"""World-space Gaussian patches with linearly interpolated vertex RGBA."""

from enum import Enum
from collections.abc import Sequence

import numpy as np
import pyvista as pv
from vtkmodules.util.numpy_support import numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonDataModel import vtkCellArray

from .gaussian import AlignmentMode, Gaussian


class RepresentationMode(str, Enum):
    MESH_ONLY = "mesh only"
    GAUSSIANS_ONLY = "Gaussians only"
    COMBINED = "combined"


# Four intervals per standard deviation, including a vertex at the peak.
_AXIS = np.linspace(-3, 3, 25)
_U, _V = (a.ravel() for a in np.meshgrid(_AXIS, _AXIS))
_IDS = np.arange(_U.size).reshape(len(_AXIS), len(_AXIS))
_QUADS = np.stack(
    (_IDS[:-1, :-1], _IDS[:-1, 1:], _IDS[1:, 1:], _IDS[1:, :-1]), axis=-1
).reshape(-1, 4)


def _patch_arrays(sample: Gaussian, mode: AlignmentMode) -> tuple[np.ndarray, np.ndarray]:
    u, v, n = sample.effective_orientation(mode).T
    qu, qv = _U * sample.su, _V * sample.sv
    # Move only the rendered vertices slightly above the mesh to avoid z-fighting.
    origin = sample.centre + 0.02 * min(sample.su, sample.sv) * n
    points = origin + qu[:, None] * u + qv[:, None] * v
    rgba = np.empty((len(points), 4), dtype=np.uint8)
    rgba[:, :3] = np.rint(255 * np.asarray(sample.colour))
    rgba[:, 3] = np.rint(255 * sample.tangent_opacity(qu, qv))
    return points, rgba


def gaussian_patch(sample: Gaussian, mode: AlignmentMode = AlignmentMode.SURFACE_ALIGNED) -> pv.PolyData:
    """Map one regular grid into the effective world-space tangent plane."""
    points, rgba = _patch_arrays(sample, mode)
    patch = pv.PolyData.from_regular_faces(points, _QUADS)
    patch.point_data["rgba"] = rgba
    return patch


class GaussianRenderer:
    """Own one unlit, non-pickable actor for the current collection."""

    def __init__(self, plotter: pv.Plotter):
        self.plotter = plotter
        self.actor: pv.Actor | None = None
        self.mode = AlignmentMode.SURFACE_ALIGNED
        self.visible = True
        self._capacity = 0
        self._count = 0
        self.dataset = pv.PolyData()

    def add(self, sample: Gaussian) -> None:
        self.add_many([sample])

    def add_many(self, samples: Sequence[Gaussian]) -> None:
        """Append one event's samples, with amortized buffer growth and one actor.

        NumPy buffers are shared with VTK. Existing points and colours are copied
        only when capacity doubles, rather than for every inserted sample.
        """
        if not samples:
            return
        needed = self._count + len(samples)
        points_per_sample, cells_per_sample = len(_U), len(_QUADS)
        if needed > self._capacity:
            capacity = max(16, needed, 2 * self._capacity)
            points = np.empty((capacity * points_per_sample, 3))
            rgba = np.empty((capacity * points_per_sample, 4), dtype=np.uint8)
            used = self._count * points_per_sample
            if used:
                points[:used] = self._points[:used]
                rgba[:used] = self._rgba[:used]
            self._points, self._rgba = points, rgba
            self._connectivity = (_QUADS[None, :, :] +
                                  np.arange(capacity)[:, None, None] * points_per_sample).astype(np.int64).ravel()
            self._offsets = np.arange(capacity * cells_per_sample + 1, dtype=np.int64) * 4
            self._capacity = capacity
        for index, sample in enumerate(samples, self._count):
            region = slice(index * points_per_sample, (index + 1) * points_per_sample)
            self._points[region], self._rgba[region] = _patch_arrays(sample, self.mode)
        self._count = needed
        self.dataset.points = self._points[:needed * points_per_sample]
        self.dataset.point_data["rgba"] = self._rgba[:needed * points_per_sample]
        cells = vtkCellArray()
        count = needed * cells_per_sample
        cells.SetData(numpy_to_vtkIdTypeArray(self._offsets[:count + 1]),
                      numpy_to_vtkIdTypeArray(self._connectivity[:count * 4]))
        self.dataset.SetPolys(cells)
        self.dataset.Modified()
        if self.actor is None:
            self.actor = self.plotter.add_mesh(
                self.dataset, name="gaussians", scalars="rgba", rgba=True, lighting=False,
                pickable=False, show_scalar_bar=False, reset_camera=False, render=False,
            )
            self.actor.visibility = self.visible

    def set_alignment(self, samples: Sequence[Gaussian], mode: AlignmentMode) -> None:
        self.mode = AlignmentMode(mode)
        # Only positions change. RGBA, topology, scales and stored samples stay.
        for index, sample in enumerate(samples):
            region = slice(index * len(_U), (index + 1) * len(_U))
            self._points[region] = _patch_arrays(sample, self.mode)[0]
        if self._count:
            self.dataset.GetPoints().Modified()
            self.dataset.Modified()

    def set_visible(self, visible: bool) -> None:
        self.visible = visible
        if self.actor is not None:
            self.actor.visibility = visible

    def clear(self) -> None:
        if self.actor is not None:
            self.plotter.remove_actor(self.actor, reset_camera=False, render=False)
            self.actor = None
        self._count = self._capacity = 0
        self.dataset = pv.PolyData()
        for name in ("_points", "_rgba", "_connectivity", "_offsets"):
            if hasattr(self, name):
                delattr(self, name)
