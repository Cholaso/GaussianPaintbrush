"""Rendering backend boundary and the legacy tessellated compatibility path."""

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
_FALLOFF = np.exp(-0.5 * (_U**2 + _V**2))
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
    rgba[:, 3] = np.rint(255 * sample.peak_opacity * _FALLOFF)
    return points, rgba


def gaussian_patch(sample: Gaussian, mode: AlignmentMode = AlignmentMode.SURFACE_ALIGNED) -> pv.PolyData:
    """Map one regular grid into the effective world-space tangent plane."""
    points, rgba = _patch_arrays(sample, mode)
    patch = pv.PolyData.from_regular_faces(points, _QUADS)
    patch.point_data["rgba"] = rgba
    return patch


class LegacyGaussianRenderer:
    """Own one unlit, non-pickable actor for the current collection."""

    def __init__(self, plotter: pv.Plotter, *, name="gaussians"):
        self.plotter = plotter
        self.name = name
        self.actor: pv.Actor | None = None
        self.mode = AlignmentMode.SURFACE_ALIGNED
        self.visible = True
        self._capacity = 0
        self._count = 0
        self.max_buffer_bytes = 1024**3
        self.dataset = pv.PolyData()

    def add(self, sample: Gaussian) -> None:
        self.add_many([sample])

    def _write_positions(self, samples, offset=0):
        # Bound temporary allocation, vectorizing many patches without creating
        # a second full-collection geometry buffer. No samples/vertices omitted.
        for start in range(0,len(samples),128):
            batch = samples[start:start+128]
            frames = (np.broadcast_to(np.eye(3),(len(batch),3,3))
                      if self.mode == AlignmentMode.FIXED_ORIENTATION else
                      np.stack([sample.orientation for sample in batch]))
            scales = np.array([[s.su,s.sv] for s in batch])
            centres = np.array([s.centre for s in batch])
            origins = centres + .02*scales.min(axis=1)[:,None]*frames[:,:,2]
            points = (origins[:,None,:] +
                (scales[:,0,None]*_U)[...,None]*frames[:,None,:,0] +
                (scales[:,1,None]*_V)[...,None]*frames[:,None,:,1])
            region = slice((offset+start)*len(_U),(offset+start+len(batch))*len(_U))
            self._points[region] = points.reshape(-1,3)

    def _write_colours(self, samples, offset=0):
        for start in range(0,len(samples),128):
            batch = samples[start:start+128]
            rgba = self._rgba[(offset+start)*len(_U):
                              (offset+start+len(batch))*len(_U)].reshape(-1,len(_U),4)
            rgba[:,:,:3] = np.rint(255*np.array([s.colour for s in batch]))[:,None,:]
            rgba[:,:,3] = np.rint(255*np.array([s.peak_opacity for s in batch])[:,None]*_FALLOFF)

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
            bytes_per_sample = len(_U)*28+len(_QUADS)*40
            maximum = (self.max_buffer_bytes-8)//bytes_per_sample
            if needed > maximum:
                raise MemoryError("Legacy renderer exceeds its 1 GiB geometry budget. Use the GPU renderer.")
            capacity = min(max(16, needed, 2 * self._capacity), maximum)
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
        self._write_positions(samples,self._count)
        self._write_colours(samples,self._count)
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
                self.dataset, name=self.name, scalars="rgba", rgba=True, lighting=False,
                pickable=False, show_scalar_bar=False, reset_camera=False, render=False,
            )
            self.actor.visibility = self.visible

    def set_alignment(self, samples: Sequence[Gaussian], mode: AlignmentMode) -> None:
        self.mode = AlignmentMode(mode)
        # Only positions change. RGBA, topology, scales and stored samples stay.
        self._write_positions(samples)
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

    def initialize(self):
        pass

    def release_resources(self):
        self.clear()

    def get_statistics(self):
        return dict(backend="legacy tessellated patches", count=self._count,
                    gpu_buffer_bytes=None, renderer=None, error=None)


class GaussianRenderer:
    """Small backend boundary; legacy remains available for regression/compatibility.

    The desktop/controller explicitly select GPU by default. The legacy default
    here preserves the public geometry-helper API and original renderer tests.
    No application code needs to inspect or reconstruct polygon mathematics.
    """

    def __init__(self, plotter, *, name="gaussians", backend="legacy"):
        if backend == "gpu":
            from .gpu_renderer import GpuGaussianRenderer
            implementation = GpuGaussianRenderer(plotter, name=name)
        elif backend == "legacy":
            implementation = LegacyGaussianRenderer(plotter, name=name)
        else:
            raise ValueError(f"Unknown rendering backend: {backend}")
        object.__setattr__(self, "_backend", implementation)
        object.__setattr__(self, "backend_name", backend)

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def __setattr__(self, name, value):
        if name in ("_backend", "backend_name"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._backend, name, value)

    def add(self, sample):
        self.add_many([sample])

    def add_many(self, samples):
        self._backend.add_many(samples)

    def set_alignment(self, samples, mode):
        self._backend.set_alignment(samples, mode)

    def set_visible(self, visible):
        self._backend.set_visible(visible)

    def clear(self):
        self._backend.clear()

    def initialize(self):
        self._backend.initialize()

    def release_resources(self):
        self._backend.release_resources()

    def get_statistics(self):
        return self._backend.get_statistics()
