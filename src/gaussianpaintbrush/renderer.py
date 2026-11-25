"""World-space Gaussian patches with linearly interpolated vertex RGBA."""

import numpy as np
import pyvista as pv

from .gaussian import Gaussian


# Four intervals per standard deviation, including a vertex at the peak.
_AXIS = np.linspace(-3, 3, 25)
_U, _V = (a.ravel() for a in np.meshgrid(_AXIS, _AXIS))
_IDS = np.arange(_U.size).reshape(len(_AXIS), len(_AXIS))
_QUADS = np.stack(
    (_IDS[:-1, :-1], _IDS[:-1, 1:], _IDS[1:, 1:], _IDS[1:, :-1]), axis=-1
).reshape(-1, 4)


def gaussian_patch(sample: Gaussian) -> pv.PolyData:
    """Map one regular grid into the sample's tangent plane."""
    u, v, n = sample.orientation.T
    qu, qv = _U * sample.su, _V * sample.sv
    # Move only the rendered vertices slightly above the mesh to avoid z-fighting.
    origin = sample.centre + 0.02 * min(sample.su, sample.sv) * n
    points = origin + qu[:, None] * u + qv[:, None] * v
    patch = pv.PolyData.from_regular_faces(points, _QUADS)
    rgba = np.empty((len(points), 4), dtype=np.uint8)
    rgba[:, :3] = np.rint(255 * np.asarray(sample.colour))
    rgba[:, 3] = np.rint(255 * sample.tangent_opacity(qu, qv))
    patch.point_data["rgba"] = rgba
    return patch


class GaussianRenderer:
    """Own one unlit, non-pickable actor for the current collection."""

    def __init__(self, plotter: pv.Plotter):
        self.plotter = plotter
        self.actor: pv.Actor | None = None

    def add(self, sample: Gaussian) -> None:
        patch = gaussian_patch(sample)
        if self.actor is None:
            self.actor = self.plotter.add_mesh(
                patch, name="gaussians", scalars="rgba", rgba=True, lighting=False,
                pickable=False, show_scalar_bar=False, reset_camera=False, render=False,
            )
        else:
            mapper = self.actor.mapper
            mapper.dataset = mapper.dataset.append_polydata(patch)

    def clear(self) -> None:
        if self.actor is not None:
            self.plotter.remove_actor(self.actor, reset_camera=False, render=False)
            self.actor = None
