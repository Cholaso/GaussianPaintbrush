"""Immutable surface samples and their numerical Gaussian parameters."""

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from .geometry import FloatArray, finite_array, gaussian_covariance, local_frame

if TYPE_CHECKING:
    from .mesh import SurfaceHit


class AlignmentMode(str, Enum):
    SURFACE_ALIGNED = "surface aligned"
    FIXED_ORIENTATION = "fixed orientation"


class ConstructionStrategy(str, Enum):
    FIXED_ORIENTATION = "fixed orientation"
    SURFACE_ALIGNED = "surface aligned"
    CURVATURE_ADAPTIVE = "curvature adaptive"
    CURVATURE_ADAPTIVE_SUBDIVISION = "curvature adaptive subdivision"


@dataclass(frozen=True, eq=False)
class Gaussian:
    centre: FloatArray
    orientation: FloatArray
    su: float
    sv: float
    epsilon: float
    colour: tuple[float, float, float]
    peak_opacity: float
    triangle_index: int
    barycentric: FloatArray
    reference_normal: FloatArray
    group_id: int = 0
    curvatures: tuple[float, float] = (0.0, 0.0)
    curvature_reliable: bool = False
    strategy: ConstructionStrategy = ConstructionStrategy.SURFACE_ALIGNED

    @classmethod
    def from_hit(cls, hit: "SurfaceHit", brush_size: float, *,
                 colour: tuple[float, float, float] = (1.0, 0.27, 0.06),
                 opacity: float = 0.85) -> "Gaussian":
        """Construct a flattened Gaussian at a validated surface intersection."""
        return cls(
            centre=hit.position, orientation=local_frame(hit.normal),
            su=brush_size, sv=brush_size, epsilon=0.05 * brush_size,
            colour=colour, peak_opacity=opacity,
            triangle_index=hit.triangle_index, barycentric=hit.barycentric,
            reference_normal=hit.normal,
        )

    def tangent_opacity(self, qu: ArrayLike, qv: ArrayLike) -> FloatArray:
        """Sample peak-scaled opacity at tangent coordinates in mesh units."""
        u = np.asarray(qu, dtype=np.float64) / self.su
        v = np.asarray(qv, dtype=np.float64) / self.sv
        return self.peak_opacity * np.exp(-0.5 * (u**2 + v**2))

    def __post_init__(self) -> None:
        if type(self.group_id) is not int or self.group_id < 0:
            raise ValueError("Placement group ID must be a nonnegative integer.")
        object.__setattr__(self, "strategy", ConstructionStrategy(self.strategy))
        object.__setattr__(self, "curvatures", tuple(float(k) for k in finite_array(self.curvatures, (2,))))
        if type(self.curvature_reliable) is not bool:
            raise ValueError("Curvature reliability must be boolean.")
        gaussian_covariance(self.orientation, self.su, self.sv, self.epsilon)
        if self.epsilon >= min(self.su, self.sv):
            raise ValueError("Normal thickness must be smaller than tangent scales.")
        if not isinstance(self.triangle_index, (int, np.integer)) or self.triangle_index < 0:
            raise ValueError("Triangle index must be a nonnegative integer.")
        colour = finite_array(self.colour, (3,))
        if np.any((colour < 0) | (colour > 1)):
            raise ValueError("RGB colour components must lie in [0, 1].")
        object.__setattr__(self, "colour", tuple(float(c) for c in colour))
        if not np.isfinite(self.peak_opacity) or not 0 <= self.peak_opacity <= 1:
            raise ValueError("Peak opacity must lie in [0, 1].")
        # Copy arrays so subsequent changes to constructor inputs cannot change
        # a sample. Covariance is derived, never stored as mutable redundant data.
        for name, shape in (
            ("centre", (3,)), ("orientation", (3, 3)),
            ("barycentric", (3,)), ("reference_normal", (3,)),
        ):
            array = finite_array(getattr(self, name), shape).copy()
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if not np.isclose(self.barycentric.sum(), 1, atol=1e-10, rtol=0):
            raise ValueError("Barycentric weights must sum to one.")
        if np.any(self.barycentric < -1e-7) or np.any(self.barycentric > 1 + 1e-7):
            raise ValueError("Barycentric weights must describe a point inside a triangle.")
        if not np.isclose(np.linalg.norm(self.reference_normal), 1, atol=1e-10, rtol=0):
            raise ValueError("Reference normal must have unit length.")
        if (self.strategy != ConstructionStrategy.FIXED_ORIENTATION and
                not np.allclose(self.orientation[:,2],self.reference_normal,atol=1e-10,rtol=0)):
            raise ValueError("Surface Gaussian orientation must agree with its reference normal.")

    @property
    def covariance(self) -> FloatArray:
        return gaussian_covariance(self.orientation, self.su, self.sv, self.epsilon)

    def effective_orientation(self, mode: AlignmentMode = AlignmentMode.SURFACE_ALIGNED) -> FloatArray:
        """The stored frame always remains surface aligned, including in the baseline."""
        mode = AlignmentMode(mode)
        return self.orientation if mode == AlignmentMode.SURFACE_ALIGNED else np.eye(3)

    def effective_covariance(self, mode: AlignmentMode = AlignmentMode.SURFACE_ALIGNED) -> FloatArray:
        return gaussian_covariance(self.effective_orientation(mode), self.su, self.sv, self.epsilon)
