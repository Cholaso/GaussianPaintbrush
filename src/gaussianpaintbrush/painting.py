"""Brush validation and spatial stroke sampling, independent of VTK."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from .gaussian import Gaussian
from .geometry import finite_array

if TYPE_CHECKING:
    from .mesh import SurfaceHit

Pick = Callable[[float, float], "SurfaceHit | None"]


@dataclass(frozen=True)
class BrushSettings:
    size: float
    colour: tuple[float, float, float] = (1.0, 0.27, 0.06)
    opacity: float = 0.85
    sampling_density: float = 2.0
    thickness_ratio: float = 0.05
    aspect_ratio: float = 1.0

    def __post_init__(self) -> None:
        for name in ("size", "sampling_density", "aspect_ratio"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not np.isfinite(self.thickness_ratio) or not 0 < self.thickness_ratio <= 0.1:
            raise ValueError("Thickness ratio must lie in (0, 0.1].")
        if not 0.1 <= self.aspect_ratio <= 10:
            raise ValueError("Aspect ratio must lie in [0.1, 10].")
        if not np.isfinite(self.opacity) or not 0 <= self.opacity <= 1:
            raise ValueError("Opacity must be finite and in [0, 1].")
        colour = finite_array(self.colour, (3,))
        if np.any((colour < 0) | (colour > 1)):
            raise ValueError("Colour must be in [0, 1].")
        object.__setattr__(self, "colour", tuple(float(c) for c in colour))
        if not np.isfinite(self.spacing) or self.spacing <= 0:
            raise ValueError("Size / density must be representably positive and finite.")

    @property
    def spacing(self) -> float:
        return self.size / self.sampling_density

    def gaussian(self, hit: "SurfaceHit") -> Gaussian:
        from dataclasses import replace
        return replace(Gaussian.from_hit(hit, self.size, colour=self.colour, opacity=self.opacity),
                       sv=self.size * self.aspect_ratio,
                       epsilon=self.thickness_ratio * min(self.size, self.size * self.aspect_ratio))


class StrokeSampler:
    """Accumulate approximate surface arc length along a re-picked screen path.

    Screen segments are at most one pixel, refined to at most a quarter spacing
    in world space. Threshold crossings are re-picked, never interpolated in
    world space. Missing hits and discontinuities restart a disconnected dab.
    """

    def __init__(self, mesh_extent: float,
                 same_region: Callable[["SurfaceHit", "SurfaceHit"], bool] | None = None,
                 placement=None, spacing=None):
        if not np.isfinite(mesh_extent) or mesh_extent <= 0:
            raise ValueError("Mesh extent must be positive and finite.")
        self.mesh_extent = mesh_extent
        self.same_region = same_region
        self.placement = placement
        self.directional_spacing = spacing
        self.end()

    def _samples(self, hit, settings):
        return self.placement(hit, settings) if self.placement else [settings.gaussian(hit)]

    def end(self) -> None:
        self.active = False
        self.previous_cursor: np.ndarray | None = None
        self.previous_hit: SurfaceHit | None = None
        self.last_accepted: SurfaceHit | None = None
        self.accumulated_distance = 0.0

    def interrupt(self) -> None:
        """Break continuity but allow a held gesture to re-enter the surface."""
        self.previous_hit = None
        self.last_accepted = None
        self.accumulated_distance = 0.0

    def _continuous(self, first: "SurfaceHit", second: "SurfaceHit", spacing: float) -> bool:
        delta = second.position - first.position
        distance = float(np.linalg.norm(delta))
        if self.same_region is not None and not self.same_region(first, second):
            return False
        return (distance <= 0.05 * self.mesh_extent
                and np.dot(first.normal, second.normal) >= 0
                and abs(np.dot(delta, first.normal)) <= 0.8 * distance + 0.01 * spacing)

    def begin(self, cursor: ArrayLike, pick: Pick, settings: BrushSettings) -> list[Gaussian]:
        self.end()
        self.active = True
        return self.move(cursor, pick, settings)

    def move(self, cursor: ArrayLike, pick: Pick, settings: BrushSettings) -> list[Gaussian]:
        if not self.active:
            return []
        cursor = finite_array(cursor, (2,)).copy()
        samples: list[Gaussian] = []
        if self.previous_cursor is None:
            self.previous_cursor = cursor
            hit = pick(*cursor)
            if hit is not None:
                self.previous_hit = self.last_accepted = hit
                samples.extend(self._samples(hit, settings))
            return samples
        start = self.previous_cursor.copy()
        if np.array_equal(cursor, start):
            return samples

        def advance(a, b, hit, depth=0):
            previous = self.previous_hit
            if hit is None:
                self.interrupt()
                return
            spacing = (self.directional_spacing(previous, hit, settings)
                       if self.directional_spacing and previous is not None else settings.spacing)
            if previous is None or not self._continuous(previous, hit, spacing):
                self.interrupt()
                self.previous_hit = self.last_accepted = hit
                samples.extend(self._samples(hit, settings))
                return
            distance = float(np.linalg.norm(hit.position - previous.position))
            if distance > spacing / 4 and depth < 16:
                midpoint = (a + b) / 2
                advance(a, midpoint, pick(*midpoint), depth + 1)
                advance(midpoint, b, hit, depth + 1)
                return
            total = self.accumulated_distance + distance
            if total >= spacing and distance > 0:
                fraction = np.clip((spacing - self.accumulated_distance) / distance, 0, 1)
                crossing = a + fraction * (b - a)
                accepted = pick(*crossing)
                if accepted is None or not self._continuous(previous, accepted, spacing):
                    self.interrupt()
                    return
                # A small chord error on curved paths is expected; prevent a
                # path that loops back on itself from adding near-duplicate dabs.
                if (self.last_accepted is None or
                    np.linalg.norm(accepted.position - self.last_accepted.position) >= 0.9 * spacing):
                    samples.extend(self._samples(accepted, settings))
                    self.last_accepted = accepted
                self.accumulated_distance = max(0.0, total - spacing)
            else:
                self.accumulated_distance = total
            self.previous_hit = hit

        steps = max(1, int(np.ceil(np.linalg.norm(cursor - start))))
        a = start
        for index in range(1, steps + 1):
            b = start + (cursor - start) * (index / steps)
            advance(a, b, pick(*b))
            a = b
        self.previous_cursor = cursor
        return samples
