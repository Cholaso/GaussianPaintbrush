"""Deterministic bounded placement groups and surface-projected subdivision."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from .curvature import AdaptationSettings, adaptive_scales
from .gaussian import ConstructionStrategy, Gaussian

if TYPE_CHECKING:
    from .mesh import SurfaceMesh


@dataclass(frozen=True)
class PlacementRequest:
    original: Gaussian
    strategy: ConstructionStrategy = ConstructionStrategy.SURFACE_ALIGNED
    adaptation: AdaptationSettings = AdaptationSettings()

    def __post_init__(self):
        object.__setattr__(self, "strategy", ConstructionStrategy(self.strategy))


@dataclass(frozen=True)
class PlacementGroup:
    request: PlacementRequest
    gaussians: tuple[Gaussian, ...]
    limitations: tuple[str, ...] = ()

    def directional_extent(self, direction) -> float:
        """Connected 1.5-sigma group coverage along a line through the request.

        Union local tangent ellipse intervals, rather than multiplying sampling
        density whenever a child budget was hit. Gaps through the request centre
        use a conservative individual extent. This is a coverage heuristic.
        """
        direction = np.asarray(direction, dtype=float)
        direction /= max(float(np.linalg.norm(direction)), 1e-30)
        origin = self.request.original.centre
        intervals,extents = [],[]
        for sample in self.gaussians:
            projections = sample.orientation[:, :2].T @ direction
            sigma = float(1 / max(np.linalg.norm(projections / [sample.su, sample.sv]),1e-30))
            extents.append(sigma)
            offset = (origin-sample.centre) @ sample.orientation[:,:2]/[sample.su,sample.sv]
            velocity = projections/[sample.su,sample.sv]
            a,b,c = float(velocity@velocity),float(offset@velocity),float(offset@offset-1.5**2)
            discriminant = b*b-a*c
            if a > 1e-30 and discriminant >= 0:
                root = np.sqrt(discriminant)
                intervals.append(((-b-root)/a,(-b+root)/a))
        merged = []
        for left,right in sorted(intervals):
            if merged and left <= merged[-1][1]:
                merged[-1] = (merged[-1][0],max(right,merged[-1][1]))
            else:
                merged.append((left,right))
        extent = min(extents)
        for left,right in merged:
            if left <= 0 <= right:
                extent = max(min(-left,right)/1.5,extent)
                break
        original = self.request.original
        requested = 1/max(np.linalg.norm((original.orientation[:,:2].T@direction)/
                                         [original.su,original.sv]),1e-30)
        return max(min(extent,requested),1e-30)


def construct_group(surface: "SurfaceMesh", request: PlacementRequest) -> PlacementGroup:
    original, strategy, settings = request.original, request.strategy, request.adaptation
    minimum, maximum = 1e-5 * surface.data.length, 0.1 * surface.data.length
    root_hit = surface.hit(original.triangle_index, original.centre)
    if root_hit is None:
        raise ValueError("Original placement is not on the project mesh.")
    if strategy in (ConstructionStrategy.FIXED_ORIENTATION, ConstructionStrategy.SURFACE_ALIGNED):
        rotation = np.eye(3) if strategy == ConstructionStrategy.FIXED_ORIENTATION else original.orientation
        return PlacementGroup(request, (replace(original, orientation=rotation, strategy=strategy),))
    limitations = set()

    def evaluate(hit, su, sv):
        curvature = surface.curvature_at(hit)
        if not curvature.reliable:
            limitations.add("Curvature unavailable; safe tangent frame used without an error estimate.")
        scales = adaptive_scales(su, sv, original.epsilon, curvature.values,
                                 settings.tolerance, minimum, maximum)
        if not scales.tolerance_satisfied:
            limitations.add("Minimum scale prevents the requested tolerance.")
        sample = replace(original, centre=hit.position, triangle_index=hit.triangle_index,
                         barycentric=hit.barycentric, reference_normal=hit.normal,
                         orientation=curvature.frame, su=scales.su, sv=scales.sv,
                         epsilon=scales.epsilon, curvatures=tuple(curvature.values),
                         curvature_reliable=curvature.reliable, strategy=strategy)
        return sample, curvature

    parent, curvature = evaluate(root_hit, original.su, original.sv)
    if strategy != ConstructionStrategy.CURVATURE_ADAPTIVE_SUBDIVISION:
        return PlacementGroup(request, (parent,), tuple(sorted(limitations)))

    # Each node contains its surface-specific principal frame and requested
    # dimensions. A split scales one dimension by 0.7 and offsets by 0.9 parent
    # sigma: 0.9+3*0.7=3 preserves the outer support interval, with substantial
    # overlap at the midpoint (1.286 child sigma from each centre).
    nodes = [(root_hit, original.su, original.sv, 0, parent, curvature)]
    index = 0
    while index < len(nodes):
        hit, su, sv, depth, sample, curve = nodes[index]
        error = float(4.5 * np.dot(np.abs(curve.values), np.array([su,sv])**2))
        ratios = np.array([su/sample.su, sv/sample.sv])
        needs_split = curve.reliable and error > settings.tolerance*(1+1e-10) and ratios.max() > 1.05
        if not needs_split:
            index += 1
            continue
        if depth >= settings.max_depth or len(nodes) >= settings.max_children:
            limitations.add("Subdivision budget limits requested footprint coverage.")
            index += 1
            continue
        axis = int(np.argmax(np.abs(curve.values) * np.array([su,sv])**2))
        dimensions = np.array([su,sv])
        offset = 0.9 * dimensions[axis]
        dimensions[axis] *= 0.7
        children = []
        for sign in (-1,1):
            target = hit.position + sign*offset*sample.orientation[:,axis]
            projected = surface.project_local(target, hit, max(2*offset, minimum))
            if projected is None:
                break
            child_curve = surface.curvature_at(projected)
            # Transport squared tangent dimensions as a tensor, then extract
            # diagonal variances in the child's principal frame. This resolves
            # swaps/signs without interpolating principal eigenvectors.
            tensor = sample.orientation[:,:2] @ np.diag(dimensions**2) @ sample.orientation[:,:2].T
            child_dimensions = np.sqrt(np.maximum(np.diag(
                child_curve.frame[:,:2].T @ tensor @ child_curve.frame[:,:2]), minimum**2))
            child, child_curve = evaluate(projected, *child_dimensions)
            children.append((projected, *child_dimensions, depth+1, child, child_curve))
        if len(children) != 2:
            limitations.add("Local projection failed; constrained candidate retained.")
            index += 1
            continue
        nodes[index:index+1] = children
    samples = [node[4] for node in nodes]
    if len(samples) > 1:
        # Map the parent opacity envelope to optical depth. Normalize overlaps
        # at each child centre using the sum of child basis functions there.
        # This is a local appearance heuristic, not exact alpha preservation.
        centres = np.array([s.centre for s in samples])
        difference = centres[:,None,:] - centres[None,:,:]
        basis = np.stack([s.orientation[:,:2] for s in samples])
        local = np.einsum("ijk,jkl->ijl", difference, basis)
        scales = np.array([[s.su,s.sv] for s in samples])
        overlap = np.exp(-0.5*np.sum((local/scales[None,:,:])**2,axis=2)).sum(axis=1)
        parent_local = (centres-original.centre) @ parent.orientation[:,:2]
        envelope = original.peak_opacity * np.exp(-0.5*np.sum(
            (parent_local/[original.su,original.sv])**2,axis=1))
        opacity = -np.expm1(np.log1p(-np.minimum(envelope,1-1e-12))/np.maximum(overlap,1))
        samples = [replace(sample, peak_opacity=float(alpha)) for sample,alpha in zip(samples,opacity)]
    return PlacementGroup(request, tuple(samples), tuple(sorted(limitations)))
