"""Union of Gaussian support tests on independent reference samples."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CoverageSettings:
    support_sigma: float = 3.
    distance_fraction: float = .005
    normal_angle_deg: float = 30.

    def __post_init__(self):
        if not np.isfinite(self.support_sigma) or self.support_sigma <= 0:
            raise ValueError("Support must be finite and positive.")
        if not np.isfinite(self.distance_fraction) or self.distance_fraction < 0:
            raise ValueError("Evaluation distance fraction must be finite and nonnegative.")
        if not 0 <= self.normal_angle_deg <= 90:
            raise ValueError("Normal agreement angle must be in [0, 90] degrees.")

    @property
    def cosine(self):
        return 0. if self.normal_angle_deg == 90 else np.cos(np.deg2rad(self.normal_angle_deg))


class SampleTree:
    """Median-split bounding volume hierarchy over one shared evaluation set."""

    def __init__(self, positions):
        centres, half_widths, branches, leaves = [], [], [], []

        def build(indices):
            points = positions[indices]
            lower, upper = points.min(axis=0), points.max(axis=0)
            extent = (upper - lower) / 2
            node = len(centres)
            centres.append(lower + extent)
            half_widths.append(extent)
            branches.append((-1, -1))
            leaves.append(None)
            if len(indices) <= 24:
                leaves[node] = indices
            else:
                middle = len(indices) // 2
                axis = int(np.argmax(extent))
                ordered = indices[np.argpartition(points[:, axis], middle)]
                branches[node] = (build(ordered[:middle]), build(ordered[middle:]))
            return node

        build(np.arange(len(positions)))
        self.centres = np.array(centres)
        self.half_widths = np.array(half_widths)
        self.branches = np.array(branches)
        self.leaves = leaves

    def candidates(self, centre, tangents, semiaxes):
        # A projected AABB gives a conservative interval on each tangent axis.
        # The closest point of that rectangle to the ellipse origin gives a
        # lower bound on elliptical radius, even for an unlimited normal offset.
        basis = np.abs(tangents)
        nodes = np.array([0])
        found = []
        while len(nodes):
            offsets = self.centres[nodes] - centre
            projected = np.abs(offsets @ tangents)
            half_width = self.half_widths[nodes] @ basis
            slack = 16 * np.finfo(float).eps * (np.abs(offsets) @ basis + half_width + semiaxes)
            nearest = np.maximum(projected - half_width - slack, 0) / semiaxes
            nodes = nodes[np.einsum("ij,ij->i", nearest, nearest) <= 1]
            children = self.branches[nodes]
            found.extend(self.leaves[node] for node in nodes[children[:, 0] < 0])
            nodes = children[children[:, 0] >= 0].ravel()
        return np.concatenate(found) if found else np.empty(0, dtype=int)


def classify_coverage(samples, records, settings, diagonal, *, brute_force=False, tree=None):
    """Per-point codes 0 (none), 1 (footprint), 2 (+distance), 3 (+normal).

    The same Gaussian must satisfy all criteria in each cumulative stage. The
    brute-force mode enumerates every point for each Gaussian and serves as the
    reference for the accelerated candidate search.
    """
    if not len(samples):
        raise ValueError("Coverage requires at least one reference sample.")
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("Coverage requires a positive, finite mesh diagonal.")
    codes = np.zeros(len(samples), dtype=np.uint8)
    if not len(records):
        return codes
    if not brute_force and tree is None:
        tree = SampleTree(samples.positions)
    all_indices = np.arange(len(samples))
    distance = diagonal * settings.distance_fraction
    remaining = len(samples)
    for gaussian in records:
        centre, frame = gaussian["centre"], gaussian["orientation"]
        semiaxes = settings.support_sigma * np.array([gaussian["su"], gaussian["sv"]])
        ids = all_indices if brute_force else tree.candidates(centre, frame[:, :2], semiaxes)
        ids = ids[codes[ids] < 3]
        offsets = samples.positions[ids] - centre
        local = offsets @ frame[:, :2] / semiaxes
        inside = np.einsum("ij,ij->i", local, local) <= 1
        ids = ids[inside]
        codes[ids] = np.maximum(codes[ids], 1)
        ids = ids[np.abs(offsets[inside] @ frame[:, 2]) <= distance]
        codes[ids] = np.maximum(codes[ids], 2)
        agreement = np.abs(samples.normals[ids] @ frame[:, 2])
        ids = ids[agreement >= settings.cosine - 8 * np.finfo(float).eps]
        codes[ids] = 3
        remaining -= len(ids)
        if remaining == 0 and not brute_force:
            break
    return codes


def coverage_summary(codes, curvature, edges):
    """Summarize cumulative coverage fractions and dimensionless curvature bins."""
    def summarize(values):
        total = len(values)
        result = {"samples": total}
        for code, name in enumerate(("footprint_only", "with_distance", "all_constraints"), start=1):
            count = int(np.count_nonzero(values >= code))
            result[name + "_count"] = count
            result[name] = count / total if total else None
        return result

    groups = []
    lower = 0.
    for upper in (*edges, None):
        selected = np.isfinite(curvature) & (curvature >= lower)
        if upper is not None:
            selected &= curvature < upper
        groups.append({"lower": lower, "upper": upper, **summarize(codes[selected])})
        lower = upper
    groups.append({"unreliable": True, **summarize(codes[~np.isfinite(curvature)])})
    summary = summarize(codes)
    return {**summary, "coverage": summary["all_constraints"], "by_curvature": groups}
