"""Sampled tangent-footprint distances to actual triangles, independent of curvature."""

import numpy as np
from vtkmodules.vtkCommonCore import reference
from vtkmodules.vtkCommonDataModel import vtkGenericCell

from ..geometry import local_frame


def _statistics(distances, weights):
    order = np.argsort(distances)
    sorted_distances = distances[order]
    cumulative = np.cumsum(weights[order])
    levels = cumulative[-1] * np.array([.5, .95, .99])
    median, p95, p99 = sorted_distances[np.searchsorted(cumulative, levels)]
    return {
        "mean": float(np.average(distances, weights=weights)),
        "rms": float(np.sqrt(np.average(distances**2, weights=weights))),
        "median": float(median), "p95": float(p95), "p99": float(p99),
        "max_sampled": float(sorted_distances[-1]),
    }


def boundary_topology(surface):
    """Flag edges with one incident triangle, and vertices on those edges."""
    triangles = surface.triangles
    edges = np.sort(triangles[:, [[1, 2], [2, 0], [0, 1]]], axis=-1)
    unique, inverse, counts = np.unique(edges.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True)
    vertices = np.zeros(len(surface.vertices), dtype=bool)
    vertices[unique[counts == 1].ravel()] = True
    return (counts[inverse] == 1).reshape(-1, 3), vertices[triangles]


def _boundary_hits(surface, closest_points, closest_ids, topology):
    edge_flags, vertex_flags = topology
    boundary = np.zeros(len(closest_ids), dtype=bool)
    selected = np.flatnonzero(vertex_flags[closest_ids].any(axis=1))
    if not len(selected):
        return boundary
    ids = closest_ids[selected]
    triangles = surface.vertices[surface.triangles[ids]]
    points = closest_points[selected, None, :]
    starts = triangles[:, [1, 2, 0]]
    edges = triangles[:, [2, 0, 1]] - starts
    tolerance = 1e-10 * surface.data.length
    # The closest point is already on the triangle. Its distance to the
    # supporting line therefore detects membership of the corresponding edge.
    edge_distance = np.linalg.norm(np.cross(points - starts, edges), axis=2) / np.linalg.norm(edges, axis=2)
    near_vertex = np.linalg.norm(points - triangles, axis=2) <= tolerance
    boundary[selected] = ((edge_distance <= tolerance) & edge_flags[ids] | near_vertex & vertex_flags[ids]).any(axis=1)
    return boundary


def measure_deviation(surface, records, settings, rng, *, samples_per_gaussian=32, max_gaussians=256, topology=None):
    if type(samples_per_gaussian) is not int or samples_per_gaussian < 1:
        raise ValueError("Footprint samples per Gaussian must be a positive integer.")
    if max_gaussians is not None and (type(max_gaussians) is not int or max_gaussians < 1):
        raise ValueError("Maximum evaluated Gaussians must be a positive integer or None.")
    total = len(records)
    count = total if max_gaussians is None else min(total, max_gaussians)
    result = {"gaussians_total": total, "gaussians_evaluated": count,
              "footprint_samples": count * samples_per_gaussian}
    if not count:
        return {**result, "status": "empty", "equal_gaussian": None, "footprint_area": None}
    if count < total:
        ids = np.sort(rng.choice(total, count, replace=False))
        records = records[ids]
        result["sampled_record_rows"] = ids.tolist()

    # sqrt(U) makes points uniform by area, including after scaling the disk to
    # each ellipse. Equal sample counts implement equal Gaussian weighting.
    radius, angle = rng.random((count, samples_per_gaussian, 2)).transpose(2, 0, 1)
    angle *= 2 * np.pi
    radius = settings.support_sigma * np.sqrt(radius)
    offsets = np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=-1)
    frames = records["orientation"]
    normals = frames[:, :, 2].copy()
    dominant = np.argmax(np.abs(normals), axis=1)
    normals *= np.sign(normals[np.arange(count), dominant])[:, None]
    canonical = np.stack([local_frame(normal)[:, :2] for normal in normals])
    tangents = frames[:, :, :2]
    # In world coordinates this maps a canonical disk by the symmetric square
    # root of the tangent covariance. Sign flips and equivalent changes of axes
    # now give the same finite sample set, even for circular footprints.
    local = offsets @ (canonical.transpose(0, 2, 1) @ tangents)
    local *= np.column_stack((records["su"], records["sv"]))[:, None, :]
    positions = local @ tangents.transpose(0, 2, 1)
    positions += records["centre"][:, None, :]
    distances = np.empty((count, samples_per_gaussian))
    closest_ids = np.empty(distances.shape, dtype=int)
    closest_points = np.empty_like(positions)
    cell = vtkGenericCell()
    cell_id, sub_id, squared = reference(-1), reference(0), reference(0.)
    closest = [0., 0., 0.]
    for index in np.ndindex(distances.shape):
        cell_id.set(-1)
        surface.locator.FindClosestPoint(positions[index], closest, cell, cell_id, sub_id, squared)
        if int(cell_id) < 0 or not np.isfinite(float(squared)) or float(squared) < 0:
            raise RuntimeError("The mesh locator did not return a valid closest point.")
        distances[index] = np.sqrt(float(squared))
        closest_ids[index] = int(cell_id)
        closest_points[index] = closest
    face_normals = surface.face_normals[closest_ids]
    normals = face_normals.astype(float)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    residual = positions - closest_points
    signed_normal = np.einsum("...i,...i->...", residual, normals)
    tangential = np.linalg.norm(residual - signed_normal[..., None] * normals, axis=-1)
    boundary = _boundary_hits(surface, closest_points.reshape(-1, 3), closest_ids.ravel(),
                              boundary_topology(surface) if topology is None else topology)
    agreement = np.abs(np.einsum("nki,ni->nk", face_normals, records["orientation"][:, :, 2]))
    compatible = agreement >= settings.cosine - 8 * np.finfo(float).eps
    original_regions = surface.triangle_regions[records["triangle_index"]]
    other_region = surface.triangle_regions[closest_ids] != original_regions[:, None]
    # The common pi*k^2 and the common sample count cancel in normalized weights.
    area_weights = np.repeat(records["su"] * records["sv"], samples_per_gaussian)
    result["status"] = "measured"
    def statistics(values, weights):
        world = _statistics(values.ravel(), weights)
        return {
            "world": world,
            "normalized": {key: value / surface.data.length for key, value in world.items()},
        }

    for name, weights in (("equal_gaussian", np.ones(distances.size)), ("footprint_area", area_weights)):
        boundary_distances = np.where(boundary, distances.ravel(), 0.)
        energy = float(weights @ distances.ravel()**2)
        result[name] = {
            **statistics(distances, weights),
            "normal_compatible_fraction": float(np.average(compatible.ravel(), weights=weights)),
            "different_component_fraction": float(np.average(other_region.ravel(), weights=weights)),
            "normal_displacement": statistics(np.abs(signed_normal), weights),
            "tangential_residual": statistics(tangential, weights),
            "boundary_associated": {
                **statistics(boundary_distances, weights),
                "sample_count": int(boundary.sum()),
                "sample_fraction": float(np.average(boundary, weights=weights)),
                "squared_distance_fraction": float(weights @ boundary_distances**2 / energy) if energy else None,
            },
        }
    return result
