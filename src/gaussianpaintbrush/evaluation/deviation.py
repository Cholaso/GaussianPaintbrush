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


def measure_deviation(surface, records, settings, rng, *, samples_per_gaussian=32, max_gaussians=256):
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
    agreement = np.abs(np.einsum("nki,ni->nk", surface.face_normals[closest_ids],
                                 records["orientation"][:, :, 2]))
    compatible = agreement >= settings.cosine - 8 * np.finfo(float).eps
    original_regions = surface.triangle_regions[records["triangle_index"]]
    other_region = surface.triangle_regions[closest_ids] != original_regions[:, None]
    # The common pi*k^2 and the common sample count cancel in normalized weights.
    area_weights = np.repeat(records["su"] * records["sv"], samples_per_gaussian)
    result["status"] = "measured"
    for name, weights in (("equal_gaussian", np.ones(distances.size)), ("footprint_area", area_weights)):
        world = _statistics(distances.ravel(), weights)
        result[name] = {
            "world": world,
            "normalized": {key: value / surface.data.length for key, value in world.items()},
            "normal_compatible_fraction": float(np.average(compatible.ravel(), weights=weights)),
            "different_component_fraction": float(np.average(other_region.ravel(), weights=weights)),
        }
    return result
