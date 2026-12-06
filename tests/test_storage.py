"""Packed authoritative storage tests, independent of VTK and OpenGL."""

from dataclasses import fields, replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from gaussianpaintbrush.construction import PlacementGroup, PlacementRequest
from gaussianpaintbrush.gaussian import Gaussian, ConstructionStrategy
from gaussianpaintbrush.storage import GaussianStore, PlacementStore, GAUSSIAN_DTYPE, validate_records


def sample(group_id=0):
    return Gaussian(np.array([.2, .3, 0.]), np.eye(3), .1, .05, .001, (.2, .4, .6), .7,
                    0, np.array([.5, .2, .3]), np.array([0., 0., 1.]), group_id=group_id)


def test_packed_records_preserve_every_field_and_float64_precision():
    original = sample()
    store = GaussianStore()
    store.extend([original])
    assert store.records.dtype == GAUSSIAN_DTYPE
    assert store.records.dtype["orientation"].base == np.float64
    assert store[0] is original
    restored = GaussianStore()
    restored.append_records(store.records)
    for field in fields(Gaussian):
        actual, expected = getattr(restored[0], field.name), getattr(original, field.name)
        if isinstance(expected, (np.ndarray, tuple)):
            assert_array_equal(actual, expected)
        else:
            assert actual == expected
    assert_allclose(restored[0].covariance, original.covariance, atol=0, rtol=0)
    with pytest.raises(ValueError):
        store.records["su"][0] = 1


def test_growth_change_ranges_ids_update_remove_and_clear():
    store = GaussianStore()
    store.extend([sample()]*10)
    original = store.records.copy()
    version = store.version
    store.extend([sample()]*100)
    assert store.capacity >= 110
    assert_array_equal(store.records[:10], original)
    current, ranges, topology = store.changes_since(version)
    assert ranges == ((10, 110),) and not topology
    changed = store.records[[2, 9]].copy()
    changed["peak_opacity"] = .3
    store.update([2, 9], changed)
    assert store[2].peak_opacity == .3
    assert_array_equal(store.records["identifier"][[2, 9]], original["identifier"][[2, 9]])
    store.remove([0, 2, 8])
    assert len(store) == 107
    assert not np.isin([0, 2, 8], store.records["identifier"]).any()
    assert store.changes_since(current)[2]
    previous_max = int(store.records["identifier"].max())
    store.clear(); store.append(sample())
    assert len(store) == 1 and int(store.records["identifier"][0]) > previous_max
    assert store.changes_since(0)[2]


@pytest.mark.parametrize("field,value", [
    ("su", 0), ("epsilon", .2), ("centre", np.inf), ("peak_opacity", 2),
    ("strategy", 255), ("triangle_index", -1), ("group_id", -1),
    ("reference_normal", 0), ("orientation", 0), ("barycentric", 1),
])
def test_invalid_batch_fails_without_mutating_collection(field, value):
    store = GaussianStore(); store.append(sample())
    before = store.records.copy()
    invalid = before.copy(); invalid[field] = value
    with pytest.raises(ValueError):
        store.append_records(invalid)
    assert_array_equal(store.records, before)


def test_large_batch_does_not_create_one_python_object_per_record():
    seed = GaussianStore(); seed.append(sample())
    records = np.repeat(seed.records, 100000)
    store = GaussianStore(); store.append_records(records)
    assert len(store) == 100000 and not store._cache
    assert store.allocated_bytes == store.capacity*GAUSSIAN_DTYPE.itemsize
    assert len(list(store.chunks())) == 2
    for _ in range(200):
        store.append(sample())
    assert len(store._changes) <= 128 and len(store._cache) <= 256


def test_placement_arrays_preserve_requests_children_and_limitations():
    store = PlacementStore()
    for i in range(3):
        original = sample(i)
        group = PlacementGroup(PlacementRequest(original),
            (original, replace(original, peak_opacity=.4)), ("Limited coverage",))
        store.append(group)
    assert_array_equal(store.offsets, [0, 2, 4, 6])
    assert store.limitation_sets == ((), ("Limited coverage",))
    assert store[-1].request.original.group_id == 2
    assert len(store[-1].gaussians) == 2
    assert store[-1].limitations == ("Limited coverage",)
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    store.validate(vertices, np.array([[0, 1, 2]]), np.sqrt(2))
    broken = store.gaussians.records[[0]].copy(); broken["centre"] += 1
    store.gaussians.update([0], broken)
    with pytest.raises(ValueError, match="mesh association"):
        store.validate(vertices, np.array([[0, 1, 2]]), np.sqrt(2))


def test_preserved_identifiers_are_strictly_increasing():
    store = GaussianStore(); store.extend([sample()]*3)
    invalid = store.records.copy(); invalid["identifier"] = [0, 1, 1]
    with pytest.raises(ValueError):
        GaussianStore().append_records(invalid, preserve_ids=True)


def test_copy_preserves_identifier_high_water_after_removal_and_clear():
    store = GaussianStore(); store.extend([sample()]*10)
    store.remove([9])
    copied = store.copy(); copied.append(sample())
    assert int(copied.records["identifier"][-1]) == 10
    store.clear()
    copied = store.copy(); copied.append(sample())
    assert int(copied.records["identifier"][0]) == 10
