"""Authoritative float64 Gaussian/placement arrays; NumPy only.

Immutable Gaussian/PlacementGroup objects are bounded, lazy adapters for existing
construction code. Rendering and binary persistence operate on array chunks.
Identifiers survive dense compaction; row positions are not identifiers.
"""

from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import fields
import operator

import numpy as np

from .gaussian import ConstructionStrategy, Gaussian


STRATEGIES = tuple(ConstructionStrategy)
GAUSSIAN_DTYPE = np.dtype([
    ("centre", "<f8", (3,)), ("orientation", "<f8", (3, 3)),
    ("su", "<f8"), ("sv", "<f8"), ("epsilon", "<f8"),
    ("colour", "<f8", (3,)), ("peak_opacity", "<f8"),
    ("triangle_index", "<i8"), ("barycentric", "<f8", (3,)),
    ("reference_normal", "<f8", (3,)), ("group_id", "<i8"),
    ("curvatures", "<f8", (2,)), ("curvature_reliable", "?"),
    ("strategy", "u1"), ("identifier", "<u8"),
])
PLACEMENT_DTYPE = np.dtype([
    ("strategy", "u1"), ("tolerance", "<f8"),
    ("max_children", "u1"), ("max_depth", "u1"), ("limitation_set", "<u4"),
])
CHUNK_SIZE = 65536


def validate_records(records):
    """Vectorized equivalent of Gaussian invariants, without per-row objects."""
    if records.dtype != GAUSSIAN_DTYPE or records.ndim != 1:
        raise ValueError("Unsupported Gaussian array layout.")
    for start in range(0, len(records), CHUNK_SIZE):
        r = records[start:start+CHUNK_SIZE]
        for name in GAUSSIAN_DTYPE.names:
            if GAUSSIAN_DTYPE[name].base.kind == "f" and not np.isfinite(r[name]).all():
                raise ValueError(f"Nonfinite Gaussian {name}.")
        scales = np.column_stack((r["su"], r["sv"], r["epsilon"]))
        with np.errstate(over="ignore", under="ignore"):
            variances = scales*scales
        if (np.any(scales <= 0) or np.any(r["epsilon"] >= np.minimum(r["su"], r["sv"]))
                or not np.isfinite(variances).all() or np.any(variances == 0)):
            raise ValueError("Invalid Gaussian standard deviations.")
        rotation = r["orientation"]
        if (not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=1e-10, rtol=0)
                or not np.allclose(np.linalg.det(rotation), 1, atol=1e-10, rtol=0)):
            raise ValueError("Gaussian frames must be proper orthonormal rotations.")
        if (np.any((r["colour"] < 0) | (r["colour"] > 1))
                or np.any((r["peak_opacity"] < 0) | (r["peak_opacity"] > 1))):
            raise ValueError("Invalid Gaussian colour/opacity.")
        if np.any(r["triangle_index"] < 0) or np.any(r["group_id"] < 0):
            raise ValueError("Negative mesh/group association.")
        if (np.any((r["barycentric"] < -1e-7) | (r["barycentric"] > 1+1e-7))
                or not np.allclose(r["barycentric"].sum(axis=1), 1, atol=1e-10, rtol=0)):
            raise ValueError("Invalid Gaussian barycentrics.")
        if np.any(r["strategy"] >= len(STRATEGIES)):
            raise ValueError("Unknown construction strategy.")
        if not np.allclose(np.linalg.norm(r["reference_normal"], axis=1), 1, atol=1e-10, rtol=0):
            raise ValueError("Reference normals must have unit length.")
        aligned = r["strategy"] != STRATEGIES.index(ConstructionStrategy.FIXED_ORIENTATION)
        if not np.allclose(rotation[aligned, :, 2], r["reference_normal"][aligned], atol=1e-10, rtol=0):
            raise ValueError("Surface frames disagree with reference normals.")
        # Check positive definiteness including extreme condition numbers, as
        # the immutable numerical constructor does (no redundant stored Sigma).
        covariance = (rotation*variances[:, None, :]) @ rotation.transpose(0, 2, 1)
        if not np.isfinite(covariance).all() or np.any(np.linalg.eigvalsh(covariance) <= 0):
            raise ValueError("Covariance is not finite positive definite.")


class GaussianStore(Sequence):
    """Capacity-managed packed records, stable IDs and a bounded change journal."""

    def __init__(self):
        self._data = np.empty(0, dtype=GAUSSIAN_DTYPE)
        self._count = self._next_id = self.version = 0
        self._changes = deque(maxlen=128)
        self._cache = OrderedDict()

    def __len__(self):
        return self._count

    @property
    def capacity(self):
        return len(self._data)

    @property
    def allocated_bytes(self):
        return self._data.nbytes

    @property
    def records(self):
        view = self._data[:self._count].view()
        view.flags.writeable = False
        return view

    def chunks(self, size=CHUNK_SIZE):
        for start in range(0, len(self), size):
            yield self.records[start:start+size]

    def reserve(self, count):
        if count <= self.capacity:
            return
        data = np.empty(max(16, count, 2*self.capacity), dtype=GAUSSIAN_DTYPE)
        data[:self._count] = self._data[:self._count]
        self._data = data

    def _changed(self, start, stop, topology=False):
        self.version += 1
        self._changes.append((self.version, start, stop, topology))

    def changes_since(self, version):
        """Return (version, dirty ranges, topology_changed); old readers resync."""
        if version == self.version:
            return self.version, (), False
        if not self._changes or version < self._changes[0][0]-1:
            return self.version, ((0, len(self)),), True
        changes = [row for row in self._changes if row[0] > version]
        return self.version, tuple((a, b) for _, a, b, _ in changes), any(t for _, _, _, t in changes)

    def _remember(self, identifier, value):
        self._cache[identifier] = value
        self._cache.move_to_end(identifier)
        if len(self._cache) > 256:
            self._cache.popitem(last=False)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        row = self._data[index]
        identifier = int(row["identifier"])
        if identifier in self._cache:
            return self._cache[identifier]
        values = {field.name: row[field.name] for field in fields(Gaussian)}
        for name in ("group_id", "triangle_index"):
            values[name] = int(values[name])
        values["curvature_reliable"] = bool(values["curvature_reliable"])
        values["strategy"] = STRATEGIES[int(values["strategy"])]
        result = Gaussian(**values)
        self._remember(identifier, result)
        return result

    def __eq__(self, other):
        if isinstance(other, GaussianStore):
            return np.array_equal(self.records, other.records)
        if isinstance(other, (list, tuple)):
            return list(self) == list(other)
        return NotImplemented

    def copy(self):
        result = GaussianStore()
        result.append_records(self.records, validate=False, preserve_ids=True)
        result._next_id = self._next_id
        result._cache.update(self._cache)
        return result

    @classmethod
    def _adopt_array(cls, records, next_identifier):
        """Transfer a loader-owned validated-layout array without a second copy."""
        if records.dtype != GAUSSIAN_DTYPE or records.ndim != 1 or not records.flags.c_contiguous:
            raise ValueError("Invalid Gaussian array layout.")
        minimum = int(records["identifier"].max())+1 if len(records) else 0
        if type(next_identifier) is not int or not minimum <= next_identifier < 2**64:
            raise ValueError("Invalid next Gaussian identifier.")
        result = cls()
        result._data = records
        result._count, result._next_id = len(records), next_identifier
        result._changed(0, len(records), True)
        return result

    def append(self, sample):
        self.extend([sample])

    def extend(self, samples):
        if isinstance(samples, GaussianStore):
            return self.append_records(samples.records)
        if not len(samples):
            return
        records = np.empty(len(samples), dtype=GAUSSIAN_DTYPE)
        for index, sample in enumerate(samples):
            if not isinstance(sample, Gaussian):
                raise ValueError("Expected mathematical Gaussian records.")
            for field in fields(Gaussian):
                value = getattr(sample, field.name)
                records[field.name][index] = STRATEGIES.index(value) if field.name == "strategy" else value
        first = self._count
        self.append_records(records, validate=False)
        for i, sample in enumerate(samples):
            self._remember(int(self._data[first+i]["identifier"]), sample)

    def append_records(self, records, *, validate=True, preserve_ids=False):
        records = np.asarray(records)
        if records.dtype != GAUSSIAN_DTYPE or records.ndim != 1:
            raise ValueError("Unsupported Gaussian array layout.")
        if not len(records):
            return
        if validate:
            validate_records(records)
        if preserve_ids:
            identifiers = records["identifier"]
            if np.any(identifiers[1:] <= identifiers[:-1]) or (len(self) and np.any(identifiers < self._next_id)):
                raise ValueError("Gaussian identifiers must increase and not be reused.")
            next_id = int(identifiers.max())+1
        else:
            next_id = self._next_id+len(records)
        if next_id >= 2**64:
            raise ValueError("Gaussian identifier range exhausted.")
        start = len(self)
        # A caller may append a view of this collection across a capacity change.
        self.reserve(start+len(records))
        self._data[start:start+len(records)] = records
        if not preserve_ids:
            self._data["identifier"][start:start+len(records)] = np.arange(self._next_id, next_id, dtype=np.uint64)
        self._count += len(records)
        self._next_id = next_id
        self._changed(start, len(self))

    def update(self, indices, records):
        indices = self._indices(indices)
        records = np.asarray(records)
        if len(records) != len(indices):
            raise ValueError("Update length differs from index count.")
        validate_records(records)
        identifiers = self._data["identifier"][indices].copy()
        self._data[indices] = records
        self._data["identifier"][indices] = identifiers
        for identifier in identifiers:
            self._cache.pop(int(identifier), None)
        for index in indices:
            self._changed(int(index), int(index)+1)

    def _indices(self, indices):
        indices = np.asarray(indices)
        if indices.ndim == 1 and not indices.size:
            return np.empty(0, dtype=np.int64)
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= len(self)):
            raise ValueError("Indices must be a one-dimensional valid integer array.")
        if len(np.unique(indices)) != len(indices):
            raise ValueError("Duplicate indices.")
        return indices.astype(np.int64)

    def remove(self, indices):
        indices = self._indices(indices)
        if not len(indices):
            return
        keep = np.ones(len(self), dtype=bool)
        keep[indices] = False
        self._data[:keep.sum()] = self._data[:self._count][keep]
        self._count = int(keep.sum())
        self._cache.clear()
        self._changed(int(indices.min()), len(self), True)

    def clear(self):
        self._data = np.empty(0, dtype=GAUSSIAN_DTYPE)
        self._count = 0
        self._cache.clear()
        # Do not reuse identifiers after clear within this collection's lifetime.
        self._changed(0, 0, True)


class PlacementStore(Sequence):
    """Original requests and group ranges without a Python object per placement."""

    def __init__(self):
        self.gaussians = GaussianStore()
        self.originals = GaussianStore()
        self._metadata = np.empty(0, dtype=PLACEMENT_DTYPE)
        self._offsets = np.zeros(1, dtype=np.int64)
        self._limitation_sets = [()]
        self._limitation_lookup = {(): 0}
        self._count = 0

    def __len__(self):
        return self._count

    @property
    def metadata(self):
        view = self._metadata[:len(self)].view(); view.flags.writeable = False
        return view

    @property
    def offsets(self):
        view = self._offsets[:len(self)+1].view(); view.flags.writeable = False
        return view

    @property
    def limitation_sets(self):
        return tuple(self._limitation_sets)

    @property
    def allocated_bytes(self):
        return self.gaussians.allocated_bytes+self.originals.allocated_bytes+self._metadata.nbytes+self._offsets.nbytes

    def reserve(self, count):
        if count <= len(self._metadata):
            return
        capacity = max(16, count, 2*len(self._metadata))
        metadata = np.empty(capacity, dtype=PLACEMENT_DTYPE)
        offsets = np.empty(capacity+1, dtype=np.int64)
        metadata[:len(self)] = self._metadata[:len(self)]
        offsets[:len(self)+1] = self._offsets[:len(self)+1]
        self._metadata, self._offsets = metadata, offsets

    def append(self, group):
        index = len(self)
        if (not group.gaussians or len(group.gaussians) > group.request.adaptation.max_children
                or any(not isinstance(g, Gaussian) or g.strategy != group.request.strategy for g in group.gaussians)):
            raise ValueError("Invalid final placement batch or construction strategy.")
        if group.request.original.group_id != index or any(g.group_id != index for g in group.gaussians):
            raise ValueError("Placement group IDs must match insertion order.")
        self.reserve(index+1)
        self.originals.reserve(index+1)
        self.gaussians.reserve(len(self.gaussians)+len(group.gaussians))
        self.originals.append(group.request.original)
        self.gaussians.extend(group.gaussians)
        settings = group.request.adaptation
        limitations = tuple(group.limitations)
        if limitations not in self._limitation_lookup:
            self._limitation_lookup[limitations] = len(self._limitation_sets)
            self._limitation_sets.append(limitations)
        self._metadata[index] = (STRATEGIES.index(group.request.strategy), settings.tolerance,
                                 settings.max_children, settings.max_depth, self._limitation_lookup[limitations])
        self._count += 1
        self._offsets[index+1] = len(self.gaussians)

    def __getitem__(self, index):
        from .construction import PlacementGroup, PlacementRequest
        from .curvature import AdaptationSettings
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        # Build final adapters on demand so numerical updates never return a
        # stale cached group. Cache only construction originals in GaussianStore.
        row = self._metadata[index]
        request = PlacementRequest(self.originals[index], STRATEGIES[int(row["strategy"])],
            AdaptationSettings(float(row["tolerance"]), int(row["max_children"]), int(row["max_depth"])))
        start, stop = self._offsets[index:index+2]
        return PlacementGroup(request, tuple(self.gaussians[int(start):int(stop)]),
                              self._limitation_sets[int(row["limitation_set"])])

    @classmethod
    def from_groups(cls, groups):
        if isinstance(groups, cls):
            return groups
        result = cls()
        for group in groups:
            result.append(group)
        return result

    def clear(self):
        self.originals.clear()
        self.gaussians.clear()
        self._metadata = np.empty(0, dtype=PLACEMENT_DTYPE)
        self._offsets = np.zeros(1, dtype=np.int64)
        self._count = 0
        self._limitation_sets = [()]
        self._limitation_lookup = {(): 0}

    def validate(self, vertices, triangles, mesh_length):
        """Check full provenance and surface associations without group objects."""
        if (len(self.originals) != len(self) or self.metadata.dtype != PLACEMENT_DTYPE
                or self.offsets[0] != 0 or self.offsets[-1] != len(self.gaussians)):
            raise ValueError("Invalid placement array lengths/ranges.")
        metadata = self.metadata
        counts = np.diff(self.offsets)
        if (np.any(counts < 1) or np.any(counts > metadata["max_children"])
                or np.any(metadata["max_children"] < 1) or np.any(metadata["max_children"] > 64)
                or np.any(metadata["max_depth"] > 8) or np.any(metadata["strategy"] >= len(STRATEGIES))
                or not np.isfinite(metadata["tolerance"]).all() or np.any(metadata["tolerance"] <= 0)
                or np.any(metadata["limitation_set"] >= len(self._limitation_sets))):
            raise ValueError("Invalid placement budgets/settings.")
        if not self._limitation_sets or self._limitation_sets[0] != () or any(
                not isinstance(value, tuple) or any(not isinstance(message, str) for message in value)
                for value in self._limitation_sets):
            raise ValueError("Invalid placement limitation messages.")
        for store, original in ((self.originals, True), (self.gaussians, False)):
            validate_records(store.records)
            identifiers = store.records["identifier"]
            if len(identifiers) and np.any(identifiers[1:] <= identifiers[:-1]):
                raise ValueError("Gaussian identifiers must be strictly increasing.")
            for start in range(0, len(store), CHUNK_SIZE):
                records = store.records[start:start+CHUNK_SIZE]
                rows = np.arange(start, start+len(records))
                groups = rows if original else np.searchsorted(self.offsets, rows, side="right")-1
                if not np.array_equal(records["group_id"], groups):
                    raise ValueError("Gaussian group associations disagree with saved ranges.")
                if not original and not np.array_equal(records["strategy"], metadata["strategy"][groups]):
                    raise ValueError("Final construction strategies differ from placement requests.")
                indices = records["triangle_index"]
                if np.any(indices >= len(triangles)):
                    raise ValueError("Gaussian triangle index is outside the mesh.")
                associated = np.einsum("ni,nij->nj", records["barycentric"], vertices[triangles[indices]])
                if not np.allclose(associated, records["centre"], atol=1e-8*mesh_length, rtol=1e-12):
                    raise ValueError("Gaussian centre disagrees with its mesh association.")
