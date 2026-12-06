"""Portable numerical container fidelity, corruption and transactional safety."""

import io
import json
import zipfile

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from gaussianpaintbrush.project import save_project, load_project, export_gaussians
from gaussianpaintbrush.storage import PlacementStore
from test_project import project


@pytest.mark.parametrize("populated,subdivided", [(False, False), (True, False), (True, True)])
def test_binary_round_trip_exact_mathematics_provenance_settings_and_ids(tmp_path, populated, subdivided):
    before = project(populated, subdivided)
    before.groups = PlacementStore.from_groups(before.groups)
    path = tmp_path/"portable.gpaint"
    progress = []
    save_project(path, before, progress=lambda *event: progress.append(event))
    after = load_project(path)
    assert isinstance(after.groups, PlacementStore)
    assert_array_equal(after.groups.gaussians.records, before.groups.gaussians.records)
    assert_array_equal(after.groups.originals.records, before.groups.originals.records)
    assert_array_equal(after.groups.metadata, before.groups.metadata)
    assert_array_equal(after.groups.offsets, before.groups.offsets)
    assert after.groups.limitation_sets == before.groups.limitation_sets
    assert_array_equal(after.surface.vertices, before.surface.vertices)
    assert_array_equal(after.surface.triangles, before.surface.triangles)
    assert after.brush == before.brush and after.adaptation == before.adaptation
    assert after.strategy == before.strategy and after.representation == before.representation
    assert after.alignment == before.alignment and after.camera == before.camera
    assert after.groups.gaussians._next_id == before.groups.gaussians._next_id
    assert progress and progress[-1] == ("Project saved", 1, 1)
    # Loader owns each one allocated record array; no million-record copy/cache.
    assert not after.groups.gaussians._cache and after.groups.gaussians.capacity == len(after.gaussians)


def rewrite(path, modifier):
    with zipfile.ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    modifier(files)
    with zipfile.ZipFile(path, "w") as archive:
        for name, contents in files.items():
            archive.writestr(name, contents)


@pytest.mark.parametrize("defect", ["version", "count", "missing", "dtype", "nan", "group", "offsets", "id", "huge"])
def test_malformed_binary_rejected(tmp_path, defect):
    path = tmp_path/"invalid.gpaint"
    save_project(path, project())
    def damage(files):
        if defect in ("version", "count", "huge"):
            metadata = json.loads(files["manifest.json"])
            if defect == "version": metadata["version"] = 999
            elif defect == "count": metadata["gaussian_count"] = -1
            else: metadata["gaussian_count"] = 2**62
            files["manifest.json"] = json.dumps(metadata).encode()
        elif defect == "missing":
            files.pop("originals.npy")
        else:
            name = "offsets.npy" if defect == "offsets" else "gaussians.npy"
            data = np.load(io.BytesIO(files[name]), allow_pickle=False)
            if defect == "dtype": data = np.array(["unsafe"], dtype=object)
            elif defect == "nan": data["su"] = np.nan
            elif defect == "group": data["group_id"] = 99
            elif defect == "offsets": data[-1] = 0
            elif defect == "id": data["identifier"] = 9999
            stream = io.BytesIO(); np.save(stream, data, allow_pickle=defect == "dtype")
            files[name] = stream.getvalue()
    rewrite(path, damage)
    with pytest.raises(ValueError):
        load_project(path)


def test_failed_atomic_binary_write_preserves_destination(tmp_path, monkeypatch):
    path = tmp_path/"painting.gpaint"
    save_project(path, project())
    before = path.read_bytes()
    def fail(*args): raise PermissionError("locked destination")
    monkeypatch.setattr("gaussianpaintbrush.project_binary.os.replace", fail)
    with pytest.raises(PermissionError):
        save_project(path, project(False))
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_npz_export_all_attributes_and_covariance_conventions(tmp_path):
    state = project(True, True)
    state.groups = PlacementStore.from_groups(state.groups)
    path = tmp_path/"gaussians.npz"
    export_gaussians(path, state.gaussians)
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].tobytes())
        assert metadata["count"] == len(state.gaussians)
        assert data["orientations"].dtype == np.float64
        assert_array_equal(data["centres"], state.gaussians.records["centre"])
        assert_array_equal(data["opacities"], state.gaussians.records["peak_opacity"])
        assert_array_equal(data["group_ids"], state.gaussians.records["group_id"])
        for i, sample in enumerate(state.gaussians):
            rotation, scales = data["orientations"][i], data["scales"][i]
            assert_allclose(rotation @ np.diag(scales**2) @ rotation.T, sample.covariance, atol=1e-14)


def test_binary_save_preflights_loader_limits_before_replacing_file(tmp_path, monkeypatch):
    path = tmp_path/"painting.gpaint"
    save_project(path, project())
    before = path.read_bytes()
    monkeypatch.setattr("gaussianpaintbrush.project_binary.MAX_ARRAY_BYTES", 1)
    with pytest.raises(ValueError, match="payload limit"):
        save_project(path, project())
    assert path.read_bytes() == before
    monkeypatch.setattr("gaussianpaintbrush.project_binary.MAX_ARRAY_BYTES", 8*1024**3)
    monkeypatch.setattr("gaussianpaintbrush.project_binary.MAX_MANIFEST_BYTES", 1)
    with pytest.raises(ValueError, match="manifest"):
        save_project(path, project())
    assert path.read_bytes() == before
