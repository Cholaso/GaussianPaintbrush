from dataclasses import fields, replace
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianpaintbrush.construction import construct_group
from gaussianpaintbrush.gaussian import AlignmentMode, ConstructionStrategy, Gaussian
from gaussianpaintbrush.painting import BrushSettings
from gaussianpaintbrush.project import ProjectData, export_gaussians, load_project, project_record, save_project
from gaussianpaintbrush.renderer import RepresentationMode
from test_construction import setup


def project(populated=True, subdivided=False):
    surface, request = setup()
    if not subdivided:
        request = replace(request,strategy=ConstructionStrategy.SURFACE_ALIGNED)
    groups = [construct_group(surface,request)] if populated else []
    return ProjectData(surface,groups,BrushSettings(.04,colour=(.2,.4,.6),thickness_ratio=.02,
        sampling_density=3,aspect_ratio=1.5), request.strategy, request.adaptation,
        RepresentationMode.GAUSSIANS_ONLY,AlignmentMode.FIXED_ORIENTATION,
        dict(pose=[[0,0,5],[0,0,0],[0,1,0]],parallel_projection=True,parallel_scale=2,view_angle=30))


@pytest.mark.parametrize("populated,subdivided", [(False,False),(True,False),(True,True)])
def test_portable_roundtrip_all_attributes_and_settings(tmp_path,populated,subdivided):
    original = project(populated,subdivided)
    path = tmp_path / "portable.gpaint.json"
    save_project(path,original)
    restored = load_project(path)
    assert len(restored.gaussians) == len(original.gaussians)
    assert_allclose(restored.surface.vertices, original.surface.vertices,atol=1e-12)
    assert_allclose(restored.surface.triangles, original.surface.triangles)
    assert restored.brush == original.brush
    assert restored.adaptation == original.adaptation
    assert restored.representation == original.representation
    assert restored.alignment == original.alignment
    assert restored.camera == original.camera
    for before,after in zip(original.groups,restored.groups):
        assert before.limitations == after.limitations
        for first,second in zip((before.request.original,*before.gaussians),
                                (after.request.original,*after.gaussians)):
            for field in fields(Gaussian):
                a,b = getattr(first,field.name),getattr(second,field.name)
                if isinstance(a,(np.ndarray,tuple)):
                    assert_allclose(a,b,rtol=1e-12,atol=1e-12)
                else:
                    assert a == b
            assert_allclose(first.covariance,second.covariance,rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize("defect", ["version","nan","triangle","fractional_index","centre",
    "rotation","scale","group","camera","normal","missing","children"])
def test_invalid_project_rejected(tmp_path,defect):
    data = project_record(project())
    sample = data["placements"][0]["gaussians"][0]
    if defect == "version": data["version"] = 999
    elif defect == "nan": sample["su"] = float("nan")
    elif defect == "triangle": sample["triangle_index"] = 100000
    elif defect == "fractional_index": data["mesh"]["triangles"][0][0] = .5
    elif defect == "centre": sample["centre"] = [100,100,100]
    elif defect == "rotation": sample["orientation"] = np.zeros((3,3)).tolist()
    elif defect == "scale": sample["epsilon"] = 0
    elif defect == "group": sample["group_id"] = 3
    elif defect == "camera": data["camera"]["pose"][0] = data["camera"]["pose"][1]
    elif defect == "normal": sample["reference_normal"] = [0,0,0]
    elif defect == "missing": del data["mesh"]
    elif defect == "children": data["placements"][0]["gaussians"] = []
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data),encoding="utf-8")
    with pytest.raises(ValueError):
        load_project(path)


def test_corrupted_json_and_failed_atomic_save_preserve_previous_file(tmp_path,monkeypatch):
    path = tmp_path / "painting.gpaint.json"
    path.write_text("{broken",encoding="utf-8")
    with pytest.raises(ValueError): load_project(path)
    save_project(path,project())
    original_bytes = path.read_bytes()
    def fail(*args): raise PermissionError("locked destination")
    monkeypatch.setattr("gaussianpaintbrush.project.os.replace",fail)
    with pytest.raises(PermissionError): save_project(path,project(False))
    assert path.read_bytes() == original_bytes
    assert not list(tmp_path.glob("*.tmp"))


def test_export_final_children_and_covariance_metadata(tmp_path):
    state = project(True,True)
    assert len(state.gaussians) > 1
    path = tmp_path / "gaussians.json"
    export_gaussians(path,state.gaussians)
    data = json.loads(path.read_text())
    assert data["metadata"]["gaussian_count"] == len(state.gaussians)
    for record,sample in zip(data["gaussians"],state.gaussians):
        r,s = np.array(record["orientation"]),np.array(record["scales"])
        assert_allclose(record["covariance"],r @ np.diag(s*s) @ r.T,atol=1e-14)
        assert_allclose(record["centre"],sample.centre)
        assert record["opacity"] == sample.peak_opacity
