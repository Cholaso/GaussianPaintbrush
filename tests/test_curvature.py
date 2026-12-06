"""Analytic geometry tests for the NumPy-only curvature and scale functions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianpaintbrush.curvature import CurvatureField, AdaptationSettings, adaptive_scales


def analytic_patch(kind, resolution=15):
    u, v = np.meshgrid(np.linspace(-0.2, 0.2, resolution),
                       np.linspace(-0.2, 0.2, resolution))
    if kind == "sphere":
        r = 2
        vertices = np.stack((u, v, np.sqrt(r*r-u*u-v*v)), axis=-1)
        normals = vertices / r
    elif kind == "cylinder":
        r = 2
        vertices = np.stack((r*np.sin(u), v, r*np.cos(u)), axis=-1)
        normals = np.stack((np.sin(u), np.zeros_like(u), np.cos(u)), axis=-1)
    else:
        a, b = (2, -1) if kind == "saddle" else (0, 0)
        vertices = np.stack((u, v, (a*u*u+b*v*v)/2), axis=-1)
        normals = np.stack((-a*u, -b*v, np.ones_like(u)), axis=-1)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    ids = np.arange(u.size).reshape(u.shape)
    triangles = np.concatenate((np.stack((ids[:-1,:-1],ids[:-1,1:],ids[1:,1:]),axis=-1).reshape(-1,3),
                               np.stack((ids[:-1,:-1],ids[1:,1:],ids[1:,:-1]),axis=-1).reshape(-1,3)))
    return vertices.reshape(-1,3), triangles, normals.reshape(-1,3)


@pytest.mark.parametrize("kind,expected", [
    ("plane", [0,0]), ("sphere", [-0.5,-0.5]),
    ("cylinder", [-0.5,0]), ("saddle", [-1,2]),
])
def test_signed_curvatures_and_frames(kind, expected):
    vertices, triangles, normals = analytic_patch(kind)
    field = CurvatureField(vertices, triangles, normals)
    middle = len(vertices)//2
    sample = field.at([middle]*3, [1,0,0], normals[middle])
    assert sample.reliable
    assert_allclose(sample.values, expected, atol=0.012)
    assert_allclose(sample.frame.T @ sample.frame, np.eye(3), atol=1e-12)
    assert_allclose(np.linalg.det(sample.frame), 1)
    assert_allclose(sample.frame[:,2], normals[middle])
    if kind == "cylinder":
        assert abs(sample.frame[:,1] @ [0,1,0]) > .999
    if kind == "saddle":
        assert abs(sample.frame[:,0] @ [0,1,0]) > .999


def test_interpolation_uses_tensors_and_boundary_estimates_are_finite():
    vertices, triangles, normals = analytic_patch("sphere")
    field = CurvatureField(vertices, triangles, normals)
    for ids in triangles[::19]:
        normal = np.array([.2,.3,.5]) @ normals[ids]
        sample = field.at(ids, [.2,.3,.5], normal)
        assert sample.reliable
        assert_allclose(sample.values, [-.5,-.5], atol=.003)
    assert np.all(np.isfinite(field.tensors))


def test_rank_deficient_and_invalid_normals_have_explicit_safe_fallback():
    vertices = np.array([[0.,0,0],[1,0,0],[2,0,0]])
    for normals in (np.tile([0,0,1.],(3,1)), np.zeros((3,3))):
        field = CurvatureField(vertices, [[0,1,2]], normals)
        sample = field.at([0,1,2], [.3,.3,.4], [0,0,1])
        assert not sample.reliable
        assert_allclose(sample.values, 0)
        assert_allclose(sample.frame.T @ sample.frame, np.eye(3))


def test_scales_flat_anisotropic_negative_biaxial_and_thickness():
    def scale(k, tolerance=.01):
        return adaptive_scales(.2,.15,.01,k,tolerance,.00001,1)
    flat = scale([0,0])
    assert_allclose([flat.su,flat.sv,flat.epsilon], [.2,.15,.01])
    curved = scale([4,0])
    assert curved.su < flat.su and curved.sv == flat.sv
    assert curved.tolerance_satisfied
    assert_allclose(curved.su, np.sqrt(.02/4)/3)
    assert scale([-4,0]) == curved
    both = scale([4,-4])
    assert both.su < .2 and both.sv < .15
    assert both.estimated_error == pytest.approx(.01)
    assert both.epsilon <= .1 * min(both.su,both.sv)
    assert scale([8,0]).su < curved.su
    assert scale([4,0],.04).su > curved.su


def test_scale_floor_does_not_claim_tolerance_satisfaction():
    result = adaptive_scales(.1,.1,.005,[100,100],1e-12,.001,1)
    assert not result.tolerance_satisfied
    assert result.estimated_error > 1e-12
    assert result.su == .001


@pytest.mark.parametrize("changes", [dict(tolerance=0),dict(tolerance=np.nan),
    dict(max_children=0),dict(max_children=65),dict(max_children=2.5),dict(max_depth=9)])
def test_invalid_adaptation_settings(changes):
    with pytest.raises(ValueError):
        AdaptationSettings(**changes)
