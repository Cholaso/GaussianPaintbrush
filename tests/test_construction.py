from dataclasses import replace

import numpy as np
import pyvista as pv
import pytest
from numpy.testing import assert_allclose

from gaussianpaintbrush.construction import PlacementRequest, construct_group
from gaussianpaintbrush.curvature import AdaptationSettings
from gaussianpaintbrush.gaussian import ConstructionStrategy as Strategy
from gaussianpaintbrush.mesh import SurfaceMesh
from gaussianpaintbrush.painting import BrushSettings
from test_curvature import analytic_patch


def setup(kind="cylinder", tolerance=.0003, children=16, depth=4):
    vertices, triangles, _ = analytic_patch(kind, 25)
    surface = SurfaceMesh(pv.PolyData.from_regular_faces(vertices, triangles))
    centre = len(vertices)//2
    triangle = next(i for i,t in enumerate(surface.triangles) if centre in t)
    hit = surface.hit(triangle, surface.vertices[centre])
    original = BrushSettings(.04, opacity=.7).gaussian(hit)
    return surface, PlacementRequest(original, Strategy.CURVATURE_ADAPTIVE_SUBDIVISION,
                                    AdaptationSettings(tolerance,children,depth))


def test_flat_does_not_subdivide_and_disabled_preserves_one_primitive():
    surface, request = setup("plane")
    group = construct_group(surface, request)
    assert len(group.gaussians) == 1 and not group.limitations
    assert_allclose([group.gaussians[0].su,group.gaussians[0].sv], [.04,.04])
    for strategy in Strategy:
        result = construct_group(surface, replace(request,strategy=strategy))
        assert len(result.gaussians) == 1


def test_directional_subdivision_surface_associations_frames_and_opacity():
    surface, request = setup()
    group = construct_group(surface, request)
    assert 1 < len(group.gaussians) <= 16
    assert not group.limitations
    centres = np.array([sample.centre for sample in group.gaussians])
    assert np.ptp(centres[:,0]) > .05
    assert np.ptp(centres[:,1]) < .002
    for sample in group.gaussians:
        assert sample is not request.original
        triangle = surface.vertices[surface.triangles[sample.triangle_index]]
        assert_allclose(sample.centre, sample.barycentric @ triangle, atol=1e-12)
        assert_allclose(sample.orientation[:,2], sample.reference_normal)
        assert_allclose(sample.orientation.T @ sample.orientation, np.eye(3), atol=1e-12)
        assert_allclose(sample.orientation, surface.curvature_at(
            surface.hit(sample.triangle_index,sample.centre)).frame, atol=1e-12)
        assert np.linalg.eigvalsh(sample.covariance)[0] > 0
        assert sample.colour == request.original.colour
        assert 0 < sample.peak_opacity <= request.original.peak_opacity
        assert 4.5*np.dot(np.abs(sample.curvatures),[sample.su**2,sample.sv**2]) <= request.adaptation.tolerance*1.0001
    assert not np.any(np.all(np.isclose(centres,request.original.centre),axis=1))


def test_biaxial_subdivision_determinism_and_hard_limits():
    surface, request = setup("saddle", tolerance=.0001)
    group = construct_group(surface, request)
    assert len(group.gaussians) > 1
    centres = np.array([s.centre for s in group.gaussians])
    assert np.ptp(centres[:,0]) > .01 and np.ptp(centres[:,1]) > .01
    again = construct_group(surface, request)
    assert_allclose(centres,[s.centre for s in again.gaussians])
    for count,depth in [(1,4),(3,4),(16,0),(64,1)]:
        bounded = construct_group(surface,replace(request, adaptation=AdaptationSettings(.00001,count,depth)))
        assert len(bounded.gaussians) <= min(count,2**depth)
        assert any("budget" in limitation for limitation in bounded.limitations)


def test_failed_child_projection_keeps_valid_constrained_parent(monkeypatch):
    surface, request = setup()
    monkeypatch.setattr(surface,"project_local",lambda *args: None)
    group = construct_group(surface,request)
    assert len(group.gaussians) == 1
    assert_allclose(group.gaussians[0].centre, request.original.centre)
    assert any("projection" in limitation for limitation in group.limitations)
    assert group.gaussians[0].su < request.original.su


def test_projection_does_not_jump_to_disconnected_thin_layer():
    first = pv.Plane(i_resolution=6,j_resolution=6).triangulate()
    second = first.copy(); second.points[:,2] += .001
    surface = SurfaceMesh(first.merge(second,merge_points=False))
    hit = surface.hit(0,surface.vertices[surface.triangles[0]].mean(axis=0))
    target = hit.position + [.02,.02,.0009]
    projected = surface.project_local(target,hit,.1)
    assert projected is not None
    assert_allclose(projected.position[2],hit.position[2],atol=1e-12)
    assert surface.triangle_regions[projected.triangle_index] == surface.triangle_regions[hit.triangle_index]


def test_adaptation_without_subdivision_and_group_sampling_extent():
    surface, request = setup()
    constrained = construct_group(surface,replace(request,strategy=Strategy.CURVATURE_ADAPTIVE))
    subdivided = construct_group(surface,request)
    assert len(constrained.gaussians) == 1
    assert constrained.directional_extent([1.,0,0]) < .04
    assert subdivided.directional_extent([1.,0,0]) > constrained.directional_extent([1.,0,0])
