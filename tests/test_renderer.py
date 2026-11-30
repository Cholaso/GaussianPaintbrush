from contextlib import closing
from dataclasses import replace

import numpy as np
import pyvista as pv
import pytest
from numpy.testing import assert_allclose

from gaussianpaintbrush.gaussian import AlignmentMode, Gaussian
from gaussianpaintbrush.mesh import SurfaceMesh
from gaussianpaintbrush.renderer import GaussianRenderer, gaussian_patch


@pytest.mark.parametrize("brush_size", [0.0, -0.2, np.nan, np.inf])
def test_placement_rejects_invalid_brush_size(brush_size):
    mesh = SurfaceMesh(pv.Triangle())
    hit = mesh.hit(0, mesh.vertices.mean(axis=0))
    with pytest.raises(ValueError):
        Gaussian.from_hit(hit, brush_size)


def test_surface_hit_to_world_space_patch():
    mesh = SurfaceMesh(pv.Sphere())
    triangle = mesh.vertices[mesh.triangles[42]]
    hit = mesh.hit(42, [0.2, 0.5, 0.3] @ triangle)
    sample = Gaussian.from_hit(hit, 0.2)
    np.testing.assert_array_equal(sample.centre, hit.position)
    assert_allclose(sample.barycentric, [0.2, 0.5, 0.3])
    assert sample.triangle_index == 42
    u, v, n = sample.orientation.T
    assert_allclose(n, hit.normal)
    assert_allclose(np.cross(u, v), hit.normal)
    assert_allclose(sample.orientation.T @ sample.orientation, np.eye(3), atol=1e-14)
    assert_allclose(np.linalg.det(sample.orientation), 1)
    assert_allclose(sample.covariance @ n, 0.01**2 * n, atol=1e-14)

    sample = replace(sample, sv=0.35)
    patch = gaussian_patch(sample)
    local = (patch.points - sample.centre) @ sample.orientation
    assert_allclose(local[:, 2], 0.02 * sample.su)
    span = 3 * np.array([sample.su, sample.sv])
    assert_allclose(local[:, :2].min(axis=0), -span)
    assert_allclose(local[:, :2].max(axis=0), span)
    assert_allclose(patch["rgba"][:, 3] / 255,
                    sample.tangent_opacity(local[:, 0], local[:, 1]), atol=0.5 / 255)


def test_pixels_show_falloff_blending_foreshortening_and_occlusion():
    mesh = SurfaceMesh(pv.Plane(i_resolution=1, j_resolution=1))
    hit = mesh.hit(0, mesh.vertices[mesh.triangles[0]].mean(axis=0))
    sample = replace(Gaussian.from_hit(hit, 0.1), colour=(1, 1, 1))
    with closing(pv.Plotter(off_screen=True, window_size=(201, 201))) as plotter:
        plotter.set_background("black")
        batch = GaussianRenderer(plotter)
        batch.add(sample)
        origin = sample.centre
        plotter.camera_position = [origin + [0, 0, 2], origin, (0, 1, 0)]
        plotter.enable_parallel_projection()
        plotter.camera.parallel_scale = 0.5025  # 20 pixels per sigma
        plotter.show(interactive=False, auto_close=False)

        def frame():
            plotter.render()
            return plotter.screenshot()[:, :, 0] / 255

        image = frame()
        offsets = np.arange(0, 61, 2)
        assert_allclose(image[100, 100 + offsets], sample.tangent_opacity(offsets / 200, 0),
                        atol=0.025)
        assert image[100, 165] == 0
        batch.add(sample)
        assert_allclose(frame()[100, 100], 1 - (1 - sample.peak_opacity)**2, atol=0.025)
        # Rotate the camera 60 degrees around the vertical. A world-space disk
        # now covers roughly half as many pixels across as it does vertically.
        plotter.camera_position = [origin + [np.sqrt(3), 0, 1], origin, (0, 1, 0)]
        mask = frame() > 0.25
        assert 0.43 < mask[100].sum() / mask[:, 100].sum() < 0.57
        plotter.camera_position = [origin + [0, 0, -2], origin, (0, 1, 0)]
        plotter.add_mesh(mesh.data, color="black", lighting=False, reset_camera=False)
        assert frame()[100, 100] == 0


def test_batched_buffers_growth_alignment_and_clear():
    mesh = SurfaceMesh(pv.Sphere())
    hit = mesh.hit(42, mesh.vertices[mesh.triangles[42]].mean(axis=0))
    sample = Gaussian.from_hit(hit, 0.1)
    with closing(pv.Plotter(off_screen=True)) as plotter:
        batch = GaussianRenderer(plotter)
        batch.add_many([sample] * 10)
        actor, dataset = batch.actor, batch.dataset
        first_points = dataset.points.copy()
        first_rgba = dataset["rgba"].copy()
        camera = [plotter.camera.position, plotter.camera.focal_point, plotter.camera.up]
        batch.add_many([replace(sample, colour=(0, 1, 0), peak_opacity=0.2)] * 30)
        assert batch.actor is actor and batch.dataset is dataset
        assert dataset.n_points == 40 * 625 and dataset.n_cells == 40 * 576
        assert_allclose(dataset.points[:6250], first_points)
        assert_allclose(dataset["rgba"][:6250], first_rgba)
        assert_allclose(dataset["rgba"][6250:, :3], np.tile([0, 255, 0], (30 * 625, 1)))
        assert_allclose([plotter.camera.position, plotter.camera.focal_point, plotter.camera.up], camera)
        assert not actor.pickable
        assert sum(name == "gaussians" for name in plotter.actors) == 1
        samples = [sample] * 10 + [replace(sample, colour=(0, 1, 0), peak_opacity=0.2)] * 30
        rgba = dataset["rgba"].copy()
        for mode in (AlignmentMode.FIXED_ORIENTATION, AlignmentMode.SURFACE_ALIGNED):
            batch.set_alignment(samples, mode)
            assert_allclose(dataset.points[:625], gaussian_patch(sample, mode).points)
            assert_allclose(dataset["rgba"], rgba)
            frame = sample.effective_orientation(mode)
            local = (dataset.points[:625] - sample.centre) @ frame
            assert_allclose(np.ptp(local, axis=0), [0.6, 0.6, 0], atol=1e-14)
        batch.set_visible(False)
        assert not actor.visibility
        batch.clear()
        assert batch.actor is None and batch.dataset.n_points == 0
        batch.add(sample)
        assert not batch.actor.visibility
