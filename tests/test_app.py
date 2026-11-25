"""Offscreen VTK integration checks; these do not certify physical UI input."""

import numpy as np
import pyvista as pv
import pytest
from numpy.testing import assert_allclose

from gaussianpaintbrush.app import Application
from gaussianpaintbrush.mesh import SurfaceMesh


@pytest.fixture
def application():
    app = Application(off_screen=True)
    app.plotter.window_size = (480, 360)
    app.plotter.show(auto_close=False, interactive=False)
    try:
        yield app
    finally:
        app.plotter.close()


def assert_valid_hit(app, hit):
    assert hit is not None
    triangle = app.surface.vertices[app.surface.triangles[hit.triangle_index]]
    assert_allclose(hit.barycentric @ triangle, hit.position, atol=1e-7)
    assert np.all(hit.barycentric >= -1e-7)
    assert_allclose(np.linalg.norm(hit.normal), 1, atol=1e-12)


def test_default_scene_renders_and_picks_after_camera_changes(application):
    app = application
    for position in [(0, 0, 5), (4, -3, 2), (-2, 4, 3)]:
        app.plotter.camera_position = [position, (0, 0, 0), (0, 1, 0)]
        app.plotter.camera.zoom(1.2)
        app.plotter.render()
        hit = app.inspect(245, 177)
        assert_valid_hit(app, hit)
        assert "picked-point" in app.plotter.actors
        assert "picked-normal" in app.plotter.actors
        # Debug actors must not intercept the next pick at the same pixel.
        again = app.inspect(245, 177)
        assert_valid_hit(app, again)
        assert_allclose(again.position, hit.position)
    image = app.plotter.screenshot(return_img=True)
    assert image.shape[:2] == (360, 480)
    assert np.ptp(image) > 0


def test_empty_space_clears_selection(application):
    app = application
    assert_valid_hit(app, app.inspect(240, 180))
    assert app.inspect(1, 1) is None
    assert app.last_hit is None
    assert "picked-point" not in app.plotter.actors
    assert "picked-normal" not in app.plotter.actors


def test_nearest_surface_is_picked_and_other_actors_ignored(application):
    app = application
    points = np.array([
        [-1, -1, 0], [1, -1, 0], [0, 1, 0],
        [-1, -1, 0.5], [1, -1, 0.5], [0, 1, 0.5],
    ], dtype=float)
    surface = SurfaceMesh(pv.PolyData(points, [3, 0, 1, 2, 3, 3, 4, 5]))
    app.set_surface(surface, "Two layers")
    app.plotter.camera_position = [(0, 0, 5), (0, 0, 0), (0, 1, 0)]
    app.plotter.add_mesh(pv.Sphere(radius=0.25, center=(0, 0, 1.5)), pickable=True)
    app.plotter.render()
    hit = app.inspect(240, 180)
    assert_valid_hit(app, hit)
    assert hit.triangle_index == 1
    assert_allclose(hit.position[2], 0.5, atol=1e-12)


def test_mesh_change_clears_markers_and_retargets_picker(application, tmp_path):
    app = application
    assert_valid_hit(app, app.inspect(240, 180))
    old_picker = app.picker
    app.select_procedural("torus")
    assert app.picker is not old_picker
    assert app.last_hit is None
    assert "picked-normal" not in app.plotter.actors
    assert app.picker.surface is app.surface
    path = tmp_path / "triangle.vtp"
    pv.Triangle().save(path)
    assert app.import_mesh(path)
    assert app.surface.data.n_cells == 1
    current = app.surface
    assert not app.import_mesh(tmp_path / "missing.obj")
    assert app.surface is current


def test_picker_rejects_nonfinite_screen_coordinates(application):
    assert application.picker.pick(np.nan, 10, application.plotter.renderer) is None


def test_click_inspects_but_drag_does_not(application):
    app = application
    interactor = app.plotter.iren
    interactor._mouse_left_button_click(240, 180)
    assert_valid_hit(app, app.last_hit)
    app.clear_markers()
    camera_before = np.array(app.plotter.camera.position)
    interactor._mouse_left_button_press(240, 180)
    interactor._mouse_move(260, 180)
    assert not np.allclose(app.plotter.camera.position, camera_before)
    # Returning to the original position still counts as a drag.
    interactor._mouse_move(240, 180)
    interactor._mouse_left_button_release()
    assert app.last_hit is None


def test_camera_pan_and_zoom_events(application):
    app = application
    interactor = app.plotter.iren
    camera_before = np.array(app.plotter.camera.position)
    interactor._mouse_middle_button_press(240, 180)
    interactor._mouse_move(260, 180)
    interactor._mouse_middle_button_release()
    assert not np.allclose(app.plotter.camera.position, camera_before)
    distance_before = app.plotter.camera.distance
    interactor.interactor.MouseWheelForwardEvent()
    assert app.plotter.camera.distance < distance_before


def test_placement_gesture_count_and_clear(application):
    app = application
    iren = app.plotter.iren
    iren._mouse_left_button_press(240, 180)
    iren._mouse_move(240, 180)
    assert len(app.gaussians) == 0
    iren._mouse_left_button_release()
    assert len(app.gaussians) == 1
    first = app.gaussians[0]
    iren._mouse_left_button_click(240, 180)
    second = app.gaussians[1]
    assert_allclose(second.centre, first.centre)
    assert second.triangle_index == first.triangle_index
    actor = app.gaussian_renderer.actor
    assert not actor.pickable
    iren._mouse_left_button_click(1, 1)
    iren._mouse_left_button_press(240, 180)
    iren._mouse_move(280, 180)
    iren._mouse_left_button_release()
    app.pick_at_cursor()
    assert len(app.gaussians) == 2
    assert app.plotter.actors["gaussian-count"].GetText(1) == "Gaussians: 2"
    app.clear_gaussians()
    assert not app.gaussians
    assert "gaussians" not in app.plotter.actors
    assert app.plotter.actors["gaussian-count"].GetText(1) == "Gaussians: 0"


def test_place_on_hidden_surface_and_switch_mesh(application, tmp_path):
    app = application
    first = app.place(240, 180)
    actor = app.gaussian_renderer.actor
    app.toggle_mesh()
    assert not app.picker.actor.visibility and actor.visibility
    second = app.place(240, 180)
    assert_allclose(first.centre, second.centre)
    assert app.gaussian_renderer.actor is actor
    assert not app.picker.actor.visibility
    assert not app.import_mesh(tmp_path / "missing.obj")
    assert app.gaussians == [first, second]
    assert app.gaussian_renderer.actor is actor
    app.select_procedural("torus")
    assert app.picker.actor.visibility
    assert not app.gaussians and "gaussians" not in app.plotter.actors
    # Aim at the torus tube, away from its central hole.
    app.plotter.camera_position = [(1, 0, 5), (1, 0, 0), (0, 1, 0)]
    app.plotter.render()
    assert app.place(240, 180) is not None


@pytest.mark.parametrize("extent", [0.001, 40])
def test_brush_size_tracks_mesh_extent(application, extent):
    plane = pv.Plane(i_size=extent, j_size=extent)
    application.set_surface(SurfaceMesh(plane), "Plane")
    sample = application.place(240, 180)
    assert_allclose([sample.su, sample.sv, sample.epsilon],
                    extent * np.sqrt(2) * 0.025 * np.array([1, 1, 0.05]))
