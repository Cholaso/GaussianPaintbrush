"""Offscreen VTK integration checks; these do not certify physical UI input."""

import numpy as np
import pyvista as pv
import pytest
from numpy.testing import assert_allclose

from gaussianpaintbrush.app import Application
from gaussianpaintbrush.mesh import SurfaceMesh
from gaussianpaintbrush.gaussian import AlignmentMode
from gaussianpaintbrush.renderer import RepresentationMode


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


def sample_attributes(sample):
    return (sample.centre.copy(), sample.orientation.copy(), sample.su, sample.sv,
            sample.epsilon, sample.colour, sample.peak_opacity, sample.triangle_index,
            sample.barycentric.copy(), sample.reference_normal.copy())


def camera_pose(plotter):
    return np.array([plotter.camera.position, plotter.camera.focal_point, plotter.camera.up])


def test_continuous_gesture_stationary_release_and_camera(application):
    app = application
    iren = app.plotter.iren
    app.toggle_paint_mode()
    camera = camera_pose(app.plotter)
    iren._mouse_left_button_press(210, 180)
    assert len(app.gaussians) == 1
    for _ in range(10):
        iren._mouse_move(210, 180)
    assert len(app.gaussians) == 1
    iren._mouse_move(270, 180)
    assert len(app.gaussians) > 5
    iren._mouse_left_button_release()
    count = len(app.gaussians)
    iren._mouse_move(290, 180)
    assert len(app.gaussians) == count
    assert not app.stroke.active
    assert_allclose(camera_pose(app.plotter), camera)
    for sample in app.gaussians:
        triangle = app.surface.vertices[app.surface.triangles[sample.triangle_index]]
        assert_allclose(sample.centre, sample.barycentric @ triangle, atol=1e-7)
    iren._mouse_middle_button_press(240, 180)
    iren._mouse_move(260, 180)
    iren._mouse_middle_button_release()
    iren.interactor.MouseWheelForwardEvent()
    assert len(app.gaussians) == count
    assert not np.allclose(camera_pose(app.plotter), camera)


@pytest.mark.parametrize("representation", list(RepresentationMode))
def test_painting_in_every_representation(application, representation):
    app = application
    app.set_representation(representation)
    app.toggle_paint_mode()
    iren = app.plotter.iren
    iren._mouse_left_button_press(220, 180)
    iren._mouse_move(260, 180)
    iren._mouse_left_button_release()
    assert len(app.gaussians) > 2
    assert app.picker.actor.visibility == (representation != RepresentationMode.GAUSSIANS_ONLY)
    assert app.gaussian_renderer.actor.visibility == (representation != RepresentationMode.MESH_ONLY)
    assert not app.gaussian_renderer.actor.pickable
    # The Gaussian actor must never replace the target, even when visible.
    hit = app.picker.pick(240, 180, app.plotter.renderer)
    assert_valid_hit(app, hit)


def test_comparisons_are_reversible_and_preserve_samples(application):
    app = application
    app.place(240, 180)
    app.place(250, 180)
    original = [sample_attributes(s) for s in app.gaussians]
    positions = app.gaussian_renderer.dataset.points.copy()
    rgba = app.gaussian_renderer.dataset["rgba"].copy()
    camera = camera_pose(app.plotter)
    brush = app.brush
    for representation in RepresentationMode:
        app.set_representation(representation)
        for alignment in (AlignmentMode.FIXED_ORIENTATION, AlignmentMode.SURFACE_ALIGNED):
            app.set_alignment(alignment)
            assert app.representation_mode == representation
            assert app.brush is brush
            assert_allclose(camera_pose(app.plotter), camera)
            assert_allclose(app.gaussian_renderer.dataset["rgba"], rgba)
            assert len(app.gaussians) == 2
            for sample, before in zip(app.gaussians, original):
                for actual, expected in zip(sample_attributes(sample), before):
                    assert_allclose(actual, expected)
        assert_allclose(app.gaussian_renderer.dataset.points, positions)


def test_fixed_creation_settings_and_clear_preserve_unrelated_state(application):
    app = application
    app.set_alignment(AlignmentMode.FIXED_ORIENTATION)
    first = app.place(240, 180)
    before = sample_attributes(first)
    app.update_brush(size=app.brush.size * 1.5, colour=(0, 0.5, 1), opacity=0.3,
                     sampling_density=3)
    second = app.place(250, 180)
    assert second.su == app.brush.size
    assert second.colour == (0, 0.5, 1) and second.peak_opacity == 0.3
    for actual, expected in zip(sample_attributes(first), before):
        assert_allclose(actual, expected)
    assert_allclose(second.orientation[:, 2], second.reference_normal)
    assert_allclose(second.effective_orientation(app.alignment_mode), np.eye(3))
    app.set_representation(RepresentationMode.GAUSSIANS_ONLY)
    camera = camera_pose(app.plotter)
    brush, surface = app.brush, app.surface
    app.clear_gaussians()
    assert app.surface is surface and app.brush is brush
    assert app.representation_mode == RepresentationMode.GAUSSIANS_ONLY
    assert app.alignment_mode == AlignmentMode.FIXED_ORIENTATION
    assert not app.picker.actor.visibility
    assert_allclose(camera_pose(app.plotter), camera)
    assert app.gaussian_renderer.dataset.n_points == 0
    assert app.gaussians == []


def test_mesh_change_ends_stroke_and_invalidates_associations(application):
    app = application
    app.toggle_paint_mode()
    app.plotter.iren._mouse_left_button_press(240, 180)
    old_stroke, old_picker = app.stroke, app.picker
    app.select_procedural("torus")
    assert not old_stroke.active and old_stroke.previous_hit is None
    assert app.stroke is not old_stroke and app.picker is not old_picker
    assert app.stroke.previous_cursor is app.stroke.last_accepted is None
    assert not app.gaussians and app.gaussian_renderer.actor is None
    assert app.brush.size == pytest.approx(0.025 * app.surface.data.length)
    assert app._sliders["size"].GetRepresentation().GetValue() == pytest.approx(app.brush.size)


@pytest.mark.parametrize("paint", [False, True])
def test_ui_controls_do_not_paint_or_move_camera(application, paint):
    app = application
    if paint:
        app.toggle_paint_mode()
    iren = app.plotter.iren
    camera = camera_pose(app.plotter)
    size = app.brush.size
    # Real VTK widget events, in the reserved panel on the right.
    iren._mouse_left_button_press(425, 277)
    iren._mouse_move(450, 277)
    iren._mouse_left_button_release()
    assert not app.gaussians
    assert app.brush.size != size
    assert_allclose(camera_pose(app.plotter), camera)
    # Text and count areas also cannot initiate strokes.
    for x, y in [(240, 350), (240, 10), (450, 100)]:
        iren._mouse_left_button_click(x, y)
    assert not app.gaussians


def test_exit_and_ui_entry_terminate_gesture(application):
    app = application
    app.toggle_paint_mode()
    iren = app.plotter.iren
    iren._mouse_left_button_press(240, 180)
    iren._mouse_move(450, 180)
    assert not app.stroke.active
    count = len(app.gaussians)
    iren._mouse_move(240, 180)
    assert len(app.gaussians) == count
    iren._mouse_left_button_release()
    iren._mouse_left_button_press(240, 180)
    iren.interactor.InvokeEvent("LeaveEvent")
    assert not app.stroke.active and app.stroke.previous_hit is None


@pytest.mark.parametrize("factor", [0.0001, 0.2])
def test_application_brush_size_limits(application, factor):
    with pytest.raises(ValueError, match="size limits"):
        application.update_brush(size=factor * application.surface.data.length)


def test_torus_stroke_batches_render_and_handles_hidden_target(application, monkeypatch):
    app = application
    app.select_procedural("torus")
    app.plotter.camera_position = [(1, 0, 5), (1, 0, 0), (0, 1, 0)]
    app.set_representation(RepresentationMode.GAUSSIANS_ONLY)
    app.toggle_paint_mode()
    iren = app.plotter.iren
    iren._mouse_left_button_press(220, 180)
    first_count = len(app.gaussians)
    calls = []
    render = app.plotter.render

    def record_render():
        calls.append(True)
        render()

    monkeypatch.setattr(app.plotter, "render", record_render)
    iren._mouse_move(260, 180)
    assert len(app.gaussians) > first_count + 1
    assert len(calls) == 1
    assert app.plotter.actors["gaussian-count"].GetText(1) == f"Gaussians: {len(app.gaussians)}"
    iren._mouse_left_button_release()
    assert not app.stroke.active and not app.picker.actor.visibility


def test_keyboard_bindings_do_not_accumulate_observers_or_trigger_vtk_defaults(application):
    app = application
    iren = app.plotter.iren.interactor

    def key(value):
        iren.SetKeyCode(value)
        iren.SetKeySym(value)
        iren.KeyPressEvent()
        iren.CharEvent()
        iren.KeyReleaseEvent()

    observers = len(app.plotter.iren._observers)
    for _ in range(4):
        key("b")
    assert not app.paint_mode
    assert len(app.plotter.iren._observers) == observers
    camera = camera_pose(app.plotter)
    stereo = app.plotter.render_window.GetStereoRender()
    for value, mode in zip(("1", "2", "3"), RepresentationMode):
        key(value)
        assert app.representation_mode == mode
    assert app.plotter.render_window.GetStereoRender() == stereo
    key("a")
    assert app.alignment_mode == AlignmentMode.FIXED_ORIENTATION
    assert_allclose(camera_pose(app.plotter), camera)
    key("b")
    app.plotter.iren._mouse_left_button_press(240, 180)
    assert app.stroke.active and len(app.gaussians) == 1
    key("r")
    assert not app.stroke.active
    app.plotter.iren._mouse_left_button_release()
    assert len(app.gaussians) == 1


def test_project_failed_load_preserves_active_state_and_exact_roundtrip(application,tmp_path):
    app = application
    app.place(240,180)
    path = tmp_path / "painting.gpaint.json"
    samples = app.gaussians.copy()
    app.save_project(path)
    assert not app.dirty
    assert not app.load_project(tmp_path / "missing.json")
    assert app.gaussians == samples and not app.dirty
    app.clear_gaussians()
    assert app.dirty
    assert app.load_project(path)
    assert not app.dirty and len(app.gaussians) == 1
    assert_allclose(app.gaussians[0].covariance,samples[0].covariance)


def test_curvature_sampling_uses_direction_and_collective_child_coverage(application):
    from dataclasses import replace
    from gaussianpaintbrush.gaussian import ConstructionStrategy as Strategy
    from test_construction import setup
    app = application
    surface,request = setup()
    app.set_surface(surface,"Cylinder patch")
    app.update_brush(size=.04)
    app.update_adaptation(tolerance=.0003)
    hit = surface.hit(request.original.triangle_index,request.original.centre)
    curvature = surface.curvature_at(hit)
    curved_previous = replace(hit,position=hit.position-.001*curvature.frame[:,0])
    flat_previous = replace(hit,position=hit.position-.001*curvature.frame[:,1])
    app.set_strategy(Strategy.CURVATURE_ADAPTIVE)
    curved_spacing = app._sampling_spacing(curved_previous,hit,app.brush)
    flat_spacing = app._sampling_spacing(flat_previous,hit,app.brush)
    assert curved_spacing < flat_spacing
    assert flat_spacing == pytest.approx(app.brush.spacing,rel=.01)
    app.set_strategy(Strategy.CURVATURE_ADAPTIVE_SUBDIVISION)
    samples = app.stroke.begin((10,10),lambda x,y:hit,app.brush)
    app._insert_samples(samples)
    assert 1 < len(app.gaussians) <= app.adaptation.max_children
    count = len(app.gaussians)
    assert app.stroke.move((10,10),lambda x,y:hit,app.brush) == []
    assert len(app.gaussians) == count
    group_spacing = app._sampling_spacing(curved_previous,hit,app.brush)
    assert curved_spacing < group_spacing <= app.brush.spacing*1.001


def test_explicit_rebuild_preserves_original_requests_and_comparison_centres(application):
    from gaussianpaintbrush.gaussian import ConstructionStrategy as Strategy
    app = application
    app.place(240,180)
    app.place(250,180)
    centres = [group.request.original.centre.copy() for group in app.placements]
    old = app.gaussians.copy()
    app.set_strategy(Strategy.CURVATURE_ADAPTIVE_SUBDIVISION)
    app.update_adaptation(tolerance=1e-4)
    assert app.gaussians == old
    for strategy in Strategy:
        app.rebuild(strategy)
        assert_allclose([group.request.original.centre for group in app.placements],centres)
        if strategy != Strategy.CURVATURE_ADAPTIVE_SUBDIVISION:
            assert_allclose([sample.centre for sample in app.gaussians],centres)
        if strategy == Strategy.FIXED_ORIENTATION:
            for sample in app.gaussians: assert_allclose(sample.orientation,np.eye(3))
        assert len(app.gaussians) == sum(len(group.gaussians) for group in app.placements)


def test_failed_renderer_preparation_during_load_preserves_current_painting(application,tmp_path,monkeypatch):
    from gaussianpaintbrush.renderer import GaussianRenderer
    app = application
    sample = app.place(240,180)
    path = tmp_path / "painting.gpaint.json"
    app.save_project(path)
    surface,picker,renderer = app.surface,app.picker,app.gaussian_renderer
    def fail(*args): raise RuntimeError("Rendering preparation failed")
    monkeypatch.setattr(GaussianRenderer,"add_many",fail)
    assert not app.load_project(path)
    assert app.surface is surface and app.picker is picker and app.gaussian_renderer is renderer
    assert app.gaussians == [sample] and not app.dirty
    assert renderer.actor.visibility and picker.actor.visibility
