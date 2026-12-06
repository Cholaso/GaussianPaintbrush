"""R1 probes are isolated from the application's default renderer."""

from contextlib import closing

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from gaussianpaintbrush.geometry import local_frame
from tools.rendering_prototypes import pack_surfels


def test_packed_surface_dimensions_and_orientation_preserve_authoritative_data():
    centres = np.array([[1., 2., 3.], [-1., 0., .5]])
    frames = np.stack([local_frame([0, 0, 1]), local_frame([1, 2, 3])])
    scales = np.array([[.1, .03, .001], [.002, .04, .0001]])
    colours = np.array([[1., .2, .4], [0., .7, 1.]])
    opacity = np.array([.6, .9])
    copies = [value.copy() for value in (centres, frames, scales, colours, opacity)]
    packed = pack_surfels(centres, frames, scales, colours, opacity)
    assert packed.dtype == np.float32 and packed.nbytes == 64*len(centres)
    assert_allclose(packed[:, 0, :3], centres)
    assert_allclose(packed[:, 3, :3], colours)
    assert_allclose(packed[:, 3, 3], opacity)
    q = np.array([1.2, -.7])
    for index in range(2):
        expected = centres[index] + frames[index, :, :2] @ (q*scales[index, :2])
        actual = packed[index, 0, :3] + q @ packed[index, 1:3, :3]
        assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
        # Tangential covariance survives the compact representation. The
        # authoritative normal variance remains separately retained, not drawn.
        basis = packed[index, 1:3, :3].T
        assert_allclose(basis @ basis.T, frames[index, :, :2] @
                        np.diag(scales[index, :2]**2) @ frames[index, :, :2].T,
                        rtol=2e-6, atol=1e-12)
    for original, copy in zip((centres, frames, scales, colours, opacity), copies):
        assert_array_equal(original, copy)


@pytest.fixture(scope="module")
def semantics():
    pytest.importorskip("OpenGL", reason="install the optional gpu-prototype extra")
    from tools.investigate_renderer import semantic_experiments
    return semantic_experiments()["planar-gl"]


def test_gpu_analytic_opacity_and_support(semantics):
    assert semantics["falloff_max_error"] < .004
    assert_allclose(semantics["peak"], [.6]*3, atol=.004)
    assert_array_equal(semantics["support_outside"], [0]*3)


def test_gpu_anisotropy_foreshortening_and_edge_on(semantics):
    # su/sv=2 and cos(60 degrees)=1/2, giving a circular projection.
    assert .9 < semantics["tilted_width_height_ratio"] < 1.1
    assert semantics["edge_on_lit_pixels"] == 0


def test_gpu_fragment_depth_occludes_only_portion_behind_mesh(semantics):
    assert semantics["mesh_crossing_left"] == 0
    assert semantics["mesh_crossing_right"] > .4
    assert semantics["behind_opaque_mesh_max"] == 0


def test_gpu_different_colour_opacity_sorting_and_camera_reversal(semantics):
    assert_allclose(semantics["overlap_rgb"], semantics["overlap_expected_rgb"], atol=.006)
    assert_allclose(semantics["reverse_camera_overlap_rgb"],
                    semantics["reverse_camera_expected_rgb"], atol=.006)


def test_gpu_near_clipping_and_partial_viewport(semantics):
    assert semantics["near_plane_finite"]
    assert semantics["near_plane_lit_pixels"] > 100
    assert semantics["partially_outside_lit_pixels"] > 100
    assert semantics["gl_errors"] == []


def test_perspective_pixels_match_ray_plane_intersection():
    pytest.importorskip("OpenGL", reason="install the optional gpu-prototype extra")
    from tools.investigate_renderer import setup_plotter, frame
    from tools.rendering_prototypes import PlanarGLPrototype
    with closing(setup_plotter()) as plotter:
        plotter.disable_parallel_projection()
        plotter.camera_position = [(0, 0, 1), (0, 0, 0), (0, 1, 0)]
        plotter.camera.view_angle = 60
        angle = np.pi/3
        rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                             [-np.sin(angle), 0, np.cos(angle)]])
        prototype = PlanarGLPrototype(plotter)
        try:
            prototype.append(pack_surfels([[0, 0, 0]], rotation[None], [[.18, .06, .001]],
                                          [[1, 1, 1]], [.7]))
            image = frame(plotter)[:, :, 0]
            m = plotter.camera.GetCompositeProjectionTransformMatrix(1, -1, 1)
            inverse = np.linalg.inv([[m.GetElement(i, j) for j in range(4)] for i in range(4)])
            y, x = np.mgrid[:201, :201]
            clip = np.stack((2*(x+.5)/201-1, 1-2*(y+.5)/201,
                             np.full(x.shape, -1), np.ones(x.shape)), axis=-1)
            near = clip @ inverse.T
            near = near[:, :, :3]/near[:, :, 3, None]
            eye = np.array([0, 0, 1])
            rays = near-eye
            t = -np.dot(eye, rotation[:, 2])/(rays @ rotation[:, 2])
            intersections = eye+t[:, :, None]*rays
            q = intersections @ rotation[:, :2]/[.18, .06]
            expected = .7*np.exp(-.5*np.sum(q*q, axis=-1))
            interior = (np.max(np.abs(q), axis=-1) < 2.9) & (t > 0)
            assert interior.sum() > 1000
            assert_allclose(image[interior], expected[interior], atol=.004)
            assert prototype.errors == []
        finally:
            prototype.close()


def test_gpu_growth_retains_old_records_and_uploads_only_append():
    pytest.importorskip("OpenGL", reason="install the optional gpu-prototype extra")
    from OpenGL import GL
    from tools.investigate_renderer import setup_plotter, frame
    from tools.rendering_prototypes import PlanarGLPrototype
    with closing(setup_plotter()) as plotter:
        prototype = PlanarGLPrototype(plotter)
        try:
            packed = pack_surfels([[0, 0, 0]], np.eye(3)[None], [[.1, .1, .001]],
                                  [[1, 0, 0]], [.6])
            prototype.append(packed)
            expected_image = frame(plotter)
            old_buffer = prototype.buffer
            old_upload = prototype.uploaded_bytes
            # Outside viewport but still retained: force capacity growth.
            extra = np.repeat(packed, 20, axis=0)
            extra[:, 0, 0] = 10
            prototype.append(extra)
            assert prototype.buffer != old_buffer
            assert prototype.count == 21 and prototype.capacity >= 21
            assert prototype.uploaded_bytes-old_upload == extra.nbytes
            assert_allclose(frame(plotter), expected_image, atol=1/255)
            GL.glBindBuffer(GL.GL_COPY_READ_BUFFER, prototype.buffer)
            stored = GL.glGetBufferSubData(GL.GL_COPY_READ_BUFFER, 0, prototype.count*64)
            GL.glBindBuffer(GL.GL_COPY_READ_BUFFER, 0)
            assert_array_equal(np.frombuffer(stored, dtype=np.float32).reshape(-1, 4, 4),
                               np.concatenate((packed, extra)))
            assert prototype.errors == []
            buffer, program, vao = prototype.buffer, prototype.program, prototype.vao
            prototype.close()
            assert not GL.glIsBuffer(buffer)
            assert not GL.glIsProgram(program)
            assert not GL.glIsVertexArray(vao)
            prototype.close()  # idempotent release
        finally:
            prototype.close()


def test_prototype_runs_in_existing_qt_interactor():
    pytest.importorskip("OpenGL", reason="install the optional gpu-prototype extra")
    from PySide6 import QtCore, QtWidgets
    from gaussianpaintbrush.desktop import Viewport
    from tools.rendering_prototypes import PlanarGLPrototype
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    viewport = Viewport(None, off_screen=True)
    prototype = None
    try:
        viewport.resize(201, 201)
        viewport.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen)
        viewport.show()
        application.processEvents()
        viewport.set_background("black")
        viewport.render_window.SetMultiSamples(0)
        viewport.camera_position = [(0, 0, 2), (0, 0, 0), (0, 1, 0)]
        viewport.camera.clipping_range = (.01, 10)
        viewport.render_window.Render()
        prototype = PlanarGLPrototype(viewport)
        prototype.append(pack_surfels([[0, 0, 0]], np.eye(3)[None], [[.1, .1, .001]],
                                      [[1, 0, 0]], [.6]))
        viewport.render()
        application.processEvents()
        viewport.render_window.Render()
        image = viewport.screenshot()
        height, width = image.shape[:2]
        assert image[height//2, width//2, 0] > 100
        assert image[height//2, width//2, 1] == 0
        assert prototype.errors == []
        viewport.resize(301, 201)
        application.processEvents()
        viewport.render_window.Render()
        assert viewport.screenshot()[:, :, 0].max() > 100
        assert prototype.errors == []
    finally:
        if prototype is not None:
            prototype.close()
        viewport.close()
