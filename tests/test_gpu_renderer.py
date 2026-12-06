"""Production GPU correctness, isolation, change tracking and lifecycle."""

from contextlib import closing
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from OpenGL import GL
import pyvista as pv
import pytest

from gaussianpaintbrush.gaussian import AlignmentMode
from gaussianpaintbrush.gpu_renderer import saved_gl_state
from gaussianpaintbrush.gpu_sort import GpuRadixSort
from gaussianpaintbrush.renderer import GaussianRenderer
from gaussianpaintbrush.storage import GaussianStore
from test_storage import sample
from tools.investigate_renderer import setup_plotter, frame


@pytest.mark.parametrize("count", [1, 255, 256, 257, 10000, 140000])
def test_gpu_radix_sort_matches_stable_cpu_reference(count):
    with closing(setup_plotter((32, 32))) as plotter:
        rng = np.random.default_rng(5115)
        pairs = np.column_stack((rng.integers(0, 2**32, count, dtype=np.uint32),
                                 np.arange(count, dtype=np.uint32)))
        pairs[::3, 0] = 7
        sorter = GpuRadixSort()
        buffer = int(GL.glGenBuffers(1))
        try:
            with saved_gl_state():
                GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, buffer)
                GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, pairs.nbytes, pairs, GL.GL_DYNAMIC_DRAW)
                sorter.sort(buffer, count)
                GL.glFinish()
                GL.glBindBuffer(GL.GL_COPY_READ_BUFFER, buffer)
                data = GL.glGetBufferSubData(GL.GL_COPY_READ_BUFFER, 0, pairs.nbytes)
                expected = pairs[np.argsort(pairs[:, 0], kind="stable")]
                assert_array_equal(np.frombuffer(data, dtype=np.uint32).reshape(-1, 2), expected)
        finally:
            sorter.close(); GL.glDeleteBuffers(1, [buffer])


def centred(**changes):
    return replace(sample(), centre=np.zeros(3), colour=(1, 1, 1), peak_opacity=.6, **changes)


def assert_healthy(renderer):
    assert renderer.get_statistics()["error"] is None


def test_analytic_pixels_anisotropy_mesh_crossing_and_sorted_alpha():
    with closing(setup_plotter()) as plotter:
        renderer = GaussianRenderer(plotter, backend="gpu")
        renderer.depth_bias_ratio = 0
        try:
            original = centred()
            renderer.add(original)
            image = frame(plotter)
            offsets = np.arange(0, 59, 2)
            assert_allclose(image[100, 100+offsets, 0], .6*np.exp(-.5*(offsets/20)**2), atol=.004)
            angle = -np.pi/3
            rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                                 [-np.sin(angle), 0, np.cos(angle)]])
            tilted = replace(original, orientation=rotation, reference_normal=rotation[:, 2], peak_opacity=.8)
            renderer.replace_gaussians([tilted])
            mesh_actor = plotter.add_mesh(pv.Plane(i_resolution=1, j_resolution=1), color="black",
                                          lighting=False, reset_camera=False, render=False)
            image = frame(plotter)
            assert image[100, 90, 0] == 0 and image[100, 110, 0] > .4
            plotter.remove_actor(mesh_actor, render=False)
            blue = replace(original, centre=np.array([0., 0., .1]), colour=(0, 0, 1), peak_opacity=.25)
            red = replace(original, centre=np.array([0., 0., -.1]), colour=(1, 0, 0), peak_opacity=.5)
            renderer.replace_gaussians([blue, red])
            assert_allclose(frame(plotter)[100, 100], [.375, 0, .25], atol=.006)
            uploaded = renderer.get_statistics()["attribute_upload_bytes"]
            plotter.camera_position = [(0, 0, -2), (0, 0, 0), (0, 1, 0)]
            assert_allclose(frame(plotter)[100, 100], [.5, 0, .125], atol=.006)
            assert renderer.get_statistics()["attribute_upload_bytes"] == uploaded
            assert_healthy(renderer)
        finally:
            renderer.release_resources()


def test_gpu_culling_handles_crossing_quads_and_retains_mathematical_collection():
    with closing(setup_plotter()) as plotter:
        renderer = GaussianRenderer(plotter, backend="gpu")
        renderer.depth_bias_ratio = 0
        store = GaussianStore()
        store.extend([centred(), replace(centred(), centre=np.array([.51, 0, 0])),
                      replace(centred(), centre=np.array([100., 0, 0]))])
        before = store.records.copy()
        try:
            renderer.add_many(store)
            image = frame(plotter)
            assert image[100, 195, 0] > .1
            backend = renderer._backend
            with saved_gl_state():
                GL.glBindBuffer(GL.GL_COPY_READ_BUFFER, backend._resources.command)
                data = GL.glGetBufferSubData(GL.GL_COPY_READ_BUFFER, 0, 16)
            assert np.frombuffer(data, dtype=np.uint32)[1] == 2
            assert_array_equal(store.records, before)
            assert len(store) == 3
            assert_healthy(renderer)
        finally:
            renderer.release_resources()


def test_incremental_upload_update_growth_visibility_and_clear_release():
    with closing(setup_plotter()) as plotter:
        renderer = GaussianRenderer(plotter, backend="gpu")
        try:
            renderer.add_many([centred()]*1024)
            frame(plotter)
            backend = renderer._backend
            uploaded = renderer.get_statistics()["attribute_upload_bytes"]
            renderer.add(centred())  # grow GPU storage, retain old records on device
            frame(plotter)
            assert renderer.get_statistics()["attribute_upload_bytes"]-uploaded == 64
            uploaded += 64
            renderer.update_gaussians([0, 1000], [replace(centred(), peak_opacity=.2)]*2)
            frame(plotter)
            assert renderer.get_statistics()["attribute_upload_bytes"]-uploaded == 128
            uploaded += 128
            renderer.set_alignment([], AlignmentMode.FIXED_ORIENTATION)
            frame(plotter)
            assert renderer.get_statistics()["attribute_upload_bytes"] == uploaded
            renderer.set_visible(False)
            assert frame(plotter).max() == 0
            renderer.set_visible(True)
            assert frame(plotter).max() > .5
            buffers = list(backend._resources.buffers)+list(backend._resources.sorter.buffers)
            queries = backend._resources.draw_queries+backend._resources.pending_queries
            renderer.clear()
            assert renderer.actor is None and renderer.dataset.n_points == 0
            assert renderer.get_statistics()["gpu_buffer_bytes"] == 0
            assert all(not GL.glIsBuffer(buffer) for buffer in buffers)
            assert all(not GL.glIsQuery(query) for query in queries)
            renderer.add(centred()); frame(plotter)
            assert_healthy(renderer)
        finally:
            renderer.release_resources()


def test_context_release_rebuild_and_error_recovery():
    with closing(setup_plotter()) as plotter:
        renderer = GaussianRenderer(plotter, backend="gpu")
        try:
            renderer.add(centred())
            expected = frame(plotter)
            renderer.release_context()
            assert renderer.get_statistics()["resident_count"] == 0
            assert_allclose(frame(plotter), expected, atol=1/255)
            assert renderer.get_statistics()["resident_count"] == 1
            assert_healthy(renderer)
        finally:
            renderer.release_resources()
            renderer.release_resources()


def test_perspective_near_plane_crossing_and_edge_on():
    with closing(setup_plotter()) as plotter:
        renderer = GaussianRenderer(plotter, backend="gpu")
        renderer.depth_bias_ratio = 0
        try:
            angle = np.pi/3
            rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                                 [-np.sin(angle), 0, np.cos(angle)]])
            renderer.add(replace(centred(), orientation=rotation, reference_normal=rotation[:, 2]))
            plotter.disable_parallel_projection()
            plotter.camera.clipping_range = (1.98, 10)
            image = frame(plotter)
            assert np.count_nonzero(image[:, :, 0]) > 100
            plotter.camera.clipping_range = (.01, 10)
            edge = np.array([[0., 0, 1], [0, 1, 0], [-1, 0, 0]])
            renderer.replace_gaussians([replace(centred(), orientation=edge, reference_normal=edge[:, 2])])
            assert np.count_nonzero(frame(plotter)) == 0
            assert_healthy(renderer)
        finally:
            renderer.release_resources()


def test_large_world_translation_uses_local_gpu_origin():
    with closing(setup_plotter()) as plotter:
        renderer = GaussianRenderer(plotter, backend="gpu")
        renderer.depth_bias_ratio = 0
        try:
            renderer.add(centred())
            expected = frame(plotter)
            translation = np.array([1e9, -1e9, 1e9])
            renderer.replace_gaussians([replace(centred(), centre=translation)])
            plotter.camera_position = [translation+[0, 0, 2], translation, (0, 1, 0)]
            plotter.camera.clipping_range = (.01, 10)
            assert_allclose(frame(plotter), expected, atol=.006)
            assert_array_equal(renderer._backend._origin, translation)
            assert_healthy(renderer)
        finally:
            renderer.release_resources()


def test_gpu_pass_precedes_vtk_text_overlay():
    with closing(setup_plotter()) as plotter:
        plotter.add_text("HUD", position=(10, 10), color="white", font_size=18, shadow=False)
        baseline = frame(plotter)
        white = (baseline.min(axis=2) > .95)
        assert white.sum() > 30
        renderer = GaussianRenderer(plotter, backend="gpu")
        try:
            renderer.add(replace(centred(), su=1., sv=1., colour=(1, 0, 0), peak_opacity=.9))
            image = frame(plotter)
            # Antialiased text edges can gain red from their new background;
            # green/blue stay unchanged when white text is composited last.
            assert_allclose(image[white][:, 1:], baseline[white][:, 1:], atol=.004)
            assert np.all(image[white][:, 0] >= baseline[white][:, 0]-.004)
            assert_healthy(renderer)
        finally:
            renderer.release_resources()


def test_invalid_replacement_preserves_visible_data():
    with closing(setup_plotter()) as plotter:
        renderer = GaussianRenderer(plotter, backend="gpu")
        try:
            renderer.add(centred())
            before = frame(plotter)
            # Valid float64 Gaussian mathematics whose world extent cannot be
            # represented in the derived float32 GPU record.
            enormous = replace(centred(), su=1e150)
            with pytest.raises(ValueError, match="rendering range"):
                renderer.replace_gaussians([enormous])
            assert_allclose(frame(plotter), before)
            assert_healthy(renderer)
        finally:
            renderer.release_resources()


def test_production_perspective_pixels_match_independent_ray_plane_reference():
    with closing(setup_plotter()) as plotter:
        renderer = GaussianRenderer(plotter, backend="gpu")
        renderer.depth_bias_ratio = 0
        try:
            plotter.disable_parallel_projection()
            plotter.camera_position = [(0, 0, 1), (0, 0, 0), (0, 1, 0)]
            plotter.camera.view_angle = 60
            angle = np.pi/3
            rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                                 [-np.sin(angle), 0, np.cos(angle)]])
            renderer.add(replace(centred(), orientation=rotation, reference_normal=rotation[:, 2], su=.18, sv=.06))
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
            q = (eye+t[:, :, None]*rays) @ rotation[:, :2]/[.18, .06]
            expected = .6*np.exp(-.5*np.sum(q*q, axis=-1))
            interior = (np.max(np.abs(q), axis=-1) < 2.9) & (t > 0)
            assert interior.sum() > 1000
            assert_allclose(image[interior], expected[interior], atol=.004)
            assert_healthy(renderer)
        finally:
            renderer.release_resources()


def test_anisotropic_torus_surface_uses_shared_camera_and_mesh_depth():
    from gaussianpaintbrush.mesh import procedural_mesh
    from gaussianpaintbrush.gaussian import Gaussian
    surface = procedural_mesh("torus")
    index = int(np.argmax(surface.triangle_centres[:, 0]))
    hit = surface.hit(index, surface.triangle_centres[index])
    gaussian = replace(Gaussian.from_hit(hit, .1), sv=.025, colour=(1, 1, 1), peak_opacity=.6)
    with closing(setup_plotter()) as plotter:
        plotter.add_mesh(surface.data, color="black", lighting=False, reset_camera=False, render=False)
        renderer = GaussianRenderer(plotter, backend="gpu")
        try:
            renderer.add(gaussian)
            plotter.camera_position = [gaussian.centre+2*hit.normal, gaussian.centre, gaussian.orientation[:, 1]]
            plotter.camera.clipping_range = (.01, 10)
            image = frame(plotter)
            assert_allclose(image[100, 100], [.6]*3, atol=.006)
            assert_allclose(image[100, 120], [.6*np.exp(-.5)]*3, atol=.006)
            assert_healthy(renderer)
        finally:
            renderer.release_resources()


def test_legacy_compatibility_renderer_checks_memory_before_expansion():
    with closing(setup_plotter()) as plotter:
        renderer = GaussianRenderer(plotter, backend="legacy")
        renderer.max_buffer_bytes = 32*40540+8
        renderer.add_many([centred()]*31)
        before = renderer.dataset.points.copy()
        actor = renderer.actor
        with pytest.raises(MemoryError, match="geometry budget"):
            renderer.add_many([centred()]*2)
        assert renderer.actor is actor and renderer.get_statistics()["count"] == 31
        assert_array_equal(renderer.dataset.points, before)
        renderer.release_resources()
