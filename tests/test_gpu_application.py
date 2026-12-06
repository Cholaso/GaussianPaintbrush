"""Default backend, binary UI workflow and Qt GPU context/resize checks."""

import numpy as np
from OpenGL import GL
from PySide6 import QtCore, QtWidgets

from gaussianpaintbrush.desktop import DesktopWindow
from gaussianpaintbrush.renderer import RepresentationMode
from gaussianpaintbrush.storage import PlacementStore


def test_production_desktop_binary_reload_pixels_and_resource_teardown(tmp_path):
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = DesktopWindow(off_screen=True)
    window.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.show()
    try:
        for _ in range(3): application.processEvents()
        controller = window.controller
        assert controller.renderer_backend == "gpu"
        assert isinstance(controller.placements, PlacementStore)
        w, h = window.viewport.window_size
        controller.place(w/2, h/2)
        controller.set_representation(RepresentationMode.GAUSSIANS_ONLY)
        for _ in range(3): application.processEvents()
        renderer = controller.gaussian_renderer
        stats = renderer.get_statistics()
        assert stats["error"] is None and stats["resident_count"] == 1
        assert int(GL.glGetIntegerv(GL.GL_MAJOR_VERSION)) >= 4
        assert window.viewport.screenshot().max() > 30
        records = controller.gaussians.records.copy()
        path = tmp_path/"desktop.gpaint"
        controller.save_project(path)
        controller.clear_gaussians()
        assert controller.load_project(path)
        for _ in range(3): application.processEvents()
        np.testing.assert_array_equal(controller.gaussians.records, records)
        current = controller.gaussian_renderer
        image = window.viewport.screenshot()
        assert np.ptp(image) > 10
        window.resize(1000, 700)
        for _ in range(3): application.processEvents()
        assert current.get_statistics()["error"] is None
        buffer_ids = list(current._backend._resources.buffers)
        window.viewport.render_window.MakeCurrent()
        controller.release_resources()
        assert all(not GL.glIsBuffer(buffer) for buffer in buffer_ids)
    finally:
        window.controller.dirty = False
        window.close()
        application.processEvents()


def test_failed_binary_load_preserves_active_application(tmp_path):
    from gaussianpaintbrush.app import Application
    app = Application(off_screen=True)
    try:
        app.plotter.show(auto_close=False, interactive=False)
        width, height = app.plotter.window_size
        app.place(width/2, height/2)
        before = app.gaussians.records.copy()
        active = app.gaussian_renderer
        path = tmp_path/"damaged.gpaint"
        path.write_bytes(b"PK\x03\x04not a project")
        assert not app.load_project(path)
        assert app.gaussian_renderer is active
        np.testing.assert_array_equal(app.gaussians.records, before)
    finally:
        app.release_resources(); app.plotter.close()


def test_transient_upload_failure_keeps_placements_and_resynchronizes(monkeypatch):
    from gaussianpaintbrush.app import Application
    from gaussianpaintbrush.renderer import GaussianRenderer
    app = Application(off_screen=True)
    try:
        app.plotter.show(auto_close=False, interactive=False)
        original = GaussianRenderer.add_many
        calls = []
        def fail_once(self, samples):
            if not calls:
                calls.append(True)
                raise RuntimeError("temporary upload failure")
            return original(self, samples)
        monkeypatch.setattr(GaussianRenderer, "add_many", fail_once)
        width, height = app.plotter.window_size
        app.place(width/2, height/2)
        assert len(app.gaussians) == len(app.placements) == 1
        assert app._render_sync_required and "Painting retained" in app.status_message
        app.place(width/2, height/2)
        assert len(app.gaussians) == len(app.placements) == 2
        assert not app._render_sync_required
        stats = app.gaussian_renderer.get_statistics()
        assert stats["resident_count"] == 2 and stats["error"] is None
    finally:
        app.release_resources(); app.plotter.close()
