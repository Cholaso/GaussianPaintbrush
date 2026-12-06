"""Scripted Qt/VTK smoke checks; physical desktop use remains manual."""

from PySide6 import QtCore, QtTest, QtWidgets
import pytest

from gaussianpaintbrush.desktop import DesktopWindow
from gaussianpaintbrush.gaussian import ConstructionStrategy


@pytest.fixture(scope="module")
def qt():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setStyle("Fusion")
    yield app


@pytest.fixture
def window(qt):
    result = DesktopWindow(off_screen=True)
    result.show()
    for _ in range(3): qt.processEvents()
    yield result
    result.controller.dirty = False
    result.close()
    qt.processEvents()


def test_shell_has_real_controls_and_no_legacy_viewport_widgets(window):
    assert window.menuBar().actions()
    assert window.controller._sliders == {}
    assert "control-background" not in window.viewport.actors
    assert "controls" not in window.viewport.actors
    assert window.viewport.width() > window.width()/2
    window.set_strategy(ConstructionStrategy.CURVATURE_ADAPTIVE_SUBDIVISION)
    assert window.controls["max_children"].isEnabled()
    window.set_strategy(ConstructionStrategy.SURFACE_ALIGNED)
    assert not window.controls["tolerance"].isEnabled()
    assert not window.controls["max_children"].isEnabled()


def test_qt_click_paints_but_sidebar_and_focus_changes_do_not(window,qt):
    app = window.controller
    window.set_paint(True)
    centre = QtCore.QPoint(window.viewport.width()//2,window.viewport.height()//2)
    QtTest.QTest.mouseClick(window.viewport,QtCore.Qt.MouseButton.LeftButton,pos=centre)
    qt.processEvents()
    assert len(app.gaussians) == 1
    count = len(app.gaussians)
    QtTest.QTest.mouseClick(window.controls["size"],QtCore.Qt.MouseButton.LeftButton)
    qt.processEvents()
    assert len(app.gaussians) == count and not app.stroke.active
    w,h = window.viewport.window_size
    app.stroke.begin((w/2,h/2),app._pick,app.brush)
    assert app.stroke.active
    window.viewport.setFocus(); qt.processEvents()
    window.controls["size"].setFocus(); qt.processEvents()
    assert not app.stroke.active


def test_native_project_actions_shortcut_and_save_guard(window,qt,tmp_path,monkeypatch):
    app = window.controller
    w,h = window.viewport.window_size
    app.place(w/2,h/2)
    path = tmp_path / "native.gpaint.json"
    monkeypatch.setattr(QtWidgets.QFileDialog,"getSaveFileName",lambda *args:(str(path),""))
    assert window.save_as()
    assert path.exists() and not app.dirty
    app.update_brush(opacity=.4)
    surface = app.surface
    QtTest.QTest.keyClick(window.viewport,QtCore.Qt.Key.Key_S,QtCore.Qt.KeyboardModifier.ControlModifier)
    qt.processEvents()
    assert not app.dirty and app.surface is surface
    app.update_brush(opacity=.6)
    monkeypatch.setattr(QtWidgets.QMessageBox,"question",lambda *args:QtWidgets.QMessageBox.StandardButton.Cancel)
    window.new()
    assert app.surface is surface and len(app.gaussians) == 1
    assert not window.close()
    assert window.isVisible()


def test_open_restores_controls_without_changing_loaded_settings(window,tmp_path):
    path = tmp_path / "brush.gpaint.json"
    app = window.controller
    app.update_brush(opacity=.314,sampling_density=3.25,thickness_ratio=.033)
    app.save_project(path)
    app.update_brush(opacity=.8)
    assert app.load_project(path)
    window.sync_controls()
    assert app.brush.opacity == .314
    assert not app.dirty
    assert window.controls["opacity"].value() == .314
    assert window.controls["thickness_ratio"].value() == .033


def test_repeated_render_requests_are_coalesced(window,qt,monkeypatch):
    from pyvistaqt import QtInteractor
    calls = []
    original = QtInteractor.render
    def render(self):
        calls.append(1)
        original(self)
    monkeypatch.setattr(QtInteractor,"render",render)
    for _ in range(10): window.viewport.render()
    qt.processEvents()
    assert len(calls) == 1
