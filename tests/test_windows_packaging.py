"""Startup and optional portable-archive checks."""

from pathlib import Path
import struct
from zipfile import ZipFile

import pytest
from PySide6 import QtCore, QtWidgets

from gaussianpaintbrush import desktop, launcher


def test_startup_exception_is_kept_in_user_log(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    def fail(*_):
        raise ImportError("unable to initialize a native component")

    monkeypatch.setattr(launcher, "_launch", fail)
    assert launcher.main([]) == 1
    log, = (tmp_path / "GaussianPaintbrush" / "Logs").glob("session-*.log")
    assert "ImportError: unable to initialize a native component" in log.read_text(encoding="utf-8")
    assert str(log) in capsys.readouterr().err


def test_startup_graphics_dialog_can_retry_with_legacy(monkeypatch):
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    result = object()
    attempted = []

    def start(renderer):
        attempted.append(renderer)
        if renderer == "gpu":
            raise RuntimeError("OpenGL 4.1")
        return result

    def choose_legacy():
        dialog = application.activeModalWidget()
        next(button for button in dialog.buttons() if button.text() == "Launch legacy renderer").click()

    monkeypatch.setattr(desktop, "_startup_window", start)
    QtCore.QTimer.singleShot(0, choose_legacy)
    assert desktop._select_renderer("gpu", None) is result
    assert attempted == ["gpu", "legacy"]


def test_windows_archive_contents():
    path = Path(__file__).resolve().parents[1] / "dist" / "GaussianPaintbrush-Windows-x64.zip"
    if not path.is_file():
        pytest.skip("Run tools/build_windows.ps1 to build the portable archive")
    with ZipFile(path) as archive:
        files = {name.lower().replace("\\", "/") for name in archive.namelist() if not name.endswith("/")}
        assert {name.split("/")[0] for name in files} == {"gaussianpaintbrush"}
        assert "gaussianpaintbrush/gaussianpaintbrush.exe" in files
        assert "gaussianpaintbrush/third-party notices.txt" in files
        assert "gaussianpaintbrush/start here.txt" in files
        with archive.open("GaussianPaintbrush/GaussianPaintbrush.exe") as exe:
            header = exe.read(64)
            exe.seek(struct.unpack_from("<I", header, 60)[0])
            assert exe.read(6) == b"PE\0\0\x64\x86"
        runtime = {name.split("/_internal/", 1)[1] for name in files if "/_internal/" in name}
        assert {"python312.dll", "vcruntime140.dll", "msvcp140.dll", "licenses/qt-lgpl-3.0.txt",
                "licenses/pyopengl.txt"} <= runtime
        assert any(name.startswith("licenses/qtbase-") and name.endswith("-third-party.txt") for name in runtime)
        assert any(name.startswith("licenses/vtk-") and name.endswith("-third-party.txt") for name in runtime)
        assert any(name.endswith("/platforms/qwindows.dll") for name in runtime)
        assert any(name.startswith("vtkmodules/vtkrenderingopengl2.") for name in runtime)
        assert any(name.startswith("numpy.libs/") and name.endswith(".dll") for name in runtime)
        assert any(name.startswith("pyvistaqt/data/") for name in runtime)
        excluded_dirs = {"__pycache__", "experiments", "results", "tools", ".git", "tests", "setuptools"}
        assert not any(set(name.split("/")) & excluded_dirs
                       or name.startswith(("pyvista/examples/", "opengl/dlls/")) for name in runtime)
