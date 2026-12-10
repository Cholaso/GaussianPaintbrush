"""Command-line entry point and startup diagnostics for source and frozen runs."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import faulthandler
from importlib.metadata import PackageNotFoundError, version
import io
import logging
import os
from pathlib import Path
import platform
import sys
import tempfile
import threading


LOG = logging.getLogger("gaussianpaintbrush")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Place surface-aligned Gaussians on a mesh.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--mesh", type=Path, help="Local polygonal surface mesh file")
    source.add_argument("--shape", choices=("sphere", "torus"), default="sphere")
    source.add_argument("--project", type=Path, help="Open a native .gpaint or .gpaint.json project")
    parser.add_argument("--renderer", choices=("gpu", "legacy"), default="gpu",
                        help="GPU planar surfels (default), or legacy compatibility renderer")
    return parser.parse_args(argv)


def _open_log():
    local_data = os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "state"
    for base in (Path(local_data), Path(tempfile.gettempdir())):
        directory = base / "GaussianPaintbrush" / "Logs"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            return tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                               prefix="session-", suffix=".log", dir=directory)
        except OSError as error:
            if sys.stderr is not None:
                print(f"Could not open a startup log in {directory}: {error}", file=sys.stderr)
    return None


def _notify(message, *, error=True):
    stream = sys.stderr if error else sys.stdout
    if stream is not None:
        print(message, file=stream)
    elif sys.platform == "win32":
        # This also works when Qt or one of its dependent DLLs could not load.
        import ctypes

        icon = 0x10 if error else 0x40
        ctypes.windll.user32.MessageBoxW(None, message, "GaussianPaintbrush", icon)


def _log_exceptions(exc_type, error, traceback):
    LOG.error("Unhandled exception", exc_info=(exc_type, error, traceback))
    if sys.stderr is not None:
        sys.__excepthook__(exc_type, error, traceback)


def _qt_message(kind, context, message):
    if kind.name in {"QtWarningMsg", "QtCriticalMsg", "QtFatalMsg"}:
        LOG.warning("Qt %s (%s): %s", kind.name, context.category, message)


def _launch(argv, log_path):
    # A windowed PyInstaller executable has no stdout/stderr. Show argparse's
    # normal help/error text in a native dialog in that case.
    if sys.stdout is None and sys.stderr is None:
        output = io.StringIO()
        try:
            with redirect_stdout(output), redirect_stderr(output):
                args = parse_args(argv)
        except SystemExit as exit_status:
            LOG.info("Command line: %s", output.getvalue().strip())
            _notify(output.getvalue(), error=bool(exit_status.code))
            return exit_status.code
    else:
        args = parse_args(argv)

    frozen = bool(getattr(sys, "frozen", False))
    LOG.info("Windows/OS: %s (%s); Python: %s; frozen: %s; requested renderer: %s",
             platform.platform(), platform.machine(), platform.python_version(), frozen, args.renderer)
    LOG.info("Executable: %s", sys.executable)
    for package in ("gaussianpaintbrush", "PySide6", "vtk", "pyvista", "pyvistaqt", "numpy", "PyOpenGL"):
        try:
            LOG.info("%s %s", package, version(package))
        except PackageNotFoundError:
            LOG.warning("Package metadata missing: %s", package)

    if frozen:
        os.environ["QT_API"] = "pyside6"
    from PySide6 import QtCore

    previous_qt_handler = QtCore.qInstallMessageHandler(_qt_message) if log_path else None
    try:
        from .desktop import run_desktop

        return run_desktop(args, log_path=log_path)
    finally:
        if log_path:
            QtCore.qInstallMessageHandler(previous_qt_handler)


def main(argv=None):
    stream = _open_log()
    log_path = Path(stream.name) if stream else None
    handler = logging.StreamHandler(stream) if stream else logging.NullHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)
    previous_hook, previous_thread_hook = sys.excepthook, threading.excepthook
    sys.excepthook = _log_exceptions
    threading.excepthook = lambda args: _log_exceptions(args.exc_type, args.exc_value, args.exc_traceback)
    enable_faults = stream is not None and not faulthandler.is_enabled()
    try:
        if enable_faults:
            faulthandler.enable(file=stream)
        status = _launch(argv, log_path)
        LOG.info("Application exited with code %s", status)
        return status
    except Exception as error:
        LOG.exception("Application could not start or continue")
        location = f"\n\nStartup log: {log_path}" if log_path else "\n\nA startup log could not be opened."
        _notify(f"GaussianPaintbrush could not start or continue.\n\n{error}{location}")
        return 1
    finally:
        if enable_faults:
            faulthandler.disable()
        sys.excepthook, threading.excepthook = previous_hook, previous_thread_hook
        LOG.removeHandler(handler)
        handler.close()
        if stream:
            stream.close()
