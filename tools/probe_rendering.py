"""R1: inspect installed APIs and the actual offscreen OpenGL device."""

import importlib.metadata
import importlib.util
import json
import platform
import subprocess
from contextlib import closing
import shutil
import sys

import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkPointGaussianMapper
from vtkmodules.vtkRenderingOpenGL2 import vtkOpenGLPolyDataMapper
from PySide6 import QtOpenGL
import PySide6


def probe(include_qt=False):
    mapper = vtkPointGaussianMapper()
    result = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "base_python_executable": getattr(sys, "_base_executable", None),
        "versions": {name: importlib.metadata.version(name) for name in
                     ("vtk", "pyvista", "pyvistaqt", "PySide6", "numpy")},
        "optional_modules": {name: importlib.util.find_spec(name) is not None
                             for name in ("OpenGL", "moderngl", "torch", "gsplat")},
        "mapper_class": mapper.GetClassName(),
        "mapper_api": [name for name in dir(mapper) if any(key in name for key in
                       ("Anisotrop", "Rotation", "Scale", "Opacity", "Splat", "Emissive"))],
        "mapper_defaults": {name: getattr(mapper, "Get" + name)() for name in
                            ("Anisotropic", "ScaleFactor", "BoundScale", "Emissive", "LowpassMatrix")},
        "vtk_buffer_api": [name for name in dir(vtkOpenGLPolyDataMapper())
                           if any(key in name for key in ("VBO", "Shader", "Buffer"))],
        "qt_gl45": hasattr(QtOpenGL, "QOpenGLFunctions_4_5_Core"),
        "build_tools_on_path": {name: shutil.which(name) for name in ("nvcc", "cl")},
    }
    result["versions"]["PySide6"] = PySide6.__version__
    if platform.system() == "Windows":
        import ctypes
        import winreg
        executable = ctypes.create_unicode_buffer(32768)
        if ctypes.windll.kernel32.GetModuleFileNameW(None, executable, len(executable)):
            result["process_executable"] = executable.value
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in
                ("physical_total", "physical_available", "page_total", "page_available",
                 "virtual_total", "virtual_available", "extended_available")]
        memory = MemoryStatus()
        memory.length = ctypes.sizeof(memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            result["system_memory_bytes"] = {name: getattr(memory, name) for name in
                                             ("physical_total", "physical_available")}
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            result["cpu_name"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    try:
        process = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
                                  "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        result["nvidia_smi"] = {"returncode": process.returncode,
                                "stdout": process.stdout.strip(), "stderr": process.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        result["nvidia_smi"] = str(error)
    with closing(pv.Plotter(off_screen=True, window_size=(201, 201))) as plotter:
        plotter.show(interactive=False, auto_close=False)
        result["opengl_capabilities"] = plotter.render_window.ReportCapabilities()
        if result["optional_modules"]["OpenGL"]:
            from OpenGL import GL
            result["gl_limits"] = {name: int(GL.glGetIntegerv(getattr(GL, "GL_"+name))) for name in
                                   ("MAX_SHADER_STORAGE_BLOCK_SIZE", "MAX_SHADER_STORAGE_BUFFER_BINDINGS",
                                    "MAX_COMPUTE_WORK_GROUP_INVOCATIONS", "SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT")}
    if include_qt:
        from PySide6 import QtWidgets, QtCore
        from gaussianpaintbrush.desktop import DesktopWindow
        from OpenGL import GL
        application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        window = DesktopWindow(off_screen=True)
        window.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen)
        try:
            window.show()
            for _ in range(3):
                application.processEvents()
            window.viewport.render_window.MakeCurrent()
            result["qt_opengl"] = {name: GL.glGetString(key).decode() for name, key in
                                   (("vendor", GL.GL_VENDOR), ("renderer", GL.GL_RENDERER), ("version", GL.GL_VERSION))}
        finally:
            window.controller.dirty = False
            window.close()
            application.processEvents()
    return result


if __name__ == "__main__":
    from pathlib import Path
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--qt", action="store_true", help="also realize the actual desktop viewport and report its context")
    args = parser.parse_args()
    result = probe(args.qt)
    output = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    # Extension strings are retained in the artifact; keep terminal output short.
    result["opengl_capabilities"] = result["opengl_capabilities"].split("OpenGL extensions:")[0]
    print(json.dumps(result, indent=2))
