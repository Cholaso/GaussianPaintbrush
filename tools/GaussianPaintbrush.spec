# -*- mode: python ; coding: utf-8 -*-

from importlib.metadata import distribution
from pathlib import Path
import sys
import sysconfig
import tomllib

from PyInstaller.config import CONF
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata, get_package_paths


if sysconfig.get_platform() != "win-amd64" or sys.version_info[:2] != (3, 12):
    raise SystemExit("Build the distribution with Windows x64 CPython 3.12.")

tools = Path(SPECPATH)
root = tools.parent
qt = Path(get_package_paths("PySide6")[1])
project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
app_metadata = f"{project['name']}-{project['version']}.dist-info"
metadata = Path(CONF["workpath"]) / app_metadata / "METADATA"
metadata.parent.mkdir(parents=True, exist_ok=True)
metadata.write_text(f"Metadata-Version: 2.4\nName: {project['name']}\nVersion: {project['version']}\n", encoding="utf-8")

# The hooks handle Qt DLL/plugin search paths, NumPy's native modules,
# vtk.libs, and the Windows/NumPy plugins PyOpenGL imports dynamically.
hiddenimports = ["PySide6.QtOpenGLWidgets"] + collect_submodules(
    "vtkmodules", filter=lambda name: name.rsplit(".", 1)[-1].startswith("vtk")
)
datas = [(str(metadata), app_metadata)]
for package in ("pyvista", "pyvistaqt", "vtk", "numpy", "PyOpenGL", "QtPy"):
    datas += copy_metadata(package, recursive=True)
for package in ("PySide6", "PySide6-Essentials", "shiboken6"):
    datas += copy_metadata(package)
datas += collect_data_files("pyvista", excludes=["examples/**", "**/__pycache__/**"])
datas += collect_data_files("pyvistaqt", includes=["data/**"])

python_license = Path(sys.base_prefix) / "LICENSE.txt"
if not python_license.is_file():
    raise SystemExit("Use a Windows CPython 3.12 installation containing LICENSE.txt.")
datas += [(str(python_license), "licenses/CPython")]
for path in sorted((tools / "windows_assets" / "licenses").glob("*.txt")):
    datas.append((str(path), "licenses"))
for package in ("pyinstaller", "pyinstaller-hooks-contrib"):
    dist = distribution(package)
    datas += [(str(dist.locate_file(file)), f"licenses/{package}")
              for file in dist.files if file.parent.name == "licenses"]

# Use the application-local MSVC runtime shipped in the locked Qt wheel.
# A clean target should not need to install an administrator-level redistributable.
crt_names = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll")
for name in crt_names:
    if not (qt / name).is_file():
        raise SystemExit(f"The PySide6 wheel is missing its application-local runtime {name}.")
crt = [(str(path), ".") for pattern in ("vcruntime140*.dll", "msvcp140*.dll") for path in qt.glob(pattern)]

analysis = Analysis(
    [str(tools / "windows_entry.py")],
    pathex=[str(root / "src")],
    binaries=crt,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[str(tools / "pyinstaller_hooks")],
    excludes=["gaussianpaintbrush.evaluation", "pytest", "_pytest", "tkinter", "PySide6.QtTest",
              "IPython", "PyQt5", "PyQt6", "PySide2", "pyvista.examples", "numpy.tests",
              "numpy.testing.tests", "matplotlib.tests", "setuptools", "pip", "wheel",
              "qtpy.QtDataVisualization", "PySide6.QtDataVisualization"],
)

# The application's shaders are Python strings. The WGL renderer uses the
# installed graphics driver. GLUT/GLE and Qt's optional software GL DLL are unused.
analysis.binaries = [entry for entry in analysis.binaries if Path(entry[0]).name.lower() != "opengl32sw.dll"]

pyz = PYZ(analysis.pure)
exe = EXE(pyz, analysis.scripts, [], exclude_binaries=True, name="GaussianPaintbrush",
          console=False, upx=False, uac_admin=False, uac_uiaccess=False, disable_windowed_traceback=False)
bundle = COLLECT(exe, analysis.binaries, analysis.datas, upx=False, name="GaussianPaintbrush")
