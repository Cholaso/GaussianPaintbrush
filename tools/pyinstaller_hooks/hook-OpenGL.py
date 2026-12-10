"""Collect dynamic WGL/array adapters without the GLUT and GLE DLLs."""

from PyInstaller.utils.hooks import collect_submodules


hiddenimports = ["OpenGL.platform.win32", *collect_submodules("OpenGL.arrays")]
