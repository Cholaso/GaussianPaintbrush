"""Use the Qt hook layout with the plugins needed by the Windows desktop."""

from pathlib import Path

from PyInstaller.utils.hooks.qt import add_qt6_dependencies


hiddenimports, binaries, datas = add_qt6_dependencies(__file__)
desktop_plugins = {"qwindows.dll", "qsvg.dll", "qsvgicon.dll", "qico.dll", "qgif.dll", "qjpeg.dll"}
binaries = [entry for entry in binaries if Path(entry[0]).name.lower() in desktop_plugins]
