"""Desktop mesh inspector and single-click Gaussian placement."""

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv

from .gaussian import Gaussian
from .mesh import SurfaceHit, SurfaceMesh, SurfacePicker, load_mesh, procedural_mesh
from .renderer import GaussianRenderer


class Application:
    def __init__(self, *, off_screen: bool = False):
        self.plotter = pv.Plotter(
            title="Surface-Aligned Gaussian Paintbrush",
            off_screen=off_screen, window_size=(1100, 800),
        )
        self.plotter.set_background("#24313d")
        self.surface: SurfaceMesh
        self.picker: SurfacePicker
        self.gaussians: list[Gaussian] = []
        self.gaussian_renderer = GaussianRenderer(self.plotter)
        self.last_hit: SurfaceHit | None = None
        self._press_position: tuple[int, int] | None = None
        self._dragged = False
        self.plotter.add_text(
            "Click to place | P to inspect | C to clear markers\n"
            "X to clear Gaussians | M to hide/show mesh\n"
            "Left drag rotates | Middle drag pans | Wheel / right drag zooms\n"
            "R resets camera | S sphere | T torus | O open mesh | Q quit",
            position="upper_left", font_size=10, color="white", shadow=True, name="controls",
        )
        self.plotter.add_axes()
        self.plotter.add_key_event("s", lambda: self.select_procedural("sphere"))
        self.plotter.add_key_event("t", lambda: self.select_procedural("torus"))
        self.plotter.add_key_event("o", self.open_mesh)
        self.plotter.add_key_event("c", self.clear_markers)
        self.plotter.add_key_event("x", self.clear_gaussians)
        self.plotter.add_key_event("m", self.toggle_mesh)
        self.plotter.add_key_event("p", self.pick_at_cursor)
        # PyVista routes release observers through its interactor style because
        # VTK camera interaction otherwise swallows button-release events.
        self.plotter.iren.add_observer("LeftButtonPressEvent", self._press)
        movement_observer = self.plotter.iren.add_observer("MouseMoveEvent", self._move)
        # Camera drags grab VTK mouse focus. A passive observer still receives
        # moves during that grab, so a drag returning to its start is not a click.
        self.plotter.iren.interactor.GetCommand(movement_observer).SetPassiveObserver(True)
        self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._release)
        self.select_procedural("sphere")

    def status(self, message: str) -> None:
        self.plotter.add_text(message, position="lower_left", font_size=10,
                              color="white", shadow=True, name="status")

    def set_surface(self, surface: SurfaceMesh, label: str) -> None:
        self.clear_markers()
        self.clear_gaussians()
        self.surface = surface
        self.brush_size = 0.025 * surface.data.length
        # No actor transforms: picked VTK coordinates and numerical coordinates
        # share the exact same prepared triangle dataset.
        actor = self.plotter.add_mesh(
            surface.data, name="surface", color="lightgray", show_edges=True,
            edge_color="#697580", smooth_shading=False, pickable=True,
        )
        self.picker = SurfacePicker(surface, actor)
        self._press_position = None
        self.status(f"{label} ({surface.data.n_cells} triangles). Click to place.")
        self.plotter.reset_camera()

    def select_procedural(self, name: str) -> None:
        self.set_surface(procedural_mesh(name), name.capitalize())

    def import_mesh(self, path: str | Path) -> bool:
        try:
            surface = load_mesh(path)
        except ValueError as error:
            # Validate first, preserving the current scene if loading fails.
            self.status(str(error))
            return False
        self.set_surface(surface, Path(path).name)
        return True

    def open_mesh(self) -> None:
        # Tk is optional in some Python distributions; CLI import always works.
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError as error:
            self.status(f"File dialog unavailable: {error}. Use --mesh PATH at launch.")
            return
        root = None
        try:
            root = tk.Tk()
            root.withdraw()
            path = filedialog.askopenfilename(
                title="Open a surface mesh",
                filetypes=[("Surface meshes", "*.obj *.ply *.stl *.vtk *.vtp *.off"),
                           ("All files", "*.*")],
            )
        except (tk.TclError, RuntimeError) as error:
            self.status(f"File dialog unavailable: {error}. Use --mesh PATH at launch.")
            return
        finally:
            if root is not None:
                root.destroy()
        if path:
            self.import_mesh(path)

    def clear_markers(self) -> None:
        for name in ("picked-point", "picked-normal"):
            self.plotter.remove_actor(name, render=False)
        self.last_hit = None
        self.status("Selection cleared.")

    def _update_count(self) -> None:
        self.plotter.add_text(
            f"Gaussians: {len(self.gaussians)}", position="lower_right",
            font_size=10, color="white", shadow=True, name="gaussian-count",
        )

    def clear_gaussians(self) -> None:
        self.gaussian_renderer.clear()
        self.gaussians.clear()
        self._update_count()
        self.status("Gaussians cleared.")
        self.plotter.render()

    def toggle_mesh(self) -> None:
        actor = self.picker.actor
        actor.visibility = not actor.visibility
        self.plotter.render()

    def place(self, x: float, y: float) -> Gaussian | None:
        hit = self.picker.pick(x, y, self.plotter.renderer)
        self.clear_markers()
        if hit is None:
            self.status("No surface hit.")
            self.plotter.render()
            return None
        sample = Gaussian.from_hit(hit, self.brush_size)
        self.gaussian_renderer.add(sample)
        self.gaussians.append(sample)
        self.last_hit = hit
        self._update_count()
        self.status(f"Placed on triangle {hit.triangle_index}. Press P to inspect.")
        self.plotter.render()
        return sample

    def inspect(self, x: float, y: float) -> SurfaceHit | None:
        hit = self.picker.pick(x, y, self.plotter.renderer)
        self.clear_markers()
        if hit is None:
            self.status("No surface hit.")
        else:
            self.last_hit = hit
            self.plotter.add_mesh(
                pv.PolyData(hit.position[None, :]), name="picked-point", color="red",
                point_size=14, render_points_as_spheres=True, pickable=False,
            )
            self.plotter.add_mesh(
                pv.Arrow(start=hit.position, direction=hit.normal,
                         scale=0.12 * self.surface.data.length),
                name="picked-normal", color="lime", pickable=False,
            )
            weights = np.array2string(hit.barycentric, precision=5)
            point = np.array2string(hit.position, precision=5)
            normal = np.array2string(hit.normal, precision=5)
            self.status(
                f"Triangle {hit.triangle_index} | position {point}\n"
                f"Barycentric {weights} | normal {normal}"
            )
        self.plotter.render()
        return hit

    def pick_at_cursor(self) -> None:
        self.inspect(*self.plotter.iren.get_event_position())

    def _press(self, *_: object) -> None:
        self._press_position = self.plotter.iren.get_event_position()
        self._dragged = False

    def _move(self, *_: object) -> None:
        if self._press_position is not None:
            current = np.array(self.plotter.iren.get_event_position())
            if np.linalg.norm(current - self._press_position) > 4:
                self._dragged = True

    def _release(self, *_: object) -> None:
        if self._press_position is None:
            return
        self._move()
        should_pick = not self._dragged
        self._press_position = None
        if should_pick:
            self.place(*self.plotter.iren.get_event_position())

    def show(self) -> None:
        self.plotter.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Place surface-aligned Gaussians on a mesh.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--mesh", type=Path, help="Local polygonal surface mesh file")
    source.add_argument("--shape", choices=("sphere", "torus"), default="sphere")
    args = parser.parse_args()
    application = Application()
    if args.mesh is not None:
        application.import_mesh(args.mesh)
    elif args.shape != "sphere":
        application.select_procedural(args.shape)
    application.show()
