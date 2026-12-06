"""Desktop painting, comparison controls and VTK event integration."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkActor2D, vtkCoordinate, vtkPolyDataMapper2D

from .gaussian import AlignmentMode, ConstructionStrategy, Gaussian
from .construction import PlacementRequest, construct_group
from .curvature import AdaptationSettings, adaptive_scales
from .mesh import SurfaceHit, SurfaceMesh, SurfacePicker, load_mesh, procedural_mesh
from .painting import BrushSettings, StrokeSampler
from .renderer import GaussianRenderer, RepresentationMode
from .storage import PlacementStore


class Application:
    def __init__(self, *, off_screen: bool = False, plotter=None, renderer_backend="gpu"):
        self.embedded = plotter is not None
        self.on_change = None
        self.on_progress = None
        self.status_message = "Ready"
        self.plotter = plotter if plotter is not None else pv.Plotter(
            title="Surface-Aligned Gaussian Paintbrush",
            off_screen=off_screen, window_size=(1100, 800),
        )
        self.plotter.set_background("#24313d")
        if not self.embedded:
            self._add_control_background()
        self.surface: SurfaceMesh
        self.picker: SurfacePicker
        self.placements = PlacementStore()
        self.gaussians = self.placements.gaussians
        self.renderer_backend = renderer_backend
        self._render_sync_required = False
        self.strategy = ConstructionStrategy.SURFACE_ALIGNED
        self.adaptation = AdaptationSettings()
        self.dirty = False
        self.project_path: Path | None = None
        self.gaussian_renderer = self._new_renderer()
        self.last_hit: SurfaceHit | None = None
        self.brush = BrushSettings(0.1)
        self.stroke: StrokeSampler | None = None
        self.paint_mode = False
        self.representation_mode = RepresentationMode.COMBINED
        self.alignment_mode = AlignmentMode.SURFACE_ALIGNED
        self._sliders = {}
        self._press_position: tuple[int, int] | None = None
        self._dragged = False
        if not self.embedded:
            self.plotter.add_text(
                "B: paint / navigate | Paint: hold left to draw\n"
                "Navigate: click places, left drag rotates\n"
                "Middle pans | Wheel / right drag zooms | P inspects\n"
                "1 mesh | 2 Gaussians | 3 combined | A alignment\n"
                "X clear paint | C clear markers | M hide/show mesh\n"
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
        # PyVista's default B binding registers an additional picking observer
        # on each press. Replace it before assigning the persistent mode toggle.
        self.plotter.clear_events_for_key("b")
        self.plotter.add_key_event("b", self.toggle_paint_mode)
        self.plotter.add_key_event("a", self.toggle_alignment)
        for key in ("r", "v", "Up", "Down"):
            self.plotter.add_key_event(key, self.end_stroke)
        for key, mode in zip(("1", "2", "3"), RepresentationMode):
            self.plotter.add_key_event(key, lambda mode=mode: self.set_representation(mode))
        # Keep one style and one observer set for the application's lifetime.
        # Replace PyVista's left-button camera forwarding: paint gestures must
        # not start a camera drag or grab focus from slider widgets.
        style = self.plotter.iren.style
        style.RemoveObservers("LeftButtonPressEvent")
        style.RemoveObservers("LeftButtonReleaseEvent")
        style.AddObserver("LeftButtonPressEvent", self._style_press)
        style.AddObserver("LeftButtonReleaseEvent", self._style_release)
        style.AddObserver("CharEvent", self._style_char)
        self.plotter.iren.add_observer("LeftButtonPressEvent", self._press)
        movement_observer = self.plotter.iren.add_observer("MouseMoveEvent", self._move)
        # Camera drags grab VTK mouse focus. A passive observer still receives
        # moves during that grab, so a drag returning to its start is not a click.
        self.plotter.iren.interactor.GetCommand(movement_observer).SetPassiveObserver(True)
        self.plotter.iren.add_observer("LeaveEvent", lambda *_: self.end_stroke())
        for event in ("MiddleButtonPressEvent", "RightButtonPressEvent", "MouseWheelForwardEvent", "MouseWheelBackwardEvent"):
            self.plotter.iren.add_observer(event, lambda *_: self.end_stroke())
        self.select_procedural("sphere")
        if not self.embedded:
            self._build_brush_controls()
        self._update_modes()
        self.dirty = False

    def _add_control_background(self) -> None:
        """Reserve non-paintable margins without changing the picking camera."""
        points = []
        for x0, y0, x1, y1 in ((0.75, 0, 1, 1), (0, 0.85, 0.75, 1), (0, 0, 0.75, 0.13)):
            points.extend([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)])
        panel = pv.PolyData.from_regular_faces(np.array(points), np.arange(12).reshape(3, 4))
        coordinate = vtkCoordinate()
        coordinate.SetCoordinateSystemToNormalizedViewport()
        mapper = vtkPolyDataMapper2D()
        mapper.SetInputData(panel)
        mapper.SetTransformCoordinate(coordinate)
        actor = vtkActor2D()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(pv.Color("#24313d").float_rgb)
        self.plotter.add_actor(actor, name="control-background", pickable=False,
                               reset_camera=False, render=False)

    def status(self, message: str, *, render: bool = True) -> None:
        self.status_message = message
        if self.embedded:
            self._notify()
            return
        actor = self.plotter.actors.get("status")
        if actor is None:
            self.plotter.add_text(message, position="lower_left", font_size=10,
                                  color="white", shadow=True, name="status", render=False)
        else:
            actor.SetText(0, message)
        if render:
            self.plotter.render()

    def _notify(self):
        if self.on_change is not None:
            self.on_change()

    def set_surface(self, surface: SurfaceMesh, label: str) -> None:
        self.end_stroke()
        self.clear_markers(render=False)
        self.clear_gaussians()
        self.surface = surface
        self.size_limits = (0.001 * surface.data.length, 0.1 * surface.data.length)
        self.brush = replace(self.brush, size=0.025 * surface.data.length)
        regions = surface.triangle_regions
        self.stroke = StrokeSampler(surface.data.length,
                                    lambda a, b: regions[a.triangle_index] == regions[b.triangle_index],
                                    self._generate, self._sampling_spacing)
        self.adaptation = replace(self.adaptation, tolerance=0.002 * surface.data.length)
        # No actor transforms: picked VTK coordinates and numerical coordinates
        # share the exact same prepared triangle dataset.
        actor = self.plotter.add_mesh(
            surface.data, name="surface", color="lightgray", show_edges=True,
            edge_color="#697580", smooth_shading=False, pickable=True,
        )
        self.picker = SurfacePicker(surface, actor)
        self.representation_mode = RepresentationMode.COMBINED
        self._apply_visibility()
        if "size" in self._sliders:
            slider = self._sliders["size"].GetRepresentation()
            slider.SetMinimumValue(self.size_limits[0])
            slider.SetMaximumValue(self.size_limits[1])
            slider.SetValue(self.brush.size)
        self._press_position = None
        self._update_modes()
        self.status(f"{label} ({surface.data.n_cells} triangles). B toggles continuous painting.", render=False)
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
        self.end_stroke()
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

    def clear_markers(self, *, render: bool = True) -> None:
        for name in ("picked-point", "picked-normal"):
            self.plotter.remove_actor(name, render=False)
        self.last_hit = None
        self.status("Selection cleared.", render=render)

    def _new_renderer(self, *, name="gaussians"):
        renderer = GaussianRenderer(self.plotter, name=name, backend=self.renderer_backend)
        if self.renderer_backend == "gpu":
            # Render callbacks must not replace VTK actors while VTK iterates
            # the prop collection. The desktop's throttled status refresh shows
            # this message outside the render pass.
            renderer.on_error = self._renderer_error
        return renderer

    def _renderer_error(self, message):
        self._render_sync_required = True
        self.status_message = message

    def _adopt_renderer(self, staged):
        self.gaussian_renderer.release_resources()
        if staged.actor is not None:
            self.plotter.remove_actor(staged.actor, reset_camera=False, render=False)
            self.plotter.add_actor(staged.actor, name="gaussians", pickable=False,
                                   reset_camera=False, render=False)
        staged.name = "gaussians"
        self.gaussian_renderer = staged
        self._render_sync_required = False

    def release_resources(self):
        self.end_stroke()
        self.gaussian_renderer.release_resources()

    def _update_count(self) -> None:
        if self.embedded:
            self._notify()
            return
        message = f"Gaussians: {len(self.gaussians)}"
        actor = self.plotter.actors.get("gaussian-count")
        if actor is None:
            self.plotter.add_text(
                message, position="lower_right", font_size=10, color="white",
                shadow=True, name="gaussian-count", render=False,
            )
        else:
            actor.SetText(1, message)

    def clear_gaussians(self) -> None:
        self.end_stroke()
        self.gaussian_renderer.clear()
        self.placements.clear()
        self._render_sync_required = False
        self.dirty = True
        self._update_count()
        self.status("Gaussians cleared.", render=False)
        self.plotter.render()

    def toggle_mesh(self) -> None:
        self.set_representation(RepresentationMode.COMBINED if
                                self.representation_mode == RepresentationMode.GAUSSIANS_ONLY
                                else RepresentationMode.GAUSSIANS_ONLY)

    def _apply_visibility(self) -> None:
        self.picker.actor.visibility = self.representation_mode != RepresentationMode.GAUSSIANS_ONLY
        self.gaussian_renderer.set_visible(self.representation_mode != RepresentationMode.MESH_ONLY)

    def set_representation(self, mode: RepresentationMode) -> None:
        self.end_stroke()
        self.representation_mode = RepresentationMode(mode)
        self.dirty = True
        self._apply_visibility()
        self._update_modes()
        self.plotter.render()

    def set_alignment(self, mode: AlignmentMode) -> None:
        self.end_stroke()
        self.alignment_mode = AlignmentMode(mode)
        self.dirty = True
        self.gaussian_renderer.set_alignment(self.gaussians, self.alignment_mode)
        self._update_modes()
        self.plotter.render()

    def toggle_alignment(self) -> None:
        self.set_alignment(AlignmentMode.FIXED_ORIENTATION if
                           self.alignment_mode == AlignmentMode.SURFACE_ALIGNED
                           else AlignmentMode.SURFACE_ALIGNED)

    def _update_modes(self) -> None:
        if self.embedded:
            self._notify()
            return
        self.plotter.add_text(
            f"{'PAINT' if self.paint_mode else 'NAVIGATE'} [B]\n"
            f"{self.representation_mode.value} [1/2/3]\n"
            f"{self.alignment_mode.value} [A]",
            position=(0.77, 0.88), viewport=True, font_size=10,
            color="white", name="modes", render=False,
        )

    @property
    def brush_size(self) -> float:
        return self.brush.size

    def update_brush(self, **changes) -> None:
        updated = replace(self.brush, **changes)
        if not self.size_limits[0] <= updated.size <= self.size_limits[1]:
            raise ValueError("Brush size is outside the active mesh's size limits.")
        self.end_stroke()
        self.brush = updated
        self.dirty = True
        self._notify()

    def _build_brush_controls(self) -> None:
        controls = [
            ("size", "Size (world units)", self.size_limits, self.brush.size),
            ("sampling_density", "Density (size / spacing)", (0.25, 8), self.brush.sampling_density),
            ("opacity", "Peak opacity", (0, 1), self.brush.opacity),
            ("red", "Red", (0, 1), self.brush.colour[0]),
            ("green", "Green", (0, 1), self.brush.colour[1]),
            ("blue", "Blue", (0, 1), self.brush.colour[2]),
        ]
        for index, (name, label, limits, value) in enumerate(controls):
            def change(value, name=name):
                if name in ("red", "green", "blue"):
                    colour = list(self.brush.colour)
                    colour[("red", "green", "blue").index(name)] = value
                    self.update_brush(colour=tuple(colour))
                else:
                    self.update_brush(**{name: value})
            y = 0.77 - 0.115 * index
            self._sliders[name] = self.plotter.add_slider_widget(
                change, limits, value=value, title=label, pointa=(0.80, y),
                pointb=(0.97, y), color="white", title_height=0.018,
                slider_width=0.02, tube_width=0.005, interaction_event="always",
                fmt="%.4g",
            )

    def end_stroke(self) -> None:
        if self.stroke is not None:
            self.stroke.end()
        self._press_position = None

    def toggle_paint_mode(self) -> None:
        self.plotter.iren.style.OnLeftButtonUp()
        self.end_stroke()
        self.paint_mode = not self.paint_mode
        self._update_modes()
        self.plotter.render()

    def _paintable_cursor(self) -> bool:
        x, y = self.plotter.iren.get_event_position()
        width, height = self.plotter.window_size
        if self.embedded:
            return 0 <= x < width and 0 <= y < height
        return 0 <= x < 0.75 * width and 0.13 * height < y < 0.85 * height

    def _pick(self, x, y):
        return self.picker.pick(x, y, self.plotter.renderer)

    def _insert_samples(self, samples: list[Gaussian]) -> None:
        if not samples:
            return
        # _generate registered complete groups in authoritative array storage.
        self.dirty = True
        staged = None
        try:
            if self._render_sync_required:
                staged = self._new_renderer(name="gaussians-staged")
                staged.mode = self.alignment_mode
                staged.set_visible(False)
                staged.add_many(self.gaussians)
                staged.initialize()
                self._adopt_renderer(staged)
                self._apply_visibility()
            else:
                self.gaussian_renderer.add_many(samples)
        except (ValueError, RuntimeError, MemoryError) as error:
            if staged is not None:
                staged.release_resources()
            self._render_sync_required = True
            # Valid placements are already authoritative. An unavailable or
            # exhausted renderer must not discard them or corrupt persistence.
            self.status(f"Painting retained; rendering update failed: {error}", render=False)
        self._update_count()
        self.plotter.render()

    def place(self, x: float, y: float) -> Gaussian | None:
        hit = self.picker.pick(x, y, self.plotter.renderer)
        self.clear_markers(render=False)
        if hit is None:
            self.status("No surface hit.", render=False)
            self.plotter.render()
            return None
        samples = self._generate(hit, self.brush)
        self.last_hit = hit
        limitations = self.placements[-1].limitations
        self.status("; ".join(limitations) if limitations else
                    f"Placed on triangle {hit.triangle_index}. Press P to inspect.", render=False)
        self._insert_samples(samples)
        return samples[0]

    def _generate(self, hit, brush):
        original = replace(brush.gaussian(hit), group_id=len(self.placements))
        group = construct_group(self.surface, PlacementRequest(original, self.strategy, self.adaptation))
        self.placements.append(group)
        if group.limitations:
            self.status("; ".join(group.limitations), render=False)
        return list(group.gaussians)

    def _sampling_spacing(self, previous, hit, brush):
        direction = hit.position - previous.position
        length = float(np.linalg.norm(direction))
        if length <= 1e-30:
            return brush.spacing
        direction /= length
        if self.strategy == ConstructionStrategy.CURVATURE_ADAPTIVE_SUBDIVISION and self.placements:
            extent = self.placements[-1].directional_extent(direction)
        elif self.strategy == ConstructionStrategy.CURVATURE_ADAPTIVE:
            curvature = self.surface.curvature_at(hit)
            scales = adaptive_scales(brush.size, brush.size*brush.aspect_ratio,
                                     brush.size*brush.thickness_ratio, curvature.values,
                                     self.adaptation.tolerance, 1e-5*self.surface.data.length,
                                     self.size_limits[1])
            extent = 1/max(np.linalg.norm((curvature.frame[:,:2].T @ direction)/[scales.su,scales.sv]),1e-30)
        else:
            from .geometry import local_frame
            extent = 1/max(np.linalg.norm((local_frame(hit.normal)[:,:2].T @ direction)/
                                         [brush.size, brush.size*brush.aspect_ratio]),1e-30)
        return max(float(extent), 1e-5*self.surface.data.length)/brush.sampling_density

    def set_strategy(self, strategy):
        self.end_stroke()
        self.strategy = ConstructionStrategy(strategy)
        self.dirty = True
        self._notify()

    def update_adaptation(self, **changes):
        settings = replace(self.adaptation, **changes)
        self.end_stroke()
        self.adaptation = settings
        self.dirty = True
        self._notify()

    def rebuild(self, strategy):
        """Explicitly reconstruct all groups from the same original requests."""
        self.end_stroke()
        strategy = ConstructionStrategy(strategy)
        groups = PlacementStore()
        for group in self.placements:
            groups.append(construct_group(self.surface, replace(group.request, strategy=strategy)))
        staged = self._new_renderer(name="gaussians-staged")
        try:
            staged.mode = self.alignment_mode
            staged.set_visible(False)
            staged.add_many(groups.gaussians)
            staged.initialize()
        except Exception:
            staged.release_resources()
            raise
        self._adopt_renderer(staged)
        self.placements, self.gaussians = groups, groups.gaussians
        self._apply_visibility()
        self.dirty = True
        self._update_count()
        self.plotter.render()

    def project_data(self):
        from .project import ProjectData
        camera = self.plotter.camera
        return ProjectData(self.surface, self.placements, self.brush, self.strategy,
            self.adaptation, self.representation_mode, self.alignment_mode,
            dict(pose=[list(camera.position),list(camera.focal_point),list(camera.up)],
                 parallel_projection=bool(camera.parallel_projection),
                 parallel_scale=camera.parallel_scale,view_angle=camera.view_angle))

    def save_project(self, path=None):
        from .project import save_project
        destination = Path(path) if path is not None else self.project_path
        if destination is None:
            raise ValueError("Save As requires a destination path.")
        save_project(destination,self.project_data(),progress=self.on_progress)
        self.project_path = destination
        self.dirty = False
        self._notify()

    def load_project(self, path):
        from .project import load_project
        staged_renderer = self._new_renderer(name="gaussians-staged")
        staged_actor = None
        try:
            project = load_project(path,progress=self.on_progress)
            groups = PlacementStore.from_groups(project.groups)
            samples = groups.gaussians
            staged_renderer.mode = project.alignment
            staged_renderer.set_visible(False)
            staged_renderer.add_many(samples)
            staged_renderer.initialize()
            staged_actor = self.plotter.add_mesh(project.surface.data,name="surface-staged",
                color="lightgray",show_edges=True,edge_color="#697580",smooth_shading=False,
                pickable=True,render=False,reset_camera=False)
            staged_actor.visibility = False
            staged_picker = SurfacePicker(project.surface,staged_actor)
        except (OSError,ValueError,RuntimeError,MemoryError) as error:
            staged_renderer.release_resources()
            if staged_actor is not None:
                self.plotter.remove_actor(staged_actor,render=False)
            self.status(str(error))
            return False
        # Validation and expensive rendering preparation have completed. Only
        # now replace active resources; failures above leave them untouched.
        self.end_stroke()
        self.clear_markers(render=False)
        self.gaussian_renderer.release_resources()
        self.plotter.remove_actor(self.picker.actor,reset_camera=False,render=False)
        self.plotter.remove_actor(staged_actor,reset_camera=False,render=False)
        self.plotter.add_actor(staged_actor,name="surface",reset_camera=False,render=False)
        if staged_renderer.actor is not None:
            self.plotter.remove_actor(staged_renderer.actor,reset_camera=False,render=False)
            self.plotter.add_actor(staged_renderer.actor,name="gaussians",pickable=False,
                                   reset_camera=False,render=False)
        staged_renderer.name = "gaussians"
        self.surface,self.picker,self.gaussian_renderer = project.surface,staged_picker,staged_renderer
        self._render_sync_required = False
        self.size_limits = (.001*self.surface.data.length,.1*self.surface.data.length)
        regions = self.surface.triangle_regions
        self.stroke = StrokeSampler(self.surface.data.length,
            lambda a,b:regions[a.triangle_index] == regions[b.triangle_index],
            self._generate,self._sampling_spacing)
        self.brush, self.strategy, self.adaptation = project.brush, project.strategy, project.adaptation
        self.placements, self.gaussians = groups, samples
        self.alignment_mode, self.representation_mode = project.alignment, project.representation
        self._apply_visibility()
        if project.camera is not None:
            camera = project.camera
            self.plotter.camera_position = camera["pose"]
            self.plotter.camera.parallel_projection = camera["parallel_projection"]
            self.plotter.camera.parallel_scale = camera["parallel_scale"]
            self.plotter.camera.view_angle = camera["view_angle"]
            self.plotter.reset_camera_clipping_range()
        self.project_path = Path(path)
        self.dirty = False
        self._update_count()
        self._update_modes()
        self.status(f"Loaded {len(self.placements)} placements / {len(self.gaussians)} Gaussians.",render=False)
        self.plotter.render()
        return True

    def export_gaussians(self, path):
        from .project import export_gaussians
        export_gaussians(path,self.gaussians,progress=self.on_progress)

    def inspect(self, x: float, y: float) -> SurfaceHit | None:
        hit = self.picker.pick(x, y, self.plotter.renderer)
        self.clear_markers(render=False)
        if hit is None:
            self.status("No surface hit.", render=False)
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
                f"Barycentric {weights} | normal {normal}", render=False,
            )
        self.plotter.render()
        return hit

    def pick_at_cursor(self) -> None:
        self.inspect(*self.plotter.iren.get_event_position())

    def _press(self, *_: object) -> None:
        if not self._paintable_cursor():
            self.end_stroke()
            return
        self._press_position = self.plotter.iren.get_event_position()
        self._dragged = False
        if self.paint_mode:
            self.clear_markers(render=False)
            self._insert_samples(self.stroke.begin(self._press_position, self._pick, self.brush))

    def _style_press(self, *_: object) -> None:
        if not self.paint_mode and self._paintable_cursor():
            self.plotter.iren.style.OnLeftButtonDown()

    def _style_release(self, *_: object) -> None:
        self.plotter.iren.style.OnLeftButtonUp()
        self._release()

    def _style_char(self, *_: object) -> None:
        # Application keys must not also invoke VTK defaults (e.g. 3 toggles
        # stereo rendering, and P invokes a different picker). Keep camera and
        # quit defaults for unclaimed keys.
        key = self.plotter.iren.interactor.GetKeySym()
        if self.embedded and (key in {"q", "e"} or self.plotter.iren.interactor.GetControlKey()):
            return
        if key not in {"b", "a", "1", "2", "3", "s", "t", "o", "c", "x", "m", "p"}:
            self.plotter.iren.style.OnChar()

    def _move(self, *_: object) -> None:
        if self.paint_mode:
            if self.stroke.active:
                if not self._paintable_cursor():
                    self.end_stroke()
                else:
                    self._insert_samples(self.stroke.move(
                        self.plotter.iren.get_event_position(), self._pick, self.brush))
            return
        if self._press_position is not None:
            current = np.array(self.plotter.iren.get_event_position())
            if np.linalg.norm(current - self._press_position) > 4:
                self._dragged = True

    def _release(self, *_: object) -> None:
        if self.paint_mode:
            self._move()
            self.end_stroke()
            return
        if self._press_position is None:
            return
        self._move()
        should_pick = not self._dragged
        self._press_position = None
        if should_pick:
            self.place(*self.plotter.iren.get_event_position())

    def show(self) -> None:
        self.plotter.show(before_close_callback=lambda *_: self.release_resources())


def main() -> None:
    parser = argparse.ArgumentParser(description="Place surface-aligned Gaussians on a mesh.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--mesh", type=Path, help="Local polygonal surface mesh file")
    source.add_argument("--shape", choices=("sphere", "torus"), default="sphere")
    source.add_argument("--project", type=Path, help="Open a native .gpaint.json project")
    parser.add_argument("--renderer", choices=("gpu", "legacy"), default="gpu",
                        help="GPU planar surfels (default), or legacy compatibility renderer")
    args = parser.parse_args()
    from .desktop import run_desktop
    run_desktop(args)
