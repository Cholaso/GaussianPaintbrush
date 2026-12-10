"""Qt desktop shell embedding the existing geometry/VTK application controller."""

from contextlib import contextmanager
import logging
from pathlib import Path
import sys
import time
import math
import weakref

from PySide6 import QtCore, QtGui, QtWidgets
from pyvistaqt import QtInteractor

from .app import Application
from .curvature import AdaptationSettings
from .gaussian import AlignmentMode, ConstructionStrategy
from .mesh import procedural_mesh
from .painting import BrushSettings
from .renderer import RepresentationMode


LOG = logging.getLogger("gaussianpaintbrush")
OPENGL_VERSIONS = {"gpu": (4, 3), "legacy": (3, 2)}
GL_VENDOR, GL_RENDERER, GL_VERSION = 0x1F00, 0x1F01, 0x1F02


def _opengl_format(renderer):
    format = QtGui.QSurfaceFormat.defaultFormat()
    format.setVersion(*OPENGL_VERSIONS[renderer])
    format.setRenderableType(QtGui.QSurfaceFormat.RenderableType.OpenGL)
    format.setProfile(QtGui.QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    format.setDepthBufferSize(24)
    format.setStencilBufferSize(8)
    format.setAlphaBufferSize(8)
    return format


def configure_opengl():
    """Request desktop GL compute support before the top-level Qt window exists."""
    format = QtGui.QSurfaceFormat.defaultFormat()
    required = _opengl_format("gpu")
    if (format.majorVersion(), format.minorVersion()) > OPENGL_VERSIONS["gpu"]:
        required.setVersion(format.majorVersion(), format.minorVersion())
    QtGui.QSurfaceFormat.setDefaultFormat(required)


def _probe_opengl(renderer):
    """Check the native driver before constructing a VTK viewport."""
    format = _opengl_format(renderer)
    QtGui.QSurfaceFormat.setDefaultFormat(format)
    context = QtGui.QOpenGLContext()
    context.setFormat(format)
    if not context.create():
        raise RuntimeError("Qt could not create a desktop OpenGL context.")
    actual = context.format()
    reported = (actual.majorVersion(), actual.minorVersion())
    LOG.info("Qt created OpenGL %s.%s (%s)", *reported, actual.profile().name)
    if context.isOpenGLES() or reported < OPENGL_VERSIONS[renderer]:
        api = "OpenGL ES" if context.isOpenGLES() else "OpenGL"
        raise RuntimeError(f"The graphics driver reported {api} {reported[0]}.{reported[1]}.")
    surface = QtGui.QOffscreenSurface()
    surface.setFormat(actual)
    surface.create()
    if not surface.isValid() or not context.makeCurrent(surface):
        raise RuntimeError("Qt could not activate the desktop OpenGL context.")
    try:
        functions = context.functions()
        LOG.info("OpenGL vendor: %s; renderer: %s; version: %s",
                 functions.glGetString(GL_VENDOR), functions.glGetString(GL_RENDERER), functions.glGetString(GL_VERSION))
    finally:
        context.doneCurrent()


class StatusLabel(QtWidgets.QLabel):
    """Keep long measured statistics from forcing the main window wider."""

    def __init__(self):
        super().__init__()
        self._full_text = ""
        self.setMinimumWidth(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)

    def setText(self, text):
        self._full_text = text
        super().setText(self.fontMetrics().elidedText(text, QtCore.Qt.TextElideMode.ElideRight,
                                                    max(0, self.contentsRect().width())))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setText(self._full_text)


class Viewport(QtInteractor):
    """Collapse repeated render requests in one Qt event-loop turn."""
    def __init__(self, parent, *, off_screen=False, gpu_rendering=True, **kwargs):
        if gpu_rendering:
            configure_opengl()
        self._gpu_backends = weakref.WeakSet()
        self._queued_render = False
        # QtInteractor's off_screen mode omits its input interactor. Keep input
        # available for scripted tests, selecting offscreen rendering afterwards.
        super().__init__(parent, auto_update=False, off_screen=False, **kwargs)
        if off_screen:
            self.render_window.SetOffScreenRendering(1)

    def register_gpu_backend(self, backend):
        self._gpu_backends.add(backend)

    def initializeGL(self):
        # Connect before pyvistaqt's cleanup slot so our buffers are released
        # while its context/surface is still available, before VTK Finalize.
        context = self.context()
        context.aboutToBeDestroyed.connect(self._release_gpu_context,
                                           QtCore.Qt.ConnectionType.DirectConnection)
        super().initializeGL()

    def _release_gpu_context(self):
        for backend in tuple(self._gpu_backends):
            backend.release_context()

    def render(self):
        if not self._queued_render and not getattr(self,"_closed",False):
            self._queued_render = True
            QtCore.QTimer.singleShot(0,self._flush_render)

    def _flush_render(self):
        self._queued_render = False
        if not getattr(self,"_closed",False):
            super().render()


class DesktopWindow(QtWidgets.QMainWindow):
    def __init__(self, *, off_screen=False, renderer_backend="gpu"):
        if renderer_backend == "gpu":
            configure_opengl()
        super().__init__()
        self.resize(1280,840)
        self.setMinimumSize(820,560)
        self.viewport = Viewport(self,off_screen=off_screen,gpu_rendering=renderer_backend == "gpu")
        self.setCentralWidget(self.viewport)
        self.controller = Application(plotter=self.viewport, renderer_backend=renderer_backend)
        self.controls = {}
        self.actions = {}
        self._last_render_ms = None
        self._menus()
        self._sidebar()
        self.message = QtWidgets.QLabel("Ready")
        self.message.setMaximumWidth(650)
        self.message.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.state = StatusLabel()
        self.statusBar().addWidget(self.message,1)
        self.statusBar().addPermanentWidget(self.state,1)
        self.controller.on_change = self.refresh
        self.controller.on_progress = self._progress
        self._last_progress_update = 0.0
        self._stats_timer = QtCore.QTimer(self)
        self._stats_timer.setInterval(500)
        self._stats_timer.timeout.connect(self.refresh)
        self._stats_timer.start()
        self.viewport.installEventFilter(self)
        self._focus_callback = lambda old,new: self.controller.end_stroke()
        QtWidgets.QApplication.instance().focusChanged.connect(self._focus_callback)
        # Route destructive keyboard operations through the same save guard.
        for key,callback in {"s":lambda:self.choose_shape("sphere"),
                             "t":lambda:self.choose_shape("torus"),
                             "o":self.import_mesh,"x":self.clear,"q":self.close,
                             "e":self.close}.items():
            self.viewport.clear_events_for_key(key)
            self.viewport.add_key_event(key,lambda callback=callback:callback())
        self.viewport.render_window.AddObserver("StartEvent",self._render_start)
        self.viewport.render_window.AddObserver("EndEvent",self._render_end)
        self.sync_controls()
        self.refresh()

    def eventFilter(self, watched, event):
        if event.type() in (QtCore.QEvent.Type.FocusOut,QtCore.QEvent.Type.WindowDeactivate,
                            QtCore.QEvent.Type.Leave,QtCore.QEvent.Type.Hide):
            self.controller.end_stroke()
        return super().eventFilter(watched,event)

    def _render_start(self,*_):
        self._render_started = time.perf_counter()

    def _render_end(self,*_):
        self._last_render_ms = 1000*(time.perf_counter()-self._render_started)

    def _progress(self, stage, completed, total):
        now = time.perf_counter()
        if now-self._last_progress_update < .1 and completed != total:
            return
        self._last_progress_update = now
        fraction = f" {100*completed/total:.0f}%" if total else ""
        self.controller.status(f"{stage}{fraction}", render=False)
        QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)

    def _action(self, menu, name, label, callback, shortcut=None, icon=None, checkable=False):
        action = QtGui.QAction(label,self)
        action.setToolTip(label)
        action.setCheckable(checkable)
        if shortcut:
            action.setShortcut(QtGui.QKeySequence(shortcut))
        if icon is not None:
            action.setIcon(self.style().standardIcon(icon))
        action.triggered.connect(lambda checked=False: callback())
        menu.addAction(action)
        self.actions[name] = action
        return action

    def _menus(self):
        standard = QtWidgets.QStyle.StandardPixmap
        file = self.menuBar().addMenu("&File")
        self._action(file,"new","&New",self.new,"Ctrl+N",standard.SP_FileIcon)
        self._action(file,"open","&Open project…",self.open,"Ctrl+O",standard.SP_DialogOpenButton)
        self._action(file,"save","&Save",self.save,"Ctrl+S",standard.SP_DialogSaveButton)
        self._action(file,"save_as","Save &As…",self.save_as,"Ctrl+Shift+S")
        file.addSeparator()
        self._action(file,"import","Import &mesh…",self.import_mesh,"Ctrl+I",standard.SP_DirOpenIcon)
        self._action(file,"export","Export &Gaussians…",self.export,"Ctrl+E",standard.SP_ArrowForward)
        file.addSeparator()
        self._action(file,"exit","E&xit",self.close,"Ctrl+Q")
        edit = self.menuBar().addMenu("&Edit")
        self._action(edit,"clear","Clear Gaussians…",self.clear,icon=standard.SP_TrashIcon)
        view = self.menuBar().addMenu("&View")
        visibility_group = QtGui.QActionGroup(self)
        for mode in RepresentationMode:
            action = self._action(view,mode.value,mode.value.title(),
                lambda mode=mode:self.controller.set_representation(mode),checkable=True)
            visibility_group.addAction(action)
        view.addSeparator()
        self._action(view,"reset","Reset camera",self.reset_camera,"Home")
        self._action(view,"alignment","Toggle fixed-orientation display comparison",
                     self.controller.toggle_alignment)
        tools = self.menuBar().addMenu("&Tools")
        interaction_group = QtGui.QActionGroup(self)
        for painting in (False,True):
            name = "paint" if painting else "navigate"
            action = self._action(tools,name,name.title(),lambda painting=painting:self.set_paint(painting),
                icon=standard.SP_DialogApplyButton if painting else standard.SP_ArrowUp,checkable=True)
            interaction_group.addAction(action)
        strategy_menu = tools.addMenu("Construction strategy (new placements)")
        strategy_group = QtGui.QActionGroup(self)
        for strategy in ConstructionStrategy:
            action = self._action(strategy_menu,strategy.value,strategy.value.title(),
                lambda strategy=strategy:self.set_strategy(strategy),checkable=True)
            strategy_group.addAction(action)
        help_menu = self.menuBar().addMenu("&Help")
        self._action(help_menu,"controls","Controls",self.show_controls,"F1")
        self._action(help_menu,"about","About",lambda:QtWidgets.QMessageBox.about(self,
            "Gaussian Paintbrush","Surface-Aligned Gaussian Paintbrush\nCOMP 5115 Geometry Processing\n"
            "Surface geometry demonstration with curvature-adaptive Gaussian primitives.\n\n"
            "Uses Qt and PySide6 under the GNU LGPL version 3. See Third-Party Notices.txt in the Windows bundle."))
        toolbar = self.addToolBar("Project and painting")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        for name in ("open","save","export","navigate","paint","clear"):
            toolbar.addAction(self.actions[name])

    def _sidebar(self):
        dock = QtWidgets.QDockWidget("Paint settings",self)
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        content = QtWidgets.QWidget()
        content.setMinimumWidth(285)
        layout = QtWidgets.QVBoxLayout(content)
        layout.setSpacing(12)

        def group(title):
            box = QtWidgets.QGroupBox(title)
            form = QtWidgets.QFormLayout(box)
            form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            layout.addWidget(box)
            return form

        mesh = group("Surface")
        shapes = QtWidgets.QHBoxLayout()
        for name in ("sphere","torus"):
            button = QtWidgets.QPushButton(name.title())
            button.clicked.connect(lambda checked=False,name=name:self.choose_shape(name))
            shapes.addWidget(button)
        mesh.addRow(shapes)
        brush = group("Brush — future placements")
        self._number(brush,"size","Size σu (world)",.001,1,lambda v:self._brush(size=v),decimals=7)
        self._number(brush,"aspect_ratio","σv / σu",.1,10,lambda v:self._brush(aspect_ratio=v))
        self._number(brush,"thickness_ratio","Thickness / min(σu,σv)",.001,.1,
                     lambda v:self._brush(thickness_ratio=v),decimals=3)
        self._number(brush,"opacity","Peak opacity",0,1,lambda v:self._brush(opacity=v))
        self._number(brush,"sampling_density","Sampling density",.25,8,
                     lambda v:self._brush(sampling_density=v))
        self.colour_button = QtWidgets.QPushButton("Choose colour…")
        self.colour_button.clicked.connect(self.choose_colour)
        brush.addRow("Colour",self.colour_button)
        curvature = group("Curvature")
        self.adapt_check = QtWidgets.QCheckBox("Adapt tangential scales")
        self.subdivide_check = QtWidgets.QCheckBox("Subdivide requested footprint")
        self.adapt_check.setToolTip("Constrain local quadratic deviation over rectangular ±3σ support.")
        self.subdivide_check.setToolTip("Generate bounded child groups to approximate the requested footprint.")
        curvature.addRow(self.adapt_check)
        curvature.addRow(self.subdivide_check)
        self.adapt_check.toggled.connect(self._toggle_adaptation)
        self.subdivide_check.toggled.connect(self._toggle_subdivision)
        self._number(curvature,"tolerance","Deviation δ (world)",1e-9,1000,
                     lambda v:self.controller.update_adaptation(tolerance=v),decimals=9)
        self._number(curvature,"max_children","Maximum children",1,64,
                     lambda v:self.controller.update_adaptation(max_children=int(v)),integer=True)
        self._number(curvature,"max_depth","Maximum depth",0,8,
                     lambda v:self.controller.update_adaptation(max_depth=int(v)),integer=True)
        self.controls["max_children"].setToolTip("Hard maximum final primitives per original placement (1–64).")
        self.controls["max_depth"].setToolTip("Binary subdivision depth (0–8), additionally bounded by child count.")
        self.controls["tolerance"].setToolTip("Local quadratic approximation tolerance; not a global surface error guarantee.")
        representation = group("Representation")
        self.visibility = QtWidgets.QComboBox()
        self.visibility.addItems([m.value.title() for m in RepresentationMode])
        self.visibility.currentIndexChanged.connect(lambda i:self.controller.set_representation(list(RepresentationMode)[i]))
        representation.addRow("Display",self.visibility)
        self.strategy = QtWidgets.QComboBox()
        self.strategy.addItems([m.value.title() for m in ConstructionStrategy])
        self.strategy.setMinimumContentsLength(14)
        self.strategy.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.strategy.currentIndexChanged.connect(lambda i:self.set_strategy(list(ConstructionStrategy)[i]))
        representation.addRow("Construction",self.strategy)
        rebuild = QtWidgets.QPushButton("Rebuild existing from original placements")
        rebuild.setToolTip("Explicitly replace final primitives using the selected strategy and saved request settings. Subdivision changes centres/counts.")
        rebuild.clicked.connect(self.rebuild)
        representation.addRow(rebuild)
        note = QtWidgets.QLabel("Size and curvature settings affect future placements. Rebuild uses each original placement's saved settings.")
        note.setWordWrap(True)
        representation.addRow(note)
        layout.addStretch()
        scroll.setWidget(content)
        dock.setWidget(scroll)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea,dock)

    def _number(self, form, name, label, low, high, callback, *, decimals=3, integer=False):
        spin = QtWidgets.QSpinBox() if integer else QtWidgets.QDoubleSpinBox()
        if not integer:
            spin.setDecimals(decimals)
        spin.setRange(low,high)
        spin.setSingleStep(1 if integer else max((high-low)/100,10**(-decimals)))
        spin.setKeyboardTracking(False)
        spin.valueChanged.connect(callback)
        self.controls[name] = spin
        if name in ("opacity","sampling_density"):
            row = QtWidgets.QWidget()
            layout = QtWidgets.QHBoxLayout(row); layout.setContentsMargins(0,0,0,0)
            slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            slider.setRange(0,1000)
            slider.valueChanged.connect(lambda v:spin.setValue(low+(high-low)*v/1000))
            spin.valueChanged.connect(lambda v:slider.setValue(round((v-low)/(high-low)*1000)))
            self.controls[name+"_slider"] = slider
            layout.addWidget(slider,1); layout.addWidget(spin)
            form.addRow(label,row)
        else:
            form.addRow(label,spin)

    def _brush(self, **changes):
        if "size" in changes:
            low,high = self.controller.size_limits
            changes["size"] = min(max(changes["size"],low),high)
        self.controller.update_brush(**changes)

    def set_strategy(self, strategy):
        self.controller.set_strategy(strategy)
        self.refresh()

    def _toggle_adaptation(self, enabled):
        self.set_strategy(ConstructionStrategy.CURVATURE_ADAPTIVE if enabled
                          else ConstructionStrategy.SURFACE_ALIGNED)

    def _toggle_subdivision(self, enabled):
        self.set_strategy(ConstructionStrategy.CURVATURE_ADAPTIVE_SUBDIVISION if enabled
                          else ConstructionStrategy.CURVATURE_ADAPTIVE)

    def sync_controls(self):
        app = self.controller
        blocker = QtCore.QSignalBlocker(self.controls["size"])
        self.controls["size"].setDecimals(min(15,max(7,math.ceil(-math.log10(app.size_limits[0]))+2)))
        self.controls["size"].setRange(*app.size_limits)
        self.controls["size"].setSingleStep(.001*app.surface.data.length)
        del blocker
        blocker = QtCore.QSignalBlocker(self.controls["tolerance"])
        low = min(1e-10*app.surface.data.length,app.adaptation.tolerance)
        high = max(app.surface.data.length,app.adaptation.tolerance)
        self.controls["tolerance"].setDecimals(min(15,max(9,math.ceil(-math.log10(low))+1)))
        self.controls["tolerance"].setRange(low,high)
        self.controls["tolerance"].setSingleStep(.0001*app.surface.data.length)
        del blocker
        for name,widget in self.controls.items():
            if name.endswith("_slider"):
                continue
            value = getattr(app.brush,name,None)
            if value is None: value = getattr(app.adaptation,name)
            blocker = QtCore.QSignalBlocker(widget)
            widget.setValue(value)
            del blocker
        for name,low,high in (("opacity",0,1),("sampling_density",.25,8)):
            widget = self.controls[name+"_slider"]
            blocker = QtCore.QSignalBlocker(widget)
            widget.setValue(round((getattr(app.brush,name)-low)/(high-low)*1000))
            del blocker
        self.refresh()

    def refresh(self):
        if not hasattr(self,"state"):
            return
        app = self.controller
        name = app.project_path.name if app.project_path else "Untitled"
        self.setWindowTitle(f"{'*' if app.dirty else ''}{name} — Gaussian Paintbrush")
        self.message.setText(app.status_message.replace("\n","  "))
        self.message.setToolTip(app.status_message)
        mode = "Paint" if app.paint_mode else "Navigate"
        timing = f" | Render CPU {self._last_render_ms:.1f} ms" if self._last_render_ms is not None else ""
        statistics = app.gaussian_renderer.get_statistics()
        if statistics.get("gpu_draw_ms") is not None:
            timing += f" | GPU draw {statistics['gpu_draw_ms']:.1f} ms"
        if statistics.get("gpu_buffer_bytes"):
            timing += f" | GPU buffers {statistics['gpu_buffer_bytes']/1024**2:.1f} MiB"
        self.state.setText(f"{len(app.gaussians)} Gaussians | {len(app.placements)} placements | {mode} | "
                           f"{'Unsaved' if app.dirty else 'Saved' if app.project_path else 'New'}{timing}")
        self.state.setToolTip(f"{statistics.get('backend', '')}\n"
            f"OpenGL device: {statistics.get('renderer') or 'not initialized'}\n"
            f"GPU resident: {statistics.get('resident_count', 'unmeasured')}\n"
            f"Last completed visible / culled: {statistics.get('visible_count')} / {statistics.get('culled_count')}\n"
            f"Allocated GPU attribute/order/scratch buffers: {statistics.get('gpu_buffer_bytes')} bytes\n"
            "CPU timing measures VTK submission. GPU draw excludes sorting/mesh. Buffer sizes exclude driver overhead.")
        adaptive = app.strategy in (ConstructionStrategy.CURVATURE_ADAPTIVE,ConstructionStrategy.CURVATURE_ADAPTIVE_SUBDIVISION)
        subdivision = app.strategy == ConstructionStrategy.CURVATURE_ADAPTIVE_SUBDIVISION
        for widget,value in ((self.adapt_check,adaptive),(self.subdivide_check,subdivision)):
            blocker = QtCore.QSignalBlocker(widget); widget.setChecked(value); del blocker
        self.subdivide_check.setEnabled(adaptive)
        self.controls["tolerance"].setEnabled(adaptive)
        for name in ("max_children","max_depth"): self.controls[name].setEnabled(subdivision)
        for combo,index in ((self.strategy,list(ConstructionStrategy).index(app.strategy)),
                            (self.visibility,list(RepresentationMode).index(app.representation_mode))):
            blocker = QtCore.QSignalBlocker(combo); combo.setCurrentIndex(index); del blocker
        for strategy in ConstructionStrategy:
            self.actions[strategy.value].setChecked(strategy == app.strategy)
        for representation in RepresentationMode:
            self.actions[representation.value].setChecked(representation == app.representation_mode)
        self.actions["paint"].setChecked(app.paint_mode)
        self.actions["navigate"].setChecked(not app.paint_mode)
        colour = QtGui.QColor.fromRgbF(*app.brush.colour)
        self.colour_button.setStyleSheet(f"border-left: 16px solid {colour.name()}; padding: 5px;")

    @contextmanager
    def busy(self, message):
        self.controller.end_stroke()
        self.controller.status(message)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        try:
            yield
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
            self.sync_controls()

    def error(self, error):
        message = str(error) or ("Not enough memory for this operation." if isinstance(error, MemoryError)
                                 else type(error).__name__)
        self.controller.status(message)
        QtWidgets.QMessageBox.warning(self,"Operation failed",message)

    def confirm_discard(self):
        self.controller.end_stroke()
        if not self.controller.dirty:
            return True
        button = QtWidgets.QMessageBox.StandardButton
        response = QtWidgets.QMessageBox.question(self,"Unsaved project",
            "Save changes before continuing?",button.Save|button.Discard|button.Cancel,button.Save)
        return self.save() if response == button.Save else response == button.Discard

    def new(self):
        if not self.confirm_discard(): return
        with self.busy("Preparing new sphere project…"):
            surface = procedural_mesh("sphere")
            self.controller.brush = BrushSettings(.1)
            self.controller.adaptation = AdaptationSettings()
            self.controller.set_strategy(ConstructionStrategy.SURFACE_ALIGNED)
            self.controller.set_alignment(AlignmentMode.SURFACE_ALIGNED)
            self.controller.set_surface(surface,"Sphere")
            self.controller.project_path = None
            self.controller.dirty = False

    def choose_shape(self, name):
        if not self.confirm_discard(): return
        with self.busy(f"Preprocessing {name} normals, connectivity and curvature…"):
            self.controller.select_procedural(name)
            self.controller.project_path = None

    def import_mesh(self):
        self.controller.end_stroke()
        path,_ = QtWidgets.QFileDialog.getOpenFileName(self,"Import mesh","",
            "Surface meshes (*.obj *.ply *.stl *.vtp *.vtk *.off);;All files (*)")
        if not path or not self.confirm_discard(): return
        with self.busy("Loading mesh and precomputing curvature…"):
            if self.controller.import_mesh(path):
                self.controller.project_path = None
            else:
                self.error(self.controller.status_message)

    def open(self):
        self.controller.end_stroke()
        path,_ = QtWidgets.QFileDialog.getOpenFileName(self,"Open project","",
            "Gaussian Paintbrush (*.gpaint *.gpaint.json);;Legacy JSON (*.json)")
        if path: self.open_path(path)

    def open_path(self, path):
        if not self.confirm_discard(): return False
        with self.busy("Validating project and restoring embedded mesh…"):
            success = self.controller.load_project(path)
            if not success: self.error(self.controller.status_message)
        return success

    def save(self):
        if self.controller.project_path is None: return self.save_as()
        try:
            with self.busy("Saving project…"):
                self.controller.save_project()
                self.controller.status("Project saved.")
            return True
        except (OSError,ValueError,MemoryError) as error:
            self.error(error)
            return False

    def save_as(self):
        self.controller.end_stroke()
        path,selected = QtWidgets.QFileDialog.getSaveFileName(self,"Save project as",
            str(self.controller.project_path or "painting.gpaint"),
            "Gaussian Paintbrush binary (*.gpaint);;Legacy project JSON (*.gpaint.json)")
        if not path: return False
        if not path.lower().endswith((".gpaint", ".gpaint.json")):
            path += ".gpaint.json" if "JSON" in selected else ".gpaint"
        try:
            with self.busy("Saving portable project…"):
                self.controller.save_project(path)
                self.controller.status("Project saved.")
            return True
        except (OSError,ValueError,MemoryError) as error:
            self.error(error)
            return False

    def export(self):
        self.controller.end_stroke()
        path,selected = QtWidgets.QFileDialog.getSaveFileName(self,"Export mathematical Gaussians",
            "gaussians.npz","Gaussian numerical arrays (*.npz);;Gaussian JSON (*.json)")
        if not path: return
        if not path.lower().endswith((".npz", ".json")):
            path += ".json" if "JSON" in selected else ".npz"
        try:
            with self.busy("Exporting final Gaussian primitives…"):
                self.controller.export_gaussians(path)
                self.controller.status(f"Exported {len(self.controller.gaussians)} mathematical Gaussians.")
        except (OSError,ValueError,MemoryError) as error: self.error(error)

    def clear(self):
        self.controller.end_stroke()
        if not self.controller.gaussians: return
        button = QtWidgets.QMessageBox.StandardButton
        if QtWidgets.QMessageBox.question(self,"Clear painting","Remove all Gaussian placements?",
                button.Yes|button.No,button.No) == button.Yes:
            self.controller.clear_gaussians()

    def rebuild(self):
        try:
            with self.busy("Rebuilding from original placements and saved request settings…"):
                self.controller.rebuild(self.controller.strategy)
                limitations = sorted({message for messages in self.controller.placements.limitation_sets for message in messages})
                self.controller.status("; ".join(limitations) if limitations else "Rebuild complete.")
        except (ValueError, RuntimeError, MemoryError) as error:
            self.error(error)

    def set_paint(self, painting):
        if self.controller.paint_mode != painting: self.controller.toggle_paint_mode()

    def reset_camera(self):
        self.controller.end_stroke()
        self.viewport.reset_camera()

    def choose_colour(self):
        self.controller.end_stroke()
        colour = QtWidgets.QColorDialog.getColor(QtGui.QColor.fromRgbF(*self.controller.brush.colour),self)
        if colour.isValid(): self._brush(colour=(colour.redF(),colour.greenF(),colour.blueF()))

    def show_controls(self):
        self.controller.end_stroke()
        QtWidgets.QMessageBox.information(self,"Controls",
            "B: paint / navigate\nPaint: left click/drag places; stationary cursor adds no duplicates.\n"
            "Navigate: left drag orbits; click places once. Middle drag pans. Right drag/wheel zooms.\n"
            "1/2/3: mesh / Gaussians / combined. A: nondestructive fixed orientation display.\n"
            "P: inspect surface. C: clear inspection. X: clear painting. R/Home: reset camera.\n"
            "S/T: sphere/torus. O: import mesh. Ctrl+O: open project. Ctrl+S: save.\n"
            "Construction changes affect future placements. Rebuild explicitly replaces existing primitives\n"
            "from saved original requests; subdivision changes final centres and counts.")

    def closeEvent(self, event):
        if not self.confirm_discard():
            event.ignore()
            return
        self.controller.end_stroke()
        self.controller.on_change = None
        self.controller.on_progress = None
        self._stats_timer.stop()
        self.controller.release_resources()
        QtWidgets.QApplication.instance().focusChanged.disconnect(self._focus_callback)
        self.viewport.close()
        event.accept()


def _startup_window(renderer):
    _probe_opengl(renderer)
    window = DesktopWindow(renderer_backend=renderer)
    try:
        window.show()
        QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        if not window.viewport.isValid() or window._last_render_ms is None:
            raise RuntimeError("The OpenGL viewport could not render its first frame.")
        if renderer == "gpu":
            try:
                window.controller.gaussian_renderer.validate_context()
            except Exception as error:
                raise RuntimeError(f"The GPU Gaussian renderer could not initialize: {error}") from error
    except Exception:
        window.close()
        raise
    return window


def _select_renderer(renderer, log_path):
    while True:
        try:
            return _startup_window(renderer)
        except RuntimeError as error:
            LOG.exception("Could not start the %s renderer", renderer)
            major, minor = OPENGL_VERSIONS[renderer]
            message = f"The {renderer} renderer needs desktop OpenGL {major}.{minor} or later.\n\n{error}"
            if log_path:
                message += f"\n\nStartup log: {log_path}"
            if renderer == "legacy":
                QtWidgets.QMessageBox.critical(None, "Graphics initialization failed", message)
                return None
            dialog = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Icon.Warning,
                                           "GPU renderer unavailable", message,
                                           QtWidgets.QMessageBox.StandardButton.Cancel)
            legacy = dialog.addButton("Launch legacy renderer", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
            dialog.exec()
            if dialog.clickedButton() is not legacy:
                return None
            renderer = "legacy"


def run_desktop(args, *, log_path=None):
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    application.setStyle("Fusion")
    LOG.info("Qt %s, platform %s, plugins %s", QtCore.qVersion(), application.platformName(),
             QtCore.QLibraryInfo.path(QtCore.QLibraryInfo.LibraryPath.PluginsPath))
    if log_path:
        from vtkmodules.vtkCommonCore import vtkFileOutputWindow, vtkOutputWindow

        vtk_log = vtkFileOutputWindow()
        vtk_log.SetFileName(str(log_path.with_suffix(".vtk.log")))
        vtk_log.FlushOn()
        vtkOutputWindow.SetInstance(vtk_log)
    # Closing a failed GPU viewport must not quit the event loop for a legacy retry.
    quit_on_close = application.quitOnLastWindowClosed()
    application.setQuitOnLastWindowClosed(False)
    try:
        window = _select_renderer(args.renderer, log_path)
    finally:
        application.setQuitOnLastWindowClosed(quit_on_close)
    if window is None:
        return 1
    LOG.info("Desktop ready with %s renderer", window.controller.renderer_backend)
    if args.mesh is not None:
        with window.busy("Loading mesh and precomputing curvature…"):
            if not window.controller.import_mesh(args.mesh): window.error(window.controller.status_message)
    elif args.project is not None:
        window.open_path(args.project)
    elif args.shape != "sphere":
        window.choose_shape(args.shape)
    return application.exec()
