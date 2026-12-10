"""Production planar surfels in VTK's translucent prop pass, before 2D overlays.

The VTK actor contains two non-pickable discarded vertices supplying bounds. Its
mapper's supported
UpdateShaderEvent supplies a current context and correct opaque-depth framebuffer.
All Gaussian geometry/opacity/culling/ordering/drawing belongs to this backend.
No dense polygon geometry, CPU sorting or frame-dependent attribute reupload.
"""

from contextlib import contextmanager
import ctypes
import threading
import time

import numpy as np
import pyvista as pv
from OpenGL import GL
from OpenGL.GL.shaders import compileProgram, compileShader
from OpenGL import platform as gl_platform
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

from .gaussian import AlignmentMode
from .gpu_shaders import VERTEX, FRAGMENT, PROJECT
from .gpu_sort import GpuRadixSort, compute_program
from .storage import GaussianStore, CHUNK_SIZE


def pack_records(records, origin=None):
    """Derive 64-byte render attributes; mathematical records remain float64."""
    packed = np.zeros((len(records), 4, 4), dtype=np.float32)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        packed[:, 0, :3] = records["centre"] if origin is None else records["centre"]-origin
        packed[:, 1, :3] = records["orientation"][:, :, 0]*records["su"][:, None]
        packed[:, 2, :3] = records["orientation"][:, :, 1]*records["sv"][:, None]
        packed[:, 3, :3] = records["colour"]
        packed[:, 3, 3] = records["peak_opacity"]
    if (not np.isfinite(packed).all() or np.any(np.max(np.abs(packed[:, 1:3, :3]), axis=2) == 0)):
        raise ValueError("Gaussian dimensions/coordinates exceed float32 rendering range.")
    return packed


def _integer64_indexed(key, index):
    from OpenGL.raw.GL.VERSION.GL_3_2 import glGetInteger64i_v
    value = ctypes.c_int64()
    glGetInteger64i_v(key, index, ctypes.byref(value))
    return value.value


def current_context_token():
    # vtkGenericOpenGLRenderWindow can legitimately return nullptr from
    # GetGenericContext even when Qt has made its native GL context current.
    return gl_platform.PLATFORM.GetCurrentContext()


@contextmanager
def saved_gl_state():
    """Restore all GL state touched here, including ranged indexed bindings."""
    program = int(GL.glGetIntegerv(GL.GL_CURRENT_PROGRAM))
    vao = int(GL.glGetIntegerv(GL.GL_VERTEX_ARRAY_BINDING))
    generic = int(GL.glGetIntegerv(GL.GL_SHADER_STORAGE_BUFFER_BINDING))
    indexed = []
    for i in range(4):
        buffer = int(GL.glGetIntegeri_v(GL.GL_SHADER_STORAGE_BUFFER_BINDING, i))
        indexed.append((buffer, _integer64_indexed(GL.GL_SHADER_STORAGE_BUFFER_START, i),
                         _integer64_indexed(GL.GL_SHADER_STORAGE_BUFFER_SIZE, i)))
    indirect = int(GL.glGetIntegerv(GL.GL_DRAW_INDIRECT_BUFFER_BINDING))
    copy_read = int(GL.glGetIntegerv(GL.GL_COPY_READ_BUFFER_BINDING))
    copy_write = int(GL.glGetIntegerv(GL.GL_COPY_WRITE_BUFFER_BINDING))
    active_texture = int(GL.glGetIntegerv(GL.GL_ACTIVE_TEXTURE))
    GL.glActiveTexture(GL.GL_TEXTURE0)
    texture = int(GL.glGetIntegerv(GL.GL_TEXTURE_BINDING_BUFFER))
    enabled = {key: bool(GL.glIsEnabled(key)) for key in
               (GL.GL_BLEND, GL.GL_DEPTH_TEST, GL.GL_CULL_FACE)}
    depth_mask = bool(GL.glGetBooleanv(GL.GL_DEPTH_WRITEMASK))
    depth_func = int(GL.glGetIntegerv(GL.GL_DEPTH_FUNC))
    blend = [int(GL.glGetIntegerv(key)) for key in
             (GL.GL_BLEND_SRC_RGB, GL.GL_BLEND_DST_RGB, GL.GL_BLEND_SRC_ALPHA,
              GL.GL_BLEND_DST_ALPHA, GL.GL_BLEND_EQUATION_RGB, GL.GL_BLEND_EQUATION_ALPHA)]
    try:
        yield
    finally:
        GL.glUseProgram(program)
        GL.glBindVertexArray(vao)
        for i, (buffer, start, size) in enumerate(indexed):
            if buffer and size:
                GL.glBindBufferRange(GL.GL_SHADER_STORAGE_BUFFER, i, buffer, start, size)
            else:
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, i, buffer)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, generic)
        GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, indirect)
        GL.glBindBuffer(GL.GL_COPY_READ_BUFFER, copy_read)
        GL.glBindBuffer(GL.GL_COPY_WRITE_BUFFER, copy_write)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_BUFFER, texture)
        GL.glActiveTexture(active_texture)
        for key, value in enabled.items():
            (GL.glEnable if value else GL.glDisable)(key)
        GL.glDepthMask(depth_mask)
        GL.glDepthFunc(depth_func)
        GL.glBlendFuncSeparate(*blend[:4])
        GL.glBlendEquationSeparate(*blend[4:])


class CompactDataset:
    """Read-only inspection adapter; no VTK polygon geometry or vertex expansion."""

    def __init__(self, backend):
        self.backend = backend

    @property
    def points(self):
        view = self.backend._packed[:self.backend._count, 0, :3].astype(np.float64)+self.backend._origin
        view.flags.writeable = False
        return view

    @property
    def n_points(self):
        return self.backend._count

    @property
    def n_cells(self):
        return 0

    def __getitem__(self, name):
        if name != "rgba":
            raise KeyError(name)
        return np.rint(255*self.backend._packed[:self.backend._count, 3]).astype(np.uint8)


class _Resources:
    def __init__(self):
        self.buffers = []
        self.programs = []
        self.vao = self.texture = 0
        self.sorter = None
        self.capacity = 0
        self.draw_queries = []
        self.pending_queries = []
        self.stat_reads = []
        self.last_stat_request = 0.0
        try:
            if (int(GL.glGetIntegerv(GL.GL_MAJOR_VERSION)), int(GL.glGetIntegerv(GL.GL_MINOR_VERSION))) < (4, 3):
                raise RuntimeError("OpenGL 4.3 is required for GPU Gaussian rendering.")
            self.renderer = GL.glGetString(GL.GL_RENDERER).decode()
            dispatch_limit = int(np.asarray(GL.glGetIntegeri_v(GL.GL_MAX_COMPUTE_WORK_GROUP_COUNT, 0)).flat[0])*256
            self.maximum_count = min(int(GL.glGetIntegerv(GL.GL_MAX_TEXTURE_BUFFER_SIZE))//4,
                                     int(GL.glGetIntegerv(GL.GL_MAX_SHADER_STORAGE_BLOCK_SIZE))//8,
                                     dispatch_limit, (2**31-1)//4)
            self.draw_program = compileProgram(compileShader(VERTEX, GL.GL_VERTEX_SHADER),
                                               compileShader(FRAGMENT, GL.GL_FRAGMENT_SHADER))
            self.programs.append(self.draw_program)
            self.project_program = compute_program(PROJECT)
            self.programs.append(self.project_program)
            self.uniforms = {}
            for program in self.programs:
                self.uniforms[program] = {name: GL.glGetUniformLocation(program, name) for name in
                    ("attributes", "fixedOrientation", "depthBiasRatio", "worldToClip", "eye", "forward",
                     "viewport", "count", "minProjectedPixels", "minOpacity")}
            self.attributes, self.pairs, self.command = self.new_buffers(3)
            GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, self.command)
            GL.glBufferData(GL.GL_DRAW_INDIRECT_BUFFER, 16, None, GL.GL_DYNAMIC_DRAW)
            self.vao = int(GL.glGenVertexArrays(1))
            self.texture = int(GL.glGenTextures(1))
            self.sorter = GpuRadixSort()
            self.draw_queries = [int(v) for v in np.atleast_1d(GL.glGenQueries(3))]
        except Exception:
            self.close()
            raise

    def new_buffers(self, count):
        values = [int(v) for v in np.atleast_1d(GL.glGenBuffers(count))]
        self.buffers.extend(values)
        return values

    def reserve(self, capacity, count):
        if capacity <= self.capacity:
            return False
        if capacity*4 > int(GL.glGetIntegerv(GL.GL_MAX_TEXTURE_BUFFER_SIZE)):
            raise RuntimeError("Gaussian attributes exceed this device's texture-buffer limit.")
        self.sorter.reserve(capacity)
        # Attribute growth retains old records through an on-device copy.
        new = self.new_buffers(1)[0]
        GL.glBindBuffer(GL.GL_COPY_WRITE_BUFFER, new)
        GL.glBufferData(GL.GL_COPY_WRITE_BUFFER, capacity*64, None, GL.GL_DYNAMIC_DRAW)
        if self.capacity and count:
            GL.glBindBuffer(GL.GL_COPY_READ_BUFFER, self.attributes)
            GL.glCopyBufferSubData(GL.GL_COPY_READ_BUFFER, GL.GL_COPY_WRITE_BUFFER, 0, 0, count*64)
        GL.glDeleteBuffers(1, [self.attributes])
        self.buffers.remove(self.attributes)
        self.attributes = new
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self.pairs)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, capacity*8, None, GL.GL_DYNAMIC_DRAW)
        GL.glBindTexture(GL.GL_TEXTURE_BUFFER, self.texture)
        GL.glTexBuffer(GL.GL_TEXTURE_BUFFER, GL.GL_RGBA32F, self.attributes)
        self.capacity = capacity
        return True

    @property
    def allocated_bytes(self):
        return self.capacity*72 + 16 + 16*len(self.stat_reads) + (self.sorter.allocated_bytes if self.sorter else 0)

    def close(self):
        for buffer, fence, _, _ in self.stat_reads:
            GL.glDeleteSync(fence)
        self.stat_reads.clear()
        if self.sorter:
            self.sorter.close()
            self.sorter = None
        if self.buffers:
            GL.glDeleteBuffers(len(self.buffers), self.buffers)
            self.buffers.clear()
        if self.vao:
            GL.glDeleteVertexArrays(1, [self.vao]); self.vao = 0
        if self.texture:
            GL.glDeleteTextures(1, [self.texture]); self.texture = 0
        queries = self.draw_queries+self.pending_queries
        if queries:
            GL.glDeleteQueries(len(queries), queries)
        self.draw_queries.clear()
        self.pending_queries.clear()
        for program in self.programs:
            GL.glDeleteProgram(program)
        self.programs.clear()


class GpuGaussianRenderer:
    """Incremental GPU backend; all methods must run on its owning GUI thread."""

    backend_name = "OpenGL planar surfels / GPU radix sort"

    def __init__(self, plotter, *, name="gaussians"):
        self.plotter, self.name = plotter, name
        self.actor = self.mapper = None
        self.visible = True
        self.mode = AlignmentMode.SURFACE_ALIGNED
        self.depth_bias_ratio = .02
        self.min_projected_pixels = self.min_opacity = 0.0
        self._packed = np.empty((0, 4, 4), dtype=np.float32)
        self._origin = np.zeros(3, dtype=np.float64)
        self._count = self._capacity = self._uploaded_count = 0
        self._dirty_ranges = []
        self._resources = self._context = None
        self._projection_key = None
        self._thread = threading.get_ident()
        self._observer = None
        self._bounds_min = np.full(3, np.inf)
        self._bounds_max = np.full(3, -np.inf)
        self._sentinel = None
        self._released = False
        self.on_error = None
        self.dataset = CompactDataset(self)
        self._statistics = dict(backend=self.backend_name, count=0, resident_count=0,
            visible_count=None, culled_count=None, gpu_buffer_bytes=0, cpu_render_cache_bytes=0,
            attribute_upload_bytes=0, order_upload_bytes=0, gpu_draw_ms=None,
            cpu_submission_ms=None, renderer=None, error=None, context_rebuilds=0)
        # Our opaque mesh already supplies depth; approximate weighted OIT would
        # change compositing and the framebuffer supplied to the prop callback.
        plotter.renderer.SetUseOIT(False)
        plotter.renderer.SetUseDepthPeeling(False)
        if hasattr(plotter, "register_gpu_backend"):
            plotter.register_gpu_backend(self)

    def _check_thread(self):
        if threading.get_ident() != self._thread:
            raise RuntimeError("Gaussian GPU resources must be accessed from their owning GUI thread.")
        if self._released:
            raise RuntimeError("Rendering backend has been released.")

    def _make_actor(self):
        if self.actor is not None:
            return
        data = pv.PolyData(np.array([self._bounds_min, self._bounds_max], dtype=np.float64))
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(data)
        mapper.ScalarVisibilityOff()
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.PickableOff()
        actor.ForceTranslucentOn()
        actor.GetProperty().LightingOff()
        actor.GetShaderProperty().AddFragmentShaderReplacement(
            "//VTK::Light::Impl", True, "discard;", False)
        self._observer = mapper.AddObserver("UpdateShaderEvent", self._draw_callback)
        self.mapper, self.actor = mapper, actor
        self._sentinel = data
        self.plotter.add_actor(actor, name=self.name, pickable=False, reset_camera=False, render=False)
        actor.SetVisibility(self.visible)

    def add(self, sample):
        self.add_many([sample])

    def add_many(self, samples):
        self._check_thread()
        if not len(samples):
            return
        store = samples if isinstance(samples, GaussianStore) else GaussianStore()
        if store is not samples:
            store.extend(samples)
        needed = self._count+len(store)
        origin = self._origin if self._count else store.records["centre"][0].copy()
        # Validate all derived values before mutation. Temporary allocation is
        # bounded in both normal painting and million-record restore paths.
        for records in store.chunks():
            pack_records(records, origin)
        self._reserve_cpu(needed)
        self._origin = origin
        offset = self._count
        for records in store.chunks():
            packed = pack_records(records, self._origin)
            self._packed[offset:offset+len(packed)] = packed
            self._extend_bounds(packed)
            offset += len(packed)
        self._mark_dirty(self._count, needed)
        self._count = needed
        self._make_actor()
        self._update_sentinel()
        self._projection_key = None
        self._statistics["error"] = None

    append_gaussians = add_many

    def _reserve_cpu(self, needed):
        if needed > self._capacity:
            capacity = max(1024, needed, 2*self._capacity)
            packed = np.empty((capacity, 4, 4), dtype=np.float32)
            packed[:self._count] = self._packed[:self._count]
            self._packed, self._capacity = packed, capacity

    def _extend_bounds(self, packed):
        if not len(packed):
            return
        u, v = packed[:, 1, :3].astype(np.float64), packed[:, 2, :3].astype(np.float64)
        su, sv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
        extent = 3*(np.abs(u)+np.abs(v))
        extent[:, 0] = np.maximum(extent[:, 0], 3*su)
        extent[:, 1] = np.maximum(extent[:, 1], 3*sv)
        extent += abs(self.depth_bias_ratio)*np.minimum(su, sv)[:, None]
        centres = packed[:, 0, :3].astype(np.float64)+self._origin
        minimum, maximum = np.min(centres-extent, axis=0), np.max(centres+extent, axis=0)
        if not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
            raise ValueError("Gaussian support exceeds the rendering coordinate range.")
        self._bounds_min = np.minimum(self._bounds_min, minimum)
        self._bounds_max = np.maximum(self._bounds_max, maximum)

    def _update_sentinel(self):
        if self._sentinel is not None:
            # Two discarded vertices supply conservative bounds for VTK camera
            # clipping/frustum bookkeeping. Gaussian geometry stays on the GPU.
            self._sentinel.points = np.array([self._bounds_min, self._bounds_max], dtype=np.float64)

    def replace_gaussians(self, samples):
        # Prepare conversion in a separate backend's cache so invalid input
        # cannot destroy the active representation.
        store = samples if isinstance(samples, GaussianStore) else GaussianStore()
        if store is not samples:
            store.extend(samples)
        converted = np.empty((len(store), 4, 4), dtype=np.float32)
        origin = store.records["centre"][0].copy() if len(store) else np.zeros(3)
        for start in range(0, len(store), CHUNK_SIZE):
            converted[start:start+CHUNK_SIZE] = pack_records(store.records[start:start+CHUNK_SIZE], origin)
        self.clear()
        self._origin = origin
        self._packed, self._count, self._capacity = converted, len(store), len(store)
        self._dirty_ranges = [(0, len(store))] if len(store) else []
        if len(store):
            for start in range(0, len(store), CHUNK_SIZE):
                self._extend_bounds(converted[start:start+CHUNK_SIZE])
            self._make_actor()

    def update_gaussians(self, indices, samples):
        self._check_thread()
        indices = np.asarray(indices)
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or np.any(indices < 0)
                or np.any(indices >= self._count) or len(np.unique(indices)) != len(indices)):
            raise ValueError("Invalid Gaussian update indices.")
        store = samples if isinstance(samples, GaussianStore) else GaussianStore()
        if store is not samples:
            store.extend(samples)
        if len(store) != len(indices):
            raise ValueError("Update length differs from index count.")
        packed = pack_records(store.records, self._origin)
        self._packed[indices] = packed
        self._extend_bounds(packed)
        self._update_sentinel()
        if len(indices):
            ordered = np.sort(indices)
            starts = np.r_[0, np.flatnonzero(np.diff(ordered) > 1)+1]
            stops = np.r_[starts[1:], len(ordered)]
            for start, stop in zip(starts, stops):
                self._mark_dirty(int(ordered[start]), int(ordered[stop-1])+1)
        self._projection_key = None

    def remove_gaussians(self, indices):
        self._check_thread()
        indices = np.asarray(indices)
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or np.any(indices < 0)
                or np.any(indices >= self._count) or len(np.unique(indices)) != len(indices)):
            raise ValueError("Invalid removal indices.")
        if not len(indices):
            return
        keep = np.ones(self._count, dtype=bool); keep[indices] = False
        self._packed[:keep.sum()] = self._packed[:self._count][keep]
        self._count = int(keep.sum())
        start = int(indices.min())
        self._mark_dirty(start, self._count)
        self._uploaded_count = min(self._uploaded_count, self._count)
        self._projection_key = None

    def set_alignment(self, samples, mode):
        self._check_thread()
        self.mode = AlignmentMode(mode)
        self._projection_key = None

    def _mark_dirty(self, start, stop):
        if start < stop:
            self._dirty_ranges.append((start, stop))
        self._statistics["visible_count"] = self._statistics["culled_count"] = None

    def set_visible(self, visible):
        self.visible = bool(visible)
        if self.actor is not None:
            self.actor.SetVisibility(self.visible)

    set_gaussian_visibility = set_visible

    def initialize(self):
        self._check_thread()
        if not self._count:
            return
        self.plotter.render_window.MakeCurrent()
        if not self.plotter.render_window.IsCurrent():
            # QtInteractor's pre-realization context is explicitly a query-only
            # throwaway context. Keep validated CPU data until initializeGL.
            return
        with saved_gl_state():
            self._ensure_resources()
            self._upload()

    def validate_context(self):
        """Check the realized viewport and compile its shaders before loading user work."""
        self._check_thread()
        self.plotter.render_window.MakeCurrent()
        if not self.plotter.render_window.IsCurrent():
            raise RuntimeError("A realized VTK OpenGL context is required.")
        with saved_gl_state():
            self._ensure_resources()

    def _ensure_resources(self):
        context = current_context_token()
        if not context or not GL.glGetString(GL.GL_VERSION):
            raise RuntimeError("A realized VTK OpenGL context is required.")
        if self._resources is not None and context != self._context:
            # The old native context owns its objects and reclaims them on
            # destruction. Never delete numerically identical IDs in a new one.
            self._resources = None
            self._uploaded_count = 0
            self._dirty_ranges = [(0, self._count)] if self._count else []
            self._statistics["context_rebuilds"] += 1
        if self._resources is None:
            self._resources = _Resources()
            self._context = context
            self._projection_key = None
            self._dirty_ranges = [(0, self._count)] if self._count else []
            self._statistics["renderer"] = self._resources.renderer

    def _upload(self):
        r = self._resources
        if self._count > r.maximum_count:
            raise RuntimeError(f"This OpenGL device supports at most {r.maximum_count:,} Gaussian records per backend.")
        r.reserve(min(self._capacity, r.maximum_count), min(self._uploaded_count, self._count))
        merged = []
        for start, stop in sorted(self._dirty_ranges):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
            else:
                merged.append((start, stop))
        for start, stop in merged:
            stop = min(stop, self._count)
            GL.glBindBuffer(GL.GL_COPY_WRITE_BUFFER, r.attributes)
            for offset in range(start, stop, CHUNK_SIZE):
                packed = self._packed[offset:min(offset+CHUNK_SIZE, stop)]
                GL.glBufferSubData(GL.GL_COPY_WRITE_BUFFER, offset*64, packed.nbytes, packed)
                self._statistics["attribute_upload_bytes"] += packed.nbytes
        self._dirty_ranges.clear()
        self._uploaded_count = self._count

    def _uniforms(self, program, matrix):
        r = self._resources
        u = r.uniforms[program]
        GL.glUseProgram(program)
        GL.glUniform1i(u["attributes"], 0)
        GL.glUniform1i(u["fixedOrientation"], self.mode == AlignmentMode.FIXED_ORIENTATION)
        GL.glUniform1f(u["depthBiasRatio"], self.depth_bias_ratio)
        GL.glUniformMatrix4fv(u["worldToClip"], 1, GL.GL_TRUE, matrix)

    def _project(self, matrix):
        r = self._resources
        camera = self.plotter.camera
        viewport = self.plotter.renderer.GetSize()
        key = (matrix.tobytes(), tuple(viewport), self._count, self.mode, self.depth_bias_ratio,
               self.min_projected_pixels, self.min_opacity)
        if key == self._projection_key:
            return
        self._uniforms(r.project_program, matrix)
        u = r.uniforms[r.project_program]
        eye = np.asarray(camera.position)
        forward = np.asarray(camera.focal_point)-eye
        forward /= np.linalg.norm(forward)
        GL.glUniform3f(u["eye"], *(eye-self._origin))
        GL.glUniform3f(u["forward"], *forward)
        GL.glUniform2f(u["viewport"], *viewport)
        GL.glUniform1ui(u["count"], self._count)
        GL.glUniform1f(u["minProjectedPixels"], self.min_projected_pixels)
        GL.glUniform1f(u["minOpacity"], self.min_opacity)
        GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, r.command)
        command = np.array([4, 0, 0, 0], dtype=np.uint32)
        GL.glBufferSubData(GL.GL_DRAW_INDIRECT_BUFFER, 0, command.nbytes, command)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, r.pairs)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, r.command)
        groups = (self._count+255)//256
        GL.glDispatchCompute(groups, 1, 1)
        GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT | GL.GL_COMMAND_BARRIER_BIT)
        r.sorter.sort(r.pairs, self._count)
        GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT | GL.GL_COMMAND_BARRIER_BIT)
        self._projection_key = key

    def _poll_statistics(self):
        r = self._resources
        from OpenGL.raw.GL.VERSION.GL_3_3 import glGetQueryObjectui64v
        while r.pending_queries:
            query = r.pending_queries[0]
            if not GL.glGetQueryObjectiv(query, GL.GL_QUERY_RESULT_AVAILABLE):
                break
            value = ctypes.c_uint64()
            glGetQueryObjectui64v(query, GL.GL_QUERY_RESULT, ctypes.byref(value))
            self._statistics["gpu_draw_ms"] = value.value/1e6
            r.pending_queries.pop(0)
            r.draw_queries.append(query)
        while r.stat_reads:
            buffer, fence, count, generation = r.stat_reads[0]
            if GL.glClientWaitSync(fence, 0, 0) not in (GL.GL_ALREADY_SIGNALED, GL.GL_CONDITION_SATISFIED):
                break
            GL.glBindBuffer(GL.GL_COPY_READ_BUFFER, buffer)
            data = GL.glGetBufferSubData(GL.GL_COPY_READ_BUFFER, 0, 16)
            visible = int(np.frombuffer(data, dtype=np.uint32)[1])
            if count == self._count:
                self._statistics["visible_count"] = visible
                self._statistics["culled_count"] = count-visible
            GL.glDeleteSync(fence)
            GL.glDeleteBuffers(1, [buffer]); r.buffers.remove(buffer)
            r.stat_reads.pop(0)
        now = time.perf_counter()
        if now-r.last_stat_request >= .5 and len(r.stat_reads) < 2:
            buffer = r.new_buffers(1)[0]
            GL.glBindBuffer(GL.GL_COPY_WRITE_BUFFER, buffer)
            GL.glBufferData(GL.GL_COPY_WRITE_BUFFER, 16, None, GL.GL_STREAM_READ)
            GL.glBindBuffer(GL.GL_COPY_READ_BUFFER, r.command)
            GL.glCopyBufferSubData(GL.GL_COPY_READ_BUFFER, GL.GL_COPY_WRITE_BUFFER, 0, 0, 16)
            fence = GL.glFenceSync(GL.GL_SYNC_GPU_COMMANDS_COMPLETE, 0)
            r.stat_reads.append((buffer, fence, self._count, self._projection_key))
            r.last_stat_request = now

    def _draw_callback(self, *_):
        if not self._count or not self.visible or self._statistics["error"]:
            return
        try:
            self.render()
        except Exception as error:
            self._statistics["error"] = f"GPU renderer: {error}"
            if self.on_error:
                self.on_error(self._statistics["error"])

    def render(self):
        self._check_thread()
        if not self._count:
            return
        started = time.perf_counter()
        with saved_gl_state():
            self._ensure_resources()
            self._upload()
            r = self._resources
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_BUFFER, r.texture)
            camera = self.plotter.camera
            m = camera.GetCompositeProjectionTransformMatrix(self.plotter.renderer.GetTiledAspectRatio(), -1, 1)
            matrix = np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)], dtype=np.float64)
            matrix[:, 3] += matrix[:, :3] @ self._origin
            matrix = matrix.astype(np.float32)
            self._project(matrix)
            self._uniforms(r.draw_program, matrix)
            GL.glBindVertexArray(r.vao)
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, r.pairs)
            GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, r.command)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthFunc(GL.GL_LEQUAL)
            GL.glDepthMask(False)
            GL.glDisable(GL.GL_CULL_FACE)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendEquation(GL.GL_FUNC_ADD)
            GL.glBlendFuncSeparate(GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)
            query = r.draw_queries.pop() if r.draw_queries else None
            if query is not None:
                GL.glBeginQuery(GL.GL_TIME_ELAPSED, query)
            try:
                GL.glDrawArraysIndirect(GL.GL_TRIANGLE_STRIP, None)
            finally:
                if query is not None:
                    GL.glEndQuery(GL.GL_TIME_ELAPSED)
                    r.pending_queries.append(query)
            self._poll_statistics()
        self._statistics["cpu_submission_ms"] = (time.perf_counter()-started)*1000

    def get_statistics(self):
        self._check_thread()
        if self._resources is not None and self._projection_key is not None and self._statistics["error"] is None:
            self.plotter.render_window.MakeCurrent()
            if self._context == current_context_token() and self.plotter.render_window.IsCurrent():
                with saved_gl_state():
                    self._poll_statistics()
        result = self._statistics.copy()
        result.update(count=self._count, resident_count=self._uploaded_count,
                      cpu_render_cache_bytes=self._packed.nbytes,
                      gpu_buffer_bytes=self._resources.allocated_bytes if self._resources else 0)
        return result

    def release_context(self):
        """Qt context-destruction hook; retain CPU cache for context recreation."""
        if self._released:
            return
        self._check_thread()
        if self._resources is not None:
            self.plotter.render_window.MakeCurrent()
            if self._context == current_context_token():
                # The context is being destroyed: no need to restore its state.
                self._resources.close()
            self._resources = None
        self._uploaded_count = 0
        self._dirty_ranges = [(0, self._count)] if self._count else []
        self._projection_key = None

    def clear(self):
        self._check_thread()
        if self.mapper is not None and self._observer is not None:
            self.mapper.RemoveObserver(self._observer)
        if self.actor is not None:
            self.plotter.remove_actor(self.actor, reset_camera=False, render=False)
        self.actor = self.mapper = self._observer = self._sentinel = None
        if self._resources is not None:
            self.plotter.render_window.MakeCurrent()
            if self._context == current_context_token():
                with saved_gl_state():
                    self._resources.close()
            self._resources = None
        self._packed = np.empty((0, 4, 4), dtype=np.float32)
        self._origin = np.zeros(3, dtype=np.float64)
        self._capacity = self._count = self._uploaded_count = 0
        self._dirty_ranges.clear()
        self._projection_key = None
        self._bounds_min = np.full(3, np.inf)
        self._bounds_max = np.full(3, -np.inf)
        self._statistics.update(error=None, visible_count=0, culled_count=0,
                                gpu_draw_ms=None, cpu_submission_ms=None)

    def release_resources(self):
        if not self._released:
            self.clear()
            self._released = True
