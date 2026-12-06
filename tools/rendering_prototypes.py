"""Isolated R1 experiments; these are not application rendering backends.

Run through tools/investigate_renderer.py. The GL experiment owns resources in
one VTK window/context, draws after the renderer's mesh pass, and restores GL
state. It deliberately uses CPU centre-depth sorting to measure that limitation
before committing to a production GPU ordering design.
"""

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkActor, vtkPointGaussianMapper


VERTEX_SHADER = """#version 430 core
struct Surfel { vec4 centre; vec4 tangentU; vec4 tangentV; vec4 rgba; };
layout(std430, binding=0) readonly buffer Surfels { Surfel surfels[]; };
layout(std430, binding=1) readonly buffer Order { uint order[]; };
uniform mat4 worldToClip;
out vec2 q;
flat out vec4 colour;
void main() {
    Surfel s = surfels[order[gl_InstanceID]];
    q = vec2((gl_VertexID & 1) == 0 ? -3.0 : 3.0,
             (gl_VertexID & 2) == 0 ? -3.0 : 3.0);
    vec3 p = s.centre.xyz + q.x*s.tangentU.xyz + q.y*s.tangentV.xyz;
    gl_Position = worldToClip * vec4(p, 1.0);
    colour = s.rgba;
}
"""

FRAGMENT_SHADER = """#version 430 core
in vec2 q;
flat in vec4 colour;
layout(location=0) out vec4 fragment;
void main() {
    float alpha = colour.a * exp(-0.5 * dot(q, q));
    fragment = vec4(colour.rgb * alpha, alpha);
}
"""


def query_nanoseconds(query):
    """Read an already-completed 64-bit timer, avoiding NumPy wrapper ambiguity."""
    import ctypes
    from OpenGL import GL
    from OpenGL.raw.GL.VERSION.GL_3_3 import glGetQueryObjectui64v
    value = ctypes.c_uint64()
    glGetQueryObjectui64v(query, GL.GL_QUERY_RESULT, ctypes.byref(value))
    return value.value


def pack_surfels(centres, frames, scales, colours, opacities):
    """Derived float32 rendering data, 64 bytes/primitive; no quaternion.

    Authoritative callers retain float64 R and all three standard deviations.
    R columns are local axes in world coordinates. Normal thickness is not drawn.
    Rectangular support is [-3,3]^2, with perspective-correct interpolation of q.
    """
    result = np.zeros((len(centres), 4, 4), dtype=np.float32)
    result[:, 0, :3] = centres
    result[:, 1, :3] = np.asarray(frames)[:, :, 0] * np.asarray(scales)[:, 0, None]
    result[:, 2, :3] = np.asarray(frames)[:, :, 1] * np.asarray(scales)[:, 1, None]
    result[:, 3, :3] = colours
    result[:, 3, 3] = opacities
    return result


def vtk_gaussians(centres, quaternions, scales, colours, opacities):
    """Installed VTK anisotropic covariance-projection comparison.

    Quaternions use wxyz, active local-to-world rotation; direct linear scales.
    Disable emissive/additive mode and VTK's approximate OIT in the caller.
    """
    data = pv.PolyData()
    data.points = np.asarray(centres, dtype=np.float32)
    data["scales"] = np.asarray(scales, dtype=np.float32)
    data["rotations"] = np.asarray(quaternions, dtype=np.float32)
    data["rgba"] = np.rint(255 * np.column_stack((colours, opacities))).astype(np.uint8)
    mapper = vtkPointGaussianMapper()
    mapper.SetInputData(data)
    mapper.AnisotropicOn()
    mapper.SetScaleArray("scales")
    mapper.SetRotationArray("rotations")
    mapper.SetScaleFactor(1.0)
    mapper.EmissiveOff()
    mapper.SetScalarModeToUsePointFieldData()
    mapper.SelectColorArray("rgba")
    mapper.SetColorModeToDirectScalars()
    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().LightingOff()
    actor.PickableOff()
    return actor, data


class PlanarGLPrototype:
    """One SSBO record per primitive, GPU quad expansion and analytic opacity.

    No application imports, no replacement of production renderer. This pass
    supports an opaque VTK mesh, not VTK translucent meshes/depth peeling/FXAA.
    Production integration must handle context destruction and pass ordering.
    """

    def __init__(self, plotter):
        from OpenGL import GL
        from OpenGL.GL.shaders import compileProgram, compileShader

        self.gl = GL
        self.plotter = plotter
        plotter.render_window.MakeCurrent()
        if not GL.glGetString(GL.GL_VERSION):
            raise RuntimeError("A current OpenGL context is required.")
        self.context = plotter.render_window.GetGenericContext()
        self.max_block_bytes = int(GL.glGetIntegerv(GL.GL_MAX_SHADER_STORAGE_BLOCK_SIZE))
        self.program = compileProgram(compileShader(VERTEX_SHADER, GL.GL_VERTEX_SHADER),
                                      compileShader(FRAGMENT_SHADER, GL.GL_FRAGMENT_SHADER))
        self.uniform = GL.glGetUniformLocation(self.program, "worldToClip")
        self.vao = int(GL.glGenVertexArrays(1))
        self.buffer = int(GL.glGenBuffers(1))
        self.order_buffer = int(GL.glGenBuffers(1))
        self.draw_query = int(GL.glGenQueries(1)[0])
        self.capacity = self.count = self.uploaded_bytes = 0
        self._camera_key = None
        self.sort_seconds = 0.0
        self.errors = []
        self.observer = plotter.renderer.AddObserver("EndEvent", self._callback)

    def append(self, packed):
        """Amortized GPU growth, device copy on growth, append-only upload."""
        g = self.gl
        packed = np.ascontiguousarray(packed, dtype=np.float32)
        if packed.ndim != 3 or packed.shape[1:] != (4, 4) or not np.isfinite(packed).all():
            raise ValueError("Expected finite [N,4,4] surfel records.")
        needed = self.count + len(packed)
        if not len(packed):
            return
        self.plotter.render_window.MakeCurrent()
        if self.plotter.render_window.GetGenericContext() != self.context:
            raise RuntimeError("VTK context changed; recreate the prototype after native widget initialization.")
        previous = int(g.glGetIntegerv(g.GL_COPY_WRITE_BUFFER_BINDING))
        previous_read = int(g.glGetIntegerv(g.GL_COPY_READ_BUFFER_BINDING))
        try:
            if needed > self.capacity:
                capacity = max(16, needed, 2*self.capacity)
                if capacity*64 > self.max_block_bytes:
                    raise ValueError("Prototype capacity exceeds this device's SSBO block limit; production needs paging.")
                new = int(g.glGenBuffers(1))
                g.glBindBuffer(g.GL_COPY_WRITE_BUFFER, new)
                g.glBufferData(g.GL_COPY_WRITE_BUFFER, capacity*64, None, g.GL_DYNAMIC_DRAW)
                if self.count:
                    g.glBindBuffer(g.GL_COPY_READ_BUFFER, self.buffer)
                    g.glCopyBufferSubData(g.GL_COPY_READ_BUFFER, g.GL_COPY_WRITE_BUFFER,
                                         0, 0, self.count*64)
                g.glDeleteBuffers(1, [self.buffer])
                self.buffer = new
                centres = np.empty((capacity, 3), dtype=np.float32)
                if self.count:
                    centres[:self.count] = self.centres[:self.count]
                self.centres = centres
                g.glBindBuffer(g.GL_COPY_WRITE_BUFFER, self.order_buffer)
                g.glBufferData(g.GL_COPY_WRITE_BUFFER, capacity*4, None, g.GL_DYNAMIC_DRAW)
                self.capacity = capacity
            g.glBindBuffer(g.GL_COPY_WRITE_BUFFER, self.buffer)
            g.glBufferSubData(g.GL_COPY_WRITE_BUFFER, self.count*64, packed.nbytes, packed)
            self.centres[self.count:needed] = packed[:, 0, :3]
            self.count = needed
            self.uploaded_bytes += packed.nbytes
            self._camera_key = None
        finally:
            g.glBindBuffer(g.GL_COPY_WRITE_BUFFER, previous)
            g.glBindBuffer(g.GL_COPY_READ_BUFFER, previous_read)

    def sort(self):
        import time
        camera = self.plotter.camera
        key = (tuple(camera.position), tuple(camera.focal_point), self.count)
        if key == self._camera_key:
            self.sort_seconds = 0.0
            return
        started = time.perf_counter()
        direction = np.asarray(camera.focal_point) - np.asarray(camera.position)
        depths = self.centres[:self.count] @ direction
        indices = np.argsort(-depths, kind="stable").astype(np.uint32)
        self.sort_seconds = time.perf_counter() - started
        g = self.gl
        previous = int(g.glGetIntegerv(g.GL_COPY_WRITE_BUFFER_BINDING))
        try:
            g.glBindBuffer(g.GL_COPY_WRITE_BUFFER, self.order_buffer)
            g.glBufferSubData(g.GL_COPY_WRITE_BUFFER, 0, indices.nbytes, indices)
        finally:
            g.glBindBuffer(g.GL_COPY_WRITE_BUFFER, previous)
        self._camera_key = key

    def _callback(self, *_):
        # VTK observers otherwise print and suppress Python exceptions.
        try:
            self.draw()
        except Exception as error:
            self.errors.append(repr(error))

    def draw(self):
        if not self.count:
            return
        if self.plotter.render_window.GetGenericContext() != self.context:
            raise RuntimeError("VTK context changed; prototype GPU resources belong to the previous context.")
        self.sort()
        g = self.gl
        program = int(g.glGetIntegerv(g.GL_CURRENT_PROGRAM))
        vao = int(g.glGetIntegerv(g.GL_VERTEX_ARRAY_BINDING))
        ssbo = int(g.glGetIntegerv(g.GL_SHADER_STORAGE_BUFFER_BINDING))
        bindings = [int(g.glGetIntegeri_v(g.GL_SHADER_STORAGE_BUFFER_BINDING, i)) for i in range(2)]
        blend, depth, cull = (g.glIsEnabled(key) for key in (g.GL_BLEND, g.GL_DEPTH_TEST, g.GL_CULL_FACE))
        mask = g.glGetBooleanv(g.GL_DEPTH_WRITEMASK)
        depth_func = int(g.glGetIntegerv(g.GL_DEPTH_FUNC))
        blend_keys = (g.GL_BLEND_SRC_RGB, g.GL_BLEND_DST_RGB, g.GL_BLEND_SRC_ALPHA,
                      g.GL_BLEND_DST_ALPHA, g.GL_BLEND_EQUATION_RGB, g.GL_BLEND_EQUATION_ALPHA)
        blend_values = [int(g.glGetIntegerv(key)) for key in blend_keys]
        try:
            g.glUseProgram(self.program)
            g.glBindVertexArray(self.vao)
            g.glBindBufferBase(g.GL_SHADER_STORAGE_BUFFER, 0, self.buffer)
            g.glBindBufferBase(g.GL_SHADER_STORAGE_BUFFER, 1, self.order_buffer)
            camera = self.plotter.camera
            matrix = camera.GetCompositeProjectionTransformMatrix(
                self.plotter.renderer.GetTiledAspectRatio(), -1, 1)
            matrix = np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)],
                              dtype=np.float32)
            g.glUniformMatrix4fv(self.uniform, 1, g.GL_TRUE, matrix)
            g.glEnable(g.GL_DEPTH_TEST)
            g.glDepthFunc(g.GL_LEQUAL)
            g.glDepthMask(False)
            g.glDisable(g.GL_CULL_FACE)
            g.glEnable(g.GL_BLEND)
            g.glBlendEquation(g.GL_FUNC_ADD)
            g.glBlendFuncSeparate(g.GL_ONE, g.GL_ONE_MINUS_SRC_ALPHA,
                                 g.GL_ONE, g.GL_ONE_MINUS_SRC_ALPHA)
            g.glBeginQuery(g.GL_TIME_ELAPSED, self.draw_query)
            try:
                g.glDrawArraysInstanced(g.GL_TRIANGLE_STRIP, 0, 4, self.count)
            finally:
                g.glEndQuery(g.GL_TIME_ELAPSED)
        finally:
            g.glUseProgram(program)
            g.glBindVertexArray(vao)
            for i, binding in enumerate(bindings):
                g.glBindBufferBase(g.GL_SHADER_STORAGE_BUFFER, i, binding)
            g.glBindBuffer(g.GL_SHADER_STORAGE_BUFFER, ssbo)
            for key, enabled in ((g.GL_BLEND, blend), (g.GL_DEPTH_TEST, depth), (g.GL_CULL_FACE, cull)):
                (g.glEnable if enabled else g.glDisable)(key)
            g.glDepthMask(mask)
            g.glDepthFunc(depth_func)
            g.glBlendFuncSeparate(*blend_values[:4])
            g.glBlendEquationSeparate(*blend_values[4:])

    def close(self):
        if self.observer is None:
            return
        self.plotter.renderer.RemoveObserver(self.observer)
        self.observer = None
        self.plotter.render_window.MakeCurrent()
        if self.plotter.render_window.GetGenericContext() != self.context:
            self.errors.append("Context changed before release; old context resources cannot be deleted in the new context.")
            return
        self.gl.glDeleteBuffers(2, [self.buffer, self.order_buffer])
        self.gl.glDeleteVertexArrays(1, [self.vao])
        self.gl.glDeleteProgram(self.program)
        self.gl.glDeleteQueries(1, [self.draw_query])
