"""Stable 32-bit LSD radix ordering in an existing OpenGL 4.3 context.

Eight four-bit passes. Workgroup bit masks compute stable local ranks without
assuming vendor-specific subgroup-to-local-invocation mappings. A hierarchical
exclusive scan supplies global bucket/group offsets. No CPU sort or readback.
The caller owns context lifetime and GL state restoration.
"""

from OpenGL import GL
from OpenGL.GL.shaders import compileProgram, compileShader
import numpy as np


HISTOGRAM = """#version 430 core
layout(local_size_x=256) in;
layout(std430,binding=0) readonly buffer InputPairs { uvec2 pairs[]; };
layout(std430,binding=1) writeonly buffer Ranks { uint ranks[]; };
layout(std430,binding=2) writeonly buffer Histogram { uint histogram[]; };
uniform uint count;
uniform uint shift;
uniform uint groups;
shared uint masks[128]; // 16 buckets x 8 words of 32 invocations
void main() {
    uint t=gl_LocalInvocationIndex, i=gl_GlobalInvocationID.x;
    if(t<128u) masks[t]=0u;
    barrier();
    uint digit=0u;
    if(i<count) {
        digit=(pairs[i].x>>shift)&15u;
        atomicOr(masks[digit*8u+t/32u],1u<<(t%32u));
    }
    barrier();
    if(i<count) {
        uint rank=0u;
        for(uint w=0u;w<t/32u;++w) rank+=bitCount(masks[digit*8u+w]);
        rank+=bitCount(masks[digit*8u+t/32u]&((1u<<(t%32u))-1u));
        ranks[i]=rank;
    }
    if(t<16u) {
        uint total=0u;
        for(uint w=0u;w<8u;++w) total+=bitCount(masks[t*8u+w]);
        histogram[t*groups+gl_WorkGroupID.x]=total;
    }
}
"""

SCAN = """#version 430 core
layout(local_size_x=256) in;
layout(std430,binding=0) buffer Values { uint values[]; };
layout(std430,binding=1) writeonly buffer Totals { uint totals[]; };
uniform uint count;
shared uint work[512];
void main() {
    uint t=gl_LocalInvocationIndex, base=gl_WorkGroupID.x*512u;
    work[t]=base+t<count?values[base+t]:0u;
    work[t+256u]=base+t+256u<count?values[base+t+256u]:0u;
    barrier();
    for(uint stride=1u;stride<512u;stride*=2u) {
        uint j=(t+1u)*stride*2u-1u;
        if(j<512u) work[j]+=work[j-stride];
        barrier();
    }
    if(t==0u) { totals[gl_WorkGroupID.x]=work[511]; work[511]=0u; }
    barrier();
    for(uint stride=256u;stride>0u;stride/=2u) {
        uint j=(t+1u)*stride*2u-1u;
        if(j<512u) { uint v=work[j-stride]; work[j-stride]=work[j]; work[j]+=v; }
        barrier();
    }
    if(base+t<count) values[base+t]=work[t];
    if(base+t+256u<count) values[base+t+256u]=work[t+256u];
}
"""

ADD_PREFIX = """#version 430 core
layout(local_size_x=256) in;
layout(std430,binding=0) buffer Values { uint values[]; };
layout(std430,binding=1) readonly buffer Prefixes { uint prefixes[]; };
uniform uint count;
void main() { uint i=gl_GlobalInvocationID.x; if(i<count) values[i]+=prefixes[i/512u]; }
"""

SCATTER = """#version 430 core
layout(local_size_x=256) in;
layout(std430,binding=0) readonly buffer InputPairs { uvec2 pairs[]; };
layout(std430,binding=1) readonly buffer Ranks { uint ranks[]; };
layout(std430,binding=2) readonly buffer Offsets { uint offsets[]; };
layout(std430,binding=3) writeonly buffer OutputPairs { uvec2 outputPairs[]; };
uniform uint count;
uniform uint shift;
uniform uint groups;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i<count) {
        uvec2 pair=pairs[i];
        uint digit=(pair.x>>shift)&15u;
        outputPairs[offsets[digit*groups+gl_WorkGroupID.x]+ranks[i]]=pair;
    }
}
"""


def compute_program(source):
    return compileProgram(compileShader(source, GL.GL_COMPUTE_SHADER))


class GpuRadixSort:
    """Sort uvec2(key, id) pairs in place; equal keys retain input ordering."""

    def __init__(self):
        self.programs = []
        self.buffers = []
        self.capacity = 0
        self.scan_buffers = []
        try:
            for source in (HISTOGRAM, SCAN, ADD_PREFIX, SCATTER):
                self.programs.append(compute_program(source))
            self.uniforms = [{name: GL.glGetUniformLocation(program, name)
                              for name in ("count", "shift", "groups")} for program in self.programs]
            self.scratch, self.ranks, self.histogram = self._buffers(3)
        except Exception:
            self.close()
            raise

    def _buffers(self, count):
        result = [int(value) for value in np.atleast_1d(GL.glGenBuffers(count))]
        self.buffers.extend(result)
        return result

    def reserve(self, capacity):
        if capacity <= self.capacity:
            return
        limit = int(GL.glGetIntegerv(GL.GL_MAX_SHADER_STORAGE_BLOCK_SIZE))
        if capacity*8 > limit:
            raise RuntimeError("GPU ordering exceeds this device's shader-storage block limit.")
        groups = (capacity+255)//256
        for buffer, size in ((self.scratch, capacity*8), (self.ranks, capacity*4),
                             (self.histogram, groups*16*4)):
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, buffer)
            GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, size, None, GL.GL_DYNAMIC_DRAW)
        self.scan_sizes = []
        length = groups*16
        level = 0
        while True:
            blocks = (length+511)//512
            if level >= len(self.scan_buffers):
                self.scan_buffers.extend(self._buffers(1))
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self.scan_buffers[level])
            GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, blocks*4, None, GL.GL_DYNAMIC_DRAW)
            self.scan_sizes.append(blocks*4)
            level += 1
            if blocks == 1:
                break
            length = blocks
        self.capacity = capacity

    @property
    def allocated_bytes(self):
        return self.capacity*12 + ((self.capacity+255)//256)*64 + sum(getattr(self, "scan_sizes", []))

    def _dispatch(self, program_index, workgroups, buffers, **uniforms):
        GL.glUseProgram(self.programs[program_index])
        for binding, buffer in enumerate(buffers):
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, binding, buffer)
        for name, value in uniforms.items():
            GL.glUniform1ui(self.uniforms[program_index][name], value)
        GL.glDispatchCompute(workgroups, 1, 1)
        GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT)

    def _scan(self, buffer, count, level=0):
        blocks = (count+511)//512
        total = self.scan_buffers[level]
        self._dispatch(1, blocks, [buffer, total], count=count)
        if blocks > 1:
            self._scan(total, blocks, level+1)
            self._dispatch(2, (count+255)//256, [buffer, total], count=count)

    def sort(self, pairs_buffer, count):
        if not count:
            return
        self.reserve(count)
        groups = (count+255)//256
        max_groups = int(np.asarray(GL.glGetIntegeri_v(GL.GL_MAX_COMPUTE_WORK_GROUP_COUNT, 0)).flat[0])
        if groups > max_groups:
            raise RuntimeError("Gaussian count exceeds this device's compute-dispatch limit.")
        source, destination = pairs_buffer, self.scratch
        for shift in range(0, 32, 4):
            self._dispatch(0, groups, [source, self.ranks, self.histogram],
                           count=count, shift=shift, groups=groups)
            self._scan(self.histogram, groups*16)
            self._dispatch(3, groups, [source, self.ranks, self.histogram, destination],
                           count=count, shift=shift, groups=groups)
            source, destination = destination, source
        assert source == pairs_buffer

    def close(self):
        if self.buffers:
            GL.glDeleteBuffers(len(self.buffers), self.buffers)
            self.buffers.clear()
        for program in self.programs:
            GL.glDeleteProgram(program)
        self.programs.clear()
        self.capacity = 0
