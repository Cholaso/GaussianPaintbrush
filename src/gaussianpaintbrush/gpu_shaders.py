"""OpenGL 4.3 planar Gaussian shaders (world coordinates, rectangular 3 sigma)."""

SURFEL = """
uniform samplerBuffer attributes;
uniform bool fixedOrientation;
uniform float depthBiasRatio;
struct Surfel { vec3 centre; vec3 u; vec3 v; vec4 rgba; };
float safeLength(vec3 v) { float m=max(max(abs(v.x),abs(v.y)),abs(v.z)); return m*length(v/m); }
Surfel loadSurfel(uint id) {
    int i=int(id)*4;
    Surfel s;
    s.centre=texelFetch(attributes,i).xyz;
    s.u=texelFetch(attributes,i+1).xyz;
    s.v=texelFetch(attributes,i+2).xyz;
    s.rgba=texelFetch(attributes,i+3);
    float su=safeLength(s.u), sv=safeLength(s.v);
    if(fixedOrientation) { s.u=vec3(su,0,0); s.v=vec3(0,sv,0); }
    s.centre+=depthBiasRatio*min(su,sv)*normalize(cross(s.u/su,s.v/sv));
    return s;
}
"""

VERTEX = """#version 430 core
layout(std430,binding=0) readonly buffer Order { uvec2 order[]; };
uniform mat4 worldToClip;
out vec2 q;
flat out vec4 colour;
""" + SURFEL + """
void main() {
    Surfel s=loadSurfel(order[gl_InstanceID].y);
    q=vec2((gl_VertexID&1)==0?-3.0:3.0,(gl_VertexID&2)==0?-3.0:3.0);
    gl_Position=worldToClip*vec4(s.centre+q.x*s.u+q.y*s.v,1);
    colour=s.rgba;
}
"""

FRAGMENT = """#version 430 core
in vec2 q;
flat in vec4 colour;
layout(location=0) out vec4 fragment;
void main() {
    float alpha=colour.a*exp(-0.5*dot(q,q));
    fragment=vec4(colour.rgb*alpha,alpha);
}
"""

PROJECT = """#version 430 core
layout(local_size_x=256) in;
layout(std430,binding=0) writeonly buffer Pairs { uvec2 pairs[]; };
layout(std430,binding=1) buffer DrawCommand {
    uint vertexCount; uint instanceCount; uint first; uint baseInstance;
};
uniform uint count;
uniform mat4 worldToClip;
uniform vec3 eye;
uniform vec3 forward;
uniform vec2 viewport;
uniform float minProjectedPixels;
uniform float minOpacity;
""" + SURFEL + """
void main() {
    uint i=gl_GlobalInvocationID.x;
    if(i>=count) return;
    Surfel s=loadSurfel(i);
    vec4 c=worldToClip*vec4(s.centre,1);
    vec4 a=worldToClip*vec4(s.u,0), b=worldToClip*vec4(s.v,0);
    bool visible=!(any(isnan(c))||any(isinf(c))||any(isnan(a))||any(isinf(a))||
                   any(isnan(b))||any(isinf(b))) && s.rgba.a>minOpacity;
    if(determinant(mat3(c.xyw,a.xyw,b.xyw))==0.0) visible=false;
    // Conservative support against all six homogeneous clip planes. In
    // particular a centre outside/behind near is retained if its quad crosses.
    for(int axis=0;axis<3;++axis) {
        for(int side=-1;side<=1;side+=2) {
            float centre=c.w+float(side)*c[axis];
            float extent=3.0*(abs(a.w+float(side)*a[axis])+abs(b.w+float(side)*b[axis]));
            if(centre+extent<0.0) visible=false;
        }
    }
    // Optional approximation only for quads wholly in front of the eye. Zero
    // disables it; hardware rasterization handles exactly edge-on geometry.
    if(minProjectedPixels>0.0 && c.w>3.0*(abs(a.w)+abs(b.w))) {
        vec2 dx=(a.xy*c.w-c.xy*a.w)/(c.w*c.w)*viewport*0.5;
        vec2 dy=(b.xy*c.w-c.xy*b.w)/(c.w*c.w)*viewport*0.5;
        if(6.0*max(length(dx),length(dy))<minProjectedPixels) visible=false;
    }
    float depth=dot(s.centre-eye,forward);
    if(isnan(depth)||isinf(depth)) visible=false;
    uint bits=floatBitsToUint(depth);
    uint monotonic=bits^((bits&0x80000000u)!=0u?0xffffffffu:0x80000000u);
    pairs[i]=uvec2(visible?~monotonic:0xffffffffu,i);
    if(visible) atomicAdd(instanceCount,1u);
}
"""
