"""Live GPU fire: a smoke / fire solver on Blender's own GPU compute shaders, drawn live in the viewport.

Grid (voxel units, velocity in voxels per second), one step:
  emit (splat emitter surface points into a mask) -> advect velocity -> advect scalars + combustion
  -> curl -> forces (buoyancy, vorticity confinement, emitter push) -> divergence -> Jacobi pressure -> project
Scalars are packed in one RGBA32F texture: x = smoke density, y = temperature, z = fuel, w = flame.
Everything stays on the GPU; the viewport ray-marches the scalar texture inside the domain box.
"""


import os

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

LIVE_TAG = "turbo_fire_live"  # custom property on a live domain object
SIMS = {}  # domain object name -> LiveSim
_DRAW_HANDLE = None
GROUP = 4  # local group size (4x4x4)
DEPTH_ZERO_TO_ONE = 0.0  # 1.0 if the depth buffer is already in NDC z (0..1), 0.0 for OpenGL style (-1..1 mapped to 0..1)

# ---------------------------------------------------------------- shaders
COMMON = """
ivec3 cell() { return ivec3(gl_GlobalInvocationID); }
bool outside(ivec3 c, vec3 n) { return any(greaterThanEqual(c, ivec3(n))) || any(lessThan(c, ivec3(0))); }
"""

SHADERS = {
    # mask <- 0
    "clear": dict(
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N")],
        src="void main(){ ivec3 c = cell(); if (outside(c, N)) return; imageStore(dst, c, vec4(0.0)); }",
    ),
    # splat emitter points (pts: RGBA32F 2D, xyz in voxel coords) into the mask, 2x2x2 voxels each
    "splat": dict(
        samplers=[("pts", "FLOAT_2D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N"), ("INT", "count"), ("INT", "width")],
        src="""
void main(){
  int i = int(gl_GlobalInvocationID.x);
  if (i >= count) return;
  vec3 p = texelFetch(pts, ivec2(i % width, i / width), 0).xyz;
  ivec3 b = ivec3(floor(p - 0.5));
  for (int z = 0; z < 2; z++) for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) {
    ivec3 c = b + ivec3(x, y, z);
    if (!outside(c, N)) imageStore(dst, c, vec4(1.0));
  }
}""",
        group=(64, 1, 1),
    ),
    # semi-Lagrangian advection of velocity, with damping and closed walls
    "advect_vel": dict(
        samplers=[("vel", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "dt"), ("FLOAT", "damp")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  vec3 p = vec3(c) + 0.5;
  vec3 v = texture(vel, p / N).xyz;
  vec3 q = p - dt * v;
  vec3 nv = texture(vel, q / N).xyz * damp;
  if (any(lessThan(q.xy, vec2(0.0))) || any(greaterThan(q.xy, N.xy))) nv = vec3(0.0);   // air from outside is still
  // sponge at the side walls: absorbs sideways wind so it can not build up over minutes
  float edge = min(min(p.x, N.x - p.x), min(p.y, N.y - p.y));
  nv.xy *= mix(0.85, 1.0, smoothstep(0.0, 4.0, edge));
  float sp = length(nv), vmax = 1.5 * max(N.x, max(N.y, N.z));               // safety cap: 1.5 domain lengths per second
  if (sp > vmax) nv *= vmax / sp;
  imageStore(dst, c, vec4(nv, 0.0));
}""",
    ),
    # advect scalars, then emit and burn
    # first half of MacCormack: plain semi-Lagrangian advection of the scalars
    "advect_sl": dict(
        samplers=[("vel", "FLOAT_3D"), ("scal", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "dt")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  vec3 p = vec3(c) + 0.5;
  vec3 q = p - dt * texture(vel, p / N).xyz;
  vec4 s = texture(scal, q / N);
  if (any(lessThan(q, vec3(0.0))) || any(greaterThan(q, N))) s = vec4(0.0);
  imageStore(dst, c, s);
}""",
    ),
    "advect_scal": dict(
        samplers=[("vel", "FLOAT_3D"), ("scal", "FLOAT_3D"), ("mask", "FLOAT_3D"), ("hat", "FLOAT_3D"), ("solid", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "dt"), ("VEC4", "emit"), ("VEC4", "burn"), ("FLOAT", "sharp")],
        src="""
// emit = (fuel amount, emit temperature, smoke amount at emitter, time)
// burn = (burn rate, heat released, smoke from burning, cooling)
float hash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x) {
  vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
}
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  vec3 p = vec3(c) + 0.5;
  vec3 v = texture(vel, p / N).xyz;
  vec3 q = p - dt * v;
  vec4 s = texelFetch(hat, c, 0);                   // semi-Lagrangian result
  bool inside = !(any(lessThan(q, vec3(0.0))) || any(greaterThan(q, N)));
  if (inside && sharp > 0.0) {
    // MacCormack: advect the result back, compare with where we started, correct half the error -> sharper detail
    vec4 back = texture(hat, (p + dt * v) / N);
    vec4 corr = s + 0.5 * sharp * (texelFetch(scal, c, 0) - back);
    // limiter: stay between the values the semi-Lagrangian step interpolated from (no new extremes, no ringing)
    ivec3 b = ivec3(floor(q - 0.5));
    vec4 lo = vec4(1e9), hi = vec4(-1e9);
    for (int z = 0; z < 2; z++) for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) {
      vec4 t = texelFetch(scal, clamp(b + ivec3(x, y, z), ivec3(0), ivec3(N) - 1), 0);
      lo = min(lo, t); hi = max(hi, t);
    }
    s = clamp(corr, lo, hi);
  }
  float m = texelFetch(mask, c, 0).r;
  // flickering emission: the emitter gives off fuel in moving patches
  float n = noise(p * 0.35 + vec3(0.0, 0.0, -emit.w * 3.0)) * 0.7 + noise(p * 0.9 - vec3(0.0, 0.0, emit.w * 5.0)) * 0.3;
  float e = m * smoothstep(0.25, 0.75, n);
  s.z = max(s.z, e * emit.x);                       // fuel
  s.y = max(s.y, e * emit.y);                       // hot: ignites
  s.x = max(s.x, e * emit.z);
  float b = min(s.z, burn.x * dt * s.z * 3.0 + 0.02 * dt) * step(0.25, s.y);
  s.z -= b;
  s.y += b * burn.y;
  s.y *= exp(-burn.w * dt);                         // cooling
  s.x = (s.x + b * burn.z) * exp(-0.08 * dt);       // smoke thins out slowly
  float f = smoothstep(0.0, 0.25, s.z) * smoothstep(0.25, 0.8, s.y);  // flames: where fuel burns
  s.w = max(s.w * exp(-10.0 * dt), f);
  if (texelFetch(solid, c, 0).r > 0.5) s = vec4(0.0);   // nothing inside colliders
  imageStore(dst, c, max(s, vec4(0.0)));
}""",
    ),
    "curl": dict(
        samplers=[("vel", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N")],
        src="""
vec3 V(ivec3 c) { return texelFetch(vel, clamp(c, ivec3(0), ivec3(N) - 1), 0).xyz; }
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  vec3 dx = (V(c + ivec3(1,0,0)) - V(c - ivec3(1,0,0))) * 0.5;
  vec3 dy = (V(c + ivec3(0,1,0)) - V(c - ivec3(0,1,0))) * 0.5;
  vec3 dz = (V(c + ivec3(0,0,1)) - V(c - ivec3(0,0,1))) * 0.5;
  vec3 w = vec3(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
  imageStore(dst, c, vec4(w, length(w)));
}""",
    ),
    # buoyancy (temperature up, smoke down), vorticity confinement (stronger in flames), push at the emitter
    "forces": dict(
        samplers=[("vel", "FLOAT_3D"), ("scal", "FLOAT_3D"), ("crl", "FLOAT_3D"), ("mask", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "dt"), ("VEC4", "frc")],
        src="""
// frc = (buoyancy, smoke weight, vorticity, flame vorticity)
float W(ivec3 c) { return texelFetch(crl, clamp(c, ivec3(0), ivec3(N) - 1), 0).w; }
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  vec3 v = texelFetch(vel, c, 0).xyz;
  vec4 s = texelFetch(scal, c, 0);
  vec4 w = texelFetch(crl, c, 0);
  float up = frc.x * s.y - frc.y * s.x;
  vec3 eta = vec3(W(c + ivec3(1,0,0)) - W(c - ivec3(1,0,0)),
                  W(c + ivec3(0,1,0)) - W(c - ivec3(0,1,0)),
                  W(c + ivec3(0,0,1)) - W(c - ivec3(0,0,1))) * 0.5;
  vec3 conf = vec3(0.0);
  if (length(eta) > 1e-5) conf = cross(normalize(eta), w.xyz) * (frc.z + frc.w * min(s.w, 1.0));
  float m = texelFetch(mask, c, 0).r;
  v += dt * (vec3(0.0, 0.0, up) + conf);
  v.z = max(v.z, m * frc.x * 0.6);                  // fuel leaves the emitter upwards
  imageStore(dst, c, vec4(v, 0.0));
}""",
    ),
    "divergence": dict(
        samplers=[("vel", "FLOAT_3D"), ("scal", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "expansion")],
        src="""
// open sides and top (the flow continues past the border), closed floor
vec3 V(ivec3 c) {
  if (c.z < 0) return vec3(0.0);
  return texelFetch(vel, clamp(c, ivec3(0), ivec3(N) - 1), 0).xyz;
}
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  float d = (V(c + ivec3(1,0,0)).x - V(c - ivec3(1,0,0)).x
           + V(c + ivec3(0,1,0)).y - V(c - ivec3(0,1,0)).y
           + V(c + ivec3(0,0,1)).z - V(c - ivec3(0,0,1)).z) * 0.5;
  d -= expansion * texelFetch(scal, c, 0).w;      // burning gas expands: the pressure solve pushes it outwards
  imageStore(dst, c, vec4(d));
}""",
    ),
    "jacobi": dict(
        samplers=[("prs", "FLOAT_3D"), ("div", "FLOAT_3D"), ("solid", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N")],
        src="""
// floor and colliders: zero pressure gradient; open sides and top: pressure 0
float P(ivec3 c, float pc) {
  if (c.z < 0) return pc;
  if (outside(c, N)) return 0.0;
  if (texelFetch(solid, c, 0).r > 0.5) return pc;
  return texelFetch(prs, c, 0).r;
}
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  float pc = texelFetch(prs, c, 0).r;
  float s = P(c + ivec3(1,0,0), pc) + P(c - ivec3(1,0,0), pc) + P(c + ivec3(0,1,0), pc)
          + P(c - ivec3(0,1,0), pc) + P(c + ivec3(0,0,1), pc) + P(c - ivec3(0,0,1), pc);
  imageStore(dst, c, vec4((s - texelFetch(div, c, 0).r) / 6.0));
}""",
    ),
    "project": dict(
        samplers=[("vel", "FLOAT_3D"), ("prs", "FLOAT_3D"), ("solid", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N")],
        src="""
float P(ivec3 c, float pc) {
  if (c.z < 0) return pc;
  if (outside(c, N)) return 0.0;
  if (texelFetch(solid, c, 0).r > 0.5) return pc;
  return texelFetch(prs, c, 0).r;
}
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  float pc = texelFetch(prs, c, 0).r;
  vec3 g = vec3(P(c + ivec3(1,0,0), pc) - P(c - ivec3(1,0,0), pc),
                P(c + ivec3(0,1,0), pc) - P(c - ivec3(0,1,0), pc),
                P(c + ivec3(0,0,1), pc) - P(c - ivec3(0,0,1), pc)) * 0.5;
  vec3 v = texelFetch(vel, c, 0).xyz - g;
  if (c.z == 0) v.z = max(v.z, 0.0);
  if (texelFetch(solid, c, 0).r > 0.5) v = vec3(0.0);
  imageStore(dst, c, vec4(v, 0.0));
}""",
    ),
}

DRAW_VERT = """
void main(){
  lpos = pos;
  gl_Position = mvp * vec4(pos, 1.0);
}"""

DRAW_FRAG = """
// ray-march the scalar grid; cam = camera position in the box's [0,1] space
vec3 fire(float f) {
  vec3 b = tint.rgb * 1.6, a = b * vec3(0.55, 0.22, 0.2), c = mix(b, vec3(1.0), 0.45) * 1.4;
  return f < 0.5 ? mix(a, b, f * 2.0) : mix(b, c, min(f * 2.0 - 1.0, 1.0));
}
float p_up(float t, vec3 ro, vec3 rd) { return (ro + rd * t).z; }   // smoke is lit a little more at the top
void main(){
  vec3 ro = cam.xyz;
  vec3 rd = normalize(lpos - ro);
  vec3 inv = 1.0 / rd;
  vec3 t0 = (vec3(0.0) - ro) * inv, t1 = (vec3(1.0) - ro) * inv;
  vec3 tn3 = min(t0, t1), tf3 = max(t0, t1);
  float tn = max(max(tn3.x, tn3.y), max(tn3.z, 0.0));
  float tf = min(min(tf3.x, tf3.y), tf3.z);
  // stop at the scene depth (meshes in front of / inside the fire hide what is behind them)
  vec2 ndc = (gl_FragCoord.xy - vp.xy) / vp.zw * 2.0 - 1.0;
  float d = texelFetch(depth, ivec2(gl_FragCoord.xy - vp.xy), 0).r;
  if (d < 1.0) {
    vec4 hp = imvp * vec4(ndc, look.z > 0.5 ? d : d * 2.0 - 1.0, 1.0);
    tf = min(tf, dot(hp.xyz / hp.w - ro, rd));
  }
  float st = 0.6 / N.w;                       // step in box space (0.6 voxel of the longest side)
  float sv = 0.6;                             // the same step in voxels
  vec3 col = vec3(0.0), glow = vec3(0.0);
  float T = 1.0;
  float t = tn + st * fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);  // jitter: no banding
  for (int i = 0; i < 1024 && t < tf && T > 0.01; i++) {
    vec4 s = texture(scal, ro + rd * t);
    float sigma = s.x * look.y;
    float a = 1.0 - exp(-sigma * sv);
    vec3 smoke = mix(vec3(0.05, 0.05, 0.055), vec3(0.16), smoothstep(0.0, 1.0, p_up(t, ro, rd))) * a;
    vec3 emit = fire(min(s.w * 0.8 + s.y * 0.3, 1.0)) * (s.w * s.w + 0.15 * s.y * s.y) * look.x * sv;
    col += T * smoke;
    glow += T * emit;
    T *= 1.0 - a;
    t += st;
  }
  glow = 1.0 - exp(-glow);                     // soft tone curve: bright flames stay orange instead of clipping to white
  FragColor = vec4(col + glow, 1.0 - T);
}"""


def _make_compute(name, spec):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(*spec.get("group", (GROUP, GROUP, GROUP)))
    slot = 0
    for nm, kind in spec.get("samplers", []):
        info.sampler(slot, kind, nm)
        slot += 1
    for nm, fmt, q in spec.get("images", []):
        info.image(slot, fmt, "FLOAT_3D", nm, qualifiers={q})
        slot += 1
    for typ, nm in spec.get("consts", []):
        info.push_constant(typ, nm)
    info.compute_source(COMMON + spec["src"])
    return gpu.shader.create_from_info(info)


_SHADER_CACHE = {}


def shaders():
    if not _SHADER_CACHE:
        for k, v in SHADERS.items():
            _SHADER_CACHE[k] = _make_compute(k, v)
        iface = gpu.types.GPUStageInterfaceInfo("tf_live_iface")
        iface.smooth("VEC3", "lpos")
        info = gpu.types.GPUShaderCreateInfo()
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_out(iface)
        info.fragment_out(0, "VEC4", "FragColor")
        info.sampler(0, "FLOAT_3D", "scal")
        info.sampler(1, "FLOAT_2D", "depth")
        info.push_constant("MAT4", "mvp")
        info.push_constant("MAT4", "imvp")
        info.push_constant("VEC4", "vp")
        info.push_constant("VEC4", "cam")
        info.push_constant("VEC4", "N")
        info.push_constant("VEC4", "look")
        info.push_constant("VEC4", "tint")
        info.vertex_source(DRAW_VERT)
        info.fragment_source(DRAW_FRAG)
        _SHADER_CACHE["draw"] = gpu.shader.create_from_info(info)
    return _SHADER_CACHE


# ---------------------------------------------------------------- simulation
def _surface_points(objs, voxel, seed=1):
    """Area-weighted random points on the evaluated surface of the objects, in each object's local space.
    About 6 points per voxel-sized patch of surface, so the shell has no holes at any resolution"""
    rng = np.random.default_rng(seed)
    deps = bpy.context.evaluated_depsgraph_get()
    tris, owners, areas = [], [], []
    for o in objs:
        me = o.evaluated_get(deps).to_mesh()
        me.calc_loop_triangles()
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        idx = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", idx)
        tl = co.reshape(-1, 3)[idx.reshape(-1, 3)]
        tw = tl @ np.array(o.matrix_world.to_3x3(), np.float32).T          # world size counts, not local
        tris.append(tl)
        areas.append(0.5 * np.linalg.norm(np.cross(tw[:, 1] - tw[:, 0], tw[:, 2] - tw[:, 0]), axis=1))
        owners.append(np.full(len(idx) // 3, len(owners)))
        o.evaluated_get(deps).to_mesh_clear()
    t = np.concatenate(tris)
    own = np.concatenate(owners)
    area = np.concatenate(areas)
    if len(t) == 0 or area.sum() <= 0:
        return np.zeros((0, 3), np.float32), np.zeros(0, int)
    count = int(np.clip(area.sum() / (voxel * voxel) * 6, 4000, 600000))
    pick = rng.choice(len(t), size=count, p=area / area.sum())
    u, v = rng.random((2, count))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    tt = t[pick]
    pts = tt[:, 0] + (tt[:, 1] - tt[:, 0]) * u[:, None] + (tt[:, 2] - tt[:, 0]) * v[:, None]
    return pts, own[pick]


class LiveSim:
    def __init__(self, domain, emitters, s, colliders=()):
        self.domain_name = domain.name
        self.emitter_names = [o.name for o in emitters]
        self.collider_names = [o.name for o in colliders]
        bb = [Vector(c) for c in domain.bound_box]
        self.bmin = Vector((min(c.x for c in bb), min(c.y for c in bb), min(c.z for c in bb)))
        self.bsize = Vector((max(c.x for c in bb), max(c.y for c in bb), max(c.z for c in bb))) - self.bmin
        longest = max(self.bsize)
        self.N = tuple(max(8, int(round(s.live_resolution * d / longest / GROUP)) * GROUP) for d in self.bsize)
        self.Nf = tuple(float(n) for n in self.N)
        vox = min(self.bsize[i] / self.N[i] for i in range(3)) * max(domain.matrix_world.to_scale())
        self.points_local, self.points_owner = _surface_points(emitters, vox)
        self.cpoints_local, self.cpoints_owner = _surface_points(colliders, vox, seed=2) if colliders else (None, None)
        self.tex = {}
        self.frame = 0
        self.time = 0.0
        self._alloc()

    def _alloc(self):
        n = self.N
        for k, fmt in (("vel", "RGBA32F"), ("vel2", "RGBA32F"), ("scal", "RGBA32F"), ("scal2", "RGBA32F"), ("hat", "RGBA32F"),
                       ("crl", "RGBA32F"), ("mask", "R32F"), ("solid", "R32F"), ("div", "R32F"), ("p", "R32F"), ("p2", "R32F")):
            t = gpu.types.GPUTexture(n, format=fmt)
            t.clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0) if fmt.startswith("RGBA") else (0.0,))
            t.filter_mode(True)
            self.tex[k] = t

    def reset(self):
        for k, t in self.tex.items():
            t.clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0) if t.format.startswith("RGBA") else (0.0,))
        self.frame = 0
        self.time = 0.0

    def free(self):
        self.tex.clear()

    def _groups(self):
        return tuple((n + GROUP - 1) // GROUP for n in self.N)

    def _run(self, name, samplers=(), images=(), **consts):
        sh = shaders()[name]
        for nm, tex in samplers:
            sh.uniform_sampler(nm, self.tex[tex])
        for nm, tex in images:
            sh.image(nm, self.tex[tex])
        for nm, val in consts.items():
            if isinstance(val, int):
                sh.uniform_int(nm, val)
            else:
                sh.uniform_float(nm, val)
        return sh

    def _upload_points(self, names=None, local=None, owner=None, key="pts"):
        """Surface points of the emitters (or colliders), world -> domain voxel coords, as an RGBA32F 2D texture.
        Re-done every step, so moving objects are followed"""
        if names is None:
            names, local, owner = self.emitter_names, self.points_local, self.points_owner
        domain = bpy.data.objects[self.domain_name]
        to_dom = domain.matrix_world.inverted()
        out = []
        for i, name in enumerate(names):
            o = bpy.data.objects.get(name)
            if o is None:
                continue
            m = np.array(to_dom @ o.matrix_world, dtype=np.float32)
            p = local[owner == i]
            p = p @ m[:3, :3].T + m[:3, 3]
            out.append(p)
        pts = np.concatenate(out) if out else np.zeros((1, 3), np.float32)
        vox = (pts - np.array(self.bmin, np.float32)) / np.array(self.bsize, np.float32) * np.array(self.Nf, np.float32)
        w = 256
        h = (len(vox) + w - 1) // w
        buf = np.zeros((h * w, 4), np.float32)
        buf[: len(vox), :3] = vox
        self.tex[key] = gpu.types.GPUTexture((w, h), format="RGBA32F", data=gpu.types.Buffer("FLOAT", h * w * 4, buf.ravel()))
        return len(vox), w

    def step(self, s, dt):
        N, g = self.Nf, self._groups()
        D = gpu.compute.dispatch
        # emitter mask
        D(self._run("clear", images=[("dst", "mask")], N=N), *g)
        count, width = self._upload_points()
        D(self._run("splat", samplers=[("pts", "pts")], images=[("dst", "mask")], N=N, count=count, width=width),
          (count + 63) // 64, 1, 1)
        D(self._run("clear", images=[("dst", "solid")], N=N), *g)
        if self.collider_names:
            count, width = self._upload_points(self.collider_names, self.cpoints_local, self.cpoints_owner, "cpts")
            D(self._run("splat", samplers=[("pts", "cpts")], images=[("dst", "solid")], N=N, count=count, width=width),
              (count + 63) // 64, 1, 1)
        scale = max(N) / 64.0  # forces are tuned at 64 voxels; keep the look when the resolution changes
        D(self._run("advect_vel", samplers=[("vel", "vel")], images=[("dst", "vel2")], N=N, dt=dt, damp=0.998), *g)
        on = 1.0 if s.live_emit_duration <= 0.0 or self.time < s.live_emit_duration else 0.0   # burst: emit only at the start
        D(self._run("advect_sl", samplers=[("vel", "vel2"), ("scal", "scal")], images=[("dst", "hat")], N=N, dt=dt), *g)
        D(self._run("advect_scal", samplers=[("vel", "vel2"), ("scal", "scal"), ("mask", "mask"), ("hat", "hat"), ("solid", "solid")],
                    images=[("dst", "scal2")], N=N, dt=dt, sharp=s.live_sharpness, emit=(s.live_fuel * on, on, 0.05 * on, self.time), burn=(s.live_burn_rate, 0.6, 0.25 * s.live_smoke_amount, s.live_cooling)), *g)
        D(self._run("curl", samplers=[("vel", "vel2")], images=[("dst", "crl")], N=N), *g)
        D(self._run("forces", samplers=[("vel", "vel2"), ("scal", "scal2"), ("crl", "crl"), ("mask", "mask")], images=[("dst", "vel")],
                    N=N, dt=dt, frc=(s.live_buoyancy * scale, 2.0 * scale, s.live_vorticity * scale, s.live_flame_vorticity * scale)), *g)
        D(self._run("divergence", samplers=[("vel", "vel"), ("scal", "scal2")], images=[("dst", "div")], N=N, expansion=s.live_expansion * scale), *g)
        a, b = "p", "p2"
        for _ in range(s.live_pressure_iterations):
            D(self._run("jacobi", samplers=[("prs", a), ("div", "div"), ("solid", "solid")], images=[("dst", b)], N=N), *g)
            a, b = b, a
        D(self._run("project", samplers=[("vel", "vel"), ("prs", a), ("solid", "solid")], images=[("dst", "vel2")], N=N), *g)
        self.tex["vel"], self.tex["vel2"] = self.tex["vel2"], self.tex["vel"]
        self.tex["scal"], self.tex["scal2"] = self.tex["scal2"], self.tex["scal"]
        self.frame += 1
        self.time += dt

    def voxel_size(self):
        return Vector(self.bsize[i] / self.N[i] for i in range(3))

    def read_scalars(self):
        """(nz, ny, nx, 4) numpy array of density, temperature, fuel, flame"""
        arr = np.frombuffer(self.tex["scal"].read(), dtype=np.float32)
        return arr.reshape(self.N[2], self.N[1], self.N[0], 4)


# ---------------------------------------------------------------- drawing
_BOX = None


def _box_batch(sh):
    global _BOX
    if _BOX is None:
        v = [(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
        f = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4), (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)]
        _BOX = batch_for_shader(sh, "TRIS", {"pos": v}, indices=f)
    return _BOX


def draw():
    if not SIMS:
        return
    sh = shaders()["draw"]
    rv3d = bpy.context.region_data
    if rv3d is None:
        return
    view_inv = rv3d.view_matrix.inverted()
    vp = gpu.state.viewport_get()
    fb = gpu.state.active_framebuffer_get()
    dbuf = fb.read_depth(*vp)   # scene depth, read back once per redraw
    dtex = gpu.types.GPUTexture((vp[2], vp[3]), format="R32F", data=gpu.types.Buffer("FLOAT", vp[2] * vp[3], dbuf))
    for name, sim in list(SIMS.items()):
        dom = bpy.data.objects.get(name)
        if dom is None or not dom.visible_get():
            continue
        s = bpy.context.scene.turbo_fire
        box = dom.matrix_world @ Matrix.Translation(sim.bmin) @ Matrix.Diagonal((*sim.bsize, 1.0))  # [0,1]^3 -> world
        cam_world = view_inv.translation if rv3d.is_perspective else view_inv.translation + view_inv.to_3x3() @ Vector((0, 0, 1e4))
        cam = box.inverted() @ cam_world
        mvp = rv3d.perspective_matrix @ box
        sh.uniform_float("mvp", mvp)
        sh.uniform_float("imvp", mvp.inverted())
        sh.uniform_float("vp", vp)
        sh.uniform_sampler("depth", dtex)
        sh.uniform_float("cam", (*cam, 1.0))
        sh.uniform_float("N", (*sim.Nf, max(sim.Nf)))
        sh.uniform_float("look", (s.live_brightness, s.live_smoke_density, DEPTH_ZERO_TO_ONE, 0.0))
        sh.uniform_float("tint", (*s.live_flame_color, 1.0))
        sh.uniform_sampler("scal", sim.tex["scal"])
        gpu.state.face_culling_set("FRONT")  # back faces: the ray starts at the camera even inside the box
        gpu.state.blend_set("ALPHA_PREMULT")
        gpu.state.depth_test_set("NONE")        # occlusion is done in the shader with the depth texture
        gpu.state.depth_mask_set(False)
        _box_batch(sh).draw(sh)
        gpu.state.face_culling_set("NONE")
        gpu.state.blend_set("NONE")
        gpu.state.depth_test_set("NONE")


def _ensure_draw_handler():
    global _DRAW_HANDLE
    if _DRAW_HANDLE is None:
        _DRAW_HANDLE = bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_VIEW")


def _redraw():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


# ---------------------------------------------------------------- playback: one sim step per timer tick
_PLAYING = set()


def _tick():
    if not _PLAYING:
        return None
    scene = bpy.context.scene
    s = scene.turbo_fire
    dt = 1.0 / 24.0 * s.live_speed
    for name in list(_PLAYING):
        sim = SIMS.get(name)
        if sim is None or name not in bpy.data.objects:
            _PLAYING.discard(name)
            continue
        for _ in range(s.live_substeps):
            sim.step(s, dt / s.live_substeps)
    _redraw()
    return 1.0 / 30.0


def _objs(domain, key):
    return [bpy.data.objects[n] for n in domain.get(key, []) if n in bpy.data.objects]


def fit_domain(domain, s):
    """(Re)build the domain box around its emitters: Width x the emitters' size around them, Height x above them"""
    from .fire import _world_bounds

    emitters = _objs(domain, "emitters")
    if not emitters:
        return
    bpy.context.view_layer.update()
    lo, hi = _world_bounds(emitters)
    span = max(*(hi - lo), 0.1)
    c = (lo + hi) / 2
    half = span * s.live_width * 0.5 + span * 0.5
    z0, z1 = lo.z - span * 0.25, hi.z + span * s.live_height
    mesh = domain.data
    mesh.clear_geometry()
    mesh.from_pydata([(x, y, z) for z in (z0 - c.z, z1 - c.z) for y in (-half, half) for x in (-half, half)],
                     [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)], [])
    domain.matrix_world = Matrix.Translation(c)
    bpy.context.view_layer.update()


def new_sim(domain, s, refit=False):
    """A fresh simulation for this domain (replaces the running one)"""
    if refit:
        fit_domain(domain, s)
    emitters = _objs(domain, "emitters")
    old = SIMS.pop(domain.name, None)
    if old:
        old.free()
    if not emitters:
        return None
    sim = SIMS[domain.name] = LiveSim(domain, emitters, s, _objs(domain, "colliders"))
    return sim


def find_live_domain(context):
    ob = context.active_object
    if ob and ob.get(LIVE_TAG):
        return ob
    if ob and ob.get(LIVE_TAG + "_baked"):
        return bpy.data.objects.get(ob[LIVE_TAG + "_baked"])
    if ob and ob.get(LIVE_TAG + "_emitter"):
        return bpy.data.objects.get(ob[LIVE_TAG + "_emitter"])
    return None


def _sim_for(domain, context):
    sim = SIMS.get(domain.name)
    if sim is None:  # e.g. after reloading the file: rebuild from the stored emitter list
        sim = new_sim(domain, context.scene.turbo_fire)
    return sim


class TURBOFIRE_OT_live_start(bpy.types.Operator):
    bl_idname = "turbo_fire.live_start"
    bl_label = "Live GPU Fire"
    bl_description = "Set the selected meshes on fire with the GPU solver: it runs live in the viewport, no bake"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and any(o.type == "MESH" for o in context.selected_objects)

    def execute(self, context):
        s = context.scene.turbo_fire
        emitters = [o for o in context.selected_objects if o.type == "MESH" and not o.get(LIVE_TAG)]
        if not emitters:
            self.report({"WARNING"}, "Select at least one mesh")
            return {"CANCELLED"}
        domain = bpy.data.objects.new(f"{emitters[0].name}_LiveFire", bpy.data.meshes.new("TurboFireLive"))
        context.collection.objects.link(domain)
        domain[LIVE_TAG] = True
        domain["emitters"] = [o.name for o in emitters]
        domain.hide_render = True
        for o in emitters:
            o[LIVE_TAG + "_emitter"] = domain.name
        new_sim(domain, s, refit=True)
        _ensure_draw_handler()
        bpy.ops.object.select_all(action="DESELECT")
        domain.select_set(True)
        context.view_layer.objects.active = domain
        _PLAYING.add(domain.name)
        if not bpy.app.timers.is_registered(_tick):
            bpy.app.timers.register(_tick)
        sim = SIMS[domain.name]
        self.report({"INFO"}, f"Live fire on the GPU, grid {sim.N[0]} x {sim.N[1]} x {sim.N[2]}")
        return {"FINISHED"}


class TURBOFIRE_OT_live_play(bpy.types.Operator):
    bl_idname = "turbo_fire.live_play"
    bl_label = "Play / Pause"
    bl_description = "Run or pause the live GPU simulation"

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def execute(self, context):
        domain = find_live_domain(context)
        if _sim_for(domain, context) is None:
            return {"CANCELLED"}
        _ensure_draw_handler()
        if domain.name in _PLAYING:
            _PLAYING.discard(domain.name)
        else:
            _PLAYING.add(domain.name)
            if not bpy.app.timers.is_registered(_tick):
                bpy.app.timers.register(_tick)
        return {"FINISHED"}


class TURBOFIRE_OT_live_reset(bpy.types.Operator):
    bl_idname = "turbo_fire.live_reset"
    bl_label = "Restart"
    bl_description = "Clear the live simulation and start from nothing (also applies a new resolution, domain size and colliders)"

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def execute(self, context):
        domain = find_live_domain(context)
        new_sim(domain, context.scene.turbo_fire, refit=True)
        _ensure_draw_handler()
        _redraw()
        return {"FINISHED"}


class TURBOFIRE_OT_live_remove(bpy.types.Operator):
    bl_idname = "turbo_fire.live_remove"
    bl_label = "Remove Live Fire"
    bl_description = "Stop the live simulation and delete its domain"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def execute(self, context):
        domain = find_live_domain(context)
        name = domain.name
        _PLAYING.discard(name)
        sim = SIMS.pop(name, None)
        if sim:
            sim.free()
        for o in bpy.data.objects:
            if o.get(LIVE_TAG + "_emitter") == name:
                del o[LIVE_TAG + "_emitter"]
        mesh = domain.data
        bpy.data.objects.remove(domain)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        _redraw()
        return {"FINISHED"}



# ---------------------------------------------------------------- bake to OpenVDB (renders in Cycles and EEVEE)
def _write_vdb(path, arr, voxel):
    """arr (nz, ny, nx, 4): density, temperature, fuel, flame -> one .vdb with the grids Principled Volume / the fire material read"""
    import openvdb as vdb

    m = [[voxel.x, 0, 0, 0], [0, voxel.y, 0, 0], [0, 0, voxel.z, 0], [0, 0, 0, 1]]
    grids = []
    for name, ch in (("density", 0), ("temperature", 1), ("flame", 3)):
        g = vdb.FloatGrid()
        g.copyFromArray(np.ascontiguousarray(arr[..., ch].transpose(2, 1, 0)), (0, 0, 0), 1e-3)  # numpy is z, y, x; VDB is x, y, z
        g.name = name
        g.transform = vdb.createLinearTransform(m)
        grids.append(g)
    vdb.write(path, grids=grids)


class TURBOFIRE_OT_live_bake(bpy.types.Operator):
    bl_idname = "turbo_fire.live_bake"
    bl_label = "Bake to VDB"
    bl_description = ("Simulate the scene frame range on the GPU and save it as OpenVDB files next to the .blend: "
                      "a Volume object that renders in Cycles and EEVEE. Esc cancels")
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def invoke(self, context, event):
        from .fire import _cache_dir

        scene = context.scene
        self.s = scene.turbo_fire
        self.domain = find_live_domain(context)
        _PLAYING.discard(self.domain.name)
        self.sim = new_sim(self.domain, self.s)
        if self.sim is None:
            self.report({"ERROR"}, "The emitters of this fire are gone")
            return {"CANCELLED"}
        self.folder = os.path.join(_cache_dir(self.domain.name), "vdb")
        os.makedirs(self.folder, exist_ok=True)
        for f in os.listdir(self.folder):          # only our own frames
            if f.startswith("fire_") and f.endswith(".vdb"):
                os.remove(os.path.join(self.folder, f))
        self.f0, self.f1 = scene.frame_start, scene.frame_end
        self.frame = self.f0
        self.frame_before = scene.frame_current
        self.dt = self.s.live_speed / (scene.render.fps / scene.render.fps_base)
        wm = context.window_manager
        wm.progress_begin(0, self.f1 - self.f0 + 1)
        self.timer = wm.event_timer_add(0.001, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC":
            return self._finish(context, cancelled=True)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        scene = context.scene
        scene.frame_set(self.frame)                 # animated emitters follow the timeline
        for _ in range(self.s.live_substeps):
            self.sim.step(self.s, self.dt / self.s.live_substeps)
        _write_vdb(os.path.join(self.folder, f"fire_{self.frame:04d}.vdb"), self.sim.read_scalars(), self.sim.voxel_size())
        context.window_manager.progress_update(self.frame - self.f0)
        context.area.header_text_set(f"Turbo Fire: baking frame {self.frame} / {self.f1}   (Esc cancels)") if context.area else None
        _redraw()
        self.frame += 1
        if self.frame > self.f1:
            return self._finish(context)
        return {"RUNNING_MODAL"}

    def _finish(self, context, cancelled=False):
        wm = context.window_manager
        wm.event_timer_remove(self.timer)
        wm.progress_end()
        if context.area:
            context.area.header_text_set(None)
        context.scene.frame_set(self.frame_before)
        done = self.frame - self.f0
        if done <= 0:
            return {"CANCELLED"}
        vol = _baked_volume(self.domain, self.sim, os.path.join(self.folder, f"fire_{self.f0:04d}.vdb"), self.f0, done, self.s)
        SIMS.pop(self.domain.name, None)            # the baked volume takes over; Play shows the live preview again
        self.domain.hide_set(True)
        _redraw()
        self.report({"WARNING" if cancelled else "INFO"}, f"{'Cancelled: ' if cancelled else ''}baked {done} frames into {vol.name}")
        return {"FINISHED"}


def _live_material(name, s, voxel):
    """Principled Volume for the baked grids. Colour follows the heat (dark red -> flame colour), brightness is
    heat^3 x flame. Colours are saturated on purpose: Blender's default AgX view turns bright orange into pale peach"""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out = N("ShaderNodeOutputMaterial"); out.location = (700, 0)
    vol = N("ShaderNodeVolumePrincipled"); vol.location = (400, 0)
    vol.name = vol.label = "TF Smoke Density"
    vol.inputs["Density"].default_value = s.live_smoke_density / max(voxel, 1e-6) * 0.6
    vol.inputs["Color"].default_value = (0.12, 0.12, 0.13, 1.0)

    def attr(nm, y):
        a = N("ShaderNodeAttribute"); a.attribute_type = "GEOMETRY"; a.attribute_name = nm; a.location = (-700, y)
        return a.outputs["Fac"]

    heat, flame = attr("temperature", -100), attr("flame", -400)
    ramp = N("ShaderNodeValToRGB"); ramp.location = (-250, 0)
    ramp.name = ramp.label = "TF Flame Color"
    c = s.live_flame_color
    el = ramp.color_ramp.elements
    el[0].position, el[0].color = 0.15, (*[0.5 * x ** 3 for x in c], 1.0)    # cooling gas: dark, deep
    el[1].position, el[1].color = 1.0, (*[x ** 1.1 for x in c], 1.0)         # hottest: the flame colour
    mid = el.new(0.55); mid.color = (*[x ** 2.2 for x in c], 1.0)
    L(heat, ramp.inputs["Fac"])
    cube = N("ShaderNodeMath"); cube.operation = "POWER"; cube.location = (-450, -300); cube.inputs[1].default_value = 3.0
    L(heat, cube.inputs[0])
    mul = N("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.location = (-250, -300)
    L(cube.outputs[0], mul.inputs[0]); L(flame, mul.inputs[1])
    strength = N("ShaderNodeMath"); strength.operation = "MULTIPLY"; strength.location = (-50, -300)
    strength.name = strength.label = "TF Flame Strength"
    L(mul.outputs[0], strength.inputs[0]); strength.inputs[1].default_value = s.live_brightness * 5.0
    L(ramp.outputs["Color"], vol.inputs["Emission Color"])
    L(strength.outputs[0], vol.inputs["Emission Strength"])
    L(vol.outputs["Volume"], out.inputs["Volume"])
    return mat


def _baked_volume(domain, sim, first_file, frame_start, count, s):
    name = domain.name.replace("_LiveFire", "") + "_Baked"
    vol = bpy.data.objects.get(name)
    if vol is None or vol.type != "VOLUME":
        vol = bpy.data.objects.new(name, bpy.data.volumes.new(name))
        for col in domain.users_collection:
            col.objects.link(vol)
    v = vol.data
    v.filepath = bpy.path.relpath(first_file) if bpy.data.filepath else first_file
    v.is_sequence = True
    v.frame_start = frame_start
    v.frame_duration = count
    v.sequence_mode = "CLIP"
    v.grids.load()
    vs = sim.voxel_size()
    vol.matrix_world = domain.matrix_world @ Matrix.Translation(sim.bmin + vs * 0.5)   # VDB voxel i sits at i * voxel size
    vol[LIVE_TAG + "_baked"] = domain.name
    mat = _live_material(name, s, min(vs) * max(domain.matrix_world.to_scale()))
    old = vol.data.materials[:]
    vol.data.materials.clear()
    vol.data.materials.append(mat)
    for m in old:
        if m and m.users == 0:
            bpy.data.materials.remove(m)
    return vol


# ---------------------------------------------------------------- colliders
class TURBOFIRE_OT_live_colliders(bpy.types.Operator):
    bl_idname = "turbo_fire.live_colliders"
    bl_label = "Use Selected as Colliders"
    bl_description = "Fire and smoke flow around the selected meshes (they can move). Select the meshes, then the fire domain last"
    bl_options = {"REGISTER", "UNDO"}
    clear: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def execute(self, context):
        domain = find_live_domain(context)
        if self.clear:
            domain["colliders"] = []
        else:
            skip = set(domain.get("emitters", [])) | {domain.name}
            new = [o.name for o in context.selected_objects if o.type == "MESH" and o.name not in skip and not o.get(LIVE_TAG)]
            if not new:
                self.report({"WARNING"}, "Select the collider meshes (not the burning ones), then the fire domain")
                return {"CANCELLED"}
            domain["colliders"] = sorted(set(domain.get("colliders", [])) | set(new))
        new_sim(domain, context.scene.turbo_fire)
        _redraw()
        return {"FINISHED"}


# ---------------------------------------------------------------- presets
QUALITY = {"DRAFT": 64, "MID": 128, "HIGH": 192, "ULTRA": 256}
PRESETS = {
    "CAMPFIRE": dict(live_width=1.5, live_height=4.0, live_fuel=1.0, live_burn_rate=1.6, live_buoyancy=12.0, live_vorticity=2.0, live_flame_vorticity=8.0, live_cooling=1.2,
                     live_smoke_amount=1.0, live_brightness=0.6, live_smoke_density=0.5, live_expansion=0.0, live_emit_duration=0.0,
                     live_flame_color=(1.0, 0.38, 0.05)),
    "TORCH": dict(live_width=1.0, live_height=5.0, live_fuel=1.5, live_burn_rate=1.0, live_buoyancy=16.0, live_vorticity=1.0, live_flame_vorticity=5.0, live_cooling=1.6,
                  live_smoke_amount=0.5, live_brightness=0.7, live_smoke_density=0.35, live_expansion=0.0, live_emit_duration=0.0,
                  live_flame_color=(1.0, 0.42, 0.08)),
    "CANDLE": dict(live_width=1.0, live_height=4.0, live_fuel=0.8, live_burn_rate=0.6, live_buoyancy=10.0, live_vorticity=0.0, live_flame_vorticity=0.5, live_cooling=2.5,
                   live_smoke_amount=0.1, live_brightness=0.8, live_smoke_density=0.2, live_expansion=0.0, live_emit_duration=0.0,
                   live_flame_color=(1.0, 0.55, 0.15)),
    "INFERNO": dict(live_width=2.0, live_height=5.0, live_fuel=2.5, live_burn_rate=1.2, live_buoyancy=20.0, live_vorticity=4.0, live_flame_vorticity=12.0, live_cooling=0.9,
                    live_smoke_amount=2.5, live_brightness=0.7, live_smoke_density=0.7, live_expansion=0.5, live_emit_duration=0.0,
                    live_flame_color=(1.0, 0.33, 0.04)),
    "EXPLOSION": dict(live_width=4.0, live_height=5.0, live_fuel=2.5, live_burn_rate=0.7, live_buoyancy=10.0, live_vorticity=4.0, live_flame_vorticity=8.0, live_cooling=0.6,
                      live_smoke_amount=1.0, live_brightness=1.2, live_smoke_density=0.4, live_expansion=1.2, live_emit_duration=0.5,
                      live_flame_color=(1.0, 0.36, 0.05)),
    "SMOKE": dict(live_width=2.0, live_height=6.0, live_fuel=0.6, live_burn_rate=0.4, live_buoyancy=8.0, live_vorticity=3.0, live_flame_vorticity=0.0, live_cooling=4.0,
                  live_smoke_amount=4.0, live_brightness=0.0, live_smoke_density=0.9, live_expansion=0.0, live_emit_duration=0.0,
                  live_flame_color=(1.0, 0.38, 0.05)),
    "GAS": dict(live_width=1.0, live_height=4.0, live_fuel=1.2, live_burn_rate=1.8, live_buoyancy=14.0, live_vorticity=1.0, live_flame_vorticity=6.0, live_cooling=1.8,
                live_smoke_amount=0.0, live_brightness=0.45, live_smoke_density=0.2, live_expansion=0.0, live_emit_duration=0.0,
                live_flame_color=(0.15, 0.45, 1.0)),
}
PRESET_ITEMS = [("CAMPFIRE", "Campfire", "Steady fire with some smoke"), ("TORCH", "Torch", "Tall, narrow flame"),
                ("CANDLE", "Candle", "Small, calm flame, almost no smoke"), ("INFERNO", "Inferno", "Big, wild fire with thick smoke"),
                ("EXPLOSION", "Explosion", "A short burst of fuel that expands into a fireball"),
                ("SMOKE", "Smoke Plume", "Smoke without visible flames"), ("GAS", "Blue Gas", "Clean blue gas flame")]


def _apply_preset(self, context):
    for k, v in PRESETS[self.live_preset].items():
        setattr(self, k, v)
    _restart_all(self)


def _restart_all(s, context=None):
    """Settings that change the grid (resolution, size): rebuild the running fires"""
    for name in list(SIMS):
        dom = bpy.data.objects.get(name)
        if dom:
            new_sim(dom, s, refit=True)
    _redraw()


def _set_quality(self, context):
    self.live_resolution = QUALITY[self.live_quality]
    _restart_all(self)


class TURBOFIRE_PT_live(bpy.types.Panel):
    bl_label = "Live GPU (preview)"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Turbo Fire"
    bl_parent_id = "TURBOFIRE_PT_main"

    def draw(self, context):
        self.layout.use_property_split = True
        self.layout.use_property_decorate = False
        draw_panel(self.layout, context)


def draw_panel(layout, context):
    s = context.scene.turbo_fire
    box = layout
    domain = find_live_domain(context)
    col = box.column()
    col.prop(s, "live_preset")
    box.row().prop(s, "live_quality", expand=True)
    if domain is None:
        col = box.column()
        col.prop(s, "live_width")
        col.prop(s, "live_height")
        box.operator(TURBOFIRE_OT_live_start.bl_idname, icon="PLAY")
        return
    sim = SIMS.get(domain.name)
    playing = domain.name in _PLAYING
    row = box.row(align=True)
    row.operator(TURBOFIRE_OT_live_play.bl_idname, text="Pause" if playing else "Play", icon="PAUSE" if playing else "PLAY")
    row.operator(TURBOFIRE_OT_live_reset.bl_idname, icon="FILE_REFRESH")
    if sim:
        box.label(text=f"Grid {sim.N[0]} x {sim.N[1]} x {sim.N[2]}, step {sim.frame}")
    for p in ("live_resolution", "live_width", "live_height"):
        col.prop(s, p)
    col = box.column()
    for p in ("live_fuel", "live_burn_rate", "live_buoyancy", "live_vorticity", "live_flame_vorticity",
              "live_cooling", "live_smoke_amount", "live_expansion", "live_emit_duration", "live_sharpness"):
        col.prop(s, p)
    cols = domain.get("colliders", [])
    row = box.row(align=True)
    row.operator(TURBOFIRE_OT_live_colliders.bl_idname, icon="MOD_PHYSICS",
                 text=f"Colliders: {len(cols)}" if cols else "Use Selected as Colliders")
    if cols:
        row.operator(TURBOFIRE_OT_live_colliders.bl_idname, text="", icon="X").clear = True
    col = box.column()
    col.prop(s, "live_flame_color")
    col.prop(s, "live_brightness")
    col.prop(s, "live_smoke_density")
    col = box.column()
    for p in ("live_speed", "live_substeps", "live_pressure_iterations"):
        col.prop(s, p)
    sc = context.scene
    box.operator(TURBOFIRE_OT_live_bake.bl_idname, icon="FILE_VOLUME", text=f"Bake to VDB (frames {sc.frame_start}-{sc.frame_end})")
    box.operator(TURBOFIRE_OT_live_remove.bl_idname, icon="TRASH")


LIVE_PROPS = dict(
    live_resolution=bpy.props.IntProperty(name="Resolution", description="Voxels along the longest side (GPU). Restart to apply", default=128, min=16, soft_max=256),
    live_fuel=bpy.props.FloatProperty(name="Fuel", default=1.0, min=0.0, soft_max=3.0),
    live_burn_rate=bpy.props.FloatProperty(name="Burn Rate", description="How fast the fuel burns", default=1.6, min=0.0, soft_max=6.0),
    live_buoyancy=bpy.props.FloatProperty(name="Buoyancy", description="How fast hot gas rises", default=12.0, min=0.0, soft_max=60.0),
    live_vorticity=bpy.props.FloatProperty(name="Vorticity", description="Small swirls in the smoke", default=2.0, min=0.0, soft_max=20.0),
    live_flame_vorticity=bpy.props.FloatProperty(name="Flame Swirl", description="Extra swirls inside the flames", default=8.0, min=0.0, soft_max=30.0),
    live_cooling=bpy.props.FloatProperty(name="Cooling", description="How fast the gas cools: shorter flames", default=1.2, min=0.0, soft_max=6.0),
    live_smoke_amount=bpy.props.FloatProperty(name="Smoke Amount", description="How much smoke the fire makes", default=1.0, min=0.0, soft_max=4.0),
    live_brightness=bpy.props.FloatProperty(name="Brightness", default=0.6, min=0.0, soft_max=10.0),
    live_smoke_density=bpy.props.FloatProperty(name="Smoke Density", default=0.5, min=0.0, soft_max=5.0),
    live_expansion=bpy.props.FloatProperty(name="Expansion", description="Burning gas pushes outwards: a fireball. 0 for normal fire", default=0.0, min=0.0, soft_max=12.0),
    live_emit_duration=bpy.props.FloatProperty(name="Emit For", description="Seconds the emitter gives off fuel. 0 = all the time; short for an explosion", default=0.0, min=0.0, soft_max=5.0, subtype="TIME_ABSOLUTE", unit="TIME_ABSOLUTE"),
    live_flame_color=bpy.props.FloatVectorProperty(name="Flame Color", subtype="COLOR", size=3, default=(1.0, 0.38, 0.05), min=0.0, max=1.0),
    live_preset=bpy.props.EnumProperty(name="Preset", items=PRESET_ITEMS, default="CAMPFIRE", update=_apply_preset,
                                       description="Set all the settings below for a kind of fire"),
    live_width=bpy.props.FloatProperty(name="Domain Width", description="Room beside the emitters, in emitter sizes. Restart to apply",
                                       default=1.5, min=0.2, soft_max=6.0),
    live_height=bpy.props.FloatProperty(name="Domain Height", description="Room above the emitters, in emitter sizes. Restart to apply",
                                        default=4.0, min=0.5, soft_max=12.0),
    live_sharpness=bpy.props.FloatProperty(name="Sharpness", description="Keeps small detail in flames and smoke (MacCormack advection). 0 = softer, cheaper",
                                           default=1.0, min=0.0, max=1.0, subtype="FACTOR"),
    live_quality=bpy.props.EnumProperty(name="Quality", items=[("DRAFT", "Draft", "64 voxels"), ("MID", "Mid", "128 voxels"),
                                        ("HIGH", "High", "192 voxels"), ("ULTRA", "Ultra", "256 voxels")], default="MID", update=_set_quality,
                                        description="Grid resolution along the longest side of the domain"),
    live_speed=bpy.props.FloatProperty(name="Speed", description="Simulation time per step: 1 = real time at 24 fps", default=1.0, min=0.05, soft_max=3.0),
    live_substeps=bpy.props.IntProperty(name="Substeps", description="Steps per update: more is stabler and slower", default=1, min=1, max=8),
    live_pressure_iterations=bpy.props.IntProperty(name="Pressure Iterations", description="More keeps the flow tighter, costs speed", default=30, min=4, max=200),
)

classes = (TURBOFIRE_OT_live_start, TURBOFIRE_OT_live_play, TURBOFIRE_OT_live_reset, TURBOFIRE_OT_live_remove, TURBOFIRE_OT_live_bake,
           TURBOFIRE_OT_live_colliders,
           TURBOFIRE_PT_live)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    global _DRAW_HANDLE
    _PLAYING.clear()
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if _DRAW_HANDLE is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLE, "WINDOW")
        _DRAW_HANDLE = None
    for sim in SIMS.values():
        sim.free()
    SIMS.clear()
    _SHADER_CACHE.clear()
    global _BOX
    _BOX = None
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
