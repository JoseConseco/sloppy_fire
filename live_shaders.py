"""Sloppy Fire live solver: the GLSL sources (compute passes, viewport drawing, particles) and how they are compiled"""

import re

import gpu

GROUP = 4  # local group size (4x4x4)
PCOUNT = 128 * 128  # sparks / embers per fire
DEPTH_ZERO_TO_ONE = 0.0  # 1.0 if the depth buffer is already in NDC z (0..1), 0.0 for OpenGL style (-1..1 mapped to 0..1)

FORCES_STRUCT = """
struct TFForces {
  mat4 vf;         // voxel -> vector field box [0,1]
  mat4 vfm;        // field vector -> voxel units (rotation / scale of the box, voxels per metre)
  vec4 vfp;        // x: field on, y: steer (per second), z: push (per second), w: strength
  vec4 la[8];      // line start (voxels), w: radius (voxels)
  vec4 lb[8];      // line end, w: push strength (voxels / s^2, negative pulls)
  vec4 lf[8];      // x: flow along the line (voxels / s^2)
  vec4 ec[16];     // eddy centre (voxels), w: radius (voxels)
  vec4 ea[16];     // eddy axis, w: strength now (voxels / s^2)
  vec4 cnt;        // x: line forces, y: eddies, z: Blender force fields, w: voxels per metre
  vec4 bp[8];      // Blender force field: centre (voxels), w: kind (1 force, 2 wind, 3 vortex, 4 turbulence, 5 drag)
  vec4 bx[8];      // its Z axis (voxel space, unit), w: strength (voxels / s^2; drag: linear per second)
  vec4 bf[8];      // x: falloff power, y: max distance (voxels, 0: none), z: min distance (voxels), w: flow (per second)
  vec4 bs[8];      // x: shape (0 point, 1 plane, 2 tube), y: turbulence size (voxels), z: seed, w: drag quadratic (per voxel)
  vec4 rc[4];      // ring force: centre (voxels), w: ring radius (voxels)
  vec4 rn[4];      // its axis (unit), w: reach around the ring (voxels)
  vec4 rf[4];      // x: roll around the ring (voxels / s^2, positive: up through the middle), y: spin around the axis
  vec4 rcnt;       // x: ring forces
};
"""

BLOCK = 8  # Skip Empty Space: the smoke grids are worked on in blocks of 8 x 8 x 8 voxels, only those that hold (or can get) gas
BLOCK_ROW = 256   # block lists: groups (and texels) per row
CELL = "ivec3 cell() { return ivec3(gl_GlobalInvocationID); }\n"
# the same shaders run on a list of blocks: blk holds the block of each group (-1: none, its cells are outside)
CELL_BLOCKS = """ivec3 cell() {
  vec4 b = texelFetch(blk, ivec2(gl_WorkGroupID.xy), 0);
  return b.w < 0.5 ? ivec3(-1) : ivec3(b.xyz) * %d + ivec3(gl_LocalInvocationID);
}
"""
# shaders that can run on blocks -> cells of the grid they write per block (the light grid: half the resolution)
BLOCKED = {"advect_sl": BLOCK, "advect_scal": BLOCK, "clear4": BLOCK, "vfilter": BLOCK, "vdilate": BLOCK, "light": BLOCK // 2}

COMMON = """
bool outside(ivec3 c, vec3 n) { return any(greaterThanEqual(c, ivec3(n))) || any(lessThan(c, ivec3(0))); }
float hash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x) {
  vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
}
"""

# Fine Smoke: the flow runs on a grid of half the resolution (h = 2: a flow cell is 2 x 2 x 2 smoke voxels; h = 1: the same grid).
# The velocity is kept in smoke voxels per second, so the smoke passes read it as before. These read a smoke grid at a flow cell
FLOW_AT = """
vec4 favg(sampler3D t, ivec3 c, float h) {          // the average of the voxels in the cell
  if (h < 1.5) return texelFetch(t, c, 0);
  vec4 a = vec4(0.0);
  for (int z = 0; z < 2; z++) for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) a += texelFetch(t, c * 2 + ivec3(x, y, z), 0);
  return a * 0.125;
}
vec4 fmax(sampler3D t, ivec3 c, float h) {          // the largest (emitter mask: a thin emitter still pushes the whole cell)
  if (h < 1.5) return texelFetch(t, c, 0);
  vec4 a = vec4(0.0);
  for (int z = 0; z < 2; z++) for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) a = max(a, texelFetch(t, c * 2 + ivec3(x, y, z), 0));
  return a;
}
vec4 fvel(sampler3D t, ivec3 c, float h) {          // emitter velocities (w > 0: set): the average of the set ones
  if (h < 1.5) return texelFetch(t, c, 0);
  vec4 a = vec4(0.0); float n = 0.0;
  for (int z = 0; z < 2; z++) for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) {
    vec4 e = texelFetch(t, c * 2 + ivec3(x, y, z), 0);
    if (e.w > 0.0) { a += vec4(e.xyz, 0.0); n += 1.0; a.w = max(a.w, e.w); }
  }
  return n > 0.0 ? vec4(a.xyz / n, a.w) : vec4(0.0);
}
"""

# the pressure of a neighbour cell, as the pressure passes read it (pc: the pressure of the cell itself).
# Floor and colliders: zero pressure gradient; open sides and top: pressure 0. Without PRESSURE_SOLID: no reads of the solid grid
PRESSURE_SOLID = "  if (texelFetch(solid, c, 0).r > 0.5) return pc;\n"
PRESSURE_AT = """
float P(ivec3 c, float pc) {
  if (c.z < 0) return pc;
  if (outside(c, N)) return 0.0;
""" + PRESSURE_SOLID + """  return texelFetch(prs, c, 0).r;
}"""

# multigrid: a neighbour of cell c as (known value, coefficient of the cell's own pressure). Floor and solid cells: zero gradient
# (1 x own). Outside the box: pressure 0 where the fine grid has it, half a fine voxel past the box: gd on the low sides, gdh per
# axis on the high sides (a level whose fine size is odd ends half a cell inside its last cell there, so that wall is closer)
MG_GHOST = """
vec2 Qn(ivec3 c) {
  if (c.z < 0) return vec2(0.0, 1.0);
  if (c.x < 0 || c.y < 0) return vec2(0.0, gd);
  if (c.x >= int(N.x)) return vec2(0.0, gdh.x);
  if (c.y >= int(N.y)) return vec2(0.0, gdh.y);
  if (c.z >= int(N.z)) return vec2(0.0, gdh.z);
  if (hs > 0.5 && texelFetch(sol, c, 0).r > 0.5) return vec2(0.0, 1.0);
  return vec2(texelFetch(prs, c, 0).r, 0.0);
}"""

SHADERS = {
    # mask <- 0
    "clear": dict(
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N")],
        src="void main(){ ivec3 c = cell(); if (outside(c, N)) return; imageStore(dst, c, vec4(0.0)); }",
    ),
    "clear4": dict(
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N")],
        src="void main(){ ivec3 c = cell(); if (outside(c, N)) return; imageStore(dst, c, vec4(0.0)); }",
    ),
    # Skip Empty Space: the fastest flow in every block of 8 x 8 x 8 smoke voxels (bs flow cells wide), in smoke voxels per second
    "vprobe": dict(
        samplers=[("vel", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N"), ("INT", "bs")],
        src="""
void main(){
  ivec3 b = cell() * bs; if (outside(b, N)) return;
  float m = 0.0;
  for (int z = 0; z < bs; z++) for (int y = 0; y < bs; y++) for (int x = 0; x < bs; x++) {
    vec3 v = abs(texelFetch(vel, min(b + ivec3(x, y, z), ivec3(N) - 1), 0).xyz);
    m = max(m, max(v.x, max(v.y, v.z)));
  }
  imageStore(dst, cell(), vec4(m));
}""",
    ),
    # Adaptive Height: for every layer (z) of the box, is there anything in it (smoke, heat, fuel, flame)? Every 2nd cell is looked at
    "zprobe": dict(
        samplers=[("scal", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE", "FLOAT_2D")],
        consts=[("VEC3", "N")],
        group=(64, 1, 1),
        src="""
void main(){
  int z = int(gl_GlobalInvocationID.x);
  if (z >= int(N.z)) return;
  float m = 0.0;
  for (int y = z & 1; y < int(N.y); y += 2)
    for (int x = z & 1; x < int(N.x); x += 2) {
      vec4 s = texelFetch(scal, ivec3(x, y, z), 0);
      m = max(m, max(max(s.x, s.z), max(s.w, s.y * 0.2)));
    }
  imageStore(dst, ivec2(z, 0), vec4(m));
}""",
    ),
    # coloured smoke: each emitter point writes its emitter's dye (rgb, w: 2 = coloured, 1 = plain smoke) into emc
    "dye_splat": dict(
        samplers=[("pts", "FLOAT_2D"), ("pcol", "FLOAT_2D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("INT", "count"), ("INT", "width")],
        src="""
void main(){
  int i = int(gl_GlobalInvocationID.x);
  if (i >= count) return;
  ivec2 t = ivec2(i % width, i / width);
  vec3 p = texelFetch(pts, t, 0).xyz;
  vec4 col = texelFetch(pcol, t, 0);
  ivec3 b = ivec3(floor(p - 0.5));
  for (int z = 0; z < 2; z++) for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) {
    ivec3 c = b + ivec3(x, y, z);
    if (!outside(c, N)) imageStore(dst, c, col);
  }
}""",
        group=(64, 1, 1),
    ),
    # the dye moves with the flow: rgb = colour x weight, a = weight (0: the smoke's own colour). Emitters set it while emitting
    "advect_dye": dict(
        samplers=[("vel", "FLOAT_3D"), ("dye", "FLOAT_3D"), ("emc", "FLOAT_3D"), ("solid", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "dt"), ("FLOAT", "on")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  vec3 p = vec3(c) + 0.5;
  vec4 d = texture(dye, (p - dt * texture(vel, p / N).xyz) / N);
  vec4 e = texelFetch(emc, c, 0);
  if (on > 0.5 && e.w > 0.5) d = e.w > 1.5 ? vec4(e.rgb, 1.0) : vec4(0.0);
  if (texelFetch(solid, c, 0).r > 0.5) d = vec4(0.0);
  imageStore(dst, c, d);
}""",
    ),
    # force objects: line forces, eddies, a vector field (all in voxel units, per second); vel -> dst
    "extforce": dict(
        samplers=[("vel", "FLOAT_3D"), ("field", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "dt"), ("FLOAT", "hc")],
        ubo=(FORCES_STRUCT, "TFForces", "F"),
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  vec3 p = (vec3(c) + 0.5) * hc;                      // in smoke voxels (Fine Smoke: a flow cell is hc voxels)
  vec4 v = texelFetch(vel, c, 0);
  vec3 a = vec3(0.0);
  for (int i = 0; i < 8; i++) {                       // line forces: push away from (or pull to) a segment, carry along it
    if (float(i) >= F.cnt.x) break;
    vec3 A = F.la[i].xyz, B = F.lb[i].xyz, ab = B - A;
    float h = clamp(dot(p - A, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
    vec3 r = p - (A + ab * h);
    float d = length(r), R = F.la[i].w;
    if (d >= R) continue;
    float fall = 1.0 - smoothstep(0.0, R, d);
    if (d > 1e-3) a += r / d * F.lb[i].w * fall;
    a += normalize(ab + vec3(1e-6)) * F.lf[i].x * fall;
  }
  for (int i = 0; i < 16; i++) {                      // eddies: swirl around an axis near their centre
    if (float(i) >= F.cnt.y) break;
    vec3 r = p - F.ec[i].xyz;
    float d = length(r), R = F.ec[i].w;
    if (d >= R || d < 1e-3) continue;
    vec3 t = cross(F.ea[i].xyz, r);
    float fall = sin(3.14159 * d / R);                  // 0 at the centre and the rim, strongest between
    a += normalize(t + vec3(1e-6)) * F.ea[i].w * fall;
  }
  for (int i = 0; i < 4; i++) {                       // ring forces: roll the gas around a ring (smoke ring, portal), spin it around the axis
    if (float(i) >= F.rcnt.x) break;
    vec3 n = F.rn[i].xyz, r = p - F.rc[i].xyz;
    vec3 pl = r - n * dot(r, n);
    float rl = length(pl);
    vec3 radial = rl > 1e-3 ? pl / rl : normalize(cross(n, abs(n.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0)));
    vec3 rr = r - radial * F.rc[i].w;                   // from the nearest point of the ring
    float d = length(rr), R = F.rn[i].w;
    if (d >= R) continue;
    vec3 t = cross(n, radial);                          // along the ring
    float fall = 1.0 - smoothstep(0.0, R, d);
    if (d > 1e-3) a += cross(t, rr) / d * F.rf[i].x * sin(3.14159 * d / R);
    a += t * F.rf[i].y * fall;
  }
  for (int i = 0; i < 8; i++) {                       // Blender force fields (Wind, Vortex, Force, Turbulence, Drag)
    if (float(i) >= F.cnt.z) break;
    int kind = int(F.bp[i].w + 0.5);
    vec3 ax = F.bx[i].xyz, r = p - F.bp[i].xyz;
    float along = dot(r, ax);
    int shape = int(F.bs[i].x + 0.5);
    float d = shape == 1 ? abs(along) : shape == 2 ? length(r - ax * along) : length(r);
    if (F.bf[i].y > 0.0 && d > F.bf[i].y) continue;
    float dmin = F.bf[i].z;                             // Blender's falloff: (1 + distance - min distance)^-power, in metres
    float fall = d < dmin ? 1.0 : pow(1.0 + (d - dmin) / F.cnt.w, -F.bf[i].x);
    float st = F.bx[i].w * fall;
    vec3 f = vec3(0.0);
    if (kind == 1) f = r / max(length(r), 1e-3) * st;                                  // force: away from the centre (negative: pulls)
    else if (kind == 2) f = ax * st;                                                   // wind: along its Z axis
    else if (kind == 3) { vec3 t = cross(ax, r); f = t / max(length(t), 1e-3) * st; } // vortex: around its Z axis
    else if (kind == 4) {                                                              // turbulence: a fixed 3D noise
      vec3 q = r / max(F.bs[i].y, 1e-3) + F.bs[i].z;
      f = (vec3(noise(q), noise(q + 31.7), noise(q + 57.3)) * 2.0 - 1.0) * st;
    } else if (kind == 5) { a -= v.xyz * fall * (F.bx[i].w + F.bs[i].w * length(v.xyz)); continue; }   // drag
    if (F.bf[i].w > 0.0) a += (f - v.xyz) * min(F.bf[i].w * fall, 1.0 / max(dt, 1e-4));   // flow: steer the gas to that speed
    else a += f;
  }
  if (F.vfp.x > 0.5) {                                // vector field: steer towards its velocity, and / or push along it
    vec3 u = (F.vf * vec4(p, 1.0)).xyz;
    if (all(greaterThanEqual(u, vec3(0.0))) && all(lessThanEqual(u, vec3(1.0)))) {
      vec3 fv = (F.vfm * vec4(texture(field, u).xyz, 0.0)).xyz * F.vfp.w;
      a += (fv - v.xyz) * min(F.vfp.y, 1.0 / max(dt, 1e-4)) + fv * F.vfp.z;
    }
  }
  imageStore(dst, c, vec4(v.xyz + a * dt, v.w));
}""",
    ),
    # follow domain: the box moved by d voxels, so its contents move by -d (what leaves the box is gone, new space is empty)
    "shift": dict(
        samplers=[("src", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("IVEC4", "d")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  ivec3 q = c + d.xyz;
  imageStore(dst, c, outside(q, N) ? vec4(0.0) : texelFetch(src, q, 0));
}""",
    ),
    # volume filters (on a copy: the simulation doesn't change). fp = (sharpen, post modulation, slice axis 0 none / 1-3 xyz, slice softness)
    # sl = (slice from, slice to, -, -) as parts of the box
    "vfilter": dict(
        samplers=[("src", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("VEC4", "fp"), ("VEC4", "sl"), ("VEC4", "shm")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  ivec3 hi = ivec3(N) - 1;
  vec4 s = texelFetch(src, c, 0);
  if (fp.x != 0.0) {                                  // sharpen: away from the average of the 6 neighbours (negative: towards it = blur)
    vec4 avg = (texelFetch(src, clamp(c + ivec3(1, 0, 0), ivec3(0), hi), 0) + texelFetch(src, clamp(c - ivec3(1, 0, 0), ivec3(0), hi), 0)
              + texelFetch(src, clamp(c + ivec3(0, 1, 0), ivec3(0), hi), 0) + texelFetch(src, clamp(c - ivec3(0, 1, 0), ivec3(0), hi), 0)
              + texelFetch(src, clamp(c + ivec3(0, 0, 1), ivec3(0), hi), 0) + texelFetch(src, clamp(c - ivec3(0, 0, 1), ivec3(0), hi), 0)) / 6.0;
    s = mix(s, max(s + (s - avg) * fp.x * 2.0, vec4(0.0)), shm);    // shm: which fields (density / heat, fuel, flame)
  }
  if (fp.y > 0.0) s.x *= 1.0 - fp.y * clamp(s.y, 0.0, 1.0);   // post modulation: hot smoke thins out
  if (fp.z > 0.5) {                                   // slice: keep a band of the box
    float u = (vec3(c) + 0.5)[int(fp.z) - 1] / N[int(fp.z) - 1];
    float w = smoothstep(sl.x - fp.w, sl.x, u) * (1.0 - smoothstep(sl.y, sl.y + fp.w, u));
    s *= w;
  }
  imageStore(dst, c, s);
}""",
    ),
    # dilate (grow by one voxel: the max of the 6 neighbours) or erode (shrink: the min); run n times
    "vdilate": dict(
        samplers=[("src", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "grow"), ("VEC4", "dm")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  ivec3 hi = ivec3(N) - 1;
  vec4 s0 = texelFetch(src, c, 0), s = s0;
  for (int k = 0; k < 6; k++) {
    ivec3 o = ivec3(0); o[k / 2] = (k % 2 == 0) ? 1 : -1;
    vec4 t = texelFetch(src, clamp(c + o, ivec3(0), hi), 0);
    s = grow > 0.0 ? max(s, t * 0.85) : min(s, t);
  }
  imageStore(dst, c, mix(s0, s, dm));
}""",
    ),
    # motion blur: average along the velocity over the shutter time (mb.x: seconds, mb.y: samples each way)
    "vblur": dict(
        samplers=[("src", "FLOAT_3D"), ("vel", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("VEC4", "mb")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  vec3 p = vec3(c) + 0.5;
  vec3 d = texture(vel, p / N).xyz * mb.x * 0.5;
  int n = int(mb.y);
  vec4 acc = vec4(0.0);
  for (int k = -n; k <= n; k++) acc += texture(src, (p + d * float(k) / float(max(n, 1))) / N);
  imageStore(dst, c, acc / float(2 * n + 1));
}""",
    ),
    # particle trails: every live particle marks its voxel with its heat (1 new .. 0 burnt out)
    "ptrail": dict(
        samplers=[("ppos", "FLOAT_2D"), ("pvel", "FLOAT_2D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("INT", "count"), ("FLOAT", "dt"), ("VEC4", "amt")],
        group=(64, 1, 1),
        src="""
void main(){
  int i = int(gl_GlobalInvocationID.x);
  if (i >= count) return;
  ivec2 t = ivec2(i % 128, i / 128);
  vec4 P = texelFetch(ppos, t, 0), V = texelFetch(pvel, t, 0);
  if (P.w <= 0.0) return;
  float h = 0.25 + 0.75 * clamp(P.w / max(V.w, 1e-6), 0.0, 1.0);
  vec3 back = V.xyz * dt;                             // the path of this step: a line, not a dot
  int n = clamp(int(ceil(length(back))), 1, 24);
  for (int k = 0; k < n; k++) {
    ivec3 c = ivec3(floor(P.xyz - back * (float(k) / float(n))));
    if (!outside(c, N)) imageStore(dst, c, amt * h);
  }
}""",
    ),
    # the pressure of the last step, as the start of this one: kept only in part (all of it overshoots after a sudden change)
    "pscale": dict(
        images=[("prs", "R32F", "READ|WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "k")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  imageStore(prs, c, imageLoad(prs, c) * k);
}""",
    ),
    "pshift": dict(
        images=[("ppos", "RGBA32F", "READ|WRITE", "FLOAT_2D")],
        consts=[("VEC4", "d"), ("INT", "count")],
        group=(64, 1, 1),
        src="""
void main(){
  int i = int(gl_GlobalInvocationID.x);
  if (i >= count) return;
  ivec2 t = ivec2(i % 128, i / 128);
  vec4 P = imageLoad(ppos, t);
  P.xyz -= d.xyz;
  imageStore(ppos, t, P);
}""",
    ),
    # splat emitter points (pts: RGBA32F 2D, xyz in voxel coords) into the mask, 2x2x2 voxels each
    "splat": dict(
        samplers=[("pts", "FLOAT_2D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N"), ("INT", "count"), ("INT", "width"), ("INT", "fp")],
        src="""
void main(){
  int i = int(gl_GlobalInvocationID.x);
  if (i >= count) return;
  vec3 p = texelFetch(pts, ivec2(i % width, i / width), 0).xyz;
  ivec3 b = ivec3(floor(p - 0.5)) - (fp / 2 - 1);      // fp x fp x fp voxels around the point (2; Fine Smoke emitters: 4, a flow cell's 2)
  for (int z = 0; z < fp; z++) for (int y = 0; y < fp; y++) for (int x = 0; x < fp; x++) {
    ivec3 c = b + ivec3(x, y, z);
    if (!outside(c, N)) imageStore(dst, c, vec4(1.0));
  }
}""",
        group=(64, 1, 1),
    ),
    # Solid Emitters: fuel comes from the layer of cells just outside the solid inside of the emitters
    "shell": dict(
        samplers=[("solid", "FLOAT_3D"), ("inner", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N"), ("INT", "wd")],
        src="""
// wd: the layer's width in voxels (1; Fine Smoke: 2, a flow cell)
float S(ivec3 c) { return texelFetch(inner, clamp(c, ivec3(0), ivec3(N) - 1), 0).r; }
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  float e = 0.0;
  if (texelFetch(solid, c, 0).r < 0.5)
    for (int k = 1; k <= wd; k++)
      e = max(e, max(max(max(S(c + ivec3(k,0,0)), S(c - ivec3(k,0,0))), max(S(c + ivec3(0,k,0)), S(c - ivec3(0,k,0)))),
                     max(S(c + ivec3(0,0,k)), S(c - ivec3(0,0,k)))));
  imageStore(dst, c, vec4(e));
}""",
    ),
    # Solid Emitters with attributes: the emitter values (and velocities) move from the surface cells, now solid, to the
    # layer of cells just outside
    "shell4": dict(
        samplers=[("solid", "FLOAT_3D"), ("inner", "FLOAT_3D"), ("src", "FLOAT_3D"), ("srcv", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE"), ("dstv", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("INT", "wd")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  vec4 a = vec4(0.0), v = vec4(0.0);
  if (texelFetch(solid, c, 0).r < 0.5)
    for (int i = 0; i < 6 * wd; i++) {
      int j = i % 6, k = i / 6 + 1;
      ivec3 q = clamp(c + (ivec3(j == 0, j == 2, j == 4) - ivec3(j == 1, j == 3, j == 5)) * k, ivec3(0), ivec3(N) - 1);
      if (texelFetch(inner, q, 0).r > 0.5) {
        vec4 qa = texelFetch(src, q, 0);
        if (qa.a > a.a || (qa.a == a.a && qa.x + qa.y + qa.z > a.x + a.y + a.z)) { a = qa; v = texelFetch(srcv, q, 0); }
        a.a = max(a.a, 1.0);                           // an emitter cell even where no point landed in the neighbour
      }
    }
  imageStore(dst, c, a);
  imageStore(dstv, c, v);
}""",
    ),
    # Closed Sides / Closed Top: the outer layer of cells is solid, so the gas cannot leave there
    "walls": dict(
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N"), ("VEC4", "w")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  bool side = c.x == 0 || c.y == 0 || c.x == int(N.x) - 1 || c.y == int(N.y) - 1;
  if ((w.x > 0.5 && side) || (w.y > 0.5 && c.z == int(N.z) - 1)) imageStore(dst, c, vec4(1.0));
}""",
    ),
    # masks: no smoke, heat or fuel inside these objects (the flow goes through them)
    "erase": dict(
        samplers=[("kill", "FLOAT_3D")],
        images=[("scal", "RGBA32F", "READ|WRITE")],
        consts=[("VEC3", "N")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  if (texelFetch(kill, c, 0).r > 0.5) imageStore(scal, c, vec4(0.0));
}""",
    ),
    # the same with the emitter attributes (Geometry Nodes): mask4 = (fuel, smoke, heat, 1), emv = (velocity in voxels/s, 1)
    # (pat.w, tf_particles, is used on the CPU: where sparks are born)
    "splat_attr": dict(
        samplers=[("pts", "FLOAT_2D"), ("pat", "FLOAT_2D"), ("pvel", "FLOAT_2D")],
        images=[("dst", "RGBA32F", "WRITE"), ("dstv", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("INT", "count"), ("INT", "width"), ("INT", "fp")],
        src="""
void main(){
  int i = int(gl_GlobalInvocationID.x);
  if (i >= count) return;
  ivec2 t = ivec2(i % width, i / width);
  vec3 p = texelFetch(pts, t, 0).xyz;
  vec4 a = texelFetch(pat, t, 0), v = texelFetch(pvel, t, 0);
  ivec3 b = ivec3(floor(p - 0.5)) - (fp / 2 - 1);      // fp x fp x fp voxels around the point (2; Fine Smoke emitters: 4, a flow cell's 2)
  for (int z = 0; z < fp; z++) for (int y = 0; y < fp; y++) for (int x = 0; x < fp; x++) {
    ivec3 c = b + ivec3(x, y, z);
    if (!outside(c, N)) { imageStore(dst, c, vec4(a.rgb, 1.0)); if (v.w > 0.0) imageStore(dstv, c, v); }
  }
}""",
        group=(64, 1, 1),
    ),
    # first half of MacCormack for the velocity (only run when Flow Detail > 0)
    "advect_vel_sl": dict(
        samplers=[("vel", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "dt")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  vec3 p = vec3(c) + 0.5;
  imageStore(dst, c, vec4(texture(vel, (p - dt * texture(vel, p / N).xyz) / N).xyz, 0.0));
}""",
    ),
    # advection of velocity (semi-Lagrangian, or MacCormack with sharp > 0), with damping and closed walls
    "advect_vel": dict(
        samplers=[("vel", "FLOAT_3D"), ("hat", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "dt"), ("FLOAT", "damp"), ("VEC3", "amb"), ("FLOAT", "sharp"), ("FLOAT", "h")],
        src="""
// amb = the wind (voxels per second): air coming in from outside moves with it
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  vec3 p = vec3(c) + 0.5;
  vec3 v = texture(vel, p / N).xyz;
  vec3 q = p - dt * v;
  vec3 nv = texture(vel, q / N).xyz;
  if (sharp > 0.0) {
    // MacCormack (Flow Detail): the small eddies survive the transport, so the flow stays busy instead of rounding off
    vec3 corr = texelFetch(hat, c, 0).xyz + 0.5 * sharp * (v - texture(hat, (p + dt * v) / N).xyz);
    ivec3 b = ivec3(floor(q - 0.5));
    vec3 lo = vec3(1e9), hi = vec3(-1e9);
    for (int z = 0; z < 2; z++) for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) {
      vec3 t = texelFetch(vel, clamp(b + ivec3(x, y, z), ivec3(0), ivec3(N) - 1), 0).xyz;
      lo = min(lo, t); hi = max(hi, t);
    }
    nv = clamp(corr, lo, hi);
  }
  nv *= damp;
  if (any(lessThan(q.xy, vec2(0.0))) || any(greaterThan(q.xy, N.xy)) || q.z > N.z) nv = amb;   // air from outside (sides, top): still, or the wind
  // sponge at the side walls: pulls the flow back to the wind, so sideways drift can not build up over minutes
  // only flow coming IN is damped: smoke and jets must be able to leave through the walls
  vec2 keep = vec2(mix(0.85, 1.0, smoothstep(0.0, 4.0, p.x <  N.x * 0.5 ? p.x : N.x - p.x)),
                   mix(0.85, 1.0, smoothstep(0.0, 4.0, p.y <  N.y * 0.5 ? p.y : N.y - p.y)));
  vec2 outward = vec2(p.x < N.x * 0.5 ? -1.0 : 1.0, p.y < N.y * 0.5 ? -1.0 : 1.0);
  vec2 rel = nv.xy - amb.xy;
  keep = mix(keep, vec2(1.0), step(0.0, rel * outward));      // leaving: untouched
  nv.xy = amb.xy + rel * keep;
  float sp = length(nv), vmax = 1.5 * h * max(N.x, max(N.y, N.z));           // safety cap: 1.5 domain lengths per second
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
        samplers=[("vel", "FLOAT_3D"), ("scal", "FLOAT_3D"), ("mask", "FLOAT_3D"), ("hat", "FLOAT_3D"), ("solid", "FLOAT_3D"),
                  ("trail", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE"), ("occ", "R32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "dt"), ("VEC4", "emit"), ("VEC4", "burn"), ("FLOAT", "sharp"), ("VEC4", "trl"), ("FLOAT", "revert"), ("FLOAT", "diss"),
                ("FLOAT", "fl_life"), ("FLOAT", "attr"), ("VEC4", "enoise")],
        src="""
// emit = (fuel amount, emit temperature, smoke amount at emitter, time); enoise = (amount, size, speed, seed offset)
// burn = (burn rate, heat released, smoke from burning, cooling)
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
    // Clamp: cut the correction at the limits. Revert: where it overshoots, keep the semi-Lagrangian value (smoother)
    s = revert > 0.5 ? mix(corr, s, min(vec4(1.0), vec4(lessThan(corr, lo)) + vec4(greaterThan(corr, hi)))) : clamp(corr, lo, hi);
  }
  vec4 mk = texelFetch(mask, c, 0);                 // attr: (fuel, smoke, heat, emitter) from the emitter's attributes
  if (attr < 0.5) mk = vec4(mk.r);
  float m = mk.a;
  // flickering emission: the emitter gives off fuel in moving patches
  vec3 pn = p * (64.0 / max(N.x, max(N.y, N.z))) / max(enoise.y, 0.05);   // patch size follows the box, not the voxels
  pn += vec3(1.0, 1.7, 2.3) * enoise.w;             // Seed: another part of the noise
  float tn = emit.w * enoise.z;
  float n = noise(pn * 0.35 + vec3(0.0, 0.0, -tn * 3.0)) * 0.7 + noise(pn * 0.9 - vec3(0.0, 0.0, tn * 5.0)) * 0.3;
  float sn = smoothstep(0.25, 0.75, n);
  float e = m * (enoise.x >= 1.0 ? sn : mix(1.0, sn, max(enoise.x, 0.0)));   // (exactly sn at 1: presets unchanged)
  s.z = max(s.z, e * mk.r * emit.x);                // fuel
  s.y = max(s.y, e * mk.b * emit.y);                // hot: ignites
  s.x = max(s.x, e * mk.g * emit.z);
  if (trl.x > 0.5) {                                  // particle trails: smoke (r, per second), fire (g: fuel + heat), heat (b)
    vec4 tr = texelFetch(trail, c, 0);
    s.x += tr.r * dt;
    s.z = max(s.z, tr.g);
    s.y = max(s.y, max(tr.g, tr.b));
  }
  float b = min(s.z, burn.x * dt * s.z * 3.0 + 0.02 * dt) * step(0.25, s.y);
  s.z -= b;
  s.y += b * burn.y;
  s.y *= exp(-burn.w * dt);                         // cooling
  s.x = (s.x + b * burn.z) * exp(-diss * dt);       // smoke fades: low keeps billows, high leaves thin wisps
  float f = smoothstep(0.0, 0.25, s.z) * smoothstep(0.25, 0.8, s.y);  // flames: where fuel burns
  s.w = max(s.w * exp(-dt / fl_life), f);             // the flame keeps glowing a moment after its fuel is gone
  if (texelFetch(solid, c, 0).r > 0.5) s = vec4(0.0);   // nothing inside colliders
  s = max(s, vec4(0.0));
  imageStore(dst, c, s);
  if (s.x > 2e-4 || s.y > 2e-3 || s.z > 2e-4 || s.w > 2e-4) imageStore(occ, c / 8, vec4(1.0));   // this block holds gas
}""",
    ),
    "curl": dict(
        samplers=[("vel", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "st")],
        src="""
// st: the stencil in voxels (Swirl Size): 1 = the smallest eddies the grid holds, wider = larger eddies
vec3 V(ivec3 c) { return texelFetch(vel, clamp(c, ivec3(0), ivec3(N) - 1), 0).xyz; }
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  int k = int(st);
  vec3 dx = (V(c + ivec3(k,0,0)) - V(c - ivec3(k,0,0))) * 0.5 / st;
  vec3 dy = (V(c + ivec3(0,k,0)) - V(c - ivec3(0,k,0))) * 0.5 / st;
  vec3 dz = (V(c + ivec3(0,0,k)) - V(c - ivec3(0,0,k))) * 0.5 / st;
  vec3 w = vec3(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
  imageStore(dst, c, vec4(w, length(w)));
}""",
    ),
    # buoyancy (temperature up, smoke down), vorticity confinement (stronger in flames), push at the emitter
    "forces": dict(
        samplers=[("vel", "FLOAT_3D"), ("scal", "FLOAT_3D"), ("crl", "FLOAT_3D"), ("crl2", "FLOAT_3D"), ("mask", "FLOAT_3D"), ("emv", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "dt"), ("VEC4", "frc"), ("VEC4", "wind"), ("VEC4", "turb"), ("VEC4", "jet"), ("FLOAT", "attr"),
                ("VEC4", "shred"), ("VEC4", "smk"), ("FLOAT", "push"), ("FLOAT", "st"), ("FLOAT", "h")],
        src=FLOW_AT + """
// frc = (buoyancy, smoke weight, vorticity, flame vorticity); shred = (strength, from heat, heat range, size in voxels)
// wind = (wind xyz in voxels/s, pull per second); turb = (strength, size in voxels, time, seed offset); jet = (velocity xyz, on)
// smk = (Smoke Swirl strength, its stencil in voxels, -, -): confinement from crl2, only in smoke that has cooled down
float W(ivec3 c) { return texelFetch(crl, clamp(c, ivec3(0), ivec3(N) - 1), 0).w; }
float W2(ivec3 c) { return texelFetch(crl2, clamp(c, ivec3(0), ivec3(N) - 1), 0).w; }
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  vec3 v = texelFetch(vel, c, 0).xyz;
  vec4 s = favg(scal, c, h);
  vec4 w = texelFetch(crl, c, 0);
  float up = frc.x * s.y - frc.y * s.x;
  int k = int(st);
  vec3 eta = vec3(W(c + ivec3(k,0,0)) - W(c - ivec3(k,0,0)),
                  W(c + ivec3(0,k,0)) - W(c - ivec3(0,k,0)),
                  W(c + ivec3(0,0,k)) - W(c - ivec3(0,0,k))) * 0.5;
  vec3 conf = vec3(0.0);
  if (length(eta) > 1e-5) conf = cross(normalize(eta), w.xyz) * (frc.z + frc.w * min(s.w, 1.0));
  if (smk.x > 0.0) {
    float cool = (1.0 - smoothstep(0.05, 0.3, s.y)) * (1.0 - min(s.w, 1.0));   // cooled gas, no flame (heat < 0.05: full, > 0.3: none)
    if (cool > 0.0) {
      int k2 = int(smk.y);
      vec4 w2 = texelFetch(crl2, c, 0);
      vec3 eta2 = vec3(W2(c + ivec3(k2,0,0)) - W2(c - ivec3(k2,0,0)),
                       W2(c + ivec3(0,k2,0)) - W2(c - ivec3(0,k2,0)),
                       W2(c + ivec3(0,0,k2)) - W2(c - ivec3(0,0,k2))) * 0.5;
      if (length(eta2) > 1e-5) conf += cross(normalize(eta2), w2.xyz) * smk.x * cool;
    }
  }
  float m = attr > 0.5 ? fmax(mask, c, h).a : fmax(mask, c, h).r;
  // turbulence: an animated noise force, only where there is gas to move
  vec3 tp = vec3(c) / max(turb.y, 1.0) + vec3(0.0, 0.0, -turb.z * 0.7) + vec3(1.0, 1.7, 2.3) * turb.w;
  vec3 tn = vec3(noise(tp), noise(tp + 31.7), noise(tp + 71.3)) * 2.0 - 1.0;
  vec3 tf = tn * turb.x * clamp(s.x + s.y, 0.0, 1.0);
  if (shred.x > 0.0) {                                // shredding: fast, small noise in the hot gas only: tears flames into tongues
    float hm = smoothstep(shred.y, shred.y + max(shred.z, 1e-3), s.y);
    vec3 sp = vec3(c) / max(shred.w, 0.5) + vec3(0.0, 0.0, -turb.z * 3.0) + vec3(1.0, 1.7, 2.3) * turb.w;
    tf += (vec3(noise(sp), noise(sp + 13.1), noise(sp + 47.9)) * 2.0 - 1.0) * shred.x * hm;
  }
  v += dt * (vec3(0.0, 0.0, up) + conf + tf);
  v.xy += (wind.xy - v.xy) * min(1.0, wind.w * dt);  // the wind slowly takes the gas along
  // jet: the fuel stream carries the jet's momentum, so the flow is pulled to the jet velocity wherever fuel is
  if (jet.w > 0.5) v = mix(v, jet.xyz, max(m, clamp(s.z * 1.5, 0.0, 1.0) * min(1.0, 6.0 * dt)));
  else if (m > 0.0 && frc.x > 0.0) v.z = max(v.z, m * frc.x * push);   // fuel leaves the emitter upwards (only there: heavy smoke must fall)
  if (attr > 0.5) {                                   // tf_velocity: the gas leaves these emitter points with their own velocity
    vec4 ev = fvel(emv, c, h);
    if (ev.w > 0.0) v = ev.xyz;
  }
  imageStore(dst, c, vec4(v, 0.0));
}""",
    ),
    "divergence": dict(
        samplers=[("vel", "FLOAT_3D"), ("scal", "FLOAT_3D"), ("sol", "FLOAT_3D"), ("solv", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "expansion"), ("FLOAT", "h"), ("FLOAT", "mv")],
        src=FLOW_AT + """
// open sides and top (the flow continues past the border), closed floor.
// mv: moving colliders: a solid cell moves with its collider, so the gas in its way is pushed (and the gas behind it pulled along)
vec3 V(ivec3 c) {
  if (c.z < 0) return vec3(0.0);
  ivec3 q = clamp(c, ivec3(0), ivec3(N) - 1);
  if (mv > 0.5 && texelFetch(sol, q, 0).r > 0.5) return texelFetch(solv, q, 0).xyz;
  return texelFetch(vel, q, 0).xyz;
}
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  float d = (V(c + ivec3(1,0,0)).x - V(c - ivec3(1,0,0)).x
           + V(c + ivec3(0,1,0)).y - V(c - ivec3(0,1,0)).y
           + V(c + ivec3(0,0,1)).z - V(c - ivec3(0,0,1)).z) * 0.5;
  d -= expansion * favg(scal, c, h).w;      // burning gas expands: the pressure solve pushes it outwards
  imageStore(dst, c, vec4(d));
}""",
    ),
    # which of a cell's six neighbours are solid, as bits (+x, -x, +y, -y, +z, -z): made once per step,
    # so each pressure iteration reads one value here and not six of the solid grid
    "nbrmask": dict(
        samplers=[("solid", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N")],
        src="""
float S(ivec3 c) { return (!outside(c, N) && c.z >= 0 && texelFetch(solid, c, 0).r > 0.5) ? 1.0 : 0.0; }
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  float m = S(c + ivec3(1,0,0)) + 2.0 * S(c - ivec3(1,0,0)) + 4.0 * S(c + ivec3(0,1,0))
          + 8.0 * S(c - ivec3(0,1,0)) + 16.0 * S(c + ivec3(0,0,1)) + 32.0 * S(c - ivec3(0,0,1));
  imageStore(dst, c, vec4(m));
}""",
    ),
    "jacobi": dict(
        samplers=[("prs", "FLOAT_3D"), ("div", "FLOAT_3D"), ("nbr", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N")],
        src=PRESSURE_AT.replace(PRESSURE_SOLID, "") + """
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  float pc = texelFetch(prs, c, 0).r;
  int m = int(texelFetch(nbr, c, 0).r + 0.5);
  float s = ((m & 1) != 0 ? pc : P(c + ivec3(1,0,0), pc)) + ((m & 2) != 0 ? pc : P(c - ivec3(1,0,0), pc))
          + ((m & 4) != 0 ? pc : P(c + ivec3(0,1,0), pc)) + ((m & 8) != 0 ? pc : P(c - ivec3(0,1,0), pc))
          + ((m & 16) != 0 ? pc : P(c + ivec3(0,0,1), pc)) + ((m & 32) != 0 ? pc : P(c - ivec3(0,0,1), pc));
  imageStore(dst, c, vec4((s - texelFetch(div, c, 0).r) / 6.0));
}""",
    ),
    # the same without colliders (most fires): no reads of the solid grid
    "jacobi_open": dict(
        samplers=[("prs", "FLOAT_3D"), ("div", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N")],
        src=PRESSURE_AT.replace(PRESSURE_SOLID, "") + """
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  float pc = texelFetch(prs, c, 0).r;
  float s = P(c + ivec3(1,0,0), pc) + P(c - ivec3(1,0,0), pc) + P(c + ivec3(0,1,0), pc)
          + P(c - ivec3(0,1,0), pc) + P(c + ivec3(0,0,1), pc) + P(c - ivec3(0,0,1), pc);
  imageStore(dst, c, vec4((s - texelFetch(div, c, 0).r) / 6.0));
}""",
    ),
    # ---- multigrid pressure (live._mg_solve): the same equation as "jacobi" (sum of the 6 neighbours - 6 p = h2 * rhs), on the
    # grid and on coarser copies of it (h2 = 4^level). Floor and solid cells: zero gradient; outside the box: pressure 0
    "mg_smooth": dict(
        samplers=[("prs", "FLOAT_3D"), ("rhs", "FLOAT_3D"), ("sol", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "h2"), ("FLOAT", "hs"), ("FLOAT", "w"), ("FLOAT", "gd"), ("VEC3", "gdh")],
        src=MG_GHOST + """
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  float pc = texelFetch(prs, c, 0).r;
  // a neighbour outside the box or in a solid is pc x a coefficient: solved for here (implicitly), so a boundary that lies
  // close to this cell's centre (a coefficient far below 0) can not make the smoothing diverge
  vec2 s = Qn(c + ivec3(1,0,0)) + Qn(c - ivec3(1,0,0)) + Qn(c + ivec3(0,1,0))
         + Qn(c - ivec3(0,1,0)) + Qn(c + ivec3(0,0,1)) + Qn(c - ivec3(0,0,1));
  // all six neighbours solid (deep inside a solid): nothing to solve, 0 / 0. The NaN would spread when the solid moves away or is switched off
  float den = 6.0 - s.y;
  imageStore(dst, c, vec4(den < 0.5 ? 0.0 : mix(pc, (s.x - h2 * texelFetch(rhs, c, 0).r) / den, w)));
}""",
    ),
    # the residual of the fine level (what its pressure still gets wrong), averaged over each 2x2x2 block: the coarse level's rhs
    "mg_restrict": dict(
        samplers=[("prs", "FLOAT_3D"), ("rhs", "FLOAT_3D"), ("sol", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N"), ("VEC3", "NC"), ("FLOAT", "h2"), ("FLOAT", "hs"), ("FLOAT", "gd"), ("VEC3", "gdh")],
        src=MG_GHOST + """
float Q(ivec3 c, float pc) { vec2 q = Qn(c); return q.x + q.y * pc; }
void main(){
  ivec3 cc = cell(); if (outside(cc, NC)) return;
  float acc = 0.0;
  for (int i = 0; i < 8; i++) {
    ivec3 c = cc * 2 + ivec3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
    if (outside(c, N) || (hs > 0.5 && texelFetch(sol, c, 0).r > 0.5)) continue;
    float pc = texelFetch(prs, c, 0).r;
    float s = Q(c + ivec3(1,0,0), pc) + Q(c - ivec3(1,0,0), pc) + Q(c + ivec3(0,1,0), pc)
            + Q(c - ivec3(0,1,0), pc) + Q(c + ivec3(0,0,1), pc) + Q(c - ivec3(0,0,1), pc);
    acc += texelFetch(rhs, c, 0).r - (s - 6.0 * pc) / h2;
  }
  imageStore(dst, cc, vec4(acc / 8.0));
}""",
    ),
    # a coarse cell is solid when all of its fine cells are
    # Fine Smoke: the solid cells of the flow grid (a cell is solid when any of its 2 x 2 x 2 voxels is)
    "flow_solid": dict(
        samplers=[("sol", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  float s = 0.0;
  for (int z = 0; z < 2; z++) for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) s = max(s, texelFetch(sol, c * 2 + ivec3(x, y, z), 0).r);
  imageStore(dst, c, vec4(s));
}""",
    ),
    # Fine Smoke: solids in whole flow cells on the smoke grid too (a voxel is solid when any voxel of its 2 x 2 x 2 block is), so the smoke
    # and the flow agree on where the walls are, and solid emitters give off their fuel in cells the flow can carry it from
    "solid_blocks": dict(
        samplers=[("sol", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  ivec3 b = (c / 2) * 2;
  float s = 0.0;
  for (int z = 0; z < 2; z++) for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) s = max(s, texelFetch(sol, b + ivec3(x, y, z), 0).r);
  imageStore(dst, c, vec4(s));
}""",
    ),
    # moving colliders: solid cells and their velocity (voxels per second, w = 1) from the collider points
    "splat_solid": dict(
        samplers=[("pts", "FLOAT_2D"), ("pvel", "FLOAT_2D")],
        images=[("dst", "R32F", "WRITE"), ("dstv", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("INT", "count"), ("INT", "width")],
        src="""
void main(){
  int i = int(gl_GlobalInvocationID.x);
  if (i >= count) return;
  ivec2 t = ivec2(i % width, i / width);
  vec3 p = texelFetch(pts, t, 0).xyz;
  vec4 v = vec4(texelFetch(pvel, t, 0).xyz, 1.0);
  ivec3 b = ivec3(floor(p - 0.5));
  for (int z = 0; z < 2; z++) for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) {
    ivec3 c = b + ivec3(x, y, z);
    if (!outside(c, N)) { imageStore(dst, c, vec4(1.0)); imageStore(dstv, c, v); }
  }
}""",
        group=(64, 1, 1),
    ),
    # Fine Smoke: the collider velocity of a flow cell (the average of its voxels that have one)
    "flow_vel": dict(
        samplers=[("src", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N")],
        src=FLOW_AT + """
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  imageStore(dst, c, fvel(src, c, 2.0));
}""",
    ),
    "mg_solid": dict(
        samplers=[("sol", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N"), ("VEC3", "NC")],
        src="""
void main(){
  ivec3 cc = cell(); if (outside(cc, NC)) return;
  float all1 = 1.0; int n = 0;
  for (int i = 0; i < 8; i++) {
    ivec3 c = cc * 2 + ivec3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
    if (outside(c, N)) continue;
    n++; all1 = min(all1, texelFetch(sol, c, 0).r);
  }
  imageStore(dst, cc, vec4(n > 0 ? all1 : 0.0));
}""",
    ),
    # fine pressure += the coarse level's correction, interpolated (trilinear)
    "mg_correct": dict(
        samplers=[("prs", "FLOAT_3D"), ("crs", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N"), ("VEC3", "NT")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  float e = texture(crs, (vec3(c) + 0.5) * 0.5 / NT).r;
  imageStore(dst, c, vec4(texelFetch(prs, c, 0).r + e));
}""",
    ),
    "project": dict(
        samplers=[("vel", "FLOAT_3D"), ("prs", "FLOAT_3D"), ("solid", "FLOAT_3D"), ("solv", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "mv")],
        src=PRESSURE_AT + """
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  float pc = texelFetch(prs, c, 0).r;
  vec3 g = vec3(P(c + ivec3(1,0,0), pc) - P(c - ivec3(1,0,0), pc),
                P(c + ivec3(0,1,0), pc) - P(c - ivec3(0,1,0), pc),
                P(c + ivec3(0,0,1), pc) - P(c - ivec3(0,0,1), pc)) * 0.5;
  vec3 v = texelFetch(vel, c, 0).xyz - g;
  if (c.z == 0) v.z = max(v.z, 0.0);
  if (texelFetch(solid, c, 0).r > 0.5) v = mv > 0.5 ? texelFetch(solv, c, 0).xyz : vec3(0.0);   // (moving colliders: their velocity)
  imageStore(dst, c, vec4(v, 0.0));
}""",
    ),
    # lighting at half resolution (soft, 8x cheaper). shad: light reaching the voxel from each of up to 4 lamps,
    # exp(-smoke towards the lamp), like Blender's own smoke display; dst.g: inner glow = heat around the voxel.
    # l0..l3: a lamp position in voxels (w = 1: Point / Spot / Area) or a unit direction towards it (w = 2: Sun), w = 0: none;
    # k.x: smoke density x shadow strength; k.y: Relief Size (voxels, 0: off): dst.b = how enclosed the voxel is (0 a tip, 0.5 a flat surface, 1 deep inside); gl: glow on, glow radius (voxels), glow detail, shadow on
    "light": dict(
        samplers=[("scal", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE"), ("shad", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("VEC4", "k"), ("VEC4", "gl"), ("VEC4", "l0"), ("VEC4", "l1"), ("VEC4", "l2"), ("VEC4", "l3")],
        src="""
const vec3 DIRS[14] = vec3[14](vec3(1, 0, 0), vec3(-1, 0, 0), vec3(0, 1, 0), vec3(0, -1, 0), vec3(0, 0, 1), vec3(0, 0, -1),
  vec3(0.577, 0.577, 0.577), vec3(-0.577, 0.577, 0.577), vec3(0.577, -0.577, 0.577), vec3(-0.577, -0.577, 0.577),
  vec3(0.577, 0.577, -0.577), vec3(-0.577, 0.577, -0.577), vec3(0.577, -0.577, -0.577), vec3(-0.577, -0.577, -0.577));
float heat(vec4 s) { return min(s.w + 0.3 * s.y * s.y, 1.0); }   // flames, and the hottest smoke
float march(vec4 L, vec3 p0) {
  if (L.w < 0.5 || gl.w < 0.5) return 1.0;
  vec3 to = L.w < 1.5 ? L.xyz - p0 : L.xyz;
  float far = L.w < 1.5 ? length(to) : 1e9;            // a lamp inside the box: stop at the lamp
  vec3 d = normalize(to) * 2.0;
  vec3 p = p0 + d * 0.5;
  float tau = 0.0, done = 1.0;
  for (int i = 0; i < 128; i++) {
    if (done > far || any(lessThan(p, vec3(0.0))) || any(greaterThan(p, N))) break;
    tau += texture(scal, p / N).x;
    p += d;
    done += 2.0;
  }
  tau *= 2.0 * k.x;
  return 0.6 * exp(-tau) + 0.4 * exp(-tau * 0.15);      // + a soft term: light scattered deeper into the smoke
}
void main(){
  ivec3 c = cell();
  if (outside(c, ceil(N * 0.5))) return;
  vec3 p0 = vec3(c) * 2.0 + 1.0;
  float glow = 0.0;
  if (gl.x > 0.5) {
    float acc = 0.0, wsum = 0.0;
    for (int j = 0; j < 14; j++) {
      for (int r = 1; r <= 3; r++) {
        vec3 q = p0 + DIRS[j] * (gl.y * float(r) / 3.0);
        float w = 1.25 - 0.25 * float(r);                 // nearer heat counts more
        wsum += w;
        if (all(greaterThanEqual(q, vec3(0.0))) && all(lessThanEqual(q, N))) acc += w * heat(texture(scal, q / N));
      }
    }
    glow = mix(acc / wsum, heat(texture(scal, p0 / N)), gl.z);
  }
  float enc = 0.0;
  if (k.y > 0.0) {                                       // how much gas is around: creases between billows more, their tops less
    float acc = 0.0;
    for (int j = 0; j < 14; j++)
      for (int r = 1; r <= 2; r++) {
        vec3 q = p0 + DIRS[j] * (k.y * float(r) * 0.5);
        vec4 s = texture(scal, q / N);
        if (all(greaterThanEqual(q, vec3(0.0))) && all(lessThanEqual(q, N))) acc += smoothstep(0.02, 0.15, max(s.x, s.y));
      }
    enc = acc / 28.0;
  }
  imageStore(dst, c, vec4(1.0, glow, enc, 0.0));
  imageStore(shad, c, vec4(march(l0, p0), march(l1, p0), march(l2, p0), march(l3, p0)));
}""",
    ),
    # sparks and embers: one invocation per particle; ppos = (position in voxels, life left), pvel = (velocity, full life)
    "particles": dict(
        samplers=[("vel", "FLOAT_3D"), ("solid", "FLOAT_3D"), ("pts", "FLOAT_2D"), ("svel", "FLOAT_2D")],
        images=[("ppos", "RGBA32F", "READ|WRITE", "FLOAT_2D"), ("pvel", "RGBA32F", "READ|WRITE", "FLOAT_2D"),
                ("pimp", "RGBA32F", "WRITE", "FLOAT_2D")],
        consts=[("VEC3", "N"), ("FLOAT", "dt"), ("FLOAT", "time"), ("IVEC4", "spawn"), ("VEC4", "motion"), ("VEC4", "birth"),
                ("VEC4", "hit"), ("VEC4", "gnd")],
        group=(64, 1, 1),
        src="""
// spawn = (first index, how many, particle count, emitter points); motion = (follow flow /s, gravity vox/s2, flutter vox/s2, unused)
// birth = (speed vox/s, life s, emitter point texture width, upward bias); hit = (bounce, friction, own velocities, start with flow)
// gnd = (ground: 0 none / 1 box floor / 2 at height, ground z in voxels, collide with colliders, die on hit)
// pimp: what this particle hit in this step, for the impacts pass: (surface normal, speed into the surface in voxels/s), 0: nothing
float rnd(float x) { return fract(sin(x * 12.9898 + time * 78.233) * 43758.5453); }
void main(){
  int i = int(gl_GlobalInvocationID.x);
  if (i >= spawn.z) return;
  ivec2 t = ivec2(i % 128, i / 128);
  vec4 P = imageLoad(ppos, t), V = imageLoad(pvel, t);
  vec4 imp = vec4(0.0);
  int k = (i - spawn.x + spawn.z) % spawn.z;
  if (k < spawn.y && spawn.w > 0) {                 // born this step, on a random emitter point
    int j = int(rnd(float(i)) * float(spawn.w)) % spawn.w;
    int w = int(birth.z);
    vec4 pt = texelFetch(pts, ivec2(j % w, j / w), 0);
    vec3 p = pt.xyz;
    vec3 d = normalize(vec3(rnd(i + 0.1), rnd(i + 0.2), rnd(i + 0.3)) * 2.0 - 1.0 + vec3(0.0, 0.0, birth.w));
    float life = birth.y * (0.5 + 0.5 * rnd(i + 0.4)) * (pt.w > 0.0 ? pt.w : 1.0);   // w: tf_particle_life (0: none given)
    vec3 v0 = d * birth.x * (0.4 + 0.6 * rnd(i + 0.5));
    if (hit.z > 0.5) {                                 // tf_particle_velocity: start with the point's own velocity, a little spread
      vec4 sv = texelFetch(svel, ivec2(j % w, j / w), 0);
      if (sv.w > 0.0) v0 = sv.xyz * (0.85 + 0.3 * rnd(i + 0.6)) + d * birth.x * 0.15;
    }
    P = vec4(p, life);
    V = vec4(v0 + texture(vel, p / N).xyz * hit.w, life);
  } else if (P.w > 0.0) {
    bool inBox = all(greaterThanEqual(P.xyz, vec3(0.0))) && all(lessThanEqual(P.xyz, N));
    vec3 fv = inBox ? texture(vel, P.xyz / N).xyz : vec3(0.0);   // outside the box: still air, the particle flies on
    V.xyz += (fv - V.xyz) * min(1.0, motion.x * dt);
    V.z -= motion.y * dt;
    if (motion.z > 0.0) {
      vec3 q = P.xyz * 0.15 + vec3(0.0, 0.0, time * 1.3) + float(i % 97);
      V.xyz += (vec3(noise(q), noise(q + 17.1), noise(q + 41.7)) * 2.0 - 1.0) * motion.z * dt;
    }
    P.xyz += V.xyz * dt;
    P.w -= dt;
    if (gnd.x > 0.5 && P.z < gnd.y && (gnd.x > 1.5 || motion.w < 0.5)) {   // the ground (the box floor: not when the box moves)
      imp = vec4(0.0, 0.0, 1.0, abs(V.z));
      P.z = gnd.y;
      if (gnd.w > 0.5) P.w = 0.0;
      else { V.z = abs(V.z) * hit.x; V.xy *= 1.0 - hit.y; }
    }
    vec3 far = N * 2.0 + 16.0;                                               // far outside the box: drop it
    if (any(lessThan(P.xyz, -far)) || any(greaterThan(P.xyz, N + far))) P.w = 0.0;
    else if (gnd.z > 0.5 && inBox && texture(solid, P.xyz / N).r > 0.5) {           // hit a collider: bounce off its surface, or die
      vec3 e = vec3(1.0, 0.0, 0.0);
      vec3 g = vec3(texture(solid, (P.xyz + e.xyy) / N).r - texture(solid, (P.xyz - e.xyy) / N).r,
                    texture(solid, (P.xyz + e.yxy) / N).r - texture(solid, (P.xyz - e.yxy) / N).r,
                    texture(solid, (P.xyz + e.yyx) / N).r - texture(solid, (P.xyz - e.yyx) / N).r);
      P.xyz -= V.xyz * dt;                                                     // back to where it was outside
      if (dot(g, g) < 1e-6) { if (gnd.w < 0.5) V.xyz *= -0.3; }               // deep inside: just turn back
      else {
        vec3 n = -normalize(g);                                                // out of the collider
        float vn = dot(V.xyz, n);
        if (vn < 0.0) {
          imp = vec4(n, -vn);
          if (gnd.w < 0.5) V.xyz = (V.xyz - n * vn) * (1.0 - hit.y) - n * vn * hit.x;   // lose speed, like on the floor
        }
      }
      if (gnd.w > 0.5) P.w = 0.0;
    }
  }
  imageStore(ppos, t, P);
  imageStore(pvel, t, V);
  imageStore(pimp, t, imp);
}""",
    ),
    # impacts: a particle that hit the ground or a collider leaves a puff (into the trail texture) and throws new sparks.
    # A new spark takes a dead slot: every dead slot looks at a few random slots, and becomes the child of one that hit.
    # Children fly slower than the hit was, so a chain of impacts dies out
    # amt = (new sparks per hit, smoke, fire, speed of the new sparks as a part of the impact speed); lim = (slowest hit that counts, -, -, -)
    "pimpact": dict(
        samplers=[("pimp", "FLOAT_2D")],
        images=[("ppos", "RGBA32F", "READ|WRITE", "FLOAT_2D"), ("pvel", "RGBA32F", "READ|WRITE", "FLOAT_2D"), ("trail", "RGBA32F", "READ|WRITE")],
        consts=[("VEC3", "N"), ("INT", "count"), ("FLOAT", "dt"), ("FLOAT", "time"), ("VEC4", "amt"), ("VEC4", "lim")],
        group=(64, 1, 1),
        src="""
float rnd(float x) { return fract(sin(x * 12.9898 + time * 78.233) * 43758.5453); }
void main(){
  int i = int(gl_GlobalInvocationID.x);
  if (i >= count) return;
  ivec2 t = ivec2(i % 128, i / 128);
  vec4 I = texelFetch(pimp, t, 0);
  if (I.w > 0.0) {                                    // this one hit: the puff. It is never a child in this step (others read it)
    if (I.w >= lim.x && (amt.y > 0.0 || amt.z > 0.0)) {
      ivec3 c = ivec3(floor(imageLoad(ppos, t).xyz + I.xyz * 0.6));
      if (!outside(c, N)) imageStore(trail, c, max(imageLoad(trail, c), vec4(amt.y / dt, amt.z, amt.z, 0.0)));
    }
    return;
  }
  if (amt.x <= 0.0 || imageLoad(ppos, t).w > 0.0) return;
  int tries = int(ceil(amt.x));
  for (int k = 0; k < tries; k++) {
    float fi = float(i) + float(k) * 0.37;
    if (float(k) + 1.0 > amt.x && rnd(fi + 0.11) > fract(amt.x)) continue;   // (2.5 sparks: the third try half of the time)
    int j = int(rnd(fi + 0.23) * float(count)) % count;
    ivec2 tj = ivec2(j % 128, j / 128);
    vec4 J = texelFetch(pimp, tj, 0);
    if (J.w < lim.x || J.w <= 0.0) continue;
    vec3 d = normalize(vec3(rnd(fi + 0.31), rnd(fi + 0.43), rnd(fi + 0.57)) * 2.0 - 1.0 + 1e-4);
    d = normalize(J.xyz * 1.1 + d);                                           // away from the surface
    float life = abs(imageLoad(pvel, tj).w) * (0.2 + 0.4 * rnd(fi + 0.61));
    imageStore(ppos, t, vec4(imageLoad(ppos, tj).xyz + J.xyz * 0.5, life));
    imageStore(pvel, t, vec4(d * J.w * amt.w * (0.4 + 0.6 * rnd(fi + 0.73)), life));
    return;
  }
}""",
    ),
}

PART_VERT = """
// two vertices per particle: head and tail of a short streak along its velocity
void main(){
  int i = int(pid);
  ivec2 t = ivec2(i % 128, i / 128);
  vec4 P = texelFetch(ppos, t, 0), V = texelFetch(pvel, t, 0);
  heat = V.w > 0.0 ? clamp(P.w / V.w, 0.0, 1.0) : 0.0;
  vec3 tail = V.xyz * look.y;
  if (length(tail) < 0.6) tail = (length(V.xyz) > 1e-4 ? normalize(V.xyz) : vec3(0.0, 0.0, 1.0)) * 0.6;
  vec3 p = (P.xyz - tail * end) / N.xyz;
  gl_Position = P.w > 0.0 ? mvp * vec4(p, 1.0) : vec4(2.0, 2.0, 2.0, 1.0);
  // dots: Render Size (metres) in pixels at this depth, x the size over life (Size At End) and Size Random
  float r = fract(sin(float(i) * 12.9898) * 43758.5453);
  float k = mix(psz.w, 1.0, heat) * (1.0 - psz.z * r);
  gl_PointSize = clamp(2.0 * psz.y * k * psz.x / max(gl_Position.w, 1e-3), 1.5, 48.0);
}"""

PART_FRAG = """
void main(){
  float d = texelFetch(depth, ivec2(gl_FragCoord.xy - vp.xy), 0).r;
  if (d > 0.0 && gl_FragCoord.z > d + 1e-5) discard; // behind a mesh (0: no depth to test, Material Preview)
  if (col1.w > 0.5 && length(gl_PointCoord - 0.5) > 0.5) discard;   // dots: round
  if (look.z > 0.5) {                                 // ash (1) / debris (2): dark bits, not glowing
    vec3 c = look.z < 1.5 ? vec3(0.42, 0.40, 0.38) : vec3(0.07, 0.055, 0.045);
    if (col0.w > 0.5) c = mix(col1.rgb, col0.rgb, heat);
    FragColor = vec4(c * look.x * look.w * min(1.0, heat * 4.0), min(1.0, heat * 4.0));
    return;
  }
  vec3 hot = col0.w > 0.5 ? mix(col1.rgb, col0.rgb, heat) : mix(vec3(1.0, 0.25, 0.03), vec3(1.0, 0.85, 0.5), heat * heat);
  FragColor = vec4(hot * (0.3 + heat) * look.x, 1.0);
}"""

DRAW_VERT = """
void main(){
  lpos = pos;
  gl_Position = mvp * vec4(pos, 1.0);
}"""

LIGHTS_STRUCT = """
struct TFLights {
  mat4 model;      // box [0,1] space -> world
  vec4 pos[4];     // world position (w = 1) or direction towards the lamp (w = 2: Sun / key light)
  vec4 dir[4];     // Spot / Area axis (where it shines), w: cos of the cone edge, -2 = no cone
  vec4 col[4];     // colour x strength x gain (Point: / 4 pi, divided by distance^2 in the shader), w: spot blend
  vec4 misc;       // x: number of lamps, y: edge fade (part of the box), z: coloured smoke on,
                   // w: what to draw (0 all, 1 motion vectors, 2 flames only, 3 smoke only, 4 white smoke lit only: six-way maps)
  vec4 fx;         // x: density contrast, y: emission mask (0 off, 1 density, 2 temperature, 3 flame), z: mask amount, w: transmitted light
  vec4 tcol;       // transmitted light colour, w: seconds per frame (motion vectors)
  vec4 disp;       // x: pixelate (pixels per block, 0 off), y: ray quality (steps per voxel / 1.67), z: bottom fade (part of the box), w: glowing cracks
};
"""
# per-view values of the draw shader: in a uniform buffer, since Vulkan only guarantees 128 bytes of push constants (the two matrices)
VIEW_STRUCT = """
struct TFView {
  vec4 smk;        // smoke colour, ambient
  vec4 lgt;        // -, toon steps, glow strength, glow on
  vec4 rmp;        // flame ramp start, end, smoke colouring (0 flat, 1 temperature, 2 density), flame ramp on
  vec4 vp;         // viewport x, y, width, height
  vec4 cam;        // camera position in the box's [0,1] space
  vec4 N;          // grid size, w: its longest side
  vec4 look;       // brightness, smoke density, depth range 0..1, light intensity
  vec4 tint;       // flame colour
  vec4 flm;        // x: flame colour from (0 flame, 1 temperature), y: flame opacity per voxel, z / w: flame / smoke ramp curve
  vec4 dorg;       // xy: where the depth texture starts in the viewport (it covers only the fire's part of the screen), z: Density Range, w: relief
};
"""
VIEW_FIELDS = ("smk", "lgt", "rmp", "vp", "cam", "N", "look", "tint", "flm", "dorg")
DRAW_FRAG = """
// ray-march the scalar grid; cam = camera position in the box's [0,1] space
vec3 fire(float f) {
  vec3 b = tint.rgb * 1.6, a = b * vec3(0.55, 0.22, 0.2), c = mix(b, vec3(1.0), 0.45) * 1.4;
  return f < 0.5 ? mix(a, b, f * 2.0) : mix(b, c, min(f * 2.0 - 1.0, 1.0));
}
float p_up(float t, vec3 ro, vec3 rd) { return (ro + rd * t).z; }   // smoke is lit a little more at the top
// light from up to 4 lamps at a point p of the box ([0,1] space); T: the light left after the smoke towards each lamp
vec3 lamps(vec3 p, vec4 T) {
  vec3 wp = (U.model * vec4(p, 1.0)).xyz, sum = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    if (float(i) >= U.misc.x) break;
    vec3 c = U.col[i].rgb * T[i] * mix(vec3(1.0), U.tcol.rgb, (1.0 - T[i]) * U.fx.w);   // light through thick smoke takes a colour
    if (U.pos[i].w > 1.5) { sum += c; continue; }                // Sun (or the key light): no falloff
    vec3 d = U.pos[i].xyz - wp;
    float d2 = max(dot(d, d), 0.04);
    float spot = 1.0;
    if (U.dir[i].w > -1.5) {                                     // Spot cone / Area: lights one side only
      float ca = dot(normalize(-d), U.dir[i].xyz);
      spot = smoothstep(U.dir[i].w, U.dir[i].w + max(U.col[i].w, 1e-3) * (1.0 - U.dir[i].w), ca);
    }
    sum += c * spot / d2;
  }
  return sum;
}
// edge fade: the smoke and fire thin out towards the sides and the top of the box; bottom fade: towards its floor
float edge(vec3 p) {
  float w = 1.0;
  if (U.misc.y > 0.0) w = smoothstep(0.0, U.misc.y, min(min(min(p.x, 1.0 - p.x), min(p.y, 1.0 - p.y)), 1.0 - p.z));
  if (U.disp.z > 0.0) { float b = smoothstep(0.0, U.disp.z, p.z); w *= b * b; }   // squared: clearer at the floor, the middle stays
  return w;
}
// ramp curve: c in -1..1 bends the ramp's input, 0 = straight, > 0 bows it up (like x^0.5), < 0 down (like x^2) - Schlick's bias
float rcurve(float x, float c) { float a = clamp(c * 0.5 + 0.5, 0.02, 0.98); return x / ((1.0 / a - 2.0) * (1.0 - x) + 1.0); }
vec3 glowc() { return rmp.w > 0.5 ? texture(ramps, vec2(mix(rmp.x, rmp.y, 0.75), 0.25)).rgb * 1.6 : fire(0.75); }
void main(){
  vec3 ro = cam.xyz;
  vec3 rd = normalize(lpos - ro);
  vec2 fc = gl_FragCoord.xy;
  if (U.disp.x > 1.0) {                       // pixelate: one ray per block of pixels
    fc = (floor((fc - vp.xy) / U.disp.x) + 0.5) * U.disp.x + vp.xy;
    vec4 pf = imvp * vec4((fc - vp.xy) / vp.zw * 2.0 - 1.0, 1.0, 1.0);
    rd = normalize(pf.xyz / pf.w - ro);
  }
  vec3 inv = 1.0 / rd;
  vec3 t0 = (vec3(0.0) - ro) * inv, t1 = (vec3(1.0) - ro) * inv;
  vec3 tn3 = min(t0, t1), tf3 = max(t0, t1);
  float tn = max(max(tn3.x, tn3.y), max(tn3.z, 0.0));
  float tf = min(min(tf3.x, tf3.y), tf3.z);
  // stop at the scene depth (meshes in front of / inside the fire hide what is behind them)
  vec2 ndc = (gl_FragCoord.xy - vp.xy) / vp.zw * 2.0 - 1.0;
  ivec2 dp = ivec2(gl_FragCoord.xy - vp.xy - dorg.xy);
  float d = all(greaterThanEqual(dp, ivec2(0))) && all(lessThan(dp, textureSize(depth, 0))) ? texelFetch(depth, dp, 0).r : 1.0;
  if (d < 1.0 && d > 0.0) {                  // 0: no depth to test against (Material Preview gives none)
    vec4 hp = imvp * vec4(ndc, look.z > 0.5 ? d : d * 2.0 - 1.0, 1.0);
    tf = min(tf, dot(hp.xyz / hp.w - ro, rd));
  }
  float q = max(U.disp.y, 0.1);
  float st = 0.6 / N.w / q;                   // step in box space (0.6 voxel of the longest side at quality 1)
  float sv = 0.6 / q;                         // the same step in voxels
  vec3 col = vec3(0.0), glow = vec3(0.0), mv = vec3(0.0), hitP = vec3(-1.0);
  vec4 dat = vec4(0.0);
  float T = 1.0;
  float t = tn + st * fract(sin(dot(fc, vec2(12.9898, 78.233))) * 43758.5453);  // jitter: no banding
  for (int i = 0; i < 4096 && t < tf && T > 0.01; i++) {
    vec4 s = texture(scal, ro + rd * t) * edge(ro + rd * t);
    if (s.x < 1e-4 && s.w < 1e-4 && s.y < 1e-3) { t += st; continue; }           // empty air: nothing to shade (most of the box)
    float sigma = s.x * look.y;
    float knee = 0.15 * dorg.z;                                                 // relative to Density Range
    if (U.fx.x > 0.0) sigma *= pow(s.x / (s.x + knee), U.fx.x * 3.0);          // density contrast: thin smoke fades, crisp surfaces
    // smoke ramp: by temperature (rmp.z 1) or by density over 0 .. Density Range (rmp.z 2)
    vec4 sr = rmp.z > 0.5 ? texture(ramps, vec2(rcurve(clamp(rmp.z < 1.5 ? s.y : s.x / max(dorg.z, 1e-3), 0.0, 1.0), flm.w), 0.75)) : vec4(1.0);
    sigma *= sr.a;                                                              // the smoke ramp's alpha: opacity along it (1 = as before)
    float a = 1.0 - exp(-sigma * sv);
    vec3 P = ro + rd * t;
    vec4 L = texture(lit, P);
    vec3 sh = vec3(smk.a) + lamps(P, texture(shad, P));                         // ambient + the lamps, shadowed by the smoke
    if (lgt.y > 0.5) sh = floor(sh * lgt.y + 0.5) / lgt.y;                      // toon: a few flat bands
    if (dorg.w > 0.0) sh *= mix(1.0, clamp(2.1 - 2.2 * L.b, 0.15, 1.8), dorg.w);          // relief: billows stand out, creases are dark
    sh *= look.w;                                                               // light intensity
    vec3 base = smk.rgb;
    if (rmp.z > 0.5) base = sr.rgb;
    if (U.misc.z > 0.5) {                                                       // coloured smoke from the emitters
      vec4 dy = texture(dye, P);
      base = mix(base, dy.rgb / max(dy.a, 1e-4), smoothstep(0.0, 0.35, dy.a));   // (the weight thins at the edges by blur alone)
    }
    if (U.misc.w > 3.5) base = vec3(1.0);
    vec3 smoke = base * sh * a;
    if (U.misc.w > 1.5 && U.misc.w < 2.5) smoke = vec3(0.0);
    if (U.misc.w > 0.5) {                                                       // motion vectors: the screen motion of what is seen
      vec4 c0 = mvp * vec4(P, 1.0), c1 = mvp * vec4(P + texture(velt, P).xyz / N.xyz * U.tcol.w, 1.0);
      float w = T * max(a, 1.0 - exp(-(s.w * s.w + 0.15 * s.y * s.y) * sv));
      mv += vec3((c1.xy / c1.w - c0.xy / c0.w) * 0.5 * w, w);
    }
    if (lgt.w > 0.5 && U.misc.w < 3.5) {                                        // inner glow: the fire lights its smoke
      float g = lgt.y > 0.5 ? floor(L.g * lgt.y * 2.0 + 0.5) / (lgt.y * 2.0) : L.g;
      smoke += glowc() * g * lgt.z * a;
    }
    // colour: from the temperature (gas that cooled on its way up turns red) or from the flame amount (classic)
    float f = flm.x > 0.5 ? clamp((s.y - 0.3) * 1.3, 0.0, 1.0) : min(s.w * 0.8 + s.y * 0.3, 1.0);
    vec3 fc = fire(rcurve(f, flm.z));                                           // Flame Curve (Color mode; the ramp bends its own)
    if (rmp.w > 0.5) {
      vec4 rc = texture(ramps, vec2(rcurve(clamp((f - rmp.x) / max(rmp.y - rmp.x, 1e-3), 0.0, 1.0), flm.z), 0.25));
      fc = rc.rgb * rc.a * 1.6;
    }
    // temperature mode: flames glow and hide what is behind them (you see the front tongues, not all of them added up)
    float af = flm.x > 0.5 ? 1.0 - exp(-s.w * flm.y * sv) : 0.0;
    vec3 emit = flm.x > 0.5 ? fc * af * look.x * 2.0 : fc * (s.w * s.w + 0.15 * s.y * s.y) * look.x * sv;
    if (U.disp.w > 0.0) emit *= mix(1.0, mix(0.06, 3.0, smoothstep(0.5, 0.88, L.b)), U.disp.w);   // cracks: a dark crust on the billows, fire in the creases
    if (U.misc.w > 2.5) emit = vec3(0.0);
    if (U.fx.y > 0.5) {                                                         // emission mask: glow only where it is dense / hot / burning
      float m = U.fx.y < 1.5 ? s.x * 2.0 : (U.fx.y < 2.5 ? s.y : s.w * 1.5);
      emit *= mix(1.0, clamp(m, 0.0, 1.0), U.fx.z);
    }
    if (U.misc.w > 4.5) {                                                       // data passes for sprites
      float e = (s.w * s.w + 0.15 * s.y * s.y) * sv;
      dat += vec4(T * a, T * e, T * a * clamp(s.y, 0.0, 1.0), 0.0);
      if (T * (1.0 - a) < 0.5 && hitP.x < -0.5) hitP = P;                       // the surface: where it turns half opaque
    }
    col += T * smoke;
    glow += T * emit;
    T *= (1.0 - a) * (1.0 - af);
    t += st;
  }
  if (U.misc.w > 4.5 && U.misc.w < 5.5) { FragColor = vec4(dat.x, 1.0 - exp(-dat.y), dat.z / max(dat.x, 1e-4), 1.0); return; }
  if (U.misc.w > 5.5 && U.misc.w < 6.5) { FragColor = vec4(hitP, hitP.x < -0.5 ? 0.0 : 1.0); return; }
  if (U.misc.w > 6.5) {                                                         // density gradient at the surface (box space)
    vec3 d = 1.5 / N.xyz, g = vec3(0.0);
    if (hitP.x > -0.5) g = vec3(texture(scal, hitP + vec3(d.x, 0, 0)).x - texture(scal, hitP - vec3(d.x, 0, 0)).x,
                                texture(scal, hitP + vec3(0, d.y, 0)).x - texture(scal, hitP - vec3(0, d.y, 0)).x,
                                texture(scal, hitP + vec3(0, 0, d.z)).x - texture(scal, hitP - vec3(0, 0, d.z)).x);
    FragColor = vec4(g, hitP.x < -0.5 ? 0.0 : 1.0); return;
  }
  // soft tone curve on the brightest channel: bright flames keep their colour; lgt.x (White Core) blends in the
  // per-channel curve, which turns the brightest parts white
  float gm = max(glow.r, max(glow.g, glow.b));
  glow = mix(glow * ((1.0 - exp(-gm)) / max(gm, 1e-5)), 1.0 - exp(-glow), lgt.x);
  if (U.misc.w > 0.5 && U.misc.w < 1.5) { FragColor = vec4(mv.xy / max(mv.z, 1e-5), 0.0, 1.0 - T); return; }
  FragColor = vec4(col + glow, 1.0 - T);
}"""


def _make_compute(name, spec, fmts=None, blocks=False):
    """fmts: the image formats to compile for (one per image; None = as declared). blocks: run on a list of blocks"""
    info = gpu.types.GPUShaderCreateInfo()
    b = BLOCKED[name] if blocks else 0
    info.local_group_size(*((b, b, b) if blocks else spec.get("group", (GROUP, GROUP, GROUP))))
    slot = 0
    for nm, kind in spec.get("samplers", []):
        info.sampler(slot, kind, nm)
        slot += 1
    for i, img in enumerate(spec.get("images", [])):
        nm, fmt, q = img[:3]
        if fmts is not None:
            fmt = fmts[i]
        if slot > 7:                                    # Blender has 8 image slots and does not check: a higher one overwrites its memory
            raise ValueError(f"shader {name}: image {nm} in slot {slot}, the last one is 7")
        info.image(slot, fmt, img[3] if len(img) > 3 else "FLOAT_3D", nm, qualifiers=set(q.split("|")))
        slot += 1
    if blocks:                                          # (last: the images keep their slots)
        info.sampler(slot, "FLOAT_2D", "blk")
    for typ, nm in spec.get("consts", []):
        info.push_constant(typ, nm)
    if "ubo" in spec:                                   # (struct source, struct name, variable name)
        info.typedef_source(spec["ubo"][0])
        info.uniform_buf(0, spec["ubo"][1], spec["ubo"][2])
    info.compute_source((CELL_BLOCKS % b if blocks else CELL) + COMMON + spec["src"])
    return gpu.shader.create_from_info(info)


_SHADER_CACHE = {}
_VARIANTS = {}


def shader_for(name, fmts, blocks=False):
    """The compute shader `name` for images of these formats (a 16 bit grid needs its own variant: the image format of a shader
    must match the texture)"""
    if not blocks and tuple(img[1] for img in SHADERS[name].get("images", [])) == fmts:
        return shaders()[name]
    key = (name, fmts, blocks)
    if key not in _VARIANTS:
        _VARIANTS[key] = _make_compute(name, SHADERS[name], fmts, blocks)
    return _VARIANTS[key]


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
        info.sampler(2, "FLOAT_3D", "lit")
        info.sampler(3, "FLOAT_2D", "ramps")
        info.sampler(4, "FLOAT_3D", "shad")
        info.sampler(5, "FLOAT_3D", "dye")
        info.sampler(6, "FLOAT_3D", "velt")
        info.typedef_source(LIGHTS_STRUCT + VIEW_STRUCT)
        info.uniform_buf(0, "TFLights", "U")
        info.uniform_buf(1, "TFView", "V")
        info.push_constant("MAT4", "mvp")
        info.push_constant("MAT4", "imvp")
        info.vertex_source(DRAW_VERT)
        # the shader text uses the short names: they live in the view buffer
        info.fragment_source(re.sub(r"(?<![.\w])(%s)\b" % "|".join(VIEW_FIELDS), r"V.\1", DRAW_FRAG))
        _SHADER_CACHE["draw"] = gpu.shader.create_from_info(info)
        iface = gpu.types.GPUStageInterfaceInfo("tf_part_iface")
        iface.smooth("FLOAT", "heat")
        info = gpu.types.GPUShaderCreateInfo()
        info.vertex_in(0, "FLOAT", "pid")
        info.vertex_in(1, "FLOAT", "end")
        info.vertex_out(iface)
        info.fragment_out(0, "VEC4", "FragColor")
        info.sampler(0, "FLOAT_2D", "ppos")
        info.sampler(1, "FLOAT_2D", "pvel")
        info.sampler(2, "FLOAT_2D", "depth")
        info.push_constant("MAT4", "mvp")
        info.push_constant("VEC4", "N")
        info.push_constant("VEC4", "vp")
        info.push_constant("VEC4", "look")
        info.push_constant("VEC4", "col0")     # start colour, w: colour over life on
        info.push_constant("VEC4", "col1")     # end colour, w: dots
        info.push_constant("VEC4", "psz")      # pixels per metre at 1 m, render size (m), size random, size at end
        info.vertex_source(PART_VERT)
        info.fragment_source(PART_FRAG)
        _SHADER_CACHE["part"] = gpu.shader.create_from_info(info)
    return _SHADER_CACHE
