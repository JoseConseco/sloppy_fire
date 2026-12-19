"""Live GPU fire: a smoke / fire solver on Blender's own GPU compute shaders, drawn live in the viewport.

Grid (voxel units, velocity in voxels per second), one step:
  emit (splat emitter surface points into a mask) -> advect velocity -> advect scalars + combustion
  -> curl -> forces (buoyancy, vorticity confinement, emitter push) -> divergence -> Jacobi pressure -> project
Scalars are packed in one RGBA32F texture: x = smoke density, y = temperature, z = fuel, w = flame.
Everything stays on the GPU; the viewport ray-marches the scalar texture inside the domain box.
"""


import math
import os
import re
import tempfile
import time

import blf
import bpy
import bpy.utils.previews
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

LIVE_TAG = "turbo_fire_live"  # custom property on a live domain object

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

SIMS = {}  # domain object name -> LiveSim
_DRAW_HANDLE = None
GROUP = 4  # local group size (4x4x4)
PCOUNT = 128 * 128  # sparks / embers per fire
DEPTH_ZERO_TO_ONE = 0.0  # 1.0 if the depth buffer is already in NDC z (0..1), 0.0 for OpenGL style (-1..1 mapped to 0..1)

# ---------------------------------------------------------------- shaders
COMMON = """
ivec3 cell() { return ivec3(gl_GlobalInvocationID); }
bool outside(ivec3 c, vec3 n) { return any(greaterThanEqual(c, ivec3(n))) || any(lessThan(c, ivec3(0))); }
float hash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x) {
  vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
}
"""

SHADERS = {
    # mask <- 0
    "clear": dict(
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N")],
        src="void main(){ ivec3 c = cell(); if (outside(c, N)) return; imageStore(dst, c, vec4(0.0)); }",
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
        consts=[("VEC3", "N"), ("FLOAT", "dt")],
        ubo=(FORCES_STRUCT, "TFForces", "F"),
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  vec3 p = vec3(c) + 0.5;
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
    # Solid Emitters: fuel comes from the layer of cells just outside the solid inside of the emitters
    "shell": dict(
        samplers=[("solid", "FLOAT_3D"), ("inner", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N")],
        src="""
float S(ivec3 c) { return texelFetch(inner, clamp(c, ivec3(0), ivec3(N) - 1), 0).r; }
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  float e = 0.0;
  if (texelFetch(solid, c, 0).r < 0.5)
    e = max(max(max(S(c + ivec3(1,0,0)), S(c - ivec3(1,0,0))), max(S(c + ivec3(0,1,0)), S(c - ivec3(0,1,0)))),
            max(S(c + ivec3(0,0,1)), S(c - ivec3(0,0,1))));
  imageStore(dst, c, vec4(e));
}""",
    ),
    # Solid Emitters with attributes: the emitter values (and velocities) move from the surface cells, now solid, to the
    # layer of cells just outside
    "shell4": dict(
        samplers=[("solid", "FLOAT_3D"), ("inner", "FLOAT_3D"), ("src", "FLOAT_3D"), ("srcv", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE"), ("dstv", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N")],
        src="""
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  vec4 a = vec4(0.0), v = vec4(0.0);
  if (texelFetch(solid, c, 0).r < 0.5)
    for (int i = 0; i < 6; i++) {
      ivec3 q = clamp(c + ivec3(i == 0, i == 2, i == 4) - ivec3(i == 1, i == 3, i == 5), ivec3(0), ivec3(N) - 1);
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
        consts=[("VEC3", "N"), ("INT", "count"), ("INT", "width")],
        src="""
void main(){
  int i = int(gl_GlobalInvocationID.x);
  if (i >= count) return;
  ivec2 t = ivec2(i % width, i / width);
  vec3 p = texelFetch(pts, t, 0).xyz;
  vec4 a = texelFetch(pat, t, 0), v = texelFetch(pvel, t, 0);
  ivec3 b = ivec3(floor(p - 0.5));
  for (int z = 0; z < 2; z++) for (int y = 0; y < 2; y++) for (int x = 0; x < 2; x++) {
    ivec3 c = b + ivec3(x, y, z);
    if (!outside(c, N)) { imageStore(dst, c, vec4(a.rgb, 1.0)); if (v.w > 0.0) imageStore(dstv, c, v); }
  }
}""",
        group=(64, 1, 1),
    ),
    # semi-Lagrangian advection of velocity, with damping and closed walls
    "advect_vel": dict(
        samplers=[("vel", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "dt"), ("FLOAT", "damp"), ("VEC3", "amb")],
        src="""
// amb = the wind (voxels per second): air coming in from outside moves with it
void main(){
  ivec3 c = cell(); if (outside(c, N)) return;
  vec3 p = vec3(c) + 0.5;
  vec3 v = texture(vel, p / N).xyz;
  vec3 q = p - dt * v;
  vec3 nv = texture(vel, q / N).xyz * damp;
  if (any(lessThan(q.xy, vec2(0.0))) || any(greaterThan(q.xy, N.xy)) || q.z > N.z) nv = amb;   // air from outside (sides, top): still, or the wind
  // sponge at the side walls: pulls the flow back to the wind, so sideways drift can not build up over minutes
  // only flow coming IN is damped: smoke and jets must be able to leave through the walls
  vec2 keep = vec2(mix(0.85, 1.0, smoothstep(0.0, 4.0, p.x <  N.x * 0.5 ? p.x : N.x - p.x)),
                   mix(0.85, 1.0, smoothstep(0.0, 4.0, p.y <  N.y * 0.5 ? p.y : N.y - p.y)));
  vec2 outward = vec2(p.x < N.x * 0.5 ? -1.0 : 1.0, p.y < N.y * 0.5 ? -1.0 : 1.0);
  vec2 rel = nv.xy - amb.xy;
  keep = mix(keep, vec2(1.0), step(0.0, rel * outward));      // leaving: untouched
  nv.xy = amb.xy + rel * keep;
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
        samplers=[("vel", "FLOAT_3D"), ("scal", "FLOAT_3D"), ("mask", "FLOAT_3D"), ("hat", "FLOAT_3D"), ("solid", "FLOAT_3D"),
                  ("trail", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "dt"), ("VEC4", "emit"), ("VEC4", "burn"), ("FLOAT", "sharp"), ("VEC4", "trl"), ("FLOAT", "revert"), ("FLOAT", "diss"),
                ("FLOAT", "fl_life"), ("FLOAT", "attr"), ("VEC4", "enoise")],
        src="""
// emit = (fuel amount, emit temperature, smoke amount at emitter, time); enoise = (amount, size, speed, 0)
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
        samplers=[("vel", "FLOAT_3D"), ("scal", "FLOAT_3D"), ("crl", "FLOAT_3D"), ("mask", "FLOAT_3D"), ("emv", "FLOAT_3D")],
        images=[("dst", "RGBA32F", "WRITE")],
        consts=[("VEC3", "N"), ("FLOAT", "dt"), ("VEC4", "frc"), ("VEC4", "wind"), ("VEC4", "turb"), ("VEC4", "jet"), ("FLOAT", "attr"),
                ("VEC4", "shred"), ("FLOAT", "push")],
        src="""
// frc = (buoyancy, smoke weight, vorticity, flame vorticity); shred = (strength, from heat, heat range, size in voxels)
// wind = (wind xyz in voxels/s, pull per second); turb = (strength, size in voxels, time, unused); jet = (velocity xyz, on)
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
  float m = attr > 0.5 ? texelFetch(mask, c, 0).a : texelFetch(mask, c, 0).r;
  // turbulence: an animated noise force, only where there is gas to move
  vec3 tp = vec3(c) / max(turb.y, 1.0) + vec3(0.0, 0.0, -turb.z * 0.7);
  vec3 tn = vec3(noise(tp), noise(tp + 31.7), noise(tp + 71.3)) * 2.0 - 1.0;
  vec3 tf = tn * turb.x * clamp(s.x + s.y, 0.0, 1.0);
  if (shred.x > 0.0) {                                // shredding: fast, small noise in the hot gas only: tears flames into tongues
    float hm = smoothstep(shred.y, shred.y + max(shred.z, 1e-3), s.y);
    vec3 sp = vec3(c) / max(shred.w, 0.5) + vec3(0.0, 0.0, -turb.z * 3.0);
    tf += (vec3(noise(sp), noise(sp + 13.1), noise(sp + 47.9)) * 2.0 - 1.0) * shred.x * hm;
  }
  v += dt * (vec3(0.0, 0.0, up) + conf + tf);
  v.xy += (wind.xy - v.xy) * min(1.0, wind.w * dt);  // the wind slowly takes the gas along
  // jet: the fuel stream carries the jet's momentum, so the flow is pulled to the jet velocity wherever fuel is
  if (jet.w > 0.5) v = mix(v, jet.xyz, max(m, clamp(s.z * 1.5, 0.0, 1.0) * min(1.0, 6.0 * dt)));
  else if (m > 0.0 && frc.x > 0.0) v.z = max(v.z, m * frc.x * push);   // fuel leaves the emitter upwards (only there: heavy smoke must fall)
  if (attr > 0.5) {                                   // tf_velocity: the gas leaves these emitter points with their own velocity
    vec4 ev = texelFetch(emv, c, 0);
    if (ev.w > 0.0) v = ev.xyz;
  }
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
    # the same without colliders (most fires): no reads of the solid grid
    "jacobi_open": dict(
        samplers=[("prs", "FLOAT_3D"), ("div", "FLOAT_3D")],
        images=[("dst", "R32F", "WRITE")],
        consts=[("VEC3", "N")],
        src="""
float P(ivec3 c, float pc) {
  if (c.z < 0) return pc;
  if (outside(c, N)) return 0.0;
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
    # lighting at half resolution (soft, 8x cheaper). shad: light reaching the voxel from each of up to 4 lamps,
    # exp(-smoke towards the lamp), like Blender's own smoke display; dst.g: inner glow = heat around the voxel.
    # l0..l3: a lamp position in voxels (w = 1: Point / Spot / Area) or a unit direction towards it (w = 2: Sun), w = 0: none;
    # k.x: smoke density x shadow strength; gl: glow on, glow radius (voxels), glow detail, shadow on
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
  imageStore(dst, c, vec4(1.0, glow, 0.0, 0.0));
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
  vec4 disp;       // x: pixelate (pixels per block, 0 off), y: ray quality (steps per voxel / 1.67)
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
  vec4 flm;        // x: flame colour from (0 flame, 1 temperature), y: flame opacity per voxel
  vec4 dorg;       // xy: where the depth texture starts in the viewport (it covers only the fire's part of the screen)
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
// edge fade: the smoke and fire thin out towards the sides and the top of the box (not the floor)
float edge(vec3 p) {
  if (U.misc.y <= 0.0) return 1.0;
  float d = min(min(min(p.x, 1.0 - p.x), min(p.y, 1.0 - p.y)), 1.0 - p.z);
  return smoothstep(0.0, U.misc.y, d);
}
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
    if (U.fx.x > 0.0) sigma *= pow(s.x / (s.x + 0.15), U.fx.x * 3.0);           // density contrast: thin smoke fades, crisp surfaces
    float a = 1.0 - exp(-sigma * sv);
    vec3 P = ro + rd * t;
    vec4 L = texture(lit, P);
    vec3 sh = vec3(smk.a) + lamps(P, texture(shad, P));                         // ambient + the lamps, shadowed by the smoke
    if (lgt.y > 0.5) sh = floor(sh * lgt.y + 0.5) / lgt.y;                      // toon: a few flat bands
    sh *= look.w;                                                               // light intensity
    vec3 base = smk.rgb;
    if (rmp.z > 0.5) base = texture(ramps, vec2(clamp(rmp.z < 1.5 ? s.y : s.x, 0.0, 1.0), 0.75)).rgb;
    if (U.misc.z > 0.5) {                                                       // coloured smoke from the emitters
      vec4 dy = texture(dye, P);
      base = mix(base, dy.rgb / max(dy.a, 1e-4), clamp(dy.a, 0.0, 1.0));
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
    vec3 fc = fire(f);
    if (rmp.w > 0.5) {
      vec4 rc = texture(ramps, vec2(clamp((f - rmp.x) / max(rmp.y - rmp.x, 1e-3), 0.0, 1.0), 0.25));
      fc = rc.rgb * rc.a * 1.6;
    }
    // temperature mode: flames glow and hide what is behind them (you see the front tongues, not all of them added up)
    float af = flm.x > 0.5 ? 1.0 - exp(-s.w * flm.y * sv) : 0.0;
    vec3 emit = flm.x > 0.5 ? fc * af * look.x * 2.0 : fc * (s.w * s.w + 0.15 * s.y * s.y) * look.x * sv;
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


def _make_compute(name, spec):
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(*spec.get("group", (GROUP, GROUP, GROUP)))
    slot = 0
    for nm, kind in spec.get("samplers", []):
        info.sampler(slot, kind, nm)
        slot += 1
    for img in spec.get("images", []):
        nm, fmt, q = img[:3]
        info.image(slot, fmt, img[3] if len(img) > 3 else "FLOAT_3D", nm, qualifiers=set(q.split("|")))
        slot += 1
    for typ, nm in spec.get("consts", []):
        info.push_constant(typ, nm)
    if "ubo" in spec:                                   # (struct source, struct name, variable name)
        info.typedef_source(spec["ubo"][0])
        info.uniform_buf(0, spec["ubo"][1], spec["ubo"][2])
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


# ---------------------------------------------------------------- simulation
# named attributes an emitter mesh can carry, e.g. made with Geometry Nodes (Store Named Attribute). Read per emitter point:
# tf_fuel, tf_smoke, tf_heat multiply the emission (1 = as the settings say, 0 = none); tf_velocity: the speed and direction
# the gas leaves that point with (metres per second, the object's axes); tf_color: the colour of the smoke it gives off;
# tf_particles: how many sparks / embers the point gives off (1 = the panel's rate, 0 = none: bursts at a given time, only some parts)
# tf_particle_velocity: the speed and direction sparks / embers start with (m/s, object axes); tf_particle_life: x their Life
GN_ATTRS = ("tf_fuel", "tf_smoke", "tf_heat", "tf_velocity", "tf_color", "tf_particles", "tf_particle_velocity", "tf_particle_life")
_ATTR_KEY = {"FLOAT": "value", "INT": "value", "INT8": "value", "BOOLEAN": "value", "FLOAT_VECTOR": "vector", "FLOAT2": "vector",
             "FLOAT_COLOR": "color", "BYTE_COLOR": "color"}


def _corner_values(me, name, idx, loops, polys):
    """(ntri, 3, 4) values of the named attribute at the triangle corners (missing components 0), or None"""
    a = me.attributes.get(name)
    if a is None or a.domain not in ("POINT", "CORNER", "FACE") or a.data_type not in _ATTR_KEY or len(a.data) == 0:
        return None
    key = _ATTR_KEY[a.data_type]
    width = {"value": 1, "color": 4}.get(key, 2 if a.data_type == "FLOAT2" else 3)
    dtype = bool if a.data_type == "BOOLEAN" else np.int32 if a.data_type in ("INT", "INT8") else np.float32
    raw = np.empty(len(a.data) * width, dtype)
    a.data.foreach_get(key, raw)
    vals = np.zeros((len(a.data), 4), np.float32)
    vals[:, :width] = raw.reshape(-1, width)
    if a.domain == "POINT":
        return vals[idx]
    if loops is None:                                      # edges / points: only point attributes
        return None
    if a.domain == "CORNER":
        return vals[loops]
    return np.repeat(vals[polys][:, None, :], 3, axis=1)


EMITTER_TYPES = ("MESH", "CURVE", "FONT", "SURFACE", "POINTCLOUD")   # objects that can burn: meshes, curves, text, surfaces, point clouds


def _mesh_key(me):
    if isinstance(me, bpy.types.PointCloud):
        return (len(me.points),)
    return (len(me.vertices), len(me.loops), len(me.polygons), len(me.edges))


def _eval_tris(o, deps, attrs=False, topo=False):
    """(ntri, 3, 3) triangles of the evaluated mesh (modifiers, shape keys, armature), in the object's local space.
    attrs: returns (triangles, {name: (ntri, 3, 4)} of the GN_ATTRS the mesh has, topology), topology = with topo,
    (mesh key, vertex, loop, polygon index of each triangle corner) for _read_points, else None"""
    ev = o.evaluated_get(deps)
    if ev.type == "POINTCLOUD":                            # points: each one a "triangle" (a, a, a)
        pc = ev.data
        co = np.empty(len(pc.points) * 3, np.float32)
        pc.attributes["position"].data.foreach_get("vector", co)
        idx = np.repeat(np.arange(len(pc.points), dtype=np.int32)[:, None], 3, axis=1)
        tl = co.reshape(-1, 3)[idx]
        if not attrs:
            return tl
        att = {n: v for n in GN_ATTRS if (v := _corner_values(pc, n, idx, None, None)) is not None}
        return tl, att, (_mesh_key(pc), idx, None, None) if topo else None
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        nt = len(me.loop_triangles)
        idx = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", idx)
        idx = idx.reshape(-1, 3)
        if nt == 0 and len(me.vertices):                   # no faces: a curve, edges, loose vertices -> (a, b, b) / (a, a, a)
            ne = len(me.edges)
            if ne:
                ev_ = np.empty(ne * 2, np.int32)
                me.edges.foreach_get("vertices", ev_)
                ev_ = ev_.reshape(-1, 2)
                idx = np.stack([ev_[:, 0], ev_[:, 1], ev_[:, 1]], axis=1)
            else:
                idx = np.repeat(np.arange(len(me.vertices), dtype=np.int32)[:, None], 3, axis=1)
            tl = co.reshape(-1, 3)[idx]
            if not attrs:
                return tl
            att = {n: v for n in GN_ATTRS if (v := _corner_values(me, n, idx, None, None)) is not None}
            return tl, att, (_mesh_key(me), idx, None, None) if topo else None
        tl = co.reshape(-1, 3)[idx]
        if not attrs:
            return tl
        att, tp = {}, None
        has = any(me.attributes.get(n) is not None for n in GN_ATTRS)
        if has or (topo and nt):
            loops = np.empty(nt * 3, np.int32)
            me.loop_triangles.foreach_get("loops", loops)
            loops = loops.reshape(-1, 3)
            polys = np.empty(nt, np.int32)
            me.loop_triangles.foreach_get("polygon_index", polys)
            if topo:
                tp = (_mesh_key(me), idx, loops, polys)
            for n in GN_ATTRS if has else ():
                v = _corner_values(me, n, idx, loops, polys)
                if v is not None:
                    att[n] = v
        return tl, att, tp
    finally:
        ev.to_mesh_clear()


def _read_points(o, deps, cache, u, v):
    """Fast path for a deforming emitter whose topology did not change: only the vertex positions and the attributes
    at the sampled triangles' corners (cache = (mesh key, vertex, loop, polygon index of those corners)).
    Returns (points (n, 3), {name: (n, 3, 4)}) or None when the mesh changed (sample it again)"""
    ev = o.evaluated_get(deps)
    if ev.type not in ("MESH", "POINTCLOUD") or cache is None:
        return None
    me = ev.data
    key, vi, li, pi = cache
    if _mesh_key(me) != key:
        return None
    if ev.type == "POINTCLOUD":
        co = np.empty(len(me.points) * 3, np.float32)
        me.attributes["position"].data.foreach_get("vector", co)
    else:
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
    t = co.reshape(-1, 3)[vi]
    pts = t[:, 0] + (t[:, 1] - t[:, 0]) * u[:, None] + (t[:, 2] - t[:, 0]) * v[:, None]
    att = {}
    for n in GN_ATTRS:
        a = _corner_values(me, n, vi, li, pi)
        if a is not None:
            att[n] = a
    return pts, att


def _point_attrs(att, tri, u, v):
    """Per point: (fuel, smoke, heat, particles), (velocity xyz, has), (colour rgb, has), (particle velocity xyz, has),
    (particle life x, 0, 0, 0) from the attributes of its triangle"""
    n = len(tri)
    pat, pvel, pcol, ppv = np.ones((n, 4), np.float32), np.zeros((n, 4), np.float32), np.zeros((n, 4), np.float32), np.zeros((n, 4), np.float32)
    plife = np.zeros((n, 4), np.float32)
    plife[:, 0] = 1.0
    if n == 0:
        return pat, pvel, pcol, ppv, plife
    if "tf_particle_velocity" in att:
        ppv[:, :3], ppv[:, 3] = _bary(att["tf_particle_velocity"], tri, u, v)[:, :3], 1.0
    if "tf_particle_life" in att:
        plife[:, 0] = np.maximum(_bary(att["tf_particle_life"], tri, u, v)[:, 0], 0.0)
    for i, name in enumerate(("tf_fuel", "tf_smoke", "tf_heat", "tf_particles")):
        if name in att:
            pat[:, i] = np.maximum(_bary(att[name], tri, u, v)[:, 0], 0.0)
    if "tf_velocity" in att:
        pvel[:, :3], pvel[:, 3] = _bary(att["tf_velocity"], tri, u, v)[:, :3], 1.0
    if "tf_color" in att:
        pcol[:, :3], pcol[:, 3] = _bary(att["tf_color"], tri, u, v)[:, :3], 1.0
    return pat, pvel, pcol, ppv, plife


def _tri_area(tl, o, voxel=None):
    """Sampling weight of each triangle: its area. Edges (a, b, b) by length, points (a, a, a) the same each, as if they were
    a strip / patch one voxel wide (voxel: metres)"""
    tw = tl @ np.array(o.matrix_world.to_3x3(), np.float32).T          # world size counts, not local
    area = 0.5 * np.linalg.norm(np.cross(tw[:, 1] - tw[:, 0], tw[:, 2] - tw[:, 0]), axis=1)
    if voxel is not None and len(area) and not area.any():
        ln = np.linalg.norm(tw[:, 1] - tw[:, 0], axis=1)
        area = np.where(ln > 0.0, ln * voxel * 0.5, voxel * voxel * 0.5).astype(np.float32)
    return area


def _sample_tris(area, count, rng, tl=None):
    """count area-weighted random (triangle, u, v). tl: edges given as (a, b, b) get points spread evenly along them"""
    tri = rng.choice(len(area), size=count, p=area / area.sum())
    u, v = rng.random((2, count)).astype(np.float32)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    if tl is not None and len(tl) and not (np.abs(tl[:, 2] - tl[:, 1]) > 0).any():   # edges: u + v -> even along a..b
        u, v = (u + v) ** 2, np.zeros_like(v)
    return tri, u, v


def _bary(tl, tri, u, v):
    t = tl[tri]
    return t[:, 0] + (t[:, 1] - t[:, 0]) * u[:, None] + (t[:, 2] - t[:, 0]) * v[:, None]


def _deforms(o):
    """Can the object's shape change over time (modifiers: armature, geometry nodes..., or shape keys)?"""
    return bool(o.modifiers) or getattr(getattr(o, "data", None), "shape_keys", None) is not None


def _corners(tp, tri):
    """(mesh key, vertex, loop, polygon index) of the corners of the sampled triangles only"""
    if tp is None or len(tri) == 0:
        return None
    key, idx, loops, polys = tp
    return key, idx[tri], loops[tri], polys[tri]


class _Surface:
    """Random points on the surfaces of some objects, kept as (triangle, u, v), so a deforming mesh can move them along"""

    def __init__(self, objs, voxel, seed=1):
        self.rng = np.random.default_rng(seed)
        self.voxel = voxel
        deps = bpy.context.evaluated_depsgraph_get()
        per, atts = [], []
        tops = []
        for o in objs:
            tl, att, tp = _eval_tris(o, deps, attrs=True, topo=_deforms(o))
            per.append((tl, _tri_area(tl, o, voxel)))
            atts.append(att)
            tops.append(tp)
        total = sum(float(a.sum()) for _tl, a in per)
        count = int(np.clip(total / (voxel * voxel) * 6, 4000, 600000)) if total > 0 else 0   # ~6 points per voxel patch
        pts, own, self.tri, self.u, self.v, self.ntri, pa = [], [], [], [], [], [], []
        self.has_attr = [bool(att) for att in atts]
        self.attr_names = [sorted(att) for att in atts]          # shown in the Emitters box
        for k, (tl, a) in enumerate(per):
            n = int(round(count * float(a.sum()) / total)) if total > 0 else 0
            if n == 0 or len(tl) == 0:
                tri = np.zeros(0, int)
                u = v = np.zeros(0, np.float32)
            else:
                tri, u, v = _sample_tris(a, n, self.rng, tl)
            pts.append(_bary(tl, tri, u, v) if len(tri) else np.zeros((0, 3), np.float32))
            pa.append(_point_attrs(atts[k], tri, u, v))
            own.append(np.full(len(tri), k))
            self.tri.append(tri)
            self.u.append(u)
            self.v.append(v)
            self.ntri.append(len(tl))
        self.cache = [_corners(tp, tri) for tp, tri in zip(tops, self.tri)]
        self.points = np.concatenate(pts).astype(np.float32) if pts else np.zeros((0, 3), np.float32)
        self.owner = np.concatenate(own) if own else np.zeros(0, int)
        self.pat, self.pvel, self.pcol, self.ppv, self.plife = ((np.concatenate([x[j] for x in pa]) if pa else np.zeros((0, 4), np.float32))
                                                                for j in range(5))
        self.stamps = {}

    @property
    def any_attr(self):
        return any(self.has_attr)

    def refresh(self, names, points):
        """Move the points of deforming objects to their current shape. points: the array the surface points start
        (the first len(self.owner) rows), changed in place"""
        deps = None
        for k, name in enumerate(names):
            o = bpy.data.objects.get(name)
            if o is None or not _deforms(o) or len(self.tri[k]) == 0:
                continue
            stamp = (bpy.context.scene.frame_current, _GEOM_STAMP.get(name, 0))
            if self.stamps.get(name) == stamp:
                continue
            self.stamps[name] = stamp
            deps = deps or bpy.context.evaluated_depsgraph_get()
            rows = np.flatnonzero(self.owner == k)
            fast = _read_points(o, deps, self.cache[k], self.u[k], self.v[k])
            if fast is not None:                              # same topology: only what the points sit on
                points[rows], att = fast
                tri = np.arange(len(rows))
            else:
                tl, att, tp = _eval_tris(o, deps, attrs=True, topo=True)
                if len(tl) == 0:
                    continue
                if len(tl) != self.ntri[k]:                   # the topology changed: sample again
                    self.tri[k], self.u[k], self.v[k] = _sample_tris(_tri_area(tl, o, self.voxel), len(self.tri[k]), self.rng, tl)
                    self.ntri[k] = len(tl)
                self.cache[k] = _corners(tp, self.tri[k])
                points[rows] = _bary(tl, self.tri[k], self.u[k], self.v[k])
                tri = self.tri[k]
            self.has_attr[k] = bool(att)                      # attributes can come and go (a node tree being edited)
            self.attr_names[k] = sorted(att)
            self.pat[rows], self.pvel[rows], self.pcol[rows], self.ppv[rows], self.plife[rows] = _point_attrs(att, tri, self.u[k], self.v[k])


_GEOM_STAMP = {}   # object name -> count of geometry updates seen (edits, posing an armature)
_BOX_EDIT_T = [0.0]   # when a live domain's geometry last changed: the grid is rebuilt once dragging stops
_BOX_GIZMO_USED = [False]   # the box handles moved a side: one undo step when the drag ends


@bpy.app.handlers.persistent
def _geom_update(scene, depsgraph):
    for u in depsgraph.updates:
        if u.is_updated_geometry and isinstance(u.id, bpy.types.Object):
            _GEOM_STAMP[u.id.name] = _GEOM_STAMP.get(u.id.name, 0) + 1
            if u.id.name in SIMS:
                _BOX_EDIT_T[0] = time.monotonic()
                if not bpy.app.timers.is_registered(_box_check):
                    bpy.app.timers.register(_box_check, first_interval=0.05)


def _box_key(domain):
    return tuple(round(v, 5) for c in domain.bound_box for v in c)


def _box_check():
    """The user edited a live domain's box (Edit Mode, the box gizmo): rebuild the grid for the new box and keep that box from now on"""
    if time.monotonic() - _BOX_EDIT_T[0] < 0.25:                 # still dragging: wait (a new grid on every mouse move is slow)
        return 0.1
    try:
        s = bpy.context.scene.turbo_fire
        for name, sim in list(SIMS.items()):
            dom = bpy.data.objects.get(name)
            if dom is None or dom.mode == "EDIT" or isinstance(sim, _BakedView):
                continue
            if getattr(sim, "box_key", None) not in (None, _box_key(dom)):
                dom[LIVE_TAG + "_manual_box"] = True
                new_sim(dom, s)
                _ensure_draw_handler()
                _redraw()
        if _BOX_GIZMO_USED[0]:                                       # a handle drag ended: make it undoable
            _BOX_GIZMO_USED[0] = False
            win = bpy.context.window_manager.windows[0] if bpy.context.window_manager.windows else None
            if win:
                with bpy.context.temp_override(window=win):
                    bpy.ops.ed.undo_push(message="Move Fire Box Side")
    except Exception as e:                                       # never let a timer raise
        print("Turbo Fire box check:", e)
    return None


def _volume_points(objs, voxel, seed=3):
    """Random points inside closed meshes (local space): ~2 per voxel, inside = the nearest surface faces away"""
    from mathutils.bvhtree import BVHTree

    rng = np.random.default_rng(seed)
    deps = bpy.context.evaluated_depsgraph_get()
    pts, owners = [], []
    for k, o in enumerate(objs):
        ev = o.evaluated_get(deps)
        try:
            bvh = BVHTree.FromObject(ev, deps)
        except (TypeError, ValueError, RuntimeError):         # point clouds and the like: no inside
            continue
        bb = np.array([list(c) for c in o.bound_box], np.float32)
        lo, hi = bb.min(0), bb.max(0)
        size_w = (hi - lo) * np.array(o.matrix_world.to_scale(), np.float32)
        count = int(np.clip(np.prod(np.maximum(size_w, voxel)) / voxel ** 3 * 2, 500, 150000 // max(1, len(objs))))
        cand = lo + rng.random((count, 3), dtype=np.float32) * (hi - lo)
        keep = []
        for q in cand:
            hit = bvh.find_nearest(Vector(q))
            if hit[0] is not None and (Vector(q) - hit[0]).dot(hit[1]) < 0.0:
                keep.append(q)
        if keep:
            pts.append(np.array(keep, np.float32))
            owners.append(np.full(len(keep), k))
    if not pts:
        return np.zeros((0, 3), np.float32), np.zeros(0, int)
    return np.concatenate(pts), np.concatenate(owners)


_EMIT_DEFAULT = (1.0, 1.0, 1.0, 1.0)


def _emit_mods(names, frame):
    """(len(names), 4) multipliers of (fuel, smoke, heat, particles) from each emitter's own settings (all 0 outside its
    frames), or None while every emitter is at the defaults: then the plain emitter path is used, as before"""
    rows, plain = [], True
    for n in names:
        e = getattr(bpy.data.objects.get(n), "turbo_fire_emitter", None)
        if e is None:
            rows.append(_EMIT_DEFAULT)
            continue
        m = (e.fuel, e.smoke, e.heat, e.particles)
        if e.use_frames:
            plain = False
            if not e.frame_start <= frame <= e.frame_end:
                m = (0.0, 0.0, 0.0, 0.0)
        plain = plain and m == _EMIT_DEFAULT
        rows.append(m)
    return None if plain else np.array(rows, np.float32).reshape(-1, 4)


class LiveSim:
    def __init__(self, domain, emitters, s, colliders=()):
        self.domain_name = domain.name
        self.emitter_names = [o.name for o in emitters]
        self.collider_names = [o.name for o in colliders]
        bb = [Vector(c) for c in domain.bound_box]
        self.bmin = Vector((min(c.x for c in bb), min(c.y for c in bb), min(c.z for c in bb)))
        self.bsize = Vector((max(c.x for c in bb), max(c.y for c in bb), max(c.z for c in bb))) - self.bmin
        self.box_key = _box_key(domain)
        longest = max(self.bsize)
        self.N = tuple(max(8, int(round(s.live_resolution * d / longest / GROUP)) * GROUP) for d in self.bsize)
        self.Nf = tuple(float(n) for n in self.N)
        vox = min(self.bsize[i] / self.N[i] for i in range(3)) * max(domain.matrix_world.to_scale())
        self.surf = _Surface(emitters, vox)
        self.points_local, self.points_owner = self.surf.points.copy(), self.surf.owner.copy()
        if s.live_emit_from == "VOLUME":                 # inside the mesh too
            vp, vo = _volume_points(emitters, vox)
            self.points_local = np.concatenate([self.points_local, vp])
            self.points_owner = np.concatenate([self.points_owner, vo])
        masks = _objs(domain, "masks")                   # objects that erase the smoke inside them
        self.mask_names = [o.name for o in masks]
        if masks:
            ms = _Surface(masks, vox, seed=6)
            vp, vo = _volume_points(masks, vox, seed=8)
            self.mpoints_local, self.mpoints_owner = np.concatenate([ms.points, vp]), np.concatenate([ms.owner, vo])
        self.solid_emit = bool(s.live_solid_emitter)
        if self.solid_emit:                              # Solid Emitters: the inside is a wall, fuel from just outside it
            vp, vo = _volume_points(emitters, vox, seed=4)
            self.spoints_local = np.concatenate([self.surf.points, vp])
            self.spoints_owner = np.concatenate([self.surf.owner, vo])
        self.attr_live = None                      # (fuel/smoke/heat/particles, velocity, colour) of the uploaded points, when emitters carry attributes
        self.spawn_rng = np.random.default_rng(5)
        self.csurf = _Surface(colliders, vox, seed=2) if colliders else None
        self.cpoints_local, self.cpoints_owner = (self.csurf.points, self.csurf.owner) if colliders else (None, None)
        self.tex = {}
        self.frame = 0
        self.time = 0.0
        self.light_key = None
        self.zact = 0                                    # Adaptive Height: layers of the box in use
        self.pcursor, self.pfrac = {}, {}          # per particle system: next index to spawn, fraction of a particle carried over
        self.shift = [0, 0, 0]                     # follow domain: voxels the box moved since the start
        self.follow_offset = None                  # follow domain: box position - emitters' centre, at the start
        self._alloc()

    def _alloc(self):
        n = self.N
        for k, fmt in (("vel", "RGBA32F"), ("vel2", "RGBA32F"), ("scal", "RGBA32F"), ("scal2", "RGBA32F"), ("hat", "RGBA32F"),
                       ("crl", "RGBA32F"), ("mask", "R32F"), ("solid", "R32F"), ("div", "R32F"), ("p", "R32F"), ("p2", "R32F"),
                       ("light", "RGBA32F"), ("shad", "RGBA32F")):
            t = gpu.types.GPUTexture(tuple((v + 1) // 2 for v in n) if k in ("light", "shad") else n, format=fmt)
            t.clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0) if fmt.startswith("RGBA") else (0.0,))
            t.filter_mode(True)
            self.tex[k] = t

    def _ensure_particles(self, slot=0):
        """-> texture names (positions, velocities) of particle system slot (0: the main one, 1-3: the extra ones)"""
        pp, pv = _pkeys(slot)
        if pp not in self.tex:
            for k in (pp, pv):
                t = gpu.types.GPUTexture((128, PCOUNT // 128), format="RGBA32F")
                t.clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0))
                self.tex[k] = t
        if "pimp" not in self.tex:                     # the hits of one step (all systems use it in turn); pimp3: a stand-in
            self.tex["pimp"] = gpu.types.GPUTexture((128, PCOUNT // 128), format="RGBA32F")
            self.tex["pimp3"] = gpu.types.GPUTexture((1, 1, 1), format="RGBA32F")
        return pp, pv

    def reset(self):
        for k, t in self.tex.items():
            t.clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0) if t.format.startswith("RGBA") else (0.0,))
        self.frame = 0
        self.time = 0.0
        self.light_key = None
        self.zact = 0

    def free(self):
        self.tex.clear()

    def _groups(self):
        return tuple((n + GROUP - 1) // GROUP for n in self.N)

    def _active_groups(self, s):
        """Adaptive Height: the groups of a simulation step. Only the layers of the box from the floor up to a margin above the
        highest fire or smoke are computed; the rest is still, empty air, and stays as it is. The height only grows (until a restart)"""
        g = self._groups()
        if not s.live_adaptive or s.live_follow or s.live_closed_top:
            self.zact = self.N[2]
            return g
        nz = self.N[2]
        if self.zact >= nz:                                # the whole box is in use: nothing to look for
            return g
        if self.zact == 0 or self.frame % 4 == 0:
            if "zprobe" not in self.tex:
                self.tex["zprobe"] = gpu.types.GPUTexture((nz, 1), format="R32F")
            gpu.compute.dispatch(self._run("zprobe", samplers=[("scal", "scal")], images=[("dst", "zprobe")], N=self.Nf), (nz + 63) // 64, 1, 1)
            full = np.nonzero(np.frombuffer(self.tex["zprobe"].read(), np.float32)[:nz] > 0.004)[0]
            top = int(full[-1]) + 1 if len(full) else 0
            pts = getattr(self, "pts_vox", None)
            if pts is not None and len(pts):               # the emitters are always inside
                top = max(top, int(pts[:, 2].max()) + 1)
            self.zact = max(self.zact, min(nz, top + max(12, int(nz * 0.15))))
        return g[0], g[1], (max(self.zact, 1) + GROUP - 1) // GROUP

    def _run(self, name, samplers=(), images=(), **consts):
        sh = shaders()[name]
        for nm, tex in samplers:
            sh.uniform_sampler(nm, self.tex[tex])
        for nm, tex in images:
            sh.image(nm, self.tex[tex])
        for nm, val in consts.items():
            if isinstance(val, int) or (isinstance(val, tuple) and isinstance(val[0], int)):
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
        mods = _emit_mods(names, bpy.context.scene.frame_current) if key == "pts" else None   # each emitter's own settings
        # nothing moved or deformed since the last upload (most substeps): keep the texture
        ck = (tuple(map(tuple, domain.matrix_world)), bpy.context.scene.frame_current,
              tuple((tuple(map(tuple, o.matrix_world)), _GEOM_STAMP.get(n, 0)) if (o := bpy.data.objects.get(n)) else None for n in names),
              None if mods is None else mods.tobytes())
        cache = self.__dict__.setdefault("_uploads", {})
        if key in self.tex and cache.get(key, (None,))[0] == ck:
            return cache[key][1]
        if key == "pts":
            self.surf.refresh(names, local)                  # deforming emitters: follow their shape
        elif key == "cpts" and self.csurf is not None:
            self.csurf.refresh(names, local)
        to_dom = domain.matrix_world.inverted()
        out, owners = [], []
        attr = key == "pts" and (self.surf.any_attr or mods is not None)
        if attr:                                             # volume points (after the surface ones) carry no attributes
            nv = len(local) - len(self.surf.owner)
            pat = np.concatenate([self.surf.pat, np.ones((nv, 4), np.float32)])
            pvel = np.concatenate([self.surf.pvel, np.zeros((nv, 4), np.float32)])
            pcol = np.concatenate([self.surf.pcol, np.zeros((nv, 4), np.float32)])
            ppv = np.concatenate([self.surf.ppv, np.zeros((nv, 4), np.float32)])
            plife = np.concatenate([self.surf.plife, np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), (nv, 1))])
            vs = np.array(self.voxel_size() * max(domain.matrix_world.to_scale()), np.float32)   # metres per voxel
            dq = domain.matrix_world.to_quaternion().inverted()
            a_out, v_out, c_out, pv_out, pl_out = [], [], [], [], []
        for i, name in enumerate(names):
            o = bpy.data.objects.get(name)
            if o is None:
                continue
            m = np.array(to_dom @ o.matrix_world, dtype=np.float32)
            sel = owner == i
            p = local[sel]
            p = p @ m[:3, :3].T + m[:3, 3]
            if mods is not None and not mods[i].any():   # off (all 0, or outside its frames): its points go outside the box
                p = np.tile(np.array(self.bmin - self.bsize, np.float32), (len(p), 1))
            out.append(p)
            owners.append(np.full(len(p), i))
            if attr:
                r = np.array((dq @ o.matrix_world.to_quaternion()).to_matrix(), np.float32)   # the object's axes -> the box's
                pv = pvel[sel].copy()
                pv[:, :3] = (pv[:, :3] @ r.T) / vs                                          # m/s -> voxels/s
                a_out.append(pat[sel] * mods[i] if mods is not None else pat[sel])   # Geometry Nodes x the panel
                v_out.append(pv)
                c_out.append(pcol[sel])
                qv = ppv[sel].copy()
                qv[:, :3] = (qv[:, :3] @ r.T) / vs
                pv_out.append(qv)
                pl_out.append(plife[sel])
        pts = np.concatenate(out) if out else np.zeros((1, 3), np.float32)
        if key == "pts":
            self.points_owner_live = np.concatenate(owners) if owners else np.zeros(1, int)   # emitter of each uploaded point
            self.attr_live = (tuple(np.concatenate(x) for x in (a_out, v_out, c_out, pv_out, pl_out))
                              if attr and a_out else None)
        vox = (pts - np.array(self.bmin, np.float32)) / np.array(self.bsize, np.float32) * np.array(self.Nf, np.float32)
        if key == "pts":
            self.pts_vox = vox
        w = 256
        h = (len(vox) + w - 1) // w
        buf = np.zeros((h * w, 4), np.float32)
        buf[: len(vox), :3] = vox
        self.tex[key] = gpu.types.GPUTexture((w, h), format="RGBA32F", data=gpu.types.Buffer("FLOAT", h * w * 4, buf.ravel()))
        if key == "pts" and self.attr_live is not None:
            for k2, arr in (("attr_pat", self.attr_live[0]), ("attr_vel", self.attr_live[1])):
                b2 = np.zeros((h * w, 4), np.float32)
                b2[: len(arr)] = arr
                self.tex[k2] = gpu.types.GPUTexture((w, h), format="RGBA32F", data=gpu.types.Buffer("FLOAT", h * w * 4, b2.ravel()))
        cache[key] = (ck, (len(vox), w))
        return len(vox), w

    def _ext_forces(self, s, dt):
        """Force objects of the scene (Line Force, Eddies, Vector Field) -> one pass: vel -> vel2. False: none"""
        objs = [o for o in bpy.context.scene.objects if o.type == "EMPTY" and o.turbo_fire_force.kind != "NONE" and o.visible_get()]
        bfields = [o for o in _field_objects(bpy.context.scene) if o.visible_get()][:8]
        if not objs and not bfields:
            return False
        domain = bpy.data.objects[self.domain_name]
        vs = self.voxel_size() * max(domain.matrix_world.to_scale())            # metres per voxel
        vox = 1.0 / min(vs)
        to_vox = (Matrix.Diagonal((*(self.Nf[i] / self.bsize[i] for i in range(3)), 1.0)) @ Matrix.Translation(-self.bmin)
                  @ domain.matrix_world.inverted())                             # world -> voxels
        d = np.zeros(16 * 2 + 4 + 8 * 3 * 4 + 16 * 2 * 4 + 4 + 8 * 4 * 4 + 4 * 3 * 4 + 4, np.float32)
        o_la, o_lb, o_lf, o_ec, o_ea = 36, 36 + 32, 36 + 64, 36 + 96, 36 + 96 + 64
        o_cnt = o_ea + 64
        nl = ne = nr = 0
        rings = []
        field = None
        for o in objs:
            f = o.turbo_fire_force
            m = o.matrix_world
            if f.kind == "LINE" and nl < 8:
                half = m.to_3x3() @ Vector((0.0, 0.0, o.empty_display_size))
                a, b = to_vox @ (m.translation - half), to_vox @ (m.translation + half)
                d[o_la + nl * 4:o_la + nl * 4 + 4] = (*a, f.radius * vox)
                d[o_lb + nl * 4:o_lb + nl * 4 + 4] = (*b, f.strength * vox)
                d[o_lf + nl * 4] = f.flow * vox
                nl += 1
            elif f.kind == "RING" and len(rings) < 4:
                rings.append((o, f))
            elif f.kind == "EDDIES":
                for e in self._eddies(o, f, dt):
                    if ne >= 16:
                        break
                    c, axis, r, strength = e
                    d[o_ec + ne * 4:o_ec + ne * 4 + 4] = (*(to_vox @ c), r * vox)
                    va = (to_vox.to_3x3() @ axis).normalized()          # world -> voxel axes (a turned or squashed box)
                    d[o_ea + ne * 4:o_ea + ne * 4 + 4] = (*va, strength * vox)
                    ne += 1
            elif f.kind == "FIELD" and field is None:
                tex = _field_texture(f)
                if tex is not None:
                    field = tex
                    # voxel -> world -> the empty's cube (-size..size) -> [0,1]
                    sz = o.empty_display_size
                    to_uvw = Matrix.Translation((0.5, 0.5, 0.5)) @ Matrix.Diagonal((0.5 / sz, 0.5 / sz, 0.5 / sz, 1.0)) @ m.inverted()
                    vf = to_uvw @ to_vox.inverted()
                    vfm = (to_vox.to_3x3() @ m.to_3x3().normalized()).to_4x4()   # field vectors (m/s, in the box's axes) -> voxels/s
                    d[0:16] = [vf[r][c] for c in range(4) for r in range(4)]
                    d[16:32] = [vfm[r][c] for c in range(4) for r in range(4)]
                    d[32:36] = (1.0, f.steer, f.push, f.strength)
        o_bp = o_cnt + 4
        o_bx, o_bf, o_bs = o_bp + 32, o_bp + 64, o_bp + 96
        for i, o in enumerate(bfields):
            fd, m = o.field, o.matrix_world
            kind = BLENDER_FIELDS[fd.type]
            ax = (to_vox.to_3x3() @ (m.to_3x3() @ Vector((0.0, 0.0, 1.0)))).normalized()
            strength = fd.linear_drag if kind == 5 else fd.strength * vox
            d[o_bp + i * 4:o_bp + i * 4 + 4] = (*(to_vox @ m.translation), kind)
            d[o_bx + i * 4:o_bx + i * 4 + 4] = (*ax, strength)
            d[o_bf + i * 4:o_bf + i * 4 + 4] = (fd.falloff_power, fd.distance_max * vox if fd.use_max_distance else 0.0,
                                                fd.distance_min * vox if fd.use_min_distance else 0.0, fd.flow if kind != 5 else 0.0)
            shape = 2.0 if fd.falloff_type == "TUBE" else 1.0 if fd.shape == "PLANE" else 0.0
            d[o_bs + i * 4:o_bs + i * 4 + 4] = (shape, max(fd.size, 1e-3) * vox, (fd.seed % 97) * 7.31, fd.quadratic_drag / vox if kind == 5 else 0.0)
        o_rc = o_bs + 32
        o_rn, o_rf, o_rcnt = o_rc + 16, o_rc + 32, o_rc + 48
        for o, f in rings:                                  # the ring is the empty's circle (radius = its Size x scale), in its XY plane
            m = o.matrix_world
            n = (to_vox.to_3x3() @ (m.to_3x3() @ Vector((0.0, 0.0, 1.0)))).normalized()
            rad = o.empty_display_size * max(m.to_scale()[0], m.to_scale()[1])
            d[o_rc + nr * 4:o_rc + nr * 4 + 4] = (*(to_vox @ m.translation), rad * vox)
            d[o_rn + nr * 4:o_rn + nr * 4 + 4] = (*n, f.radius * vox)
            d[o_rf + nr * 4:o_rf + nr * 4 + 2] = (f.strength * vox, f.flow * vox)
            nr += 1
        d[o_rcnt] = nr
        d[o_cnt:o_cnt + 4] = (nl, ne, len(bfields), vox)
        if not (nl or ne or nr or bfields or field is not None):
            return False
        ubo = _UBOS.get(("forces", self.domain_name))
        if ubo is None:
            ubo = _UBOS[("forces", self.domain_name)] = gpu.types.GPUUniformBuf(d)
        else:
            ubo.update(d)
        sh = self._run("extforce", samplers=[("vel", "vel")], images=[("dst", "vel2")], N=self.Nf, dt=dt)
        sh.uniform_sampler("field", field if field is not None else _dummy3d())
        sh.uniform_block("F", ubo)
        gpu.compute.dispatch(sh, *self._groups())
        return True

    def _eddies(self, o, f, dt):
        """The eddies of one Eddies object: they appear, drift and fade inside its box. -> [(centre, axis, radius, strength)]"""
        st = self.__dict__.setdefault("eddy_state", {}).setdefault(o.name, [])
        rng = self.__dict__.setdefault("eddy_rng", np.random.default_rng(7))
        m, sz = o.matrix_world, o.empty_display_size
        for e in st:
            e["age"] += dt
            e["pos"] += e["drift"] * dt
        st[:] = [e for e in st if e["age"] < e["life"]][: f.count]
        while len(st) < f.count:
            ax = Vector(rng.normal(size=3)).normalized()
            st.append(dict(pos=Vector(rng.uniform(-1.0, 1.0, 3)), drift=Vector(rng.normal(size=3)) * 0.15, axis=ax,
                           age=0.0 if st else float(rng.uniform(0.0, f.life)), life=f.life * float(rng.uniform(0.6, 1.4))))
        out = []
        for e in st:
            fade = math.sin(math.pi * min(e["age"] / e["life"], 1.0))
            out.append((m @ (e["pos"] * sz), (m.to_3x3() @ e["axis"]).normalized(), f.radius, f.strength * fade))
        return out

    def _filters(self, s):
        """Volume filters -> the texture the viewport and the bake show (self.view): 'scal' when none is on"""
        key = (self.frame, _filter_key(s))
        if key != getattr(self, "filter_key", None):
            self.light_key = None                           # the light pass reads the filtered volume
        self.filter_key = key
        on = (s.live_filter_sharpen != 0.0 or s.live_filter_dilate != 0 or s.live_filter_modulation > 0.0 or s.live_slice != "NONE"
              or s.live_filter_motion_blur > 0.0)
        if not on:
            self.view = "scal"
            for k in ("fscal", "fscal2"):
                self.tex.pop(k, None)
            return
        for k in ("fscal", "fscal2"):
            if k not in self.tex:
                t = gpu.types.GPUTexture(self.N, format="RGBA32F")
                t.filter_mode(True)
                self.tex[k] = t
        D, g = gpu.compute.dispatch, self._groups()
        axis = {"NONE": 0.0, "X": 1.0, "Y": 2.0, "Z": 3.0}[s.live_slice]
        D(self._run("vfilter", samplers=[("src", "scal")], images=[("dst", "fscal")], N=self.Nf,
                    fp=(s.live_filter_sharpen, s.live_filter_modulation, axis, s.live_slice_soft),
                    sl=(s.live_slice_from, s.live_slice_to, 0.0, 0.0), shm=FILTER_FIELDS[s.live_filter_sharpen_what]), *g)
        a, b = "fscal", "fscal2"
        for _ in range(abs(s.live_filter_dilate)):
            D(self._run("vdilate", samplers=[("src", a)], images=[("dst", b)], N=self.Nf, grow=float(s.live_filter_dilate),
                        dm=FILTER_FIELDS[s.live_filter_dilate_what]), *g)
            a, b = b, a
        if s.live_filter_motion_blur > 0.0:                # shutter: the part of a frame (1/24 s of simulated time) the blur spans
            D(self._run("vblur", samplers=[("src", a), ("vel", "vel")], images=[("dst", b)], N=self.Nf,
                        mb=(s.live_filter_motion_blur / 24.0 * s.live_speed, 4.0, 0.0, 0.0)), *g)
            a, b = b, a
        self.view = a

    def _dyes(self):
        """Per emitter: (r, g, b, 2) when it has its own smoke colour, (0, 0, 0, 1) for plain smoke. None: nobody is coloured"""
        out, any_dye = [], False
        for name in self.emitter_names:
            o = bpy.data.objects.get(name)
            if o is not None and o.turbo_fire_dye:
                out.append((*o.turbo_fire_dye_color, 2.0))
                any_dye = True
            else:
                out.append((0.0, 0.0, 0.0, 1.0))
        return out if any_dye else None

    def _dye_step(self, dt, on):
        dyes = self._dyes()
        pc = self.attr_live[2] if self.attr_live is not None and self.attr_live[2][:, 3].any() else None   # tf_color of the points
        if dyes is None and pc is not None:
            dyes = [(0.0, 0.0, 0.0, 1.0)] * len(self.emitter_names)
        if dyes is None:
            for k in ("dye", "dye2", "emc", "pcol"):
                self.tex.pop(k, None)
            return
        N, g = self.Nf, self._groups()
        for k in ("dye", "dye2", "emc"):
            if k not in self.tex:
                t = gpu.types.GPUTexture(self.N, format="RGBA32F")
                t.clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0))
                t.filter_mode(True)
                self.tex[k] = t
        self.tex["emc"].clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0))
        w = self.wpts
        h = (self.npts + w - 1) // w
        buf = np.zeros((h * w, 4), np.float32)
        cols = np.array(dyes, np.float32)
        own = self.points_owner_live
        buf[: len(own)] = cols[own]
        if pc is not None:
            has = pc[:, 3] > 0.0
            buf[: len(pc)][has] = np.concatenate([pc[has, :3], np.full((int(has.sum()), 1), 2.0, np.float32)], 1)
        self.tex["pcol"] = gpu.types.GPUTexture((w, h), format="RGBA32F", data=gpu.types.Buffer("FLOAT", h * w * 4, buf.ravel()))
        D = gpu.compute.dispatch
        D(self._run("dye_splat", samplers=[("pts", "pts"), ("pcol", "pcol")], images=[("dst", "emc")], N=N, count=self.npts, width=w),
          (self.npts + 63) // 64, 1, 1)
        D(self._run("advect_dye", samplers=[("vel", "vel"), ("dye", "dye"), ("emc", "emc"), ("solid", "solid")], images=[("dst", "dye2")],
                    N=N, dt=dt, on=on), *g)
        self.tex["dye"], self.tex["dye2"] = self.tex["dye2"], self.tex["dye"]

    def _emitters_center(self):
        objs = [bpy.data.objects[n] for n in self.emitter_names if n in bpy.data.objects]
        if not objs:
            return None
        return sum((o.matrix_world.translation for o in objs), Vector()) / len(objs)

    def _follow(self, s):
        """Follow Domain: move the box with its emitters, in whole voxels, and move the contents back the other way"""
        domain = bpy.data.objects[self.domain_name]
        fo = s.live_follow_object
        c = fo.matrix_world.translation.copy() if fo is not None else self._emitters_center()
        if c is None:
            return
        if (fo.name if fo else None) != getattr(self, "follow_target", None):     # other target: start over from here
            self.follow_target = fo.name if fo else None
            self.follow_offset = None
        if not s.live_follow or self.follow_offset is None:
            self.follow_offset = domain.matrix_world.translation - c
            return
        want = c + self.follow_offset - domain.matrix_world.translation          # world
        q = domain.matrix_world.to_3x3().inverted() @ want                       # domain local
        vs = self.voxel_size()
        d = [int(round(q[i] / vs[i])) for i in range(3)]
        if not any(d):
            return
        D = gpu.compute.dispatch
        g = self._groups()
        tmp = {}
        for k in ("vel", "scal", "dye"):
            if k not in self.tex:
                continue
            other = {"vel": "vel2", "scal": "scal2", "dye": "dye2"}[k]
            D(self._run("shift", samplers=[("src", k)], images=[("dst", other)], N=self.Nf, d=(d[0], d[1], d[2], 0)), *g)
            tmp[k] = other
        for k, other in tmp.items():
            self.tex[k], self.tex[other] = self.tex[other], self.tex[k]
        for k in ("p", "p2"):
            self.tex[k].clear(format="FLOAT", value=(0.0,))
        for slot in range(4):
            pp = _pkeys(slot)[0]
            if pp in self.tex:
                D(self._run("pshift", images=[("ppos", pp)], d=(float(d[0]), float(d[1]), float(d[2]), 0.0), count=PCOUNT), PCOUNT // 64, 1, 1)
        move = domain.matrix_world.to_3x3() @ Vector(d[i] * vs[i] for i in range(3))
        domain.matrix_world = Matrix.Translation(move) @ domain.matrix_world
        self.shift = [self.shift[i] + d[i] for i in range(3)]
        self.light_key = None

    def step(self, s, dt):
        N = self.Nf
        D = gpu.compute.dispatch
        self._follow(s)
        # emitter mask
        count, width = self._upload_points()
        self.npts, self.wpts = count, width
        g = self._active_groups(s)
        attr = self.attr_live is not None
        if attr:                                             # the emitters carry attributes (Geometry Nodes): fuel, smoke, heat, velocity
            for k in ("mask4", "emv"):
                if k not in self.tex:
                    t = gpu.types.GPUTexture(self.N, format="RGBA32F")
                    t.filter_mode(True)
                    self.tex[k] = t
                self.tex[k].clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0))
            D(self._run("splat_attr", samplers=[("pts", "pts"), ("pat", "attr_pat"), ("pvel", "attr_vel")], images=[("dst", "mask4"), ("dstv", "emv")],
                        N=N, count=count, width=width), (count + 63) // 64, 1, 1)
        else:
            for k in ("mask4", "emv", "attr_pat", "attr_vel"):
                self.tex.pop(k, None)
            D(self._run("clear", images=[("dst", "mask")], N=N), *g)
            D(self._run("splat", samplers=[("pts", "pts")], images=[("dst", "mask")], N=N, count=count, width=width),
              (count + 63) // 64, 1, 1)
        mk = "mask4" if attr else "mask"
        D(self._run("clear", images=[("dst", "solid")], N=N), *g)
        if self.collider_names:
            count, width = self._upload_points(self.collider_names, self.cpoints_local, self.cpoints_owner, "cpts")
            D(self._run("splat", samplers=[("pts", "cpts")], images=[("dst", "solid")], N=N, count=count, width=width),
              (count + 63) // 64, 1, 1)
        walls = (1.0 if s.live_closed_sides else 0.0, 1.0 if s.live_closed_top else 0.0, 0.0, 0.0)
        if walls[0] or walls[1]:
            D(self._run("walls", images=[("dst", "solid")], N=N, w=walls), *g)
        solid_emit = self.solid_emit
        if solid_emit:                                       # the emitters' inside is solid; fuel from the cells just outside
            if "inner" not in self.tex:
                self.tex["inner"] = gpu.types.GPUTexture(self.N, format="R32F")
            D(self._run("clear", images=[("dst", "inner")], N=N), *g)
            count, width = self._upload_points(self.emitter_names, self.spoints_local, self.spoints_owner, "spts")
            for k in ("inner", "solid"):
                D(self._run("splat", samplers=[("pts", "spts")], images=[("dst", k)], N=N, count=count, width=width),
                  (count + 63) // 64, 1, 1)
            if attr:                                         # (Geometry Nodes values and velocities go to that layer too)
                for k in ("mask4s", "emvs"):
                    if k not in self.tex:
                        self.tex[k] = gpu.types.GPUTexture(self.N, format="RGBA32F")
                D(self._run("shell4", samplers=[("solid", "solid"), ("inner", "inner"), ("src", "mask4"), ("srcv", "emv")],
                            images=[("dst", "mask4s"), ("dstv", "emvs")], N=N), *g)
                mk = "mask4s"
            else:
                D(self._run("shell", samplers=[("solid", "solid"), ("inner", "inner")], images=[("dst", "mask")], N=N), *g)
        emv = "emvs" if solid_emit and attr else "emv"
        scale = max(N) / 64.0  # forces are tuned at 64 voxels; keep the look when the resolution changes
        vs = self.voxel_size() * max(bpy.data.objects[self.domain_name].matrix_world.to_scale())   # metres per voxel
        amb = tuple(s.live_wind[i] / vs[i] for i in range(3))
        jw = _jet(s, self.emitter_names)
        jw = bpy.data.objects[self.domain_name].matrix_world.to_quaternion().inverted() @ jw   # into the box's axes
        jet = tuple(jw[i] / vs[i] for i in range(3))
        D(self._run("advect_vel", samplers=[("vel", "vel")], images=[("dst", "vel2")], N=N, dt=dt, damp=0.998 * math.exp(-s.live_drag * dt), amb=amb), *g)
        on = _emit_on(s, self.time)                         # bursts: emit only now and then (and some bursts stronger)
        D(self._run("advect_sl", samplers=[("vel", "vel2"), ("scal", "scal")], images=[("dst", "hat")], N=N, dt=dt), *g)
        trail = "trail" in self.tex and any(_trails(ps) for _k, ps in particle_systems(s))
        trl = (1.0 if trail else 0.0, 0.0, 0.0, 0.0)
        D(self._run("advect_scal", samplers=[("vel", "vel2"), ("scal", "scal"), ("mask", mk), ("hat", "hat"), ("solid", "solid"),
                                              ("trail", "trail" if trail else "mask")],
                    images=[("dst", "scal2")], N=N, dt=dt, sharp=s.live_sharpness, trl=trl, revert=1.0 if s.live_limiter == "REVERT" else 0.0, diss=s.live_dissipation, fl_life=max(s.live_flame_life, 0.01), attr=1.0 if attr else 0.0,
                    enoise=(s.live_emit_noise, s.live_emit_noise_size, s.live_emit_noise_speed, 0.0), emit=(s.live_fuel * on, on, 0.08 * s.live_smoke_amount * on, self.time), burn=(s.live_burn_rate, 0.6, 0.25 * s.live_smoke_amount, s.live_cooling)), *g)
        D(self._run("curl", samplers=[("vel", "vel2")], images=[("dst", "crl")], N=N), *g)
        D(self._run("forces", samplers=[("vel", "vel2"), ("scal", "scal2"), ("crl", "crl"), ("mask", mk), ("emv", emv if attr else "mask")], images=[("dst", "vel")],
                    N=N, dt=dt, frc=(s.live_buoyancy * scale, s.live_smoke_weight * scale, s.live_vorticity * scale, s.live_flame_vorticity * scale),
                    wind=(*amb, 0.5), turb=(s.live_turbulence * scale * 4.0, s.live_turbulence_size * max(N) / 64.0, self.time, 0.0),
                    jet=(*jet, 1.0 if any(s.live_jet) else 0.0), attr=1.0 if attr else 0.0, push=0.0 if solid_emit else 0.6,
                    shred=(s.live_shredding * scale * 4.0, s.live_shred_heat, s.live_shred_width, s.live_shred_size * max(N) / 64.0)), *g)
        if self._ext_forces(s, dt):
            self.tex["vel"], self.tex["vel2"] = self.tex["vel2"], self.tex["vel"]
        D(self._run("divergence", samplers=[("vel", "vel"), ("scal", "scal2")], images=[("dst", "div")], N=N, expansion=s.live_expansion * 2.0), *g)   # a rate per second: the same at any resolution (as at 128 before)
        a, b = "p", "p2"
        if s.live_expansion > 0.0:                          # keep part of the last pressure: all of it bounces back after a blast
            D(self._run("pscale", images=[("prs", "p")], N=N, k=0.7), *g)
        if self.collider_names or solid_emit or walls[0] or walls[1]:
            for _ in range(s.live_pressure_iterations):
                D(self._run("jacobi", samplers=[("prs", a), ("div", "div"), ("solid", "solid")], images=[("dst", b)], N=N), *g)
                a, b = b, a
        else:                                               # nothing solid in the box: half the texture reads
            for _ in range(s.live_pressure_iterations):
                D(self._run("jacobi_open", samplers=[("prs", a), ("div", "div")], images=[("dst", b)], N=N), *g)
                a, b = b, a
        D(self._run("project", samplers=[("vel", "vel"), ("prs", a), ("solid", "solid")], images=[("dst", "vel2")], N=N), *g)
        self.tex["vel"], self.tex["vel2"] = self.tex["vel2"], self.tex["vel"]
        self.tex["scal"], self.tex["scal2"] = self.tex["scal2"], self.tex["scal"]
        if self.mask_names:                                 # masks erase what is inside them
            if "kill" not in self.tex:
                self.tex["kill"] = gpu.types.GPUTexture(self.N, format="R32F")
            D(self._run("clear", images=[("dst", "kill")], N=N), *g)
            count, width = self._upload_points(self.mask_names, self.mpoints_local, self.mpoints_owner, "mpts")
            D(self._run("splat", samplers=[("pts", "mpts")], images=[("dst", "kill")], N=N, count=count, width=width), (count + 63) // 64, 1, 1)
            D(self._run("erase", samplers=[("kill", "kill")], images=[("scal", "scal")], N=N), *g)
        self._dye_step(dt, 1.0 if on > 0.0 else 0.0)
        systems = particle_systems(s)
        trails = [x for x in systems if _trails(x[1])]             # (also: puffs where the particles hit something)
        if trails:
            if "trail" not in self.tex:
                t = gpu.types.GPUTexture(self.N, format="RGBA32F")
                t.filter_mode(False)
                self.tex["trail"] = t
            self.tex["trail"].clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0))
        else:
            self.tex.pop("trail", None)
        vmin = min(vs)
        spts, sn, sw, rate_k, svel = "pts", self.npts, float(self.wpts), 1.0, None
        al = self.attr_live
        if systems and al is not None and (not np.all(al[0][:, 3] == 1.0) or al[3][:, 3].any() or not np.all(al[4][:, 0] == 1.0)):
            # tf_particles: sparks are born on points picked by their weight, as many as the weights add up to;
            # tf_particle_velocity / tf_particle_life: what they start with
            wgt = al[0][:, 3]
            tot = float(wgt.sum())
            rate_k = tot / max(len(wgt), 1)
            if tot > 0.0:
                kk = min(4096, len(wgt))
                idx = self.spawn_rng.choice(len(wgt), kk, p=wgt / tot)
                rows = ((kk + 255) // 256) * 256
                buf = np.zeros((rows, 4), np.float32)
                buf[:kk, :3] = self.pts_vox[idx]
                buf[:kk, 3] = np.maximum(al[4][idx, 0], 1e-3)
                self.tex["spawn_pts"] = gpu.types.GPUTexture((256, rows // 256), format="RGBA32F", data=gpu.types.Buffer("FLOAT", buf.size, buf.ravel()))
                spts, sn, sw = "spawn_pts", kk, 256.0
                if al[3][:, 3].any():
                    vb = np.zeros((rows, 4), np.float32)
                    vb[:kk] = al[3][idx]
                    self.tex["spawn_vel"] = gpu.types.GPUTexture((256, rows // 256), format="RGBA32F", data=gpu.types.Buffer("FLOAT", vb.size, vb.ravel()))
                    svel = "spawn_vel"
        for k, ps in systems:
            pp, pv = self._ensure_particles(k)
            self.pfrac[k] = self.pfrac.get(k, 0.0) + ps.live_particle_rate * dt * on * rate_k
            born = min(int(self.pfrac[k]), PCOUNT)
            self.pfrac[k] -= born
            cur = self.pcursor.get(k, 0)
            sp = ps.live_particle_spread                       # 0.5: the bias the particles always had (1.5); 1: none (every way)
            gmode = {"NONE": 0.0, "BOX": 1.0, "HEIGHT": 2.0}[ps.live_particle_ground]
            gz = 0.0
            if gmode == 2.0:                                   # world height -> voxels of the box (its Z axis)
                dom = bpy.data.objects[self.domain_name]
                loc = dom.matrix_world.inverted() @ Vector((dom.matrix_world.translation.x, dom.matrix_world.translation.y, ps.live_particle_ground_height))
                gz = (loc.z - self.bmin[2]) * self.Nf[2] / self.bsize[2]
            D(self._run("particles", samplers=[("vel", "vel"), ("solid", "solid"), ("pts", spts), ("svel", svel or spts)],
                        images=[("ppos", pp), ("pvel", pv), ("pimp", "pimp")],
                        N=N, dt=dt, time=self.time + k * 17.3, spawn=(cur, born, PCOUNT, sn),
                        motion=(ps.live_particle_follow, ps.live_particle_gravity / vmin, ps.live_particle_flutter / vmin,
                                1.0 if s.live_follow else 0.0),
                        birth=(ps.live_particle_speed / vmin, ps.live_particle_life, sw, 1.5 * (1.0 - sp) / max(sp, 0.02) * 1.0),
                        hit=(ps.live_particle_bounce, ps.live_particle_friction, 1.0 if svel else 0.0, ps.live_particle_start_flow),
                        gnd=(gmode, gz, 1.0 if ps.live_particle_collide else 0.0, 1.0 if ps.live_particle_die else 0.0)), PCOUNT // 64, 1, 1)
            self.pcursor[k] = (cur + born) % PCOUNT
            puff = ps.live_particle_impact_smoke > 0.0 or ps.live_particle_impact_fire > 0.0
            if ps.live_particle_impact_sparks > 0.0 or puff:   # what the hits of this step leave behind
                D(self._run("pimpact", samplers=[("pimp", "pimp")], images=[("ppos", pp), ("pvel", pv), ("trail", "trail" if puff else "pimp3")],
                            N=N, count=PCOUNT, dt=dt, time=self.time + k * 5.1,
                            amt=(ps.live_particle_impact_sparks, ps.live_particle_impact_smoke, min(1.0, ps.live_particle_impact_fire),
                                 ps.live_particle_impact_scatter),
                            lim=(ps.live_particle_impact_speed / vmin, 0.0, 0.0, 0.0)), PCOUNT // 64, 1, 1)
            if ps.live_particle_trail_smoke > 0.0 or ps.live_particle_trail_heat > 0.0 or ps.live_particle_trail_fuel > 0.0:
                sm, ht, fu = ps.live_particle_trail_smoke, ps.live_particle_trail_heat, ps.live_particle_trail_fuel
                amt = (sm * 4.0 + fu, min(1.0, fu), min(1.0, ht), 0.0)     # smoke (per second), burning fuel, heat
                D(self._run("ptrail", samplers=[("ppos", pp), ("pvel", pv)], images=[("dst", "trail")], N=N, count=PCOUNT, dt=dt, amt=amt),
                  PCOUNT // 64, 1, 1)
        self.frame += 1
        self.time += dt
        self._filters(s)                                   # after the frame count: the draw sees an up-to-date key

    def read_particles(self, slot=0):
        """(alive positions in world space, heat 0..1, particle id) of particle system slot"""
        pp, pv = _pkeys(slot)
        if pp not in self.tex:
            return np.zeros((0, 3), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
        P = np.frombuffer(self.tex[pp].read(), np.float32).reshape(-1, 4)
        V = np.frombuffer(self.tex[pv].read(), np.float32).reshape(-1, 4)
        alive = P[:, 3] > 0.0
        ids = np.nonzero(alive)[0].astype(np.float32)        # the slot: the same particle keeps it while it lives
        P, V = P[alive], V[alive]
        dom = bpy.data.objects[self.domain_name]
        local = np.array(self.bmin, np.float32) + P[:, :3] / np.array(self.Nf, np.float32) * np.array(self.bsize, np.float32)
        m = np.array(dom.matrix_world, np.float32)
        return local @ m[:3, :3].T + m[:3, 3], np.clip(P[:, 3] / np.maximum(V[:, 3], 1e-6), 0.0, 1.0).astype(np.float32), ids

    def voxel_size(self):
        return Vector(self.bsize[i] / self.N[i] for i in range(3))

    def read_velocity(self):
        """(nz, ny, nx, 3) numpy array: velocity in voxels per second"""
        arr = np.frombuffer(self.tex["vel"].read(), dtype=np.float32)
        return arr.reshape(self.N[2], self.N[1], self.N[0], 4)[..., :3].copy()

    def read_dye(self):
        """(nz, ny, nx, 4) dye: rgb x weight, weight; None when no emitter has its own smoke colour"""
        if "dye" not in self.tex:
            return None
        arr = np.frombuffer(self.tex["dye"].read(), dtype=np.float32)
        return arr.reshape(self.N[2], self.N[1], self.N[0], 4)

    def read_scalars(self):
        """(nz, ny, nx, 4) numpy array of density, temperature, fuel, flame"""
        arr = np.frombuffer(self.tex[getattr(self, "view", "scal")].read(), dtype=np.float32)
        return arr.reshape(self.N[2], self.N[1], self.N[0], 4)

    def save_state(self):
        """-> (arrays, info): what the next step reads from the last one, to go on later exactly from here (a cancelled bake).
        The other textures are rebuilt or cleared by every step"""
        keys = ["vel", "scal", "p"] + [k for k in ("dye", "trail") if k in self.tex]
        keys += [k for slot in range(4) for k in _pkeys(slot) if k in self.tex]
        arrays = {k: np.frombuffer(self.tex[k].read(), dtype=np.float32).copy() for k in keys}
        rng = self.__dict__.get("eddy_rng")
        info = dict(formats={k: self.tex[k].format for k in keys}, frame=self.frame, time=self.time,
                    pcursor={str(k): v for k, v in self.pcursor.items()}, pfrac={str(k): v for k, v in self.pfrac.items()},
                    shift=list(self.shift), follow_offset=list(self.follow_offset) if self.follow_offset is not None else None,
                    follow_target=getattr(self, "follow_target", None), spawn_rng=self.spawn_rng.bit_generator.state,
                    eddy_rng=rng.bit_generator.state if rng is not None else None,
                    eddies={n: [{k: list(v) if isinstance(v, Vector) else v for k, v in e.items()} for e in st]
                            for n, st in self.__dict__.get("eddy_state", {}).items()})
        return arrays, info

    def load_state(self, arrays, info):
        """The other half of save_state: same grid size (N) as when it was saved"""
        for k, arr in arrays.items():
            part = k.startswith(("ppos", "pvel"))
            size = (128, PCOUNT // 128) if part else self.N
            fmt = info["formats"][k]
            if arr.size != size[0] * size[1] * (size[2] if len(size) > 2 else 1) * (4 if fmt.startswith("RGBA") else 1):
                raise ValueError(f"texture {k} has another size")
            t = gpu.types.GPUTexture(size, format=fmt, data=gpu.types.Buffer("FLOAT", arr.size, arr.astype(np.float32).ravel()))
            if not part:                               # (as made in _alloc / step: trails are read voxel by voxel)
                t.filter_mode(k != "trail")
            self.tex[k] = t
        self.frame, self.time = info["frame"], info["time"]
        self.pcursor = {int(k): v for k, v in info["pcursor"].items()}
        self.pfrac = {int(k): v for k, v in info["pfrac"].items()}
        self.shift = list(info["shift"])
        self.follow_offset = Vector(info["follow_offset"]) if info["follow_offset"] is not None else None
        self.follow_target = info["follow_target"]
        self.spawn_rng.bit_generator.state = info["spawn_rng"]
        if info["eddy_rng"] is not None:
            self.eddy_rng = np.random.default_rng(7)
            self.eddy_rng.bit_generator.state = info["eddy_rng"]
        self.eddy_state = {n: [{k: Vector(v) if k in ("pos", "drift", "axis") else v for k, v in e.items()} for e in st]
                           for n, st in info["eddies"].items()}
        self.light_key = None


# ---------------------------------------------------------------- drawing
_BOX = None


def _box_batch(sh):
    global _BOX
    if _BOX is None:
        v = [(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
        f = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4), (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)]
        _BOX = batch_for_shader(sh, "TRIS", {"pos": v}, indices=f)
    return _BOX


RAMP_GROUP = "TurboFire Ramps"
FLAME_RAMP = [(0.0, (0.0, 0.0, 0.0, 0.0)), (0.25, (0.5, 0.04, 0.0, 1.0)), (0.55, (1.0, 0.3, 0.02, 1.0)),
              (0.85, (1.0, 0.65, 0.15, 1.0)), (1.0, (1.0, 0.92, 0.7, 1.0))]
SMOKE_RAMP = [(0.0, (0.42, 0.41, 0.4, 1.0)), (1.0, (0.14, 0.13, 0.12, 1.0))]
_RAMP_TEX = {"sig": None, "tex": None}


def _set_ramp(ramp, stops):
    el = ramp.elements
    while len(el) > 1:
        el.remove(el[-1])
    el[0].position, el[0].color = stops[0]
    for pos, col in stops[1:]:
        el.new(pos).color = col


def _ramps(create=False):
    """The node group that holds the flame and smoke colour ramps (nodes 'flame', 'smoke'); None if it is not made yet"""
    ng = bpy.data.node_groups.get(RAMP_GROUP)
    if ng is None:
        if not create:
            return None
        ng = bpy.data.node_groups.new(RAMP_GROUP, "ShaderNodeTree")
        ng.use_fake_user = True
    for key, stops in (("flame", FLAME_RAMP), ("smoke", SMOKE_RAMP)):
        if key not in ng.nodes:
            n = ng.nodes.new("ShaderNodeValToRGB")
            n.name = n.label = key
            _set_ramp(n.color_ramp, stops)
    return ng


def _ramp_nodes():
    ng = _ramps()
    if ng is None or "flame" not in ng.nodes or "smoke" not in ng.nodes:
        return None
    return ng.nodes["flame"].color_ramp, ng.nodes["smoke"].color_ramp


def _ramp_sig():
    rn = _ramp_nodes()
    return None if rn is None else tuple((r.interpolation, r.color_mode, r.hue_interpolation,
                                          tuple((round(e.position, 5), tuple(round(c, 5) for c in e.color)) for e in r.elements))
                                         for r in rn)


def _ramp_texture():
    """256 x 2 texture: row 0 the flame ramp, row 1 the smoke ramp; rebuilt only when a ramp changed"""
    rn = _ramp_nodes()
    sig = _ramp_sig()
    if _RAMP_TEX["tex"] is None or _RAMP_TEX["sig"] != sig:
        data = []
        for r in (rn or (None, None)):
            for i in range(256):
                data.extend(r.evaluate(i / 255.0) if r else (1.0, 1.0, 1.0, 1.0))
        t = gpu.types.GPUTexture((256, 2), format="RGBA32F", data=gpu.types.Buffer("FLOAT", len(data), data))
        t.filter_mode(True)
        _RAMP_TEX["tex"], _RAMP_TEX["sig"] = t, sig
    return _RAMP_TEX["tex"]


def _scene_lamps(s, center):
    """-> (used, dropped): the up to 4 visible lamps that light the smoke most at the fire's centre, strongest first"""
    if not s.live_scene_lights:
        return [], []
    lamps = []
    for o in bpy.context.view_layer.objects:
        if o.type != "LIGHT" or not o.visible_get() or o.data.energy <= 0.0:
            continue
        L = o.data
        e = L.energy if L.type == "SUN" else L.energy / (4.0 * math.pi * max((o.matrix_world.translation - center).length_squared, 1e-4))
        lamps.append((e, o))
    lamps.sort(key=lambda x: -x[0])
    return [o for _e, o in lamps[:4]], [o.name for _e, o in lamps[4:]]


_LIGHT_OVERRIDE = []
LIGHT_NORM = 0.5    # irradiance 2 W/m^2 (a Sun of strength 2, a 1000 W Point 6 m away) lights the smoke fully


def _lights(box, s):
    """The lamps that light the smoke: [(kind, world position or direction towards it, colour x strength, cone axis, cone)].
    kind "POINT" (Point / Spot / Area) or "SUN". With no usable lamp: the Light Direction key light"""
    if _LIGHT_OVERRIDE:                                  # sprite export: six-way maps light from one side at a time
        return _LIGHT_OVERRIDE
    used, _dropped = _scene_lamps(s, box @ Vector((0.5, 0.5, 0.5)))
    out = []
    for o in used:
        L, m = o.data, o.matrix_world
        c = Vector(L.color) * (L.energy * s.live_scene_gain * LIGHT_NORM)
        if L.type == "SUN":
            out.append(("SUN", (m.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized(), c, Vector(), (-2.0, 0.0)))
            continue
        axis = (m.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
        cone = (math.cos(L.spot_size * 0.5), L.spot_blend) if L.type == "SPOT" else (0.0, 1.0) if L.type == "AREA" else (-2.0, 0.0)
        out.append(("POINT", m.translation.copy(), c / (4.0 * math.pi), axis, cone))
    if not out:
        out.append(("SUN", Vector(s.live_light_dir).normalized(), Vector((1.0, 1.0, 1.0)) * (1.0 - s.live_ambient), Vector(), (-2.0, 0.0)))
    return out


_FIELDS = {}   # (path, z fastest, mtime) -> 3D texture


def _read_fga(path, z_fastest=False):
    """.fga vector field (text): nx, ny, nz, min xyz, max xyz, then nx*ny*nz vectors, x fastest. -> (nz, ny, nx, 3)"""
    with open(path) as fh:
        vals = np.array([float(t) for t in fh.read().replace("\n", ",").split(",") if t.strip()], np.float32)
    n = [int(v) for v in vals[:3]]
    if min(n) < 1 or max(n) > 256:
        raise ValueError("bad size %s (1..256 per side)" % n)
    vec = vals[9:9 + n[0] * n[1] * n[2] * 3].reshape(-1, 3)
    if len(vec) < n[0] * n[1] * n[2]:
        raise ValueError("file too short")
    if z_fastest:
        return np.ascontiguousarray(vec.reshape(n[0], n[1], n[2], 3).transpose(2, 1, 0, 3))
    return vec.reshape(n[2], n[1], n[0], 3)


def _field_texture(f):
    path = bpy.path.abspath(f.filepath)
    if not path or not os.path.isfile(path):
        return None
    key = (path, f.z_fastest, os.path.getmtime(path))
    if key not in _FIELDS:
        _FIELDS.clear()
        try:
            a = _read_fga(path, f.z_fastest)
        except (OSError, ValueError) as e:
            print("Turbo Fire: vector field %s skipped: %s" % (path, e))
            _FIELDS[key] = None
            return None
        nz, ny, nx = a.shape[:3]
        buf = np.zeros((nz, ny, nx, 4), np.float32)
        buf[..., :3] = a
        t = gpu.types.GPUTexture((nx, ny, nz), format="RGBA32F", data=gpu.types.Buffer("FLOAT", buf.size, buf.ravel()))
        t.filter_mode(True)
        _FIELDS[key] = t
    return _FIELDS[key]


_DUMMY = {}


def _dummy3d():
    if "t" not in _DUMMY:
        _DUMMY["t"] = gpu.types.GPUTexture((1, 1, 1), format="RGBA32F")
        _DUMMY["t"].clear(format="FLOAT", value=(0.0, 0.0, 0.0, 0.0))
    return _DUMMY["t"]


MASK_MODES = ("NONE", "DENSITY", "TEMPERATURE", "FLAME")
_UBOS = {}   # one uniform buffer per fire, kept alive: freeing it while the GPU still reads it crashes Blender


def _lights_ubo(key, box, lights, s, dye=False, mode=0.0, fdt=0.0, baked=False):
    d = np.zeros(16 + 16 * 3 + 16, np.float32)
    d[:16] = [box[r][c] for c in range(4) for r in range(4)]                  # column-major mat4
    for i, (kind, v, col, axis, cone) in enumerate(lights):
        d[16 + i * 4:20 + i * 4] = (*v, 2.0 if kind == "SUN" else 1.0)
        d[32 + i * 4:36 + i * 4] = (*axis, cone[0])
        d[48 + i * 4:52 + i * 4] = (*col, cone[1])
    d[64] = len(lights)
    d[65] = 0.0 if baked else s.live_edge_fade           # a bake has the fade in its grids already
    d[66] = 1.0 if dye else 0.0
    d[67] = mode
    d[68:72] = (s.live_density_contrast, float(MASK_MODES.index(s.live_emission_mask)), s.live_emission_mask_amount, s.live_transmit)
    d[72:75] = s.live_transmit_color
    d[75] = fdt
    d[76:78] = (float(s.live_pixelate), s.live_ray_quality)
    ubo = _UBOS.get(key)
    if ubo is None:
        ubo = _UBOS[key] = gpu.types.GPUUniformBuf(d)
    else:
        ubo.update(d)
    return ubo


def _box(dom, sim):
    """The domain's [0,1]^3 grid space -> world"""
    return dom.matrix_world @ Matrix.Translation(sim.bmin) @ Matrix.Diagonal((*sim.bsize, 1.0))


def _update_light(sim, box, s, force=False):
    """Recompute the light texture (shadow + inner glow) when the smoke, the light or the look changed"""
    vox = Vector(sim.Nf)
    srcs = []
    for kind, v, *_rest in _lights(box, s):
        if kind == "POINT":
            q = box.inverted() @ v                                     # world -> box [0,1] -> voxels
            srcs.append((q.x * vox.x, q.y * vox.y, q.z * vox.z, 1.0))
        else:
            q = box.to_3x3().inverted() @ v
            q = Vector((q.x * vox.x, q.y * vox.y, q.z * vox.z))
            srcs.append((*q.normalized(), 2.0) if q.length > 1e-9 else (0.0, 0.0, 1.0, 0.0))
    srcs += [(0.0, 0.0, 0.0, 0.0)] * (4 - len(srcs))
    k = s.live_smoke_density * s.live_shadow
    radius = s.live_glow_radius * max(sim.Nf) / 128.0          # the radius is set in voxels at Mid quality
    gl = (1.0 if s.live_glow else 0.0, radius, s.live_glow_detail, 1.0 if s.live_shadow > 0.0 else 0.0)
    key = (sim.frame, *(round(x, 3) for src in srcs for x in src), round(k, 4), *(round(x, 3) for x in gl))
    if key == getattr(sim, "light_key", None) and not force:
        return
    sim.light_key = key
    g = [((n + 1) // 2 + GROUP - 1) // GROUP for n in sim.N]
    gpu.compute.dispatch(sim._run("light", samplers=[("scal", getattr(sim, "view", "scal"))], images=[("dst", "light"), ("shad", "shad")], N=sim.Nf,
                                  k=(k, 0.0, 0.0, 0.0), gl=gl, l0=srcs[0], l1=srcs[1], l2=srcs[2], l3=srcs[3]), *g)


def read_fire_light(sim, box, s):
    """The inner-glow grid at full resolution, (nz, ny, nx) numpy (the light texture has half the resolution)"""
    _update_light(sim, box, s, force=True)
    nx, ny, nz = sim.N
    h = np.frombuffer(sim.tex["light"].read(), dtype=np.float32).reshape((nz + 1) // 2, (ny + 1) // 2, (nx + 1) // 2, 4)[..., 1]
    return np.ascontiguousarray(h.repeat(2, 0).repeat(2, 1).repeat(2, 2)[:nz, :ny, :nx])


def draw():
    sc = bpy.context.scene
    vols = _baked_volumes(sc) if sc.turbo_fire.live_show_bake else []
    if not SIMS and not vols:
        return
    rv3d = bpy.context.region_data
    if rv3d is None:
        return
    view_inv = rv3d.view_matrix.inverted()
    vp = gpu.state.viewport_get()
    fb = gpu.state.active_framebuffer_get()
    live = [(name, sim, dom) for name, sim in list(SIMS.items()) if (dom := bpy.data.objects.get(name)) is not None and dom.visible_get()]
    # scene depth, read back once per redraw: only the part of the screen the boxes cover (the read-back is the cost).
    # Sparks fly out of the box and baked volumes have no box mesh: the whole viewport then
    x0, y0, x1, y1 = 0, 0, vp[2], vp[3]
    if not vols and not any(particle_systems(sc.turbo_fire)) and live:
        P = rv3d.perspective_matrix
        cs = [P @ (dom.matrix_world @ Vector(c)).to_4d() for _n, _s, dom in live for c in dom.bound_box]
        if all(c.w > 1e-4 for c in cs):                       # (a corner behind the eye: no simple rectangle)
            xs = [(c.x / c.w * 0.5 + 0.5) * vp[2] for c in cs]
            ys = [(c.y / c.w * 0.5 + 0.5) * vp[3] for c in cs]
            x0, y0 = max(0, int(min(xs)) - 2), max(0, int(min(ys)) - 2)
            x1, y1 = min(vp[2], int(max(xs)) + 3), min(vp[3], int(max(ys)) + 3)
    if x1 <= x0 or y1 <= y0:                                  # off screen
        x0, y0, x1, y1 = 0, 0, 1, 1
    dbuf = fb.read_depth(vp[0] + x0, vp[1] + y0, x1 - x0, y1 - y0)
    dtex = gpu.types.GPUTexture((x1 - x0, y1 - y0), format="R32F", data=gpu.types.Buffer("FLOAT", (x1 - x0) * (y1 - y0), dbuf))
    dorg = (float(x0), float(y0))
    for name, sim, dom in live:
        cam_world = view_inv.translation if rv3d.is_perspective else view_inv.translation + view_inv.to_3x3() @ Vector((0, 0, 1e4))
        _draw_sim(name, sim, dom, bpy.context.scene.turbo_fire, rv3d.perspective_matrix, cam_world, vp, dtex, dorg=dorg)
    for vol in vols:                    # baked playback
        if vol.hide_viewport or vol.data.get(LIVE_TAG + "_none"):
            continue
        bv = BAKED.get(vol.name)
        if bv is None or bv.N != tuple(vol[LIVE_TAG + "_grid"]):
            bv = BAKED[vol.name] = _BakedView(vol)
        try:
            bv.load(vol, sc.frame_current, sc.turbo_fire)
        except Exception as e:          # a missing / broken file: draw nothing rather than break the viewport
            print("Turbo Fire: baked playback", e)
            continue
        cam_world = view_inv.translation if rv3d.is_perspective else view_inv.translation + view_inv.to_3x3() @ Vector((0, 0, 1e4))
        _draw_sim(vol.name, bv, vol, sc.turbo_fire, rv3d.perspective_matrix, cam_world, vp, dtex, particles=False)


def _draw_sim(name, sim, dom, s, persp, cam_world, vp, dtex, mode=0.0, fdt=0.0, particles=True, dorg=(0.0, 0.0)):
    """Draw one fire into the bound framebuffer: persp = projection @ view, cam_world = the eye (far away for orthographic)"""
    if True:   # (kept: the block below is indented)
        sh = shaders()["draw"]
        box = _box(dom, sim)  # [0,1]^3 -> world
        cam = box.inverted() @ cam_world
        mvp = persp @ box
        sh.uniform_float("mvp", mvp)
        sh.uniform_float("imvp", mvp.inverted())
        sh.uniform_sampler("depth", dtex)
        view = dict(vp=tuple(float(v) for v in vp), cam=(*cam, 1.0), N=(*sim.Nf, max(sim.Nf)),
                    look=(s.live_brightness, s.live_smoke_density, DEPTH_ZERO_TO_ONE, 1.0 if mode > 3.5 else s.live_light_intensity),
                    tint=(*s.live_flame_color, 1.0),
                    flm=(1.0 if s.live_flame_source == "TEMPERATURE" else 0.0, 0.3 * max(sim.Nf) / 256.0, 0.0, 0.0),
                    dorg=(dorg[0], dorg[1], 0.0, 0.0))
        fkey = (sim.frame, _filter_key(s))
        if getattr(sim, "filter_key", None) != fkey:         # filters changed while paused, or a new baked frame
            sim._filters(s)
        _update_light(sim, box, s)
        ramps = _ramp_nodes() is not None
        smoke_mode = {"FLAT": 0.0, "TEMPERATURE": 1.0, "DENSITY": 2.0}[s.live_smoke_mode] if ramps else 0.0
        view["smk"] = (*s.live_smoke_color, 0.0 if mode > 3.5 else s.live_ambient)   # six-way maps: only the one light
        view["lgt"] = (s.live_white_core, float(s.live_toon), s.live_glow_strength, 1.0 if s.live_glow else 0.0)
        view["rmp"] = (s.live_ramp_start, s.live_ramp_end, smoke_mode, 1.0 if ramps and s.live_flame_mode == "RAMP" else 0.0)
        vd = np.array([view[k] for k in VIEW_FIELDS], np.float32).ravel()
        vubo = _UBOS.get(("view", name))
        if vubo is None:
            vubo = _UBOS[("view", name)] = gpu.types.GPUUniformBuf(vd)
        else:
            vubo.update(vd)
        sh.uniform_block("V", vubo)
        sh.uniform_sampler("ramps", _ramp_texture())
        sh.uniform_sampler("lit", sim.tex["light"])
        sh.uniform_sampler("shad", sim.tex["shad"])
        dye = "dye" in sim.tex
        sh.uniform_sampler("dye", sim.tex["dye"] if dye else _dummy3d())
        sh.uniform_sampler("velt", sim.tex["vel"])
        sh.uniform_block("U", _lights_ubo(name, box, _lights(box, s), s, dye, mode, fdt, isinstance(sim, _BakedView)))
        sh.uniform_sampler("scal", sim.tex[getattr(sim, "view", "scal")])
        gpu.state.face_culling_set("FRONT")  # back faces: the ray starts at the camera even inside the box
        gpu.state.blend_set("ALPHA_PREMULT")
        gpu.state.depth_test_set("NONE")        # occlusion is done in the shader with the depth texture
        gpu.state.depth_mask_set(False)
        space = bpy.context.space_data
        if isinstance(sim, _BakedView) or not (s.live_eevee_preview and space and space.shading.type in SHADED):   # else EEVEE draws the preview
            _box_batch(sh).draw(sh)
        gpu.state.face_culling_set("NONE")
        for slot, pset in particle_systems(s) if particles else ():
            pp, pv = _pkeys(slot)
            if pp not in sim.tex:
                continue
            ps = shaders()["part"]
            ps.uniform_float("mvp", mvp)
            ps.uniform_float("N", (*sim.Nf, 1.0))
            ps.uniform_float("vp", vp)
            kind = {"ASH": 1.0, "DEBRIS": 2.0}.get(pset.live_particles, 0.0)
            ps.uniform_float("look", (pset.live_particle_brightness, pset.live_particle_streak, kind, s.live_light_intensity * 0.8 + 0.2))
            ps.uniform_sampler("ppos", sim.tex[pp])
            ps.uniform_sampler("pvel", sim.tex[pv])
            ps.uniform_sampler("depth", dtex)
            dots = pset.live_particle_style == "DOT"
            ps.uniform_float("col0", (*pset.live_particle_color, 1.0 if pset.live_particle_color_mode == "CUSTOM" else 0.0))
            ps.uniform_float("col1", (*pset.live_particle_color_end, 1.0 if dots else 0.0))
            pxm = Vector(persp[1][:3]).length * vp[3] * 0.5   # pixels per metre at 1 m depth (the projection's vertical scale)
            ps.uniform_float("psz", (pxm, pset.live_particle_size, pset.live_particle_size_random, pset.live_particle_size_end))
            gpu.state.blend_set("ADDITIVE" if kind == 0.0 else "ALPHA")
            if dots:
                gpu.state.program_point_size_set(True)
                _part_batch(ps, points=True).draw(ps)
                gpu.state.program_point_size_set(False)
            else:
                gpu.state.line_width_set(2.0 if kind < 1.5 else 3.0)
                _part_batch(ps).draw(ps)
                gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")
        gpu.state.depth_test_set("NONE")


_PART = {}


def _part_batch(sh, points=False):
    """streaks: two vertices per particle (head, tail); dots: one"""
    if points not in _PART:
        if points:
            _PART[True] = batch_for_shader(sh, "POINTS", {"pid": np.arange(PCOUNT, dtype=np.float32), "end": np.zeros(PCOUNT, np.float32)})
        else:
            pid = np.repeat(np.arange(PCOUNT, dtype=np.float32), 2)
            end = np.tile(np.array([0.0, 1.0], np.float32), PCOUNT)
            _PART[False] = batch_for_shader(sh, "LINES", {"pid": pid, "end": end})
    return _PART[points]


BAKED = {}      # baked volume object name -> _BakedView


class _BakedView(LiveSim):
    """A finished bake drawn with the live renderer: the VDB of the current frame goes into the textures, no solver runs.
    The look (lights, ramps, glow, filters of the draw) still acts at once"""

    def __init__(self, vol):
        self.domain_name = vol.name
        self.N = tuple(int(n) for n in vol[LIVE_TAG + "_grid"])
        self.Nf = tuple(float(n) for n in self.N)
        self.vs = Vector(vol[LIVE_TAG + "_voxel"])
        self.bsize = Vector(self.N[i] * self.vs[i] for i in range(3))
        self.bmin = -self.vs * 0.5
        self.tex, self.frame, self.light_key, self.loaded, self.path = {}, 0, None, None, None
        self.shift = [0, 0, 0]
        for k in ("light", "shad"):
            t = gpu.types.GPUTexture(tuple((v + 1) // 2 for v in self.N), format="RGBA32F")
            t.filter_mode(True)
            self.tex[k] = t
        self._put("scal", np.zeros((*self.N[::-1], 4), np.float32))
        self._put("vel", np.zeros((*self.N[::-1], 4), np.float32))

    def _put(self, key, arr):
        """(nz, ny, nx, 4) float32 -> an RGBA32F 3D texture"""
        t = gpu.types.GPUTexture(self.N, format="RGBA32F", data=gpu.types.Buffer("FLOAT", arr.size, np.ascontiguousarray(arr).ravel()))
        t.filter_mode(True)
        self.tex[key] = t

    def load(self, vol, frame, s):
        import re

        import openvdb as vdb

        v = vol.data
        f = min(max(frame, v.frame_start), v.frame_start + v.frame_duration - 1)
        path = re.sub(r"\d{4}\.vdb$", f"{f:04d}.vdb", bpy.path.abspath(v.filepath))
        if path == self.path:
            return
        self.path = path
        if not os.path.isfile(path):
            return
        grids = {g.name: g for g in vdb.readAll(path)[0]}
        nx, ny, nz = self.N

        def get(name, comps=1):
            a = np.zeros((nx, ny, nz, comps) if comps > 1 else (nx, ny, nz), np.float32)
            if name in grids:
                grids[name].copyToArray(a, ijk=(0, 0, 0))
            return a.transpose(2, 1, 0, 3) if comps > 1 else a.transpose(2, 1, 0)

        sc = np.zeros((nz, ny, nx, 4), np.float32)
        sc[..., 0], sc[..., 1], sc[..., 3] = get("density"), get("temperature"), get("flame")
        self._put("scal", sc)
        vel = np.zeros((nz, ny, nx, 4), np.float32)
        vel[..., :3] = get("velocity", 3) / np.array(self.vs, np.float32) / max(s.live_speed, 1e-3)   # m/s -> voxels per sim second
        self._put("vel", vel)
        if "dye" in grids:
            w = get("dye_weight")
            dye = np.zeros((nz, ny, nx, 4), np.float32)
            dye[..., :3], dye[..., 3] = get("dye", 3) * w[..., None], w
            self._put("dye", dye)
        else:
            self.tex.pop("dye", None)
        g = next(iter(grids.values()), None)
        if g is not None:                                   # follow domain: the box of this frame
            o = g.transform.indexToWorld((0, 0, 0))
            self.bmin = Vector(o) - self.vs * 0.5
        self.frame = f
        self.light_key = None


def _sim_hash(context):
    """A fingerprint of everything that changes the simulation (not the look): stored with the bake, compared in the panel"""
    s = context.scene.turbo_fire
    keys = (TURBOFIRE_PT_live_sim.props + TURBOFIRE_PT_live_forces.props + PARTICLE_PROPS
            + ("live_speed", "live_substeps", "live_pressure_iterations", "live_quality", "live_edge_fade", "live_glow",
               "live_glow_strength", "live_glow_radius", "live_glow_detail") + FILTER_PROPS)
    vals = [repr(getattr(s, k, None)) for k in keys]
    vals += [repr([tuple(getattr(ps, k) for k in PARTICLE_PROPS) for ps in context.scene.turbo_fire_psystems])]
    for o in context.scene.objects:
        f = getattr(o, "turbo_fire_force", None)
        if f is not None and getattr(f, "kind", "NONE") != "NONE":
            vals.append(repr((o.name, tuple(getattr(f, k) for k in f.bl_rna.properties.keys() if k not in ("rna_type", "name")))))
        if o.get(LIVE_TAG + "_emitter") or getattr(o, "turbo_fire_dye", False):
            vals.append(repr((o.name, getattr(o, "turbo_fire_dye", False), tuple(getattr(o, "turbo_fire_dye_color", ())))))
    for o in _field_objects(context.scene):                # Blender force fields
        fd = o.field
        vals.append(repr((o.name, fd.type, fd.strength, fd.flow, fd.size, fd.seed, fd.falloff_power, fd.use_max_distance, fd.distance_max,
                          fd.use_min_distance, fd.distance_min, fd.shape, fd.falloff_type, fd.linear_drag, fd.quadratic_drag,
                          tuple(round(v, 5) for r in o.matrix_world for v in r))))
    import hashlib
    return hashlib.md5("|".join(vals).encode()).hexdigest()[:12]


def _baked_volumes(scene):
    return [o for o in scene.objects if o.type == "VOLUME" and o.get(LIVE_TAG + "_baked") and o.get(LIVE_TAG + "_grid")]


@bpy.app.handlers.persistent
def _load_post(_dummy):
    """A file with a bake: Baked Playback draws it without the user starting anything"""
    BAKED.clear()
    try:
        scene = bpy.context.scene
        if scene is not None and scene.turbo_fire.live_show_bake and _baked_volumes(scene):
            _ensure_draw_handler()
            _redraw()
    except (AttributeError, RuntimeError):
        pass


def _set_show_bake(self, context):
    for vol in _baked_volumes(context.scene):
        try:
            vol.hide_set(self.live_show_bake)          # one or the other: Blender's volume display or ours
        except RuntimeError:
            pass
    if not self.live_show_bake:
        BAKED.clear()
    _ensure_draw_handler()
    _redraw()


def _ensure_draw_handler():
    global _DRAW_HANDLE
    if _DRAW_HANDLE is None:
        _DRAW_HANDLE = bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_VIEW")
    global _STATUS_HANDLE
    if _STATUS_HANDLE is None:
        _STATUS_HANDLE = bpy.types.SpaceView3D.draw_handler_add(_draw_status, (), "WINDOW", "POST_PIXEL")


def _redraw():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


# ---------------------------------------------------------------- playback: one sim step per timer tick
_PLAYING = set()


_TIMELINE_T = [0.0]   # fire time not yet turned into timeline frames (Play Timeline)


def _advance_timeline(scene, s, dt):
    """Play Timeline: move the timeline along with the fire (dt seconds of fire time), so animated emitters,
    Geometry Nodes simulation zones and Scene Time follow it. Not while the timeline plays by itself"""
    if not s.live_play_timeline or any(w.screen and w.screen.is_animation_playing for w in bpy.context.window_manager.windows):
        return
    fps = scene.render.fps / scene.render.fps_base
    _TIMELINE_T[0] += dt
    n = int(_TIMELINE_T[0] * fps + 1e-6)
    if n:
        _TIMELINE_T[0] -= n / fps
        f = scene.frame_current + n
        _own_frame_set(scene, scene.frame_start if f > scene.frame_end else f)


_TL_DRIVE = {"on": False, "frame": 0}   # Play With Timeline: the timeline plays, each new frame steps the fire


def _timeline_playing():
    return any(w.screen and w.screen.is_animation_playing for w in bpy.context.window_manager.windows)


@bpy.app.handlers.persistent
def _playback_pre(scene, *_args):
    """The timeline starts playing: with Play With Timeline, the scene's live fires play with it, one step per frame"""
    s = scene.turbo_fire
    if not s.live_timeline_play:
        return
    baked = {v.get(LIVE_TAG + "_baked") for v in _baked_volumes(scene)} if s.live_show_bake else set()
    doms = []
    for o in scene.objects:
        if o.get(LIVE_TAG) and o.name not in baked:        # a fire whose bake is shown plays the bake instead
            if not isinstance(SIMS.get(o.name), LiveSim):
                new_sim(o, s)
            doms.append(o.name)
    if not doms:
        return
    _TL_DRIVE.update(on=True, frame=scene.frame_current)
    _PLAYING.update(doms)
    _ensure_draw_handler()
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick)


@bpy.app.handlers.persistent
def _playback_post(scene, *_args):
    if _TL_DRIVE["on"]:
        _TL_DRIVE["on"] = False
        _PLAYING.clear()
        _redraw()


_OWN_FRAME = [False]     # True while Turbo Fire moves the timeline itself (Move Timeline, the bake): no restart then
_LAST_FRAME = [None]


def _own_frame_set(scene, f):
    """Set the frame for Turbo Fire's own needs: going to the first frame does not restart the fires"""
    keep = _OWN_FRAME[0]
    _OWN_FRAME[0] = True
    try:
        scene.frame_set(f)
    finally:
        _OWN_FRAME[0] = keep


@bpy.app.handlers.persistent
def _frame_change(scene, *_args):
    last, _LAST_FRAME[0] = _LAST_FRAME[0], scene.frame_current
    if not _TL_DRIVE["on"]:
        # back to the first frame by hand (Jump to Start, a click in the timeline): the fires start again, as when playback loops
        if (not _OWN_FRAME[0] and scene.frame_current == scene.frame_start and last is not None and last != scene.frame_start):
            for o in scene.objects:
                if o.get(LIVE_TAG) and isinstance(SIMS.get(o.name), LiveSim):
                    new_sim(o, scene.turbo_fire)
            _redraw()
        return
    f = scene.frame_current
    n, _TL_DRIVE["frame"] = f - _TL_DRIVE["frame"], f
    s = scene.turbo_fire
    for name in list(_PLAYING):
        sim = SIMS.get(name)
        if not isinstance(sim, LiveSim) or name not in bpy.data.objects:
            _PLAYING.discard(name)
            continue
        if n < 0:                                          # looped back to the start: the fire starts again, like the animation
            if f == scene.frame_start:
                new_sim(bpy.data.objects[name], s)
            continue
        dt = s.live_speed / (scene.render.fps / scene.render.fps_base)
        t0 = time.perf_counter()
        for _ in range(min(n, 3)):                          # frames dropped to keep up: a few steps, not a backlog
            for _ in range(s.live_substeps):
                sim.step(s, dt / s.live_substeps)
        _STEP_MS[name] = (time.perf_counter() - t0) * 1000.0


def _tick():
    if not _PLAYING:
        return None
    scene = bpy.context.scene
    s = scene.turbo_fire
    if _TL_DRIVE["on"]:                                    # the timeline steps the fire (_frame_change)
        return 1.0 / 30.0
    dt = 1.0 / 24.0 * s.live_speed
    _advance_timeline(scene, s, dt)
    for name in list(_PLAYING):
        sim = SIMS.get(name)
        if sim is None or name not in bpy.data.objects:
            _PLAYING.discard(name)
            continue
        t0 = time.perf_counter()
        for _ in range(s.live_substeps):
            sim.step(s, dt / s.live_substeps)
        _STEP_MS[name] = (time.perf_counter() - t0) * 1000.0
    _redraw()
    return 1.0 / 30.0


_STEP_MS = {}       # domain name -> milliseconds of its last step (shown in the status line)
_STATUS_HANDLE = None
_KEYMAPS = []


def _draw_status():
    """Bottom left of each 3D View: is the live fire playing, its step and speed, and that Esc pauses it"""
    ctx = bpy.context
    scene = ctx.scene
    s = getattr(scene, "turbo_fire", None)
    if s is None or not s.live_show_status or not SIMS:
        return
    names = [n for n in SIMS if n in scene.objects and not isinstance(SIMS[n], _BakedView)]
    if not names:
        return
    playing = [n for n in names if n in _PLAYING]
    sim = SIMS[(playing or names)[0]]
    ui = ctx.preferences.system.ui_scale
    x = 22 * ui
    for r in ctx.area.regions:
        if r.type == "TOOLS" and r.width > 1 and ctx.preferences.system.use_region_overlap:
            x += r.width
    if playing:
        ms = max((_STEP_MS.get(n, 0.0) for n in playing), default=0.0)
        text, col = f"Turbo Fire: playing, step {sim.frame}, {ms:.1f} ms  (Esc pauses)", (1.0, 0.62, 0.25, 1.0)
    else:
        text, col = f"Turbo Fire: paused, step {sim.frame}  (Play in the sidebar)", (0.75, 0.78, 0.82, 1.0)
    if len(names) > 1:
        text += f"  [{len(playing)} of {len(names)} fires playing]"
    font = 0
    blf.size(font, 13 * ui)
    tw, th = blf.dimensions(font, text)
    y, pad = 12 * ui, 6 * ui
    x0, y0, x1, y1 = x - pad, y - pad, x + tw + pad, y + th + pad
    sh = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    sh.uniform_float("color", (0.05, 0.06, 0.08, 0.72))
    batch_for_shader(sh, "TRIS", {"pos": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]}, indices=[(0, 1, 2), (0, 2, 3)]).draw(sh)
    if playing:                                               # a small ember dot: it plays
        sh.uniform_float("color", col)
        r, cx, cy = 3.5 * ui, x0 + pad * 0.5 - 1, (y0 + y1) * 0.5
        dot = [(cx + r * math.cos(a * math.pi / 8), cy + r * math.sin(a * math.pi / 8)) for a in range(16)]
        batch_for_shader(sh, "TRI_FAN", {"pos": [(cx, cy)] + dot + [dot[0]]}).draw(sh)
    gpu.state.blend_set("NONE")
    blf.position(font, x + (2 * ui if playing else 0), y, 0)
    blf.color(font, *col)
    blf.draw(font, text)


class TURBOFIRE_OT_live_pause_all(bpy.types.Operator):
    bl_idname = "turbo_fire.live_pause_all"
    bl_label = "Pause Live Fire"
    bl_description = "Pause every playing live fire (Esc while one plays)"

    @classmethod
    def poll(cls, context):
        return bool(_PLAYING)                                    # otherwise Esc does what it always does

    def execute(self, context):
        _PLAYING.clear()
        if _TL_DRIVE["on"] and _timeline_playing():
            bpy.ops.screen.animation_cancel(restore_frame=False)
        _redraw()
        for win in context.window_manager.windows:              # the Play / Pause button
            for a in win.screen.areas:
                a.tag_redraw()
        return {"FINISHED"}


def _objs(domain, key):
    return [bpy.data.objects[n] for n in domain.get(key, []) if n in bpy.data.objects]


def fit_domain(domain, s):
    """(Re)build the domain box around its emitters: Width x the emitters' size around them, Height x above them"""

    emitters = _objs(domain, "emitters")
    if not emitters:
        return
    bpy.context.view_layer.update()
    if s.live_fit_path and not s.live_follow:             # one box around the emitters at every frame of the animation
        sc = bpy.context.scene
        keep = sc.frame_current
        n = sc.frame_end - sc.frame_start
        boxes = []
        for f in sorted(set(range(sc.frame_start, sc.frame_end + 1, max(1, n // 24))) | {sc.frame_end}):
            _own_frame_set(sc, f)
            boxes.append(_fit_box(*_world_bounds(emitters), s, _jet(s, [o.name for o in emitters])))
        _own_frame_set(sc, keep)
        b0 = Vector(tuple(min(b[0][i] for b in boxes) for i in range(3)))
        b1 = Vector(tuple(max(b[1][i] for b in boxes) for i in range(3)))
    else:
        b0, b1 = _fit_box(*_world_bounds(emitters), s, _jet(s, [o.name for o in emitters]))
    c = (b0 + b1) * 0.5
    mesh = domain.data
    mesh.clear_geometry()
    mesh.from_pydata([(x, y, z) for z in (b0.z - c.z, b1.z - c.z) for y in (b0.y - c.y, b1.y - c.y) for x in (b0.x - c.x, b1.x - c.x)],
                     [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)], [])
    domain.matrix_world = Matrix.Translation(c)
    bpy.context.view_layer.update()


def _world_bounds(objs):
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def _cache_dir(name):
    """turbo_fire_cache/<name> next to the .blend file (the system's temporary folder for an unsaved file)"""
    base = bpy.path.abspath("//") if bpy.data.filepath else tempfile.gettempdir()
    return os.path.join(base, "turbo_fire_cache", bpy.path.clean_name(name))


def _jet(s, names):
    """The Jet in world space: with Jet Follows Rotation, turned by the first emitter's rotation (its local axes)"""
    j = Vector(s.live_jet)
    if s.live_jet_rotate and j.length > 0.0:
        ob = next((bpy.data.objects[n] for n in names if n in bpy.data.objects), None)
        if ob is not None:
            j = ob.matrix_world.to_quaternion() @ j
    return j


def _fit_box(lo, hi, s, jet=None):
    """World corners of the box around emitters with these bounds: Width x their size around, Height x above"""
    size = hi - lo
    span = max(math.sqrt(max(size.x, 0.01) * max(size.y, 0.01)), max(size) * 0.5, 0.1)   # the footprint: a long log is not a big fire
    if s.live_expansion > 0.8:
        span = max(span, max(size))                               # a blast grows with the whole emitter
    c = (lo + hi) / 2
    hx, hy = size.x * 0.5 + span * s.live_width * 0.5, size.y * 0.5 + span * s.live_width * 0.5   # room around it on each side
    half = max(hx, hy)
    z0, z1 = lo.z - span * 0.25, hi.z + span * s.live_height
    jet = Vector(s.live_jet) if jet is None else jet
    push = jet + Vector(s.live_wind) * 0.5                       # where the fire is blown to
    if push.length > 1e-6:
        d = push.normalized()
        if d.z < -0.7:                                            # pointing down (a rocket): the room goes below
            z0, z1 = lo.z - span * s.live_height, hi.z + span * 0.5
        horiz = Vector((d.x, d.y, 0.0))
        if horiz.length > 0.3:                                    # sideways: a longer box on that side
            c = c + Vector((horiz.x * hx, horiz.y * hy, 0.0)) * 0.75   # the emitter near the upwind wall
            half *= 1.4
            hx, hy = hx * 1.4, hy * 1.4
    if s.live_smoke_weight >= 8.0 and s.live_buoyancy <= 1.0:     # a heavy fluid falls and pools: down to the ground (z = 0)
        z0 = 0.0 if lo.z >= -1e-3 else lo.z - span * s.live_height      # below the ground: room below it
        z1 = hi.z + span * (s.live_height if jet.z > 0.5 else 0.75)   # a fountain needs room above too
    return Vector((c.x - hx, c.y - hy, z0)), Vector((c.x + hx, c.y + hy, z1))


def new_sim(domain, s, refit=False):
    """A fresh simulation for this domain (replaces the running one)"""
    if refit and not domain.get(LIVE_TAG + "_manual_box"):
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
    doms = [o for o in context.scene.objects if o.get(LIVE_TAG)]   # else the scene's fire: a playing one, or the first
    return next((o for o in doms if o.name in _PLAYING), doms[0] if doms else None)


def sc_objs(context):
    return context.scene.objects


def _fresh_selection(context):
    """Selected meshes that are not part of a live fire yet (Start makes a new fire from them)"""
    return [o for o in context.selected_objects if o.type in EMITTER_TYPES
            and not any(o.get(LIVE_TAG + k) for k in ("", "_emitter", "_baked"))]


def _sim_for(domain, context):
    sim = SIMS.get(domain.name)
    if sim is None:  # e.g. after reloading the file: rebuild from the stored emitter list
        sim = new_sim(domain, context.scene.turbo_fire)
    return sim


class TURBOFIRE_OT_live_start(bpy.types.Operator):
    bl_idname = "turbo_fire.live_start"
    bl_label = "Live GPU Fire"
    bl_description = ("Set the selected meshes on fire with the GPU solver: it runs live in the viewport, no bake. "
                      "With nothing selected: a new emitter that suits the preset, at the 3D cursor")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def execute(self, context):
        s = context.scene.turbo_fire
        emitters = [o for o in context.selected_objects if o.type in EMITTER_TYPES and not o.get(LIVE_TAG)]
        if not emitters:
            emitters = [_new_emitter(context, s)]
            emitters[0][AUTO_EMITTER] = _emitter_shape(s)       # made by us: a preset may reshape it
        domain = bpy.data.objects.new(f"{emitters[0].name}_LiveFire", bpy.data.meshes.new("TurboFireLive"))
        context.collection.objects.link(domain)
        domain[LIVE_TAG] = True
        domain["emitters"] = [o.name for o in emitters]
        domain.hide_render = True
        for o in emitters:
            o[LIVE_TAG + "_emitter"] = domain.name
        _preset_forces(context, s, domain)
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


AUTO_EMITTER = LIVE_TAG + "_auto_emitter"   # on emitters Turbo Fire made itself: the shape they have


def _emitter_shape(s):
    """The emitter shape the current preset asks for: its own (RING, CLUSTER ..) or its category's"""
    return PRESETS.get(s.live_preset, (0, 0, 0, {}))[3].get("emitter") or s.live_preset_category


def _reshape_auto_emitter(context, s, domain):
    """A fire whose only emitter Turbo Fire made: give it the shape the new preset wants (a ring for the portal ..).
    The user's own emitters are never changed"""
    names = [n for n in domain.get("emitters", []) if n in bpy.data.objects]
    if len(names) != 1:
        return
    ob = bpy.data.objects[names[0]]
    want = _emitter_shape(s)
    if ob.type != "MESH" or AUTO_EMITTER not in ob or ob[AUTO_EMITTER] == want:
        return
    cur = context.scene.cursor.location.copy()
    lift = {"CLOUD": 2.0, "LIQUID": 1.5, "EXPLOSION": 0.4, "JET": 0.15, "MAGIC": 0.25, "FIRE": 0.1, "SMOKE": 0.1,
            "RING": 0.1, "DISC": 0.03, "CLUSTER": 0.35, "PUFFS": 2.0, "SHEET": 2.0, "GROUND_SHEET": 0.1,
            "TIP": 0.3, "BOWL": 0.6}               # how high _new_emitter puts each shape
    old = lift.get(ob[AUTO_EMITTER], 0.0) * ob.scale.x
    context.scene.cursor.location = ob.location - Vector((0.0, 0.0, old))   # where it was made
    try:
        tmp = _new_emitter(context, s)
    finally:
        context.scene.cursor.location = cur
    old_me = ob.data
    ob.data, ob.location, ob.scale = tmp.data, tmp.location, tmp.scale
    bpy.data.objects.remove(tmp)
    if old_me.users == 0:
        bpy.data.meshes.remove(old_me)
    ob[AUTO_EMITTER] = want


def _emitter_material():
    """One black material for the emitters Turbo Fire makes: they don't shine through the fire"""
    mat = bpy.data.materials.get("Turbo Fire Emitter")
    if mat is None:
        mat = bpy.data.materials.new("Turbo Fire Emitter")
        mat.diffuse_color = (0.02, 0.02, 0.02, 1.0)          # Solid shading
        mat.roughness = 0.8
        mat.use_nodes = True
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.01, 0.01, 0.01, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.8
    return mat


def _new_emitter(context, s):
    """A simple emitter mesh at the 3D cursor, shaped for the preset's category"""
    ob = _new_emitter_mesh(context, s)
    if ob.type == "MESH" and not ob.data.materials:
        ob.data.materials.append(_emitter_material())
    return ob


def _new_emitter_mesh(context, s):
    import bmesh

    cat = s.live_preset_category
    over = PRESETS.get(s.live_preset, (0, 0, 0, {}))[3]
    if over.get("emitter"):
        ob = _shaped_emitter(context, over["emitter"])
        ob.scale = (over.get("emitter_scale", 1.0),) * 3
        return ob
    name = {"FIRE": "Fire Emitter", "EXPLOSION": "Blast Emitter", "SMOKE": "Smoke Emitter", "JET": "Jet Nozzle", "CLOUD": "Cloud Emitter",
            "LIQUID": "Liquid Spout"}.get(cat, "Emitter")
    bm = bmesh.new()
    if cat == "CLOUD":                                       # a flat blob up in the air
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.6)
        bmesh.ops.scale(bm, vec=(1.4, 1.0, 0.55), verts=bm.verts)
        lift = 2.0
    elif cat == "LIQUID":                                    # a small spout above the ground
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.12)
        lift = 1.5
    elif cat == "EXPLOSION":
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.4)
        lift = 0.4
    elif cat == "JET":
        bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=0.12, radius2=0.12, depth=0.3)
        lift = 0.15
    elif cat == "MAGIC":
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.25)
        lift = 0.25
    else:                                                    # fire / smoke: a low, round bed
        bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=0.4, radius2=0.35, depth=0.2)
        lift = 0.1
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    context.collection.objects.link(ob)
    ob.location = context.scene.cursor.location + Vector((0.0, 0.0, lift))
    return ob


def _shaped_emitter(context, shape):
    """The emitter a preset asks for: RING (a flat torus: portals, fire rings) or DISC (a thin round pad on the ground: tornadoes)"""
    import bmesh

    bm = bmesh.new()
    if shape == "RING":
        name, lift, R, r, nu, nv = "Ring Emitter", 0.1, 0.7, 0.07, 48, 8
        grid = [[bm.verts.new(((R + r * math.cos(v * 2 * math.pi / nv)) * math.cos(u * 2 * math.pi / nu),
                               (R + r * math.cos(v * 2 * math.pi / nv)) * math.sin(u * 2 * math.pi / nu),
                               r * math.sin(v * 2 * math.pi / nv))) for v in range(nv)] for u in range(nu)]
        for u in range(nu):
            for v in range(nv):
                bm.faces.new((grid[u][v], grid[(u + 1) % nu][v], grid[(u + 1) % nu][(v + 1) % nv], grid[u][(v + 1) % nv]))
    elif shape in ("CLUSTER", "PUFFS"):
        # several balls of different sizes: blasts that go off in several places, clouds made of puffs (flat bottom)
        import random
        rng = random.Random(7)
        if shape == "CLUSTER":
            name, lift, n, spread, rr = "Cluster Emitter", 0.35, 6, (0.5, 0.5, 0.2), (0.14, 0.32)
        else:
            name, lift, n, spread, rr = "Cloud Puffs", 2.0, 9, (1.1, 0.55, 0.15), (0.28, 0.55)
        for i in range(n):
            r = rng.uniform(*rr) if i else rr[1]
            c = Vector((0.0, 0.0, 0.0)) if i == 0 else Vector(rng.uniform(-1, 1) * spread[j] for j in range(3))
            if shape == "PUFFS":
                c.z += r * 0.5 - rr[1] * 0.5                       # bottoms near one height
            geom = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=r)
            bmesh.ops.translate(bm, vec=c, verts=geom["verts"])
        if shape == "PUFFS":
            floor = -rr[1] * 0.35
            for v in bm.verts:                                     # a flat base, like real cumulus
                v.co.z = max(v.co.z, floor)
    elif shape == "TIP":                                   # a tiny glowing tip: cigarette, incense, a smoking wick (thin wisps)
        name, lift = "Smoke Tip", 0.3
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=0.03)   # ~12 voxels: Solid Emitters can neck the smoke
    elif shape == "BOWL":                                  # a raised round pad: fog that pours over the rim (dry ice)
        name, lift = "Fog Bowl", 0.6
        bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=0.3, radius2=0.3, depth=0.08)
    elif shape in ("SHEET", "GROUND_SHEET"):                 # a long, thin sheet across the wind: cirrus streaks, a fog bank
        name, lift = ("Cloud Sheet", 2.0) if shape == "SHEET" else ("Fog Sheet", 0.1)
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(2.0, 6.2, 0.19), verts=bm.verts)
    else:
        name, lift = "Disc Emitter", 0.03
        bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=0.5, radius2=0.5, depth=0.06)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for poly in me.polygons:
        poly.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    context.collection.objects.link(ob)
    ob.location = context.scene.cursor.location + Vector((0.0, 0.0, lift))
    return ob


PRESET_FORCE_TAG = LIVE_TAG + "_preset_force"   # on force objects a preset made: the name of their live domain


def _preset_forces(context, s, domain):
    """Remove the forces the last preset made for this fire, make the ones the current preset lists ("forces": [dict(kind=..)]).
    They sit at the first emitter (sizes and offsets in multiples of its radius) and are parented to it, so they move with it.
    kind: RING / LINE / EDDIES (Turbo Fire forces) or a Blender field type (VORTEX, FORCE, TURBULENCE, WIND)"""
    for o in [o for o in bpy.data.objects if o.get(PRESET_FORCE_TAG) == domain.name]:
        bpy.data.objects.remove(o)
    specs = PRESETS.get(s.live_preset, (0, 0, 0, {}))[3].get("forces", [])
    em = next((bpy.data.objects[n] for n in domain.get("emitters", []) if n in bpy.data.objects), None)
    if not specs or em is None:
        return
    bb = [em.matrix_world @ Vector(c) for c in em.bound_box]
    lo = Vector([min(c[i] for c in bb) for i in range(3)])
    hi = Vector([max(c[i] for c in bb) for i in range(3)])
    rad = max(hi.x - lo.x, hi.y - lo.y) / 2.0 or 0.5
    base = Vector(((lo.x + hi.x) / 2.0, (lo.y + hi.y) / 2.0, lo.z))
    colls = list(domain.users_collection) or [context.scene.collection]
    for k, sp in enumerate(specs):
        kind = sp["kind"]
        ob = bpy.data.objects.new(f"TF {s.live_preset.title()} {kind.title()}", None)
        for c in colls:
            c.objects.link(ob)
        ob[PRESET_FORCE_TAG] = domain.name
        ob.hide_render = True
        ob.location = base + Vector(sp.get("offset", (0.0, 0.0, 0.0))) * rad
        ob.rotation_euler = sp.get("rotation", (0.0, 0.0, 0.0))
        ob.empty_display_size = sp.get("size", 1.0) * rad
        if sp.get("full_height"):                              # a line up the whole box: from the base to near its top
            top = hi.z + s.live_height * max(hi - lo)            # the room above the emitter the box will get (it may not be sized yet)
            half = max(0.1, (top - base.z) * 0.45)
            ob.location.z = base.z + half
            ob.empty_display_size = half
        if kind in ("RING", "LINE", "EDDIES"):
            ob.empty_display_type = {"LINE": "SINGLE_ARROW", "RING": "CIRCLE"}.get(kind, "CUBE")
            f = ob.turbo_fire_force
            f.kind = kind
            f.strength, f.flow = sp.get("strength", 4.0), sp.get("flow", 0.0)
            f.radius = sp.get("reach", 0.5) * rad
        else:
            ob.empty_display_type = "PLAIN_AXES"
            with context.temp_override(object=ob, active_object=ob, selected_objects=[ob], selected_editable_objects=[ob]):
                bpy.ops.object.forcefield_toggle()             # an empty made in code has no field settings until this
            fd = ob.field
            fd.type = kind
            fd.strength, fd.flow = sp.get("strength", 4.0), sp.get("flow", 0.0)
            fd.falloff_type = sp.get("falloff", "SPHERE")
            fd.falloff_power = sp.get("power", 0.0)
            if "max_distance" in sp:
                fd.use_max_distance, fd.distance_max = True, sp["max_distance"] * rad
            if kind == "TURBULENCE":
                fd.size = sp.get("noise_size", 0.5) * rad
            fc = s.live_field_collection
            if fc is not None and ob.name not in fc.objects:
                fc.objects.link(ob)
        ob.parent = em
        ob.matrix_parent_inverse = em.matrix_world.inverted()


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
        if context.scene.turbo_fire.live_timeline_play:      # the timeline plays the fire: play / stop the timeline
            if _timeline_playing():
                bpy.ops.screen.animation_cancel(restore_frame=False)
            else:
                bpy.ops.screen.animation_play()
            return {"FINISHED"}
        if domain.name in _PLAYING:
            _PLAYING.discard(domain.name)
        else:
            _PLAYING.add(domain.name)
            if not bpy.app.timers.is_registered(_tick):
                bpy.app.timers.register(_tick)
        return {"FINISHED"}


class TurboFireForce(bpy.types.PropertyGroup):
    kind: bpy.props.EnumProperty(name="Force", items=[("NONE", "None", ""), ("LINE", "Line Force", "Pushes the flow away from a line (negative: pulls it in), Flow carries it along"),
                                                       ("EDDIES", "Eddies", "Short-lived swirls that drift around inside the box"),
                                                       ("RING", "Ring Force", "Rolls the flow around a ring (smoke rings, portals) and spins it around the ring's axis"),
                                                       ("FIELD", "Vector Field", "A .fga vector field, inside the box")], default="NONE")
    strength: bpy.props.FloatProperty(name="Strength", default=4.0, soft_min=-30.0, soft_max=30.0,
                                      description="Line Force: push away (negative pulls in), m/s². Eddies: swirl, m/s². Ring Force: roll around the ring, up through the middle (negative: down), m/s². Vector Field: scales its velocities")
    radius: bpy.props.FloatProperty(name="Radius", default=1.0, min=0.01, soft_max=10.0, subtype="DISTANCE", unit="LENGTH",
                                    description="Line Force: how far from the line it reaches. Eddies: size of one swirl. Ring Force: how far from the ring it reaches")
    flow: bpy.props.FloatProperty(name="Flow", default=0.0, soft_min=-30.0, soft_max=30.0, description="Line Force: carry the flow along the line (its arrow). Ring Force: spin the flow around the ring's axis (negative: the other way). m/s²")
    count: bpy.props.IntProperty(name="Most At Once", default=6, min=1, max=16, description="How many eddies there are at the same time")
    life: bpy.props.FloatProperty(name="Life", default=1.5, min=0.1, soft_max=10.0, subtype="TIME_ABSOLUTE", description="Seconds one eddy lasts")
    filepath: bpy.props.StringProperty(name="File", subtype="FILE_PATH", description="The .fga vector field file")
    steer: bpy.props.FloatProperty(name="Steer", default=2.0, min=0.0, soft_max=20.0,
                                   description="How fast the flow turns to the field's velocity (per second). It never gets faster than the field")
    push: bpy.props.FloatProperty(name="Push", default=0.0, min=0.0, soft_max=10.0, description="Keep accelerating the flow along the field (per second)")
    z_fastest: bpy.props.BoolProperty(name="Z Fastest", default=False, description="The file lists Z first: try this if the field looks scrambled")


class TurboFireEmitter(bpy.types.PropertyGroup):
    """One emitter's own settings. They multiply the fire's settings (and the tf_ Geometry Nodes attributes)"""
    show_expanded: bpy.props.BoolProperty(name="Show Settings", default=False, options=set(), description="Show this emitter's own settings")
    fuel: bpy.props.FloatProperty(name="Fuel", default=1.0, min=0.0, soft_max=4.0, description="How much fuel this emitter gives off. 1: as the panel says, 0: none")
    smoke: bpy.props.FloatProperty(name="Smoke", default=1.0, min=0.0, soft_max=4.0, description="How much smoke this emitter gives off. 1: as the panel says, 0: none")
    heat: bpy.props.FloatProperty(name="Heat", default=1.0, min=0.0, soft_max=4.0, description="How hot this emitter's gas is. At 0 its fuel does not ignite")
    particles: bpy.props.FloatProperty(name="Particles", default=1.0, min=0.0, soft_max=4.0, description="How many sparks or embers this emitter gives off. 1: the particle Rate, 0: none")
    use_frames: bpy.props.BoolProperty(name="Only Between Frames", default=False, description="This emitter gives off fire only from Start to End")
    frame_start: bpy.props.IntProperty(name="Start", default=1, description="First frame this emitter gives off fire")
    frame_end: bpy.props.IntProperty(name="End", default=50, description="Last frame this emitter gives off fire")


def _draw_emitter_settings(layout, o):
    """The expandable row of one emitter's own settings in the Emitters box"""
    e = o.turbo_fire_emitter
    col = layout.column(align=True)
    for p in ("fuel", "smoke", "heat", "particles"):
        col.prop(e, p)
    col.prop(e, "use_frames")
    row = col.row(align=True)
    row.active = e.use_frames                                # greyed out while off (still editable, like Blender does)
    row.prop(e, "frame_start")
    row.prop(e, "frame_end")


class TURBOFIRE_OT_live_add_force(bpy.types.Operator):
    bl_idname = "turbo_fire.live_add_force"
    bl_label = "Add Force"
    bl_description = "Add a force object for the live fire at the 3D cursor"
    bl_options = {"REGISTER", "UNDO"}
    kind: bpy.props.EnumProperty(items=[("LINE", "Line Force", ""), ("EDDIES", "Eddies", ""), ("RING", "Ring Force", ""), ("FIELD", "Vector Field", "")])

    def execute(self, context):
        name = {"LINE": "TF Line Force", "EDDIES": "TF Eddies", "RING": "TF Ring Force", "FIELD": "TF Vector Field"}[self.kind]
        ob = bpy.data.objects.new(name, None)
        ob.empty_display_type = {"LINE": "SINGLE_ARROW", "RING": "CIRCLE"}.get(self.kind, "CUBE")
        ob.empty_display_size = 1.0
        ob.location = context.scene.cursor.location
        context.collection.objects.link(ob)
        f = ob.turbo_fire_force
        f.kind = self.kind
        if self.kind == "EDDIES":
            f.strength, f.radius = 6.0, 0.5
        elif self.kind == "RING":
            f.strength, f.radius, f.flow = 6.0, 0.5, 0.0
        elif self.kind == "FIELD":
            f.strength = 1.0
        for o in context.selected_objects:
            o.select_set(False)
        ob.select_set(True)
        context.view_layer.objects.active = ob
        return {"FINISHED"}


class TURBOFIRE_PT_force(bpy.types.Panel):
    bl_label = "Turbo Fire Force"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "object"

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == "EMPTY" and context.object.turbo_fire_force.kind != "NONE"

    def draw(self, context):
        _draw_force(self.layout, context.object)


# Blender's own force field objects (Add > Force Field) the live fire follows, -> kind in the shader
BLENDER_FIELDS = {"FORCE": 1, "WIND": 2, "VORTEX": 3, "TURBULENCE": 4, "DRAG": 5}


def _blender_field(o):
    fd = getattr(o, "field", None)
    return fd is not None and fd.type in BLENDER_FIELDS and not o.get(LIVE_TAG)


def _field_objects(scene):
    """The force fields the live fire follows: those in Field Collection, or every one in the scene"""
    coll = scene.turbo_fire.live_field_collection
    return [o for o in (coll.all_objects if coll else scene.objects) if _blender_field(o)]


def _draw_blender_field(layout, ob):
    fd = ob.field
    col = layout.column()
    col.use_property_split = True
    col.use_property_decorate = False
    if fd.type == "DRAG":
        col.prop(fd, "linear_drag", text="Linear")
        col.prop(fd, "quadratic_drag", text="Quadratic")
    else:
        col.prop(fd, "strength")
        col.prop(fd, "flow")
        if fd.type == "TURBULENCE":
            col.prop(fd, "size")
            col.prop(fd, "seed")
    col.prop(fd, "falloff_power", text="Falloff Power")
    row = col.row(heading="Max Distance")
    row.prop(fd, "use_max_distance", text="")
    sub = row.row()
    sub.active = fd.use_max_distance
    sub.prop(fd, "distance_max", text="")


def _draw_force(layout, ob):
    f = ob.turbo_fire_force
    col = layout.column()
    col.use_property_split = True
    col.use_property_decorate = False
    col.prop(f, "kind")
    if f.kind == "LINE":
        for p in ("strength", "flow", "radius"):
            col.prop(f, p)
        col.label(text="The line runs along the arrow; its length is the empty's Size x 2", icon="INFO")
    elif f.kind == "EDDIES":
        for p in ("strength", "radius", "count", "life"):
            col.prop(f, p)
    elif f.kind == "RING":
        col.prop(f, "strength", text="Roll")
        col.prop(f, "flow", text="Spin")
        col.prop(f, "radius", text="Reach")
        col.label(text="The ring is the empty's circle: scale the empty to size it", icon="INFO")
    elif f.kind == "FIELD":
        for p in ("filepath", "strength", "steer", "push", "z_fastest"):
            col.prop(f, p)
        if f.filepath and _field_texture(f) is None:
            col.label(text="The file can't be read (see the console)", icon="ERROR")


EMITTER_GROUP = "Turbo Fire Emitter"


def emitter_group():
    """The 'Turbo Fire Emitter' Geometry Nodes group: one node that stores every tf_ attribute from its inputs
    (fields: plug noise, Scene Time, a simulation zone... into them). Made once per file"""
    ng = bpy.data.node_groups.get(EMITTER_GROUP)
    if ng is not None and ng.bl_idname == "GeometryNodeTree":
        return ng
    ng = bpy.data.node_groups.new(EMITTER_GROUP, "GeometryNodeTree")
    ng.description = "Stores the attributes Turbo Fire reads from an emitter: how much fuel, smoke, heat and sparks each point gives off, its gas velocity and smoke colour"
    ng.is_modifier = True
    io = ng.interface
    io.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    io.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    specs = (("Fuel", "NodeSocketFloat", 1.0, "Fuel given off here (1 = the panel's Fuel, 0 = none)"),
             ("Smoke", "NodeSocketFloat", 1.0, "Smoke given off here (1 = the panel's amount)"),
             ("Heat", "NodeSocketFloat", 1.0, "Heat given off here (1 = the panel's amount)"),
             ("Particles", "NodeSocketFloat", 1.0, "Sparks / embers born here (1 = the particle Rate, 0 = none)"),
             ("Use Velocity", "NodeSocketBool", False, "The gas leaves each point with Velocity"),
             ("Velocity", "NodeSocketVector", (0.0, 0.0, 2.0), "Metres per second, in the object's axes"),
             ("Use Color", "NodeSocketBool", False, "The smoke takes Color"),
             ("Color", "NodeSocketColor", (1.0, 0.4, 0.1, 1.0), "Colour of the smoke given off here"),
             ("Particle Life", "NodeSocketFloat", 1.0, "Sparks / embers born here live this many times the particle Life"),
             ("Use Particle Velocity", "NodeSocketBool", False, "Sparks / embers born here start with Particle Velocity"),
             ("Particle Velocity", "NodeSocketVector", (0.0, 0.0, 4.0), "Start speed and direction of the sparks / embers, m/s in the object's axes"))
    for name, typ, dflt, desc in specs:
        it = io.new_socket(name, in_out="INPUT", socket_type=typ)
        it.default_value = dflt
        it.description = desc
        if typ == "NodeSocketFloat":
            it.min_value = 0.0
    N, L = ng.nodes, ng.links
    gin, gout = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    gin.location, gout.location = (-900, 0), (1900, 0)
    geo = gin.outputs["Geometry"]
    x = -600
    for attr, sock, dtype, switch in (("tf_fuel", "Fuel", "FLOAT", None), ("tf_smoke", "Smoke", "FLOAT", None), ("tf_heat", "Heat", "FLOAT", None),
                                      ("tf_particles", "Particles", "FLOAT", None), ("tf_velocity", "Velocity", "FLOAT_VECTOR", "Use Velocity"),
                                      ("tf_color", "Color", "FLOAT_COLOR", "Use Color"), ("tf_particle_life", "Particle Life", "FLOAT", None),
                                      ("tf_particle_velocity", "Particle Velocity", "FLOAT_VECTOR", "Use Particle Velocity")):
        st = N.new("GeometryNodeStoreNamedAttribute")
        st.location, st.label = (x, 0), attr
        st.data_type, st.domain = dtype, "POINT"
        st.inputs["Name"].default_value = attr
        L.new(geo, st.inputs["Geometry"])
        L.new(gin.outputs[sock], st.inputs["Value"])
        if switch:                                         # stored only when asked: a stored velocity / colour always counts
            sw = N.new("GeometryNodeSwitch")
            sw.input_type = "GEOMETRY"
            sw.location = (x + 180, -220)
            L.new(gin.outputs[switch], sw.inputs["Switch"])
            L.new(geo, sw.inputs["False"])
            L.new(st.outputs["Geometry"], sw.inputs["True"])
            geo = sw.outputs[0]
            x += 360
        else:
            geo = st.outputs["Geometry"]
            x += 200
    L.new(geo, gout.inputs["Geometry"])
    return ng


class TURBOFIRE_OT_live_emitter_nodes(bpy.types.Operator):
    bl_idname = "turbo_fire.live_emitter_nodes"
    bl_label = "Add Emitter Attributes"
    bl_description = ("Add the 'Turbo Fire Emitter' Geometry Nodes modifier to the selected emitters: fuel, smoke, heat, sparks, velocity "
                      "and colour per point. Plug fields into it, or use it as a node in your own node tree (Add > Group)")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return any(o.type in ("MESH", "CURVE", "FONT") and not o.get(LIVE_TAG) for o in context.selected_objects)

    def execute(self, context):
        ng = emitter_group()
        n = 0
        for o in context.selected_objects:
            if o.type not in ("MESH", "CURVE", "FONT") or o.get(LIVE_TAG):
                continue
            if any(m.type == "NODES" and m.node_group == ng for m in o.modifiers):
                continue
            o.modifiers.new(EMITTER_GROUP, "NODES").node_group = ng
            n += 1
        self.report({"INFO"}, "Added to %d object(s)" % n)
        return {"FINISHED"}


class TURBOFIRE_OT_live_add_field(bpy.types.Operator):
    bl_idname = "turbo_fire.live_add_field"
    bl_label = "Add Force Field"
    bl_description = "Add one of Blender's force fields in the middle of the fire's box. The live fire follows Wind, Vortex, Force, Turbulence and Drag fields"
    bl_options = {"REGISTER", "UNDO"}
    kind: bpy.props.EnumProperty(items=[(k, k.title(), "") for k in BLENDER_FIELDS])

    def execute(self, context):
        domain = find_live_domain(context)
        loc = domain.matrix_world @ (sum((Vector(c) for c in domain.bound_box), Vector()) / 8.0) if domain else context.scene.cursor.location
        if context.object and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.effector_add(type=self.kind, location=loc)
        ob = context.active_object
        if self.kind == "WIND":                                 # blow sideways (+X), not up into the fire
            ob.rotation_euler = (0.0, math.radians(90.0), 0.0)
            ob.field.strength = 4.0
        elif self.kind == "VORTEX":
            ob.field.strength = 6.0
        elif self.kind == "TURBULENCE":
            ob.field.strength, ob.field.size = 6.0, 0.5
        elif self.kind == "DRAG":
            ob.field.linear_drag = 1.0
        return {"FINISHED"}


class TURBOFIRE_OT_live_step(bpy.types.Operator):
    bl_idname = "turbo_fire.live_step"
    bl_label = "Step"
    bl_description = "Pause and advance the live simulation by one frame, to look at it closely"

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def execute(self, context):
        domain = find_live_domain(context)
        sim = _sim_for(domain, context)
        if sim is None:
            return {"CANCELLED"}
        _PLAYING.discard(domain.name)
        _ensure_draw_handler()
        s = context.scene.turbo_fire
        _advance_timeline(context.scene, s, 1.0 / 24.0 * s.live_speed)
        for _ in range(s.live_substeps):
            sim.step(s, 1.0 / 24.0 * s.live_speed / s.live_substeps)
        _redraw()
        return {"FINISHED"}


class TURBOFIRE_OT_live_render_sun(bpy.types.Operator):
    bl_idname = "turbo_fire.live_render_sun"
    bl_label = "Add Render Sun"
    bl_description = ("Add a Sun lamp along the viewport key light (Light Direction), as strong as the viewport shows it: "
                      "renders of the bake are then lit like the viewport. Click again after changing the key light")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.turbo_fire
        ob = bpy.data.objects.get("TurboFire Sun")
        if ob is None or ob.type != "LIGHT":
            ob = bpy.data.objects.new("TurboFire Sun", bpy.data.lights.new("TurboFire Sun", "SUN"))
            context.scene.collection.objects.link(ob)
        d = Vector(s.live_light_dir).normalized()
        ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler()        # a Sun shines along its -Z: +Z points at the light
        ob.data.energy = (1.0 - s.live_ambient) / (LIGHT_NORM * max(s.live_scene_gain, 1e-3))   # the viewport stays as it was
        ob.data.angle = 0.1
        for dom in (o for o in context.scene.objects if o.get(LIVE_TAG)):
            ob.location = dom.matrix_world.translation + d * 6.0
            break
        self.report({"INFO"}, f"{ob.name}: strength {ob.data.energy:.2f}")
        _redraw()
        return {"FINISHED"}


_BOX_GIZMO_COLORS = ((1.0, 0.2, 0.1), (1.0, 0.2, 0.1), (0.2, 1.0, 0.1), (0.2, 1.0, 0.1), (0.2, 0.1, 1.0), (0.2, 0.1, 1.0))


class TURBOFIRE_GGT_domain_box(bpy.types.GizmoGroup):
    """Six handles on the faces of the selected live domain's box: drag one to move that side"""
    bl_idname = "TURBOFIRE_GGT_domain_box"
    bl_label = "Turbo Fire Domain Box"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT", "SCALE"}

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return (ob is not None and ob.get(LIVE_TAG) and ob.type == "MESH" and ob.mode == "OBJECT" and ob.select_get()
                and context.scene.turbo_fire.live_box_gizmo and len(ob.data.vertices) > 0)

    def setup(self, context):
        self.handles = []
        for i, col in enumerate(_BOX_GIZMO_COLORS):
            gz = self.gizmos.new("GIZMO_GT_arrow_3d")
            gz.target_set_handler("offset", get=lambda: 0.0, set=lambda v, i=i: self._drag(i, v))
            gz.draw_style = "CROSS"
            gz.use_draw_value = True
            gz.color, gz.alpha = col, 0.9
            gz.color_highlight, gz.alpha_highlight = (1.0, 1.0, 1.0), 1.0
            gz.scale_basis = 0.4
            self.handles.append(gz)
        self.start = None

    def invoke_prepare(self, context, gizmo):
        ob = context.active_object
        co = np.empty(len(ob.data.vertices) * 3, np.float32)
        ob.data.vertices.foreach_get("co", co)
        self.start = (ob.name, co.reshape(-1, 3))

    def _drag(self, i, value):
        """Move the box side i (-x, +x, -y, +y, -z, +z) out by value (world units) from where the drag started"""
        ob = bpy.context.active_object
        if ob is None or self.start is None or self.start[0] != ob.name:
            return
        co = self.start[1].copy()
        axis, sign = i // 2, (-1.0 if i % 2 == 0 else 1.0)
        lo, hi = co[:, axis].min(), co[:, axis].max()
        span = max(hi - lo, 1e-6)
        d = value / max(ob.matrix_world.to_scale()[axis], 1e-6)       # world -> the mesh's units
        low, high = co[:, axis] < lo + span * 1e-3, co[:, axis] > hi - span * 1e-3
        if axis < 2 and bpy.context.scene.turbo_fire.live_box_symmetric:   # X, Y: both sides move, the centre stays
            d = max(d, -span * 0.475)                               # keep at least a sliver of the box
            co[low, axis], co[high, axis] = lo - d, hi + d
        elif sign < 0:
            co[low, axis] = min(lo - d, hi - span * 0.05)
        else:
            co[high, axis] = max(hi + d, lo + span * 0.05)
        ob.data.vertices.foreach_set("co", co.ravel())
        ob.data.update()
        _BOX_GIZMO_USED[0] = True

    def draw_prepare(self, context):
        ob = context.active_object
        if ob is None or not self.handles:
            return
        bb = [Vector(c) for c in ob.bound_box]
        lo = Vector((min(c.x for c in bb), min(c.y for c in bb), min(c.z for c in bb)))
        hi = Vector((max(c.x for c in bb), max(c.y for c in bb), max(c.z for c in bb)))
        mid = (lo + hi) * 0.5
        mw = ob.matrix_world
        rot = mw.to_quaternion().to_matrix()
        for i, gz in enumerate(self.handles):
            axis, sign = i // 2, (-1.0 if i % 2 == 0 else 1.0)
            p = mid.copy()
            p[axis] = lo[axis] if sign < 0 else hi[axis]
            n = Vector((0.0, 0.0, 0.0))
            n[axis] = sign
            z = (rot @ n).normalized()                              # the arrow points out of the face
            y = z.orthogonal().normalized()
            m = Matrix.Identity(4)
            m.col[0].xyz, m.col[1].xyz, m.col[2].xyz, m.col[3].xyz = z.cross(y) * -1.0, y, z, mw @ p
            gz.matrix_basis = m


class TURBOFIRE_OT_live_fit_box(bpy.types.Operator):
    bl_idname = "turbo_fire.live_fit_box"
    bl_label = "Fit Box To Emitters"
    bl_description = "Size the box from the emitters again (Domain Width / Height) and restart. Edit the box in Edit Mode to size it by hand"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def execute(self, context):
        domain = find_live_domain(context)
        domain.pop(LIVE_TAG + "_manual_box", None)
        new_sim(domain, context.scene.turbo_fire, refit=True)
        _ensure_draw_handler()
        _redraw()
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
        if context.scene.turbo_fire.live_play_timeline:    # simulation zones start again with the fire
            _TIMELINE_T[0] = 0.0
            _own_frame_set(context.scene, context.scene.frame_start)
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
        for o in [o for o in bpy.data.objects if o.get(PRESET_FORCE_TAG) == name]:
            bpy.data.objects.remove(o)
        remove_preview(name)
        mesh = domain.data
        bpy.data.objects.remove(domain)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        _redraw()
        return {"FINISHED"}



# ---------------------------------------------------------------- bake to OpenVDB (renders in Cycles and EEVEE)
def _edge_fade(n, e):
    """(nz, ny, nx) weights of the Edge Fade: 1 inside, 0 at the sides and the top of the box (as the viewport draws it)"""
    if e <= 0.0:
        return None
    x, y, z = ((np.arange(k, dtype=np.float32) + 0.5) / k for k in n)
    side = lambda a: np.minimum(a, 1.0 - a)  # noqa: E731
    d = np.minimum(np.minimum(side(x)[None, None, :], side(y)[None, :, None]), (1.0 - z)[:, None, None])
    t = np.clip(d / e, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _write_vdb(path, arr, voxel, fire_light=None, velocity=None, dye=None, offset=(0, 0, 0)):
    """arr (nz, ny, nx, 4): density, temperature, fuel, flame -> one .vdb with the grids Principled Volume / the fire material read.
    fire_light (nz, ny, nx): the inner glow, written as the grid 'fire_light'.
    velocity (nz, ny, nx, 3): metres per second in the volume object's space, the grid 'velocity' (motion blur)"""
    import openvdb as vdb

    m = [[voxel.x, 0, 0, 0], [0, voxel.y, 0, 0], [0, 0, voxel.z, 0],
         [offset[0] * voxel.x, offset[1] * voxel.y, offset[2] * voxel.z, 1]]     # follow domain: where the box is this frame
    grids = []
    chans = [("density", arr[..., 0]), ("temperature", arr[..., 1]), ("flame", arr[..., 3])]
    if fire_light is not None:
        chans.append(("fire_light", fire_light))
    for name, a in chans:
        g = vdb.FloatGrid()
        g.copyFromArray(np.ascontiguousarray(a.transpose(2, 1, 0)), (0, 0, 0), 1e-3)  # numpy is z, y, x; VDB is x, y, z
        g.name = name
        g.transform = vdb.createLinearTransform(m)
        grids.append(g)
    if dye is not None:                                 # coloured smoke: 'dye' colour and 'dye_weight' (how much of it)
        wgt = np.clip(dye[..., 3], 0.0, 1.0)
        col = dye[..., :3] / np.maximum(dye[..., 3:4], 1e-4)
        col[wgt < 1e-3] = 0.0
        for name, a, G, tol in (("dye", col, vdb.Vec3SGrid, (1e-3,) * 3), ("dye_weight", wgt, vdb.FloatGrid, 1e-3)):
            g = G()
            g.copyFromArray(np.ascontiguousarray(a.transpose(2, 1, 0, 3) if a.ndim == 4 else a.transpose(2, 1, 0)), (0, 0, 0), tol)
            g.name = name
            g.transform = vdb.createLinearTransform(m)
            grids.append(g)
    if velocity is not None:
        g = vdb.Vec3SGrid()
        g.copyFromArray(np.ascontiguousarray(velocity.transpose(2, 1, 0, 3)), (0, 0, 0), (1e-4, 1e-4, 1e-4))
        g.name = "velocity"
        g.transform = vdb.createLinearTransform(m)
        grids.append(g)
    vdb.write(path, grids=grids)


def _bake_range(scene):
    """(first, last) frame the bake writes: the scene's frame range, or Custom Range (never before the scene's first frame,
    where the fire starts)"""
    s = scene.turbo_fire
    if not s.live_bake_range:
        return scene.frame_start, scene.frame_end
    r0 = max(s.live_bake_start, scene.frame_start)
    return r0, max(s.live_bake_end, r0)


def _mkey(m):
    return [round(v, 5) for r in m for v in r]


RESUME_FILE = "resume.json"     # the checkpoint of a cancelled bake: this (settings, frames) + resume_<tag>.npz (the grids)
_RESUME_CACHE = {}              # path -> (file time, its contents): the panel asks on every redraw


def _remove_resume(folder):
    for f in os.listdir(folder) if os.path.isdir(folder) else ():
        if f == RESUME_FILE or (f.startswith("resume_") and (f.endswith(".npz") or f.endswith(".tmp"))):
            os.remove(os.path.join(folder, f))


def _resume_info(context, domain):
    """The checkpoint of this fire's cancelled bake when Resume can go on from it with the current settings, else None"""
    import json
    folder = os.path.join(_cache_dir(domain.name), "vdb")
    path = os.path.join(folder, RESUME_FILE)
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return None
    hit = _RESUME_CACHE.get(path)
    if hit is None or hit[0] != mt:
        try:
            with open(path) as f:
                hit = _RESUME_CACHE[path] = (mt, json.load(f))
        except (OSError, ValueError):
            return None
    info = hit[1]
    s = context.scene.turbo_fire
    if (info.get("hash") != _sim_hash(context) or info.get("f0") != context.scene.frame_start or info.get("box") != list(_box_key(domain))
            or info.get("follow") != bool(s.live_follow) or not os.path.exists(os.path.join(folder, info.get("file", ""))) or
            (not s.live_follow and info.get("matrix0") != _mkey(domain.matrix_world))):   # (Follow Emitters: the bake fits the box again)
        return None
    return info


class TURBOFIRE_OT_live_bake(bpy.types.Operator):
    bl_idname = "turbo_fire.live_bake"
    bl_label = "Bake to VDB"
    bl_description = ("Simulate the scene frame range on the GPU and save it as OpenVDB files next to the .blend: "
                      "a Volume object that renders in Cycles and EEVEE. Esc cancels, and Resume can go on from there later")
    bl_options = {"REGISTER"}

    resume: bpy.props.BoolProperty(name="Resume", default=False, options={"HIDDEN", "SKIP_SAVE"},
                                   description="Go on with the cancelled bake from the frame where it stopped")

    @classmethod
    def description(cls, context, props):
        if props.resume:
            return ("Go on with the cancelled bake from the frame where it stopped. "
                    "The new files join the ones already written: one bake, as if it never stopped")
        return cls.bl_description

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def invoke(self, context, event):

        scene = context.scene
        self.s = scene.turbo_fire
        self.domain = find_live_domain(context)
        info = _resume_info(context, self.domain) if self.resume else None
        if self.resume and info is None:
            self.report({"ERROR"}, "No cancelled bake to go on with, or settings changed since: bake again")
            return {"CANCELLED"}
        _PLAYING.discard(self.domain.name)
        self.frame_before = scene.frame_current
        self.matrix_before = self.domain.matrix_world.copy()   # Follow Emitters moves the box during the bake: put it back after
        if self.s.live_follow:                     # the box moved with the emitters: put it back around them at the first frame
            _own_frame_set(scene, scene.frame_start)
        self.sim = new_sim(self.domain, self.s, refit=self.s.live_follow)
        self.dom_matrix0 = self.domain.matrix_world.copy() if self.sim else None   # follow domain: the box moves during the bake
        if self.sim is None:
            _own_frame_set(scene, self.frame_before)
            self.report({"ERROR"}, "The emitters of this fire are gone")
            return {"CANCELLED"}
        self.folder = os.path.join(_cache_dir(self.domain.name), "vdb")
        os.makedirs(self.folder, exist_ok=True)
        if info is not None:
            err = self._restore(info)
            if err:
                _own_frame_set(scene, self.frame_before)
                self.domain.matrix_world = self.matrix_before
                SIMS.pop(self.domain.name, None)
                self.report({"ERROR"}, err)
                return {"CANCELLED"}
        else:
            _remove_resume(self.folder)            # a new bake: the old checkpoint can't go on with these files
            for f in os.listdir(self.folder):      # only our own frames
                if (f.startswith("fire_") and f.endswith(".vdb")) or (f.startswith("sparks") and f.endswith(".ply")) or f.startswith("loop_"):
                    os.remove(os.path.join(self.folder, f))
            # new file names for every bake: Blender caches volume / PLY files by path and would keep showing an older bake
            self.tag = f"{int(time.time() * 10) % 10 ** 8:08d}"
            self.dyed = False
            self.f0 = scene.frame_start            # the fire always starts here
            self.r0, self.r1 = _bake_range(scene)  # the frames written (Custom Range: the frames before r0 only simulate)
            self.frame = self.f0
            self.last_vdb = None
            # Seamless Loop: the first frames are kept (half floats, next to the VDBs), then the fire runs on past the end and
            # those extra frames are blended into the first ones
            self.loop = min(self.s.live_loop_blend, (self.r1 - self.r0 + 1) // 2) if self.s.live_loop and not self.s.live_follow else 0
            self.dt = self.s.live_speed / (scene.render.fps / scene.render.fps_base)
        wm = context.window_manager
        wm.progress_begin(0, self.r1 - self.f0 + 1 + self.loop)
        self.timer = wm.event_timer_add(0.001, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _restore(self, info):
        """Resume: the bake's own state and the simulation's from the checkpoint. -> an error message, or None"""
        if list(self.sim.N) != info["N"] or _mkey(self.domain.matrix_world) != info["matrix0"]:
            return "The fire's box changed since the bake stopped: bake again"
        try:
            with np.load(os.path.join(self.folder, info["file"])) as z:
                arrays = {k: z[k] for k in z.files}
            self.sim.load_state(arrays, info["sim"])
        except (OSError, ValueError, KeyError) as e:
            return f"Could not read the checkpoint ({e}): bake again"
        for k in ("tag", "f0", "r0", "r1", "loop", "frame", "dt", "dyed"):
            setattr(self, k, info[k])
        self.last_vdb = os.path.join(self.folder, info["last_vdb"]) if info["last_vdb"] else None
        if info["follow"]:
            self.domain.matrix_world = Matrix(info["matrix"])     # Follow Emitters: where the box had moved to
        return None

    def _save_resume(self, context):
        """Esc: keep what Resume needs to go on exactly from this frame, next to the VDB files"""
        import json
        arrays, sim_info = self.sim.save_state()
        name = f"resume_{self.tag}.npz"
        with open(os.path.join(self.folder, name + ".tmp"), "wb") as f:   # (compressed: the empty air takes no space)
            np.savez_compressed(f, **arrays)
        os.replace(os.path.join(self.folder, name + ".tmp"), os.path.join(self.folder, name))
        info = dict(hash=_sim_hash(context), file=name, tag=self.tag, f0=self.f0, r0=self.r0, r1=self.r1, loop=self.loop,
                    frame=self.frame, dt=self.dt, dyed=self.dyed, last_vdb=os.path.basename(self.last_vdb) if self.last_vdb else None,
                    N=list(self.sim.N), box=list(_box_key(self.domain)), follow=bool(self.s.live_follow), matrix0=_mkey(self.dom_matrix0),
                    matrix=[list(r) for r in self.domain.matrix_world], sim=sim_info)
        path = os.path.join(self.folder, RESUME_FILE)
        with open(path + ".tmp", "w") as f:
            json.dump(info, f)
        os.replace(path + ".tmp", path)

    def modal(self, context, event):
        if event.type == "ESC":
            return self._finish(context, cancelled=True)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        scene = context.scene
        extra = self.frame - self.r1 - 1               # >= 0: Seamless Loop, the frames past the end
        out = self.r0 + extra if extra >= 0 else self.frame   # the frame this one is written as
        _own_frame_set(scene, out)                  # animated emitters follow the timeline (past the end: from the start again)
        for _ in range(self.s.live_substeps):
            self.sim.step(self.s, self.dt / self.s.live_substeps)
        if self.frame < self.r0:                    # Custom Range: before its start the fire only burns, nothing is written
            return self._next(context)
        path = os.path.join(self.folder, f"fire_{self.tag}_{out:04d}.vdb")
        early = self.frame - self.r0 < self.loop       # kept for the loop: always written
        if extra < 0 and not early and (self.frame - self.r0) % max(1, self.s.live_bake_step) and self.last_vdb:
            try:                                    # Frame Step: hold the last written frame (a hard link uses no space)
                os.link(self.last_vdb, path)
            except OSError:
                import shutil
                shutil.copyfile(self.last_vdb, path)
            return self._next(context)
        glow = read_fire_light(self.sim, _box(self.domain, self.sim), self.s) if self.s.live_glow else None
        arr = self.sim.read_scalars()
        fade = _edge_fade(self.sim.N, self.s.live_edge_fade)
        if fade is not None:
            arr = arr * fade[..., None]
            glow = glow * fade if glow is not None else None
        vs = self.sim.voxel_size()
        vel = self.sim.read_velocity() * np.array((vs.x, vs.y, vs.z), np.float32) * self.s.live_speed   # voxels/sim s -> m/s
        vel[(arr[..., 0] + arr[..., 3]) < 1e-3] = 0.0                    # only where there is smoke or fire: small files
        dye = self.sim.read_dye()
        if dye is not None:
            self.dyed = True
            dye = dye * fade[..., None] if fade is not None else dye
        keep = os.path.join(self.folder, f"loop_{self.tag}_{(extra if extra >= 0 else self.frame - self.r0):04d}.npz")
        if extra < 0 and early:
            np.savez(keep, arr=arr.astype(np.float16), vel=vel.astype(np.float16),
                     **({"glow": glow.astype(np.float16)} if glow is not None else {}), **({"dye": dye.astype(np.float16)} if dye is not None else {}))
        elif extra >= 0:                            # blend into the kept start: 0 = all the run-on (it follows the last frame), 1 = the start
            k = np.load(keep)
            t = (extra + 1) / (self.loop + 1)
            t = t * t * (3.0 - 2.0 * t)
            mix = lambda a, b: (a * (1.0 - t) + b.astype(np.float32) * t).astype(np.float32)
            arr, vel = mix(arr, k["arr"]), mix(vel, k["vel"])
            glow = mix(glow, k["glow"]) if glow is not None and "glow" in k else glow
            dye = mix(dye, k["dye"]) if dye is not None and "dye" in k else dye
            k.close()
            os.remove(keep)
            if os.path.exists(path):
                os.remove(path)                     # (may be a Frame Step link to another frame)
        _write_vdb(path, arr, vs, glow, vel, dye, self.sim.shift)
        self.last_vdb = path
        return self._next(context)

    def _next(self, context):
        if self.r0 <= self.frame <= self.r1:        # (past the end, Seamless Loop: the particles of the start stay as they are)
            for slot, _ps in particle_systems(self.s):
                _write_ply(os.path.join(self.folder, f"sparks{slot or ''}_{self.tag}_{self.frame}.ply"), *self.sim.read_particles(slot))
        context.window_manager.progress_update(self.frame - self.f0)
        if self.frame < self.r0:
            txt = f"running up to the first frame {self.frame} / {self.r0}"
        elif self.frame <= self.r1:
            txt = f"baking frame {self.frame} / {self.r1}"
        else:
            txt = f"blending the loop {self.frame - self.r1} / {self.loop}"
        context.area.header_text_set(f"Turbo Fire: {txt}   (Esc cancels)") if context.area else None
        _redraw()
        self.frame += 1
        if self.frame > self.r1 + self.loop:
            return self._finish(context)
        return {"RUNNING_MODAL"}

    def _finish(self, context, cancelled=False):
        wm = context.window_manager
        wm.event_timer_remove(self.timer)
        wm.progress_end()
        if context.area:
            context.area.header_text_set(None)
        _own_frame_set(context.scene, self.frame_before)
        saved = False
        if cancelled and self.frame > self.f0:      # (before the box goes back: Follow Emitters goes on from where it is now)
            try:
                self._save_resume(context)
                saved = True
            except (OSError, ValueError) as e:
                self.report({"WARNING"}, f"Could not save the bake to resume it later: {e}")
        if not saved:
            _remove_resume(self.folder)
        if self.s.live_follow:
            self.domain.matrix_world = self.matrix_before
            SIMS.pop(self.domain.name, None)
        done = min(self.frame, self.r1 + 1) - self.r0
        if not saved:                               # loop frames not used (cancelled); a checkpoint still needs them
            for f in os.listdir(self.folder):
                if f.startswith(f"loop_{self.tag}_"):
                    os.remove(os.path.join(self.folder, f))
        if done <= 0:
            if saved:
                self.report({"INFO"}, "Cancelled before the first frame of the bake: Resume goes on from here")
            return {"CANCELLED"}
        remove_preview(self.domain.name)            # the baked volume takes over
        vol = _baked_volume(self.domain, self.sim, os.path.join(self.folder, f"fire_{self.tag}_{self.r0:04d}.vdb"), self.r0, done, self.s,
                            self.dyed, self.dom_matrix0)
        for slot, ps in particle_systems(self.s):
            _sparks_object(self.domain, self.folder, ps, self.tag, slot)
        vol[LIVE_TAG + "_hash"] = _sim_hash(context)
        SIMS.pop(self.domain.name, None)            # the baked volume takes over; Play shows the live preview again
        self.domain.hide_set(True)
        if self.s.live_show_bake:
            vol.hide_set(True)                      # baked playback draws it with the live renderer
        _ensure_draw_handler()
        _redraw()
        msg = f"baked {done} frames into {vol.name}" + (" (Resume goes on from here)" if saved else "")
        self.report({"WARNING" if cancelled else "INFO"}, f"{'Cancelled: ' if cancelled else ''}{msg}")
        return {"FINISHED"}


def _write_ply(path, pos, heat, ids=None):
    """Binary PLY point cloud: x, y, z, a 'heat' attribute (1 = just born, 0 = burnt out) and 'pid' (the particle, steady over frames)"""
    if len(pos) == 0:                      # an empty file confuses importers: one invisible point
        pos, heat, ids = np.zeros((1, 3), np.float32), np.zeros(1, np.float32), np.zeros(1, np.float32)
    if ids is None:
        ids = np.arange(len(pos), dtype=np.float32)
    data = np.concatenate([pos.astype(np.float32), heat.astype(np.float32)[:, None], ids.astype(np.float32)[:, None]], axis=1)
    with open(path, "wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(data)}\nproperty float x\nproperty float y\n"
                f"property float z\nproperty float heat\nproperty float pid\nend_header\n".encode())
        f.write(data.tobytes())


def _sparks_object(domain, folder, s, tag, slot=0):
    """An object whose Geometry Nodes load sparks<slot>_<tag>_<frame>.ply of the current frame: renders in Cycles and EEVEE.
    s: the particle system's settings (the scene settings for the main one)"""
    kind = {"SPARKS": "Sparks", "EMBERS": "Embers", "ASH": "Ash", "DEBRIS": "Debris"}.get(s.live_particles, "Sparks")
    name = domain.name.replace("_LiveFire", "") + "_" + kind + (f" {slot + 1}" if slot else "")
    ob = bpy.data.objects.get(name)
    if ob is None:
        ob = bpy.data.objects.new(name, bpy.data.meshes.new(name))
        for col in domain.users_collection:
            col.objects.link(ob)
    ob[LIVE_TAG + "_baked"] = domain.name
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes.new, ng.links.new
    t = N("GeometryNodeInputSceneTime")
    num = N("FunctionNodeFloatToInt")
    L(t.outputs["Frame"], num.inputs[0])
    fmt = N("FunctionNodeFormatString")          # (String Join drops parts of the path here; Format String works)
    fmt.inputs["Format"].default_value = os.path.join(bpy.path.abspath(folder), f"sparks{slot or ''}_{tag}_" + "{frame}.ply")
    fmt.format_items.new("INT", "frame")
    L(num.outputs[0], fmt.inputs["frame"])
    imp = N("GeometryNodeImportPLY")
    L(fmt.outputs[0], imp.inputs["Path"])
    pts = N("GeometryNodeMeshToPoints")
    pts.inputs["Radius"].default_value = s.live_particle_size
    L(imp.outputs[0], pts.inputs["Mesh"])
    if s.live_particle_size_end != 1.0 or s.live_particle_size_random > 0.0:   # radius x mix(Size At End, 1, heat) x random
        hn = N("GeometryNodeInputNamedAttribute"); hn.data_type = "FLOAT"; hn.inputs["Name"].default_value = "heat"
        mr = N("ShaderNodeMapRange"); mr.inputs["To Min"].default_value = s.live_particle_size * s.live_particle_size_end
        mr.inputs["To Max"].default_value = s.live_particle_size
        L(hn.outputs["Attribute"], mr.inputs["Value"])
        rv = N("FunctionNodeRandomValue"); rv.data_type = "FLOAT"
        rv.inputs["Min"].default_value, rv.inputs["Max"].default_value = 1.0 - s.live_particle_size_random, 1.0
        pn = N("GeometryNodeInputNamedAttribute"); pn.data_type = "INT"; pn.inputs["Name"].default_value = "pid"   # steady per particle
        L(pn.outputs["Attribute"], rv.inputs["ID"])
        mu = N("ShaderNodeMath"); mu.operation = "MULTIPLY"
        L(mr.outputs["Result"], mu.inputs[0]); L(rv.outputs["Value"], mu.inputs[1])
        L(mu.outputs[0], pts.inputs["Radius"])
        for i, n in enumerate((hn, mr, rv, mu)):
            n.location = (i * 180, -400)
    # the importer's 'heat' reaches Cycles as 0 on point clouds: store it again as an attribute of our own
    na = N("GeometryNodeInputNamedAttribute"); na.data_type = "FLOAT"; na.inputs["Name"].default_value = "heat"
    st = N("GeometryNodeStoreNamedAttribute"); st.data_type = "FLOAT"; st.domain = "POINT"; st.inputs["Name"].default_value = "tf_heat"
    L(pts.outputs[0], st.inputs["Geometry"]); L(na.outputs["Attribute"], st.inputs["Value"])
    mat = _sparks_material(name, s)
    sm = N("GeometryNodeSetMaterial")
    sm.inputs["Material"].default_value = mat
    L(st.outputs[0], sm.inputs["Geometry"])
    out = N("NodeGroupOutput")
    L(sm.outputs[0], out.inputs[0])
    na.location = (520, -200)
    for i, n in enumerate((t, num, fmt, imp, pts, st, sm, out)):
        n.location = (i * 220 - 800, 0)
    mod = ob.modifiers.get("Turbo Fire Sparks") or ob.modifiers.new("Turbo Fire Sparks", "NODES")
    old = mod.node_group
    mod.node_group = ng
    if old and old.users == 0:
        bpy.data.node_groups.remove(old)
    return ob


def _sparks_material(name, s):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    custom = s.live_particle_color_mode == "CUSTOM"
    if s.live_particles not in PARTICLE_GLOWS:            # ash / debris: plain dark, rough bits lit by the scene
        b = N("ShaderNodeBsdfPrincipled"); out = N("ShaderNodeOutputMaterial"); out.location = (300, 0)
        c = (0.35, 0.33, 0.31) if s.live_particles == "ASH" else (0.04, 0.032, 0.026)
        b.inputs["Base Color"].default_value = (*(min(1.0, x * s.live_particle_brightness) for x in c), 1.0)
        b.inputs["Roughness"].default_value = 0.9
        if custom:                                         # colour over life: End (heat 0) .. Start (heat 1)
            a = N("ShaderNodeAttribute"); a.attribute_type = "GEOMETRY"; a.attribute_name = "tf_heat"; a.location = (-500, 0)
            ramp = N("ShaderNodeValToRGB"); ramp.location = (-280, 0)
            el = ramp.color_ramp.elements
            el[0].color, el[1].color = (*s.live_particle_color_end, 1.0), (*s.live_particle_color, 1.0)
            L(a.outputs["Fac"], ramp.inputs["Fac"]); L(ramp.outputs["Color"], b.inputs["Base Color"])
        L(b.outputs[0], out.inputs["Surface"])
        return mat
    a = N("ShaderNodeAttribute"); a.attribute_type = "GEOMETRY"; a.attribute_name = "tf_heat"
    ramp = N("ShaderNodeValToRGB")
    el = ramp.color_ramp.elements
    el[0].color, el[1].color = (0.6, 0.03, 0.0, 1.0), (1.0, 0.45, 0.06, 1.0)
    if custom:
        el[0].color, el[1].color = (*s.live_particle_color_end, 1.0), (*s.live_particle_color, 1.0)
    mul = N("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = 40.0 * s.live_particle_brightness
    em = N("ShaderNodeEmission"); out = N("ShaderNodeOutputMaterial")
    L(a.outputs["Fac"], ramp.inputs["Fac"]); L(a.outputs["Fac"], mul.inputs[0])
    L(ramp.outputs["Color"], em.inputs["Color"]); L(mul.outputs[0], em.inputs["Strength"])
    L(em.outputs[0], out.inputs["Surface"])
    for i, n in enumerate((a, ramp, mul, em, out)):
        n.location = (i * 220 - 500, 0)
    return mat


def _live_material(name, s, voxel, dyed=False):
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
    vol.inputs["Color"].default_value = (*s.live_smoke_color, 1.0)
    if s.live_transmit > 0.0:                    # transmitted light: what passes through the smoke takes this colour
        vol.inputs["Absorption Color"].default_value = (*(1.0 + (c - 1.0) * s.live_transmit for c in s.live_transmit_color), 1.0)

    def attr(nm, y):
        a = N("ShaderNodeAttribute"); a.attribute_type = "GEOMETRY"; a.attribute_name = nm; a.location = (-700, y)
        return a.outputs["Fac"]

    heat, flame = attr("temperature", -100), attr("flame", -400)
    ramp = N("ShaderNodeValToRGB"); ramp.location = (-250, 0)
    ramp.name = ramp.label = "TF Flame Color"
    rn = _ramp_nodes()
    if rn and s.live_flame_mode == "RAMP":                                     # the user's flame ramp over Ramp Start .. End
        _copy_ramp(rn[0], ramp.color_ramp, deepen=2.0)                         # deeper: AgX pales bright saturated colours
        mr = N("ShaderNodeMapRange"); mr.location = (-450, 0)
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = s.live_ramp_start, s.live_ramp_end
        L(heat, mr.inputs["Value"]); L(mr.outputs["Result"], ramp.inputs["Fac"])
    else:
        c = s.live_flame_color
        el = ramp.color_ramp.elements
        el[0].position, el[0].color = 0.15, (*[0.5 * x ** 3 for x in c], 1.0)    # cooling gas: dark, deep
        el[1].position, el[1].color = 1.0, (*[x ** 1.1 for x in c], 1.0)         # hottest: the flame colour
        mid = el.new(0.55); mid.color = (*[x ** 2.2 for x in c], 1.0)
        L(heat, ramp.inputs["Fac"])
    if rn and s.live_smoke_mode != "FLAT":                                     # smoke coloured by temperature or density
        sr = N("ShaderNodeValToRGB"); sr.location = (-250, 300)
        sr.name = sr.label = "TF Smoke Color"
        _copy_ramp(rn[1], sr.color_ramp)
        L(heat if s.live_smoke_mode == "TEMPERATURE" else attr("density", 300), sr.inputs["Fac"])
        L(sr.outputs["Color"], vol.inputs["Color"])
    if s.live_density_contrast > 0.0:            # crisp smoke: density x (d / (d + 0.15))^(3 contrast), as in the viewport
        d = attr("density", 700)
        a1 = N("ShaderNodeMath"); a1.operation = "ADD"; a1.location = (-500, 700); L(d, a1.inputs[0]); a1.inputs[1].default_value = 0.15
        a2 = N("ShaderNodeMath"); a2.operation = "DIVIDE"; a2.location = (-350, 700); L(d, a2.inputs[0]); L(a1.outputs[0], a2.inputs[1])
        a3 = N("ShaderNodeMath"); a3.operation = "POWER"; a3.location = (-200, 700); L(a2.outputs[0], a3.inputs[0])
        a3.inputs[1].default_value = s.live_density_contrast * 3.0
        a4 = N("ShaderNodeMath"); a4.operation = "MULTIPLY"; a4.location = (-50, 700); a4.name = a4.label = "TF Density Contrast"
        L(a3.outputs[0], a4.inputs[0]); a4.inputs[1].default_value = vol.inputs["Density"].default_value
        L(a4.outputs[0], vol.inputs["Density"])
    if dyed:                                                                   # coloured smoke from the emitters
        mix = N("ShaderNodeMix"); mix.data_type = "RGBA"; mix.location = (150, 300)
        mix.name = mix.label = "TF Smoke Dye"
        a_in, b_in = (next(i for i in mix.inputs if i.name == n and i.type == "RGBA") for n in ("A", "B"))
        fac = next(i for i in mix.inputs if i.name == "Factor" and i.type == "VALUE")
        res = next(o for o in mix.outputs if o.name == "Result" and o.type == "RGBA")
        src = vol.inputs["Color"].links[0].from_socket if vol.inputs["Color"].links else None
        if src is not None:
            L(src, a_in)
        else:
            a_in.default_value = (*s.live_smoke_color, 1.0)
        da = N("ShaderNodeAttribute"); da.attribute_type = "GEOMETRY"; da.attribute_name = "dye"; da.location = (-50, 450)
        L(da.outputs["Color"], b_in); L(attr("dye_weight", 500), fac)
        L(res, vol.inputs["Color"])
    cube = N("ShaderNodeMath"); cube.operation = "POWER"; cube.location = (-450, -300); cube.inputs[1].default_value = 3.0
    L(heat, cube.inputs[0])
    mul = N("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.location = (-250, -300)
    L(cube.outputs[0], mul.inputs[0]); L(flame, mul.inputs[1])
    strength = N("ShaderNodeMath"); strength.operation = "MULTIPLY"; strength.location = (-50, -300)
    strength.name = strength.label = "TF Flame Strength"
    L(mul.outputs[0], strength.inputs[0]); strength.inputs[1].default_value = s.live_brightness * 5.0
    L(ramp.outputs["Color"], vol.inputs["Emission Color"])
    if s.live_emission_mask != "NONE":           # glow only where it is dense / hot / burning
        src, k = {"DENSITY": ("density", 2.0), "TEMPERATURE": ("temperature", 1.0), "FLAME": ("flame", 1.5)}[s.live_emission_mask]
        m1 = N("ShaderNodeMath"); m1.operation = "MULTIPLY"; m1.use_clamp = True; m1.location = (-50, -480)
        L(attr(src, -480), m1.inputs[0]); m1.inputs[1].default_value = k
        m2 = N("ShaderNodeMix"); m2.data_type = "FLOAT"; m2.location = (100, -480)
        m2.inputs["Factor"].default_value = s.live_emission_mask_amount
        m2.inputs["A"].default_value = 1.0
        L(m1.outputs[0], m2.inputs["B"])
        m3 = N("ShaderNodeMath"); m3.operation = "MULTIPLY"; m3.location = (250, -300)
        m3.name = m3.label = "TF Emission Mask"
        L(strength.outputs[0], m3.inputs[0]); L(m2.outputs["Result"], m3.inputs[1])
        strength = m3
    L(strength.outputs[0], vol.inputs["Emission Strength"])
    if s.live_glow:     # inner glow: the baked 'fire_light' grid makes the smoke glow, per metre: density x glow
        g1 = N("ShaderNodeMath"); g1.operation = "MULTIPLY"; g1.location = (-50, -600)
        L(attr("density", -600), g1.inputs[0]); L(attr("fire_light", -800), g1.inputs[1])
        g2 = N("ShaderNodeMath"); g2.operation = "MULTIPLY"; g2.location = (150, -600)
        g2.name = g2.label = "TF Inner Glow"
        L(g1.outputs[0], g2.inputs[0]); g2.inputs[1].default_value = s.live_glow_strength * s.live_smoke_density / max(voxel, 1e-6) * 0.6
        em = N("ShaderNodeEmission"); em.location = (400, -400)
        em.inputs["Color"].default_value = (*_glow_color(s), 1.0)
        L(g2.outputs[0], em.inputs["Strength"])
        add = N("ShaderNodeAddShader"); add.location = (600, -100)
        L(vol.outputs["Volume"], add.inputs[0]); L(em.outputs["Emission"], add.inputs[1])
        L(add.outputs["Shader"], out.inputs["Volume"])
        out.location = (850, 0)
    else:
        L(vol.outputs["Volume"], out.inputs["Volume"])
    return mat


def _copy_ramp(src, dst, deepen=1.0):
    dst.interpolation, dst.color_mode, dst.hue_interpolation = src.interpolation, src.color_mode, src.hue_interpolation
    _set_ramp(dst, [(e.position, (*[c ** deepen for c in e.color[:3]], e.color[3])) for e in src.elements])


def _glow_color(s):
    """The colour the fire lights its smoke with: the flame ramp at 3/4 of its range, else a saturated flame colour"""
    rn = _ramp_nodes()
    if rn and s.live_flame_mode == "RAMP":
        return tuple(c ** 2.0 for c in rn[0].evaluate(s.live_ramp_start + (s.live_ramp_end - s.live_ramp_start) * 0.75)[:3])
    return tuple(x ** 1.6 for x in s.live_flame_color)


def _baked_volume(domain, sim, first_file, frame_start, count, s, dyed=False, dom_matrix=None):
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
    v.velocity_unit = "SECOND"                        # motion blur: Blender finds the grid 'velocity' (metres per second) itself
    v.velocity_scale = 1.0
    vs = sim.voxel_size()
    vol.matrix_world = (dom_matrix or domain.matrix_world) @ Matrix.Translation(sim.bmin + vs * 0.5)   # VDB voxel i sits at i * voxel size
    vol[LIVE_TAG + "_baked"] = domain.name
    vol[LIVE_TAG + "_grid"] = list(sim.N)                 # baked playback reads the VDBs back into textures of this size
    vol[LIVE_TAG + "_voxel"] = list(vs)
    BAKED.pop(vol.name, None)
    mat = _live_material(name, s, min(vs) * max(domain.matrix_world.to_scale()), dyed)
    old = vol.data.materials[:]
    vol.data.materials.clear()
    vol.data.materials.append(mat)
    for m in old:
        if m and m.users == 0:
            bpy.data.materials.remove(m)
    return vol


# ---------------------------------------------------------------- EEVEE preview
# Where a 3D View is in Material Preview or Rendered shading, the running fire is copied into a Volume object a few times
# a second. It has the bake's material, so EEVEE (or Cycles) lights it with the scene's lamps: their colour, strength, shadows.
SHADED = {"MATERIAL", "RENDERED"}
_PREVIEW = {}   # domain name -> state of its preview volume


def _preview_dir():
    d = os.path.join(bpy.app.tempdir or tempfile.gettempdir(), "turbo_fire_preview")
    os.makedirs(d, exist_ok=True)
    return d


def _shaded_views():
    for win in bpy.context.window_manager.windows:
        for a in win.screen.areas:
            if a.type == "VIEW_3D" and a.spaces.active.shading.type in SHADED:
                return True
    return False


def _preview_name(domain_name):
    return domain_name.replace("_LiveFire", "") + "_Preview"


_MATERIAL_PROPS = ("live_smoke_density", "live_smoke_color", "live_flame_color", "live_flame_mode", "live_smoke_mode", "live_ramp_start",
                   "live_ramp_end", "live_glow", "live_glow_strength", "live_brightness", "live_density_contrast", "live_emission_mask",
                   "live_emission_mask_amount", "live_transmit", "live_transmit_color")


def _material_key(s, voxel, dyed):
    vals = tuple(tuple(v) if hasattr(v, "__len__") and not isinstance(v, str) else v for v in (getattr(s, p) for p in _MATERIAL_PROPS))
    return vals + (_ramp_sig(), round(voxel, 6), dyed)


def remove_preview(domain_name):
    st = _PREVIEW.pop(domain_name, None)
    vol = bpy.data.objects.get(_preview_name(domain_name))
    if vol is not None and vol.get(LIVE_TAG + "_preview") == domain_name:
        data, mats = vol.data, [m for m in vol.data.materials if m]
        bpy.data.objects.remove(vol)
        if data.users == 0:
            bpy.data.volumes.remove(data)
        for m in mats:
            if m.users == 0:
                bpy.data.materials.remove(m)
    if st and st.get("path") and os.path.exists(st["path"]):
        os.remove(st["path"])


def _update_preview(dom, sim, s):
    st = _PREVIEW.setdefault(dom.name, dict(n=0, t=0.0, frame=None, mkey=None, path=None))
    now = time.perf_counter()
    if now - st["t"] < 1.0 / max(s.live_preview_rate, 0.1):
        return
    vs = sim.voxel_size()
    voxel = min(vs) * max(dom.matrix_world.to_scale())
    mkey = _material_key(s, voxel, "dye" in sim.tex)
    name = _preview_name(dom.name)
    vol = bpy.data.objects.get(name)
    fresh = vol is None
    if (st["frame"] == (sim.frame, id(sim)) and st["mkey"] == mkey and not fresh
            and st["path"] and os.path.exists(st["path"])):
        return                                                   # nothing new: a paused fire costs nothing
    st["t"] = now
    if vol is None or vol.type != "VOLUME":
        vol = bpy.data.objects.new(name, bpy.data.volumes.new(name))
        for col in dom.users_collection:
            col.objects.link(vol)
        vol[LIVE_TAG + "_preview"] = dom.name
        vol.hide_select = True
        vol.hide_render = True                                   # renders use the bake; the viewport shows the preview
        vol.data.display.density = 0.0                           # Solid shading keeps the fast GPU drawing
        st["mkey"] = None
    if st["frame"] != (sim.frame, id(sim)) or fresh or not (st["path"] and os.path.exists(st["path"])):
        st["n"] += 1
        path = os.path.join(_preview_dir(), f"{bpy.path.clean_name(dom.name)}_{st['n']:06d}.vdb")   # a new name: no stale cache
        glow = read_fire_light(sim, _box(dom, sim), s) if s.live_glow else None
        arr, dye = sim.read_scalars(), sim.read_dye()
        fade = _edge_fade(sim.N, s.live_edge_fade)
        if fade is not None:
            arr = arr * fade[..., None]
            glow = glow * fade if glow is not None else None
            dye = dye * fade[..., None] if dye is not None else None
        _write_vdb(path, arr, vs, glow, None, dye)
        vol.data.filepath = path
        old, st["path"], st["frame"] = st["path"], path, (sim.frame, id(sim))
        if old and old != path and os.path.exists(old):
            os.remove(old)
    vol.matrix_world = dom.matrix_world @ Matrix.Translation(sim.bmin + vs * 0.5)   # VDB voxel i sits at i * voxel size
    if st["mkey"] != mkey:
        old = [m for m in vol.data.materials if m]
        vol.data.materials.clear()
        vol.data.materials.append(_live_material(name, s, voxel, "dye" in sim.tex))
        for m in old:
            if m.users == 0:
                bpy.data.materials.remove(m)
        st["mkey"] = mkey


def _preview_tick():
    try:
        scene = bpy.context.scene
        s = scene.turbo_fire if scene else None
        if s is None:
            return 0.25
        for name in list(_PREVIEW):                              # fires that are gone
            if name not in SIMS or name not in bpy.data.objects:
                remove_preview(name)
        for o in [o for o in bpy.data.objects if o.get(LIVE_TAG + "_preview") and o[LIVE_TAG + "_preview"] not in SIMS]:
            remove_preview(o[LIVE_TAG + "_preview"])            # e.g. saved with the file: its temporary VDB is gone
        if not SIMS:
            return 0.25
        if not s.live_eevee_preview:
            for name in list(_PREVIEW):
                remove_preview(name)
            return 0.25
        if _shaded_views():
            for name, sim in list(SIMS.items()):
                dom = bpy.data.objects.get(name)
                if dom is not None and dom.visible_get():
                    _update_preview(dom, sim, s)
    except Exception as e:                                       # a timer that raises is dropped by Blender: keep it alive
        print("Turbo Fire preview:", e)
    return 0.03


# ---------------------------------------------------------------- colliders
class TURBOFIRE_OT_live_emitters(bpy.types.Operator):
    bl_idname = "turbo_fire.live_emitters"
    bl_label = "Add Selected as Emitters"
    bl_description = "The selected meshes burn too, in this fire. With several fires, select the fire's box last. Restart refits the box"
    bl_options = {"REGISTER", "UNDO"}
    remove: bpy.props.StringProperty(default="", options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def execute(self, context):
        domain = find_live_domain(context)
        names = list(domain.get("emitters", []))
        if self.remove:
            if len(names) <= 1:
                self.report({"WARNING"}, "A fire needs at least one emitter")
                return {"CANCELLED"}
            names = [n for n in names if n != self.remove]
            o = bpy.data.objects.get(self.remove)
            if o is not None and o.get(LIVE_TAG + "_emitter"):
                del o[LIVE_TAG + "_emitter"]
        else:
            skip = set(names) | set(domain.get("colliders", [])) | {domain.name}
            new = [o for o in context.selected_objects if o.type in EMITTER_TYPES and o.name not in skip and not o.get(LIVE_TAG)]
            if not new:
                self.report({"WARNING"}, "Select the meshes to set on fire, then the fire domain")
                return {"CANCELLED"}
            for o in new:
                o[LIVE_TAG + "_emitter"] = domain.name
            names += [o.name for o in new]
        domain["emitters"] = names
        new_sim(domain, context.scene.turbo_fire, refit=True)
        _redraw()
        return {"FINISHED"}


class TURBOFIRE_OT_live_colliders(bpy.types.Operator):
    bl_idname = "turbo_fire.live_colliders"
    bl_label = "Use Selected as Colliders"
    bl_description = "Fire and smoke flow around the selected meshes (they can move). With several fires, select the fire's box last"
    bl_options = {"REGISTER", "UNDO"}
    clear: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE"})
    masks: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE"})   # masks (erase the smoke inside) instead of colliders

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    @classmethod
    def description(cls, context, properties):
        if properties.masks:
            return ("The selected closed meshes erase the smoke and fire inside them; the flow goes through them (they can move). "
                    "With several fires, select the fire's box last")
        return cls.bl_description

    def execute(self, context):
        domain = find_live_domain(context)
        key = "masks" if self.masks else "colliders"
        if self.clear:
            domain[key] = []
        else:
            skip = set(domain.get("emitters", [])) | {domain.name}
            new = [o.name for o in context.selected_objects if o.type == "MESH" and o.name not in skip and not o.get(LIVE_TAG)]
            if not new:
                self.report({"WARNING"}, "Select the meshes (not the burning ones), then the fire domain")
                return {"CANCELLED"}
            domain[key] = sorted(set(domain.get(key, [])) | set(new))
        new_sim(domain, context.scene.turbo_fire)
        _redraw()
        return {"FINISHED"}


# ---------------------------------------------------------------- presets
QUALITY = {"DRAFT": 64, "MID": 128, "HIGH": 192, "ULTRA": 256}

# every preset starts from BASE (so no setting is left over from the previous one) and changes what makes it different
BASE = dict(live_flame_life=0.3, live_sharpness=1.0, live_fuel=1.0, live_burn_rate=1.6, live_buoyancy=20.0, live_vorticity=2.0, live_flame_vorticity=8.0, live_cooling=1.2,
            live_smoke_amount=1.0, live_brightness=0.6, live_smoke_density=0.5, live_expansion=0.0, live_emit_duration=0.0,
            live_flame_color=(1.0, 0.38, 0.05), live_width=1.5, live_height=4.0, live_wind=(0.0, 0.0, 0.0), live_turbulence=0.0,
            live_turbulence_size=8.0, live_jet=(0.0, 0.0, 0.0), live_emit_from="SURFACE", live_particles="NONE",
            live_smoke_color=(0.42, 0.41, 0.4), live_smoke_weight=2.0, live_drag=0.0, live_dissipation=1.0,
            live_emit_noise=1.0, live_emit_noise_size=1.0, live_emit_noise_speed=1.0, live_bursts=1, live_burst_gap=0.6, live_burst_random=0.5,
            live_shredding=0.0, live_shred_heat=0.3, live_shred_width=0.5, live_shred_size=2.0, live_solid_emitter=False,
            live_closed_sides=False, live_closed_top=False)
ORANGE, DEEP, YELLOW = (1.0, 0.38, 0.05), (1.0, 0.28, 0.03), (1.0, 0.55, 0.15)
BLUE, GREEN, PURPLE, CYAN = (0.15, 0.45, 1.0), (0.3, 1.0, 0.15), (0.7, 0.2, 1.0), (0.2, 0.9, 1.0)
# explosions: the fuel burns for a moment inside a growing shell of dark smoke; the Inferno ramp shows the fire's structure
EXPLODE = dict(look="INFERNO", after=dict(live_smoke_mode="FLAT", live_glow_strength=0.8, live_white_core=0.0),
               live_fuel=2.0, live_burn_rate=0.6, live_buoyancy=22.0, live_vorticity=5.0, live_flame_vorticity=8.0, live_cooling=1.0,
               live_brightness=3.0, live_smoke_density=0.5, live_smoke_amount=3.0, live_smoke_weight=5.0, live_dissipation=1.0, live_sharpness=0.8,
               live_turbulence=2.0, live_turbulence_size=3.0, live_smoke_color=(0.1, 0.095, 0.09),
               live_expansion=1.5, live_emit_duration=0.9, live_width=4.0, live_height=5.0)

CLOUDY = dict(live_fuel=1.0, live_burn_rate=0.5, live_buoyancy=5.0, live_vorticity=0.5, live_flame_vorticity=0.0, live_cooling=1.5,
              live_smoke_amount=5.0, live_brightness=0.0, live_smoke_density=1.4, live_smoke_color=(0.93, 0.94, 0.96), live_emit_from="VOLUME",
              live_emit_duration=1.5, live_turbulence=1.0, live_turbulence_size=4.0, live_width=2.0, live_height=2.5, live_dissipation=0.08)
# puffy clouds: a cluster of puffs with a flat base, a short emission, no weight and little lift: the puffs swell into billows
PUFFY = dict(CLOUDY, emitter="PUFFS", live_smoke_weight=0.0, live_buoyancy=0.6, live_emit_duration=0.4, live_expansion=2.0, live_vorticity=0.2,
             live_turbulence=2.5, live_turbulence_size=2.0, live_sharpness=1.0, live_smoke_density=2.5,
             live_width=3.0, live_height=3.0)                   # room to swell: the puffs don't reach the walls
LIQUID = dict(live_fuel=0.5, live_burn_rate=0.3, live_buoyancy=0.0, live_vorticity=1.0, live_flame_vorticity=0.0, live_cooling=6.0,
              live_smoke_amount=6.0, live_brightness=0.0, live_smoke_density=2.5, live_smoke_weight=250.0, live_width=6.0, live_height=6.0, live_dissipation=0.08)

INFERNO_RAMP = [(0.0, (0.0, 0.0, 0.0, 0.0)), (0.28, (0.35, 0.0, 0.0, 1.0)), (0.61, (0.9, 0.12, 0.0, 1.0)),
                (0.88, (1.0, 0.45, 0.02, 1.0)), (1.0, (1.0, 0.85, 0.4, 1.0))]
FIRE_RAMP = dict(after=dict(live_flame_mode="RAMP"), ramp=INFERNO_RAMP)   # orange fires: dark red tips, orange body, yellow base
CINEMA_RAMP = [(0.0, (0.0, 0.0, 0.0, 0.0)), (0.25, (0.6, 0.08, 0.01, 1.0)), (0.6, (1.0, 0.42, 0.08, 1.0)), (1.0, (1.0, 0.8, 0.45, 1.0))]
HEAT_SMOKE = [(0.0, (0.09, 0.085, 0.08, 1.0)), (0.55, (0.17, 0.11, 0.08, 1.0)), (1.0, (0.95, 0.38, 0.08, 1.0))]
LOOK_BASE = dict(live_flame_source="TEMPERATURE", live_white_core=0.3, live_shadow=1.5, live_ambient=0.12, live_light_intensity=1.0, live_glow=True, live_glow_strength=1.0, live_glow_radius=6.0, live_glow_detail=0.3,
                 live_flame_mode="COLOR", live_smoke_mode="FLAT", live_ramp_start=0.1, live_ramp_end=1.0, live_toon=0,
                 live_density_contrast=0.0, live_transmit=0.0, live_emission_mask="NONE")
LOOKS = {  # id: (name, description, settings (the rest from LOOK_BASE), flame ramp, smoke ramp)
    "DEFAULT": ("Default", "Balanced shading and a soft inner glow", {}, None, None),
    "NIGHT": ("Night", "Dark shadows; the fire lights its smoke strongly",
              dict(live_shadow=2.5, live_ambient=0.03, live_light_intensity=0.3, live_glow_strength=2.5, live_glow_radius=8.0, live_glow_detail=0.4), None, None),
    "INFERNO": ("Inferno", "Deep red flames, smoke coloured by heat", dict(live_shadow=2.0, live_ambient=0.05, live_light_intensity=0.5, live_glow_strength=2.5,
                live_glow_radius=8.0, live_glow_detail=0.5, live_flame_mode="RAMP", live_smoke_mode="TEMPERATURE", live_ramp_start=0.05,
                live_ramp_end=0.9), INFERNO_RAMP, HEAT_SMOKE),
    "SOFT": ("Soft", "Light shadows, a wide gentle glow", dict(live_shadow=0.6, live_ambient=0.35, live_glow_strength=0.6,
             live_glow_radius=12.0, live_glow_detail=0.0), None, None),
    "DAYLIGHT": ("Daylight", "Bright, open shadows, no glow: smoke and dust in daylight",
                 dict(live_shadow=1.2, live_ambient=0.45, live_glow=False), None, None),
    "CINEMATIC": ("Cinematic", "Film-like orange flames and a strong glow", dict(live_shadow=2.0, live_ambient=0.08, live_light_intensity=0.7, live_glow_strength=1.8,
                  live_glow_radius=10.0, live_glow_detail=0.5, live_flame_mode="RAMP", live_transmit=0.5), CINEMA_RAMP, None),
    "TOON": ("Toon", "Flat bands of light, like a cartoon", dict(live_shadow=3.0, live_ambient=0.2, live_glow_radius=4.0,
             live_glow_detail=1.0, live_toon=3, live_density_contrast=0.6), None, None),
    "BLAST": ("Blast", "Hot smoke glows: explosions", dict(live_shadow=1.8, live_ambient=0.1, live_light_intensity=0.8, live_glow_strength=2.0, live_glow_radius=8.0,
              live_glow_detail=0.4, live_smoke_mode="TEMPERATURE"), None, HEAT_SMOKE),
}


def _apply_look(s, key):
    _name, _desc, settings, flame, smoke = LOOKS[key]
    if flame or smoke or settings.get("live_flame_mode") == "RAMP" or settings.get("live_smoke_mode", "FLAT") != "FLAT":
        _ramps(create=True)
    for k, v in {**LOOK_BASE, **settings}.items():
        setattr(s, k, v)
    rn = _ramp_nodes()
    if rn:
        if flame:
            _set_ramp(rn[0], flame)
        if smoke:
            _set_ramp(rn[1], smoke)
    _redraw()


def _look_update(self, context):
    _apply_look(self, self.live_look)


def _preset_look(key):
    cat, _name, _desc, over = PRESETS[key]
    if "look" in over:
        return over["look"]
    return {"FIRE": "NIGHT", "EXPLOSION": "BLAST", "SMOKE": "DAYLIGHT", "JET": "DEFAULT", "MAGIC": "NIGHT", "CLOUD": "DAYLIGHT", "LIQUID": "DAYLIGHT"}[cat]


def _ensure_ramps(self, context):
    if (self.live_flame_mode == "RAMP" or self.live_smoke_mode != "FLAT") and _ramps() is None:
        _ramps(create=True)


CATEGORIES = [("FIRE", "Fire", "Campfires, torches, candles, big fires"), ("EXPLOSION", "Explosions", "Short bursts that expand into fireballs"),
              ("SMOKE", "Smoke & Steam", "Smoke, steam and dust without much flame"), ("JET", "Jets", "Fire blown out of the emitter: rockets, burners"),
              ("MAGIC", "Magic", "Coloured and stylised fire"), ("CLOUD", "Clouds", "Clouds, fog banks and contrails"),
              ("LIQUID", "Liquids", "Ink, pours and lava, imitated with a heavy fluid: no free surface or droplets")]
PRESETS = {  # id: (category, name, description, overrides)
    # ---- fire
    "CAMPFIRE": ("FIRE", "Campfire", "Steady fire with some smoke, embers", dict(FIRE_RAMP, live_particles="EMBERS")),
    "BONFIRE": ("FIRE", "Bonfire", "Big, tall fire", dict(FIRE_RAMP, live_fuel=1.8, live_buoyancy=24.0, live_flame_vorticity=10.0, live_smoke_amount=1.5, live_width=2.0, live_height=5.0, live_particles="EMBERS", live_particle_rate=80.0)),
    "TORCH": ("FIRE", "Torch", "Tall, narrow flame", dict(FIRE_RAMP, live_fuel=1.5, live_burn_rate=1.0, live_buoyancy=24.0, live_vorticity=1.0, live_flame_vorticity=5.0,
                                                        live_cooling=1.6, live_smoke_amount=0.5, live_brightness=0.7, live_smoke_density=0.35, live_width=1.0, live_height=5.0, live_particles="EMBERS", live_particle_rate=15.0)),
    "CANDLE": ("FIRE", "Candle", "Small, calm flame, almost no smoke", dict(live_fuel=0.8, live_burn_rate=0.6, live_buoyancy=12.0, live_vorticity=0.0, live_flame_vorticity=0.5,
                                                                           live_cooling=2.5, live_smoke_amount=0.1, live_brightness=0.8, live_smoke_density=0.2,
                                                                           live_flame_color=YELLOW, live_width=1.0)),
    "FIREPLACE": ("FIRE", "Fireplace", "Lively flames, little smoke", dict(FIRE_RAMP, live_flame_vorticity=10.0, live_smoke_amount=0.4, live_cooling=1.6, live_turbulence=1.0, live_particles="EMBERS", live_particle_rate=20.0)),
    "BRAZIER": ("FIRE", "Brazier", "Bowl of burning coals", dict(FIRE_RAMP, live_fuel=1.2, live_burn_rate=1.2, live_flame_vorticity=6.0, live_cooling=1.8, live_smoke_amount=0.6, live_emit_from="VOLUME", live_particles="EMBERS", live_particle_rate=30.0)),
    "LANTERN": ("FIRE", "Lantern", "Small steady flame", dict(live_buoyancy=14.0, live_fuel=0.7, live_burn_rate=0.8, live_vorticity=0.3, live_flame_vorticity=1.5, live_cooling=2.2,
                                                         live_smoke_amount=0.05, live_flame_color=YELLOW, live_width=1.0, live_height=3.0)),
    "LOG": ("FIRE", "Burning Log", "Flames licking along a log", dict(look="INFERNO", live_fuel=2.0, live_burn_rate=4.0, live_buoyancy=22.0, live_flame_vorticity=8.0, live_cooling=1.0,
                                                                     live_brightness=1.0, live_turbulence=0.8, live_particles="EMBERS", live_particle_rate=25.0)),
    "INFERNO": ("FIRE", "Inferno", "Big, wild fire with thick smoke", dict(live_fuel=1.2, live_burn_rate=1.2, live_buoyancy=20.0, live_vorticity=4.0, live_flame_vorticity=12.0,
                                                                         live_cooling=1.1, live_smoke_amount=2.5, live_brightness=0.7, live_smoke_density=0.7,
                                                                         live_expansion=0.5, live_flame_color=DEEP, live_width=2.0, live_height=5.0, live_particles="EMBERS", live_particle_rate=60.0,
                                                                         after=dict(live_flame_mode="RAMP"), ramp=INFERNO_RAMP)),
    "WILDFIRE": ("FIRE", "Wildfire", "Fire bent by the wind", dict(FIRE_RAMP, live_fuel=1.8, live_smoke_amount=2.0, live_dissipation=1.5, live_wind=(1.5, 0.0, 0.0), live_turbulence=1.5, live_width=3.0, live_height=4.0, live_particles="EMBERS", live_particle_rate=120.0)),
    "FIRE_WALL": ("FIRE", "Wall of Fire", "A curtain of flame (use a long, thin emitter)", dict(FIRE_RAMP, live_fuel=1.5, live_buoyancy=22.0, live_flame_vorticity=10.0, live_width=1.2, live_height=3.0)),
    "SMOLDER": ("FIRE", "Smoldering", "Low flames, lots of smoke", dict(FIRE_RAMP, look="NIGHT", live_fuel=0.6, live_burn_rate=0.5, live_buoyancy=10.0, live_cooling=2.5, live_smoke_amount=3.0, live_smoke_density=0.6, live_dissipation=0.6)),
    "STOVE": ("FIRE", "Gas Ring", "Small blue gas flames", dict(look="DEFAULT", live_fuel=1.2, live_burn_rate=2.0, live_buoyancy=30.0, live_smoke_weight=0.7, live_vorticity=1.0,
                                                           live_flame_vorticity=2.0, live_cooling=3.0, live_smoke_amount=0.0, live_brightness=1.6, live_sharpness=0.8,
                                                           live_flame_color=BLUE, live_width=1.0, live_height=2.5)),
    "FIRE_PIT": ("FIRE", "Fire Pit", "Wide, low fire", dict(FIRE_RAMP, live_fuel=1.3, live_buoyancy=16.0, live_flame_vorticity=9.0, live_cooling=1.6, live_width=2.0, live_height=3.0, live_particles="EMBERS", live_particle_rate=50.0)),
    # ---- explosions
    "MATCH": ("FIRE", "Match", "A tiny, calm flame on a match head", dict(live_fuel=0.7, live_burn_rate=0.8, live_buoyancy=14.0, live_vorticity=0.0,
              live_flame_vorticity=1.0, live_cooling=3.5, live_smoke_amount=0.25, live_brightness=0.9, live_smoke_density=0.3, live_flame_color=YELLOW,
              live_width=1.0, live_height=3.0)),
    "ROAD_FLARE": ("FIRE", "Road Flare", "A fierce red flame with pink smoke and sparks",
                   dict(live_fuel=1.2, live_burn_rate=2.5, live_buoyancy=18.0, live_flame_color=(1.0, 0.08, 0.05), live_smoke_color=(0.85, 0.45, 0.45),
                        live_smoke_amount=2.0, live_brightness=1.6, live_width=1.5, live_height=5.0, live_particles="SPARKS", live_particle_rate=120.0,
                        live_particle_speed=1.5, live_particle_gravity=6.0, live_particle_size=0.003)),
    "GRINDER_SPARKS": ("FIRE", "Grinder Sparks", "A spray of sparks from an angle grinder, to the side",
                       dict(live_fuel=0.2, live_smoke_amount=0.1, live_brightness=0.4, live_buoyancy=6.0, live_jet=(6.0, 0.0, 1.0), live_width=4.0, live_height=2.0,
                            live_particles="SPARKS", live_particle_rate=1500.0, live_particle_speed=3.0, live_particle_life=0.7, live_particle_spread=0.2,
                            live_particle_start_flow=1.0, live_particle_follow=0.1, live_particle_bounce=0.5, live_particle_streak=0.03,
                            live_particle_color_mode="CUSTOM", live_particle_color=(1.0, 0.95, 0.75), live_particle_color_end=(1.0, 0.3, 0.02),
                            live_particle_brightness=1.5, live_particle_size=0.003, live_particle_size_random=0.5)),
    "BARREL_FIRE": ("FIRE", "Barrel Fire", "Flames licking out of an oil drum, dark smoke", dict(FIRE_RAMP, live_fuel=1.4, live_flame_vorticity=10.0, live_smoke_amount=1.5,
                    live_smoke_color=(0.12, 0.11, 0.1), live_smoke_density=0.8, live_width=1.2, live_height=5.0, live_particles="EMBERS", live_particle_rate=60.0)),
    "SPARKLER": ("FIRE", "Sparkler", "A tiny flame that throws bright sparks every way",
                 dict(live_fuel=0.5, live_buoyancy=10.0, live_smoke_amount=0.2, live_brightness=1.2, live_flame_color=YELLOW, live_width=2.5, live_height=3.0,
                      live_particles="SPARKS", live_particle_rate=900.0, live_particle_speed=3.0, live_particle_life=0.5, live_particle_spread=1.0,
                      live_particle_gravity=4.0, live_particle_follow=0.2, live_particle_color_mode="CUSTOM", live_particle_color=(1.0, 0.95, 0.8),
                      live_particle_color_end=(1.0, 0.35, 0.05), live_particle_brightness=1.6, live_particle_streak=0.03, live_particle_size=0.004,
                      live_particle_size_random=0.5)),
    "FIRE_RING": ("FIRE", "Ring of Fire", "Flames rise from a ring on the ground and lean in", dict(emitter="RING", emitter_scale=2.0, live_fuel=1.3, live_buoyancy=18.0, live_flame_vorticity=8.0,
                  live_smoke_amount=0.8, live_width=2.2, live_height=3.5, forces=[dict(kind="RING", size=1.0, reach=0.7, strength=2.0)])),
    "FIRE_TORNADO": ("FIRE", "Fire Tornado", "A spinning column of fire", dict(emitter="DISC", live_fuel=1.6, live_burn_rate=1.0, live_buoyancy=26.0, live_flame_vorticity=6.0,
                     live_flame_life=0.45, live_smoke_amount=1.5, live_width=3.0, live_height=7.0, live_particles="EMBERS", live_particle_rate=150.0,
                     forces=[dict(kind="VORTEX", strength=6.0, falloff="TUBE", power=0.0, max_distance=1.6), dict(kind="RING", size=1.6, reach=1.6, strength=8.0),
                             dict(kind="LINE", full_height=True, reach=1.0, strength=-2.0, flow=4.0)])),
    "FIREBALL": ("EXPLOSION", "Fireball", "A rolling ball of fire", dict(EXPLODE, live_particles="SPARKS", live_particle_size=0.004)),
    "SMALL_BLAST": ("EXPLOSION", "Small Blast", "Quick, small explosion", dict(EXPLODE, live_fuel=1.8, live_emit_duration=0.2, live_expansion=1.4, live_cooling=1.2, live_particles="SPARKS", live_particle_rate=200.0, live_particle_speed=4.5, live_particle_size=0.004)),
    "BIG_BLAST": ("EXPLOSION", "Big Blast", "Large explosion with a big smoke cloud", dict(EXPLODE, live_fuel=3.0, live_expansion=1.8, live_smoke_amount=2.5, live_dissipation=0.8,
                                                                                      live_emit_duration=0.7, live_width=5.0, live_height=6.0, live_particles="SPARKS", live_particle_rate=400.0, live_particle_speed=6.0, live_particle_life=1.6, live_particle_size=0.004)),
    "MUSHROOM": ("EXPLOSION", "Mushroom Cloud", "Rises into a mushroom shape", dict(EXPLODE, live_buoyancy=28.0, live_expansion=1.0, live_vorticity=6.0,
                                                                                live_smoke_amount=2.0, live_dissipation=0.5, live_width=4.0, live_height=8.0)),
    "GAS_BLAST": ("EXPLOSION", "Gas Explosion", "Bright flash, little smoke", dict(EXPLODE, after=dict(live_smoke_mode="FLAT", live_glow_strength=0.8, live_white_core=0.6), live_burn_rate=1.2, live_smoke_amount=0.3, live_brightness=4.0, live_emit_duration=0.4)),
    "GRENADE": ("EXPLOSION", "Grenade", "Short, smoky pop", dict(EXPLODE, live_fuel=1.5, live_emit_duration=0.15, live_expansion=2.0, live_cooling=1.2, live_smoke_amount=3.5, live_smoke_density=0.8, live_dissipation=0.4, live_particles="SPARKS", live_particle_rate=400.0, live_particle_speed=6.0, live_particle_size=0.004)),
    "FUEL_TANK": ("EXPLOSION", "Fuel Tank", "Long burn, black smoke", dict(EXPLODE, live_emit_duration=1.2, live_smoke_amount=4.0, live_smoke_density=0.9, live_smoke_color=(0.04, 0.04, 0.04), live_dissipation=0.6, live_flame_color=DEEP, live_particles="EMBERS", live_particle_rate=150.0, live_particle_speed=1.5)),
    "TNT": ("EXPLOSION", "TNT", "Several charges go off almost together: a lumpy, uneven blast",
            dict(EXPLODE, emitter="CLUSTER", live_emit_duration=0.15, live_bursts=3, live_burst_gap=0.14, live_burst_random=0.9, live_fuel=2.0,
                 live_expansion=1.3, live_smoke_amount=2.0, live_dissipation=1.3, live_smoke_color=(0.08, 0.06, 0.05), live_particles="SPARKS", live_particle_rate=500.0, live_particle_speed=6.0,
                 live_particle_spread=1.0, live_particle_size=0.004)),
    "COOK_OFF": ("EXPLOSION", "Cook-Off", "Ammunition going off: pops at different places, one after another",
                 dict(EXPLODE, emitter="CLUSTER", live_emit_duration=0.08, live_bursts=7, live_burst_gap=0.6, live_burst_random=1.0, live_fuel=1.4,
                      live_expansion=2.4, live_burn_rate=1.8, live_cooling=1.8, live_emit_noise=1.0, live_emit_noise_size=0.5, live_emit_noise_speed=6.0, live_smoke_amount=2.0,
                      live_particles="SPARKS", live_particle_rate=1200.0, live_particle_speed=7.0, live_particle_spread=1.0, live_particle_life=0.8,
                      live_particle_size=0.003, live_width=5.0, live_height=6.0)),
    "PYROCLASTIC": ("EXPLOSION", "Pyroclastic Flow", "A heavy, hot ash cloud that rolls along the ground",
                    dict(EXPLODE, look="DAYLIGHT", emitter="CLUSTER", live_smoke_color=(0.3, 0.28, 0.26), live_smoke_density=1.6, live_brightness=0.6,
                         live_fuel=1.5, live_buoyancy=5.0, live_smoke_weight=9.0, live_expansion=2.6, live_emit_duration=1.4, live_smoke_amount=4.0,
                         live_dissipation=0.3, live_cooling=2.0, live_vorticity=7.0, live_width=7.0, live_height=2.5)),
    "GRAIN_DUST": ("EXPLOSION", "Grain Dust Blast", "Dust that catches fire: a short flash in a big pale cloud",
                   dict(EXPLODE, look="DAYLIGHT", emitter="CLUSTER", live_smoke_color=(0.8, 0.75, 0.64), live_smoke_density=0.7, live_brightness=1.5,
                        live_cooling=3.0, live_smoke_amount=6.0, live_buoyancy=12.0, live_dissipation=0.3, live_emit_duration=0.2, live_bursts=4,
                        live_burst_gap=0.18, live_burst_random=0.8, live_expansion=3.2)),
    "DUST_BLAST": ("EXPLOSION", "Dust Explosion", "A cloud of dust", dict(EXPLODE, look="DAYLIGHT", live_smoke_color=(0.5, 0.42, 0.32), live_brightness=0.0, live_smoke_amount=3.5, live_cooling=3.0, live_buoyancy=4.0, live_dissipation=0.4)),
    "NAPALM": ("EXPLOSION", "Napalm", "Wide, low burst of fire", dict(EXPLODE, live_buoyancy=10.0, live_emit_duration=1.0, live_flame_vorticity=12.0, live_width=6.0, live_height=4.0, live_particles="EMBERS", live_particle_rate=200.0, live_particle_speed=1.5)),
    "C4": ("EXPLOSION", "C4", "A sharp white-hot flash, a fast shock and grey smoke",
           dict(EXPLODE, after=dict(live_smoke_mode="FLAT", live_glow_strength=0.8, live_white_core=0.7), live_emit_duration=0.1, live_expansion=2.8,
                live_burn_rate=2.0, live_smoke_color=(0.35, 0.34, 0.33), live_smoke_amount=2.5, live_dissipation=0.6, live_particles="SPARKS",
                live_particle_rate=6000.0, live_particle_speed=9.0, live_particle_spread=1.0, live_particle_size=0.003)),
    "HOLLYWOOD": ("EXPLOSION", "Hollywood Explosion", "A huge, slow, bright orange fireball rolling up into black smoke",
                  dict(EXPLODE, live_fuel=3.0, live_burn_rate=0.4, live_emit_duration=0.6, live_expansion=1.2, live_brightness=3.5, live_flame_color=ORANGE,
                       live_smoke_color=(0.03, 0.03, 0.03), live_smoke_amount=3.5, live_buoyancy=26.0, live_width=5.0, live_height=7.0)),
    "OIL_BARREL": ("EXPLOSION", "Oil Barrel", "A column of fire shoots up and turns into black smoke",
                   dict(EXPLODE, live_fuel=2.5, live_emit_duration=0.5, live_jet=(0.0, 0.0, 8.0), live_expansion=1.0, live_smoke_color=(0.03, 0.03, 0.03),
                        live_smoke_amount=4.0, live_smoke_density=0.9, live_width=3.0, live_height=8.0)),
    "FIREWORK": ("EXPLOSION", "Firework Shell", "A burst of coloured sparks with a little smoke",
                 dict(EXPLODE, look="DEFAULT", live_fuel=0.15, live_smoke_amount=0.2, live_smoke_color=(0.5, 0.5, 0.52), live_brightness=2.0, live_emit_duration=0.08,
                      live_expansion=1.0, live_buoyancy=4.0, live_width=6.0, live_height=6.0, live_particles="SPARKS", live_particle_rate=6000.0,
                      live_particle_speed=4.0, live_particle_spread=1.0, live_particle_life=2.0, live_particle_gravity=1.5, live_particle_follow=0.05,
                      live_particle_start_flow=0.0, live_particle_ground="NONE", live_particle_streak=0.06, live_particle_color_mode="CUSTOM",
                      live_particle_color=(1.0, 0.95, 0.7), live_particle_color_end=(1.0, 0.15, 0.6), live_particle_brightness=3.0, live_particle_size=0.008)),
    "GUNPOWDER": ("EXPLOSION", "Gunpowder", "A bright pop in a big puff of white smoke",
                  dict(EXPLODE, look="DAYLIGHT", live_smoke_color=(0.85, 0.85, 0.82), live_brightness=1.5, live_emit_duration=0.12, live_expansion=2.0,
                       live_smoke_amount=4.0, live_dissipation=0.25, live_buoyancy=6.0, live_cooling=3.0)),
    "LANDMINE": ("EXPLOSION", "Anti-Tank Mine", "Earth and debris thrown straight up from the ground",
                 dict(EXPLODE, look="DAYLIGHT", emitter="DISC", live_smoke_color=(0.35, 0.27, 0.2), live_jet=(0.0, 0.0, 12.0), live_emit_duration=0.15,
                      live_expansion=1.5, live_fuel=1.5, live_brightness=1.0, live_smoke_amount=5.0, live_smoke_density=0.9, live_buoyancy=6.0, live_vorticity=8.0,
                      live_turbulence=3.0, live_turbulence_size=2.0,
                      live_smoke_weight=6.0, live_dissipation=0.3, live_width=3.0, live_height=6.0, live_particles="DEBRIS", live_particle_rate=3000.0,
                      live_particle_speed=10.0, live_particle_spread=0.2, live_particle_size=0.02, live_particle_size_random=0.7)),
    "BURNING_DEBRIS": ("EXPLOSION", "Burning Debris", "A blast that throws burning chunks: each one trails fire and smoke",
                       dict(EXPLODE, live_emit_duration=0.2, live_expansion=1.6, live_width=5.0, live_height=5.0, live_particles="DEBRIS",
                            live_particle_rate=180.0, live_particle_speed=7.0, live_particle_life=3.5, live_particle_spread=0.7,
                            live_particle_trail_fuel=1.0, live_particle_trail_smoke=0.6, live_particle_bounce=0.1, live_particle_friction=0.9, live_particle_size=0.04,
                            live_particle_size_random=0.6)),
    "SPARK_BURST": ("EXPLOSION", "Flash Burst", "A brief flash of fire", dict(EXPLODE, live_emit_duration=0.25, live_expansion=2.4, live_smoke_amount=0.2, live_cooling=1.2, live_burn_rate=1.5, live_brightness=4.0, live_particles="SPARKS", live_particle_rate=600.0, live_particle_speed=5.0, live_particle_size=0.004)),
    # ---- smoke and steam
    "SMOKE": ("SMOKE", "Smoke Plume", "Smoke without visible flames", dict(live_fuel=0.6, live_burn_rate=0.4, live_buoyancy=22.0, live_dissipation=1.0, live_vorticity=3.0, live_flame_vorticity=0.0,
                                                                         live_cooling=4.0, live_smoke_amount=4.0, live_brightness=0.0, live_smoke_density=0.9,
                                                                         live_width=2.0, live_height=6.0)),
    "CHIMNEY": ("SMOKE", "Chimney", "Thin smoke drifting in the wind", dict(live_fuel=0.5, live_burn_rate=0.4, live_buoyancy=10.0, live_dissipation=1.0, live_cooling=4.0, live_smoke_amount=2.5,
                                                                         live_brightness=0.0, live_smoke_density=0.5, live_wind=(0.8, 0.0, 0.0), live_turbulence=1.0,
                                                                         live_width=3.0, live_height=5.0)),
    "STEAM": ("SMOKE", "Steam Vent", "White steam jet", dict(live_smoke_color=(0.85, 0.86, 0.88), live_dissipation=1.5, live_fuel=0.8, live_burn_rate=0.4, live_cooling=5.0, live_smoke_amount=3.0, live_brightness=0.0,
                                                           live_smoke_density=0.4, live_jet=(0.0, 0.0, 4.0), live_turbulence=2.0, live_height=5.0)),
    "SMOKE_BOMB": ("SMOKE", "Smoke Bomb", "Thick smoke spreading out", dict(live_fuel=1.0, live_burn_rate=0.6, live_buoyancy=3.0, live_dissipation=0.4, live_cooling=3.0, live_smoke_amount=5.0,
                                                                          live_brightness=0.0, live_smoke_density=0.8, live_expansion=0.4, live_width=4.0, live_height=3.0)),
    "BLACK_SMOKE": ("SMOKE", "Black Smoke", "Heavy, dark smoke column", dict(live_smoke_color=(0.06, 0.06, 0.06), live_fuel=1.2, live_burn_rate=0.8, live_buoyancy=22.0, live_dissipation=0.8, live_smoke_amount=4.0,
                                                                           live_smoke_density=1.2, live_brightness=0.2, live_width=2.0, live_height=6.0)),
    "SIGNAL": ("SMOKE", "Signal Smoke", "Tall, thin column", dict(live_smoke_color=(0.55, 0.55, 0.56), live_fuel=0.6, live_burn_rate=0.4, live_buoyancy=16.0, live_dissipation=0.8, live_vorticity=1.0, live_cooling=4.0,
                                                               live_smoke_amount=3.0, live_brightness=0.0, live_width=1.2, live_height=8.0)),
    "DUST": ("SMOKE", "Dust Cloud", "Dust kicked up, settles slowly", dict(live_smoke_color=(0.5, 0.42, 0.32), live_fuel=1.2, live_burn_rate=0.6, live_buoyancy=2.0, live_dissipation=0.3, live_cooling=5.0, live_smoke_amount=5.0,
                                                                        live_brightness=0.0, live_smoke_density=0.9, live_expansion=0.6, live_emit_duration=0.6,
                                                                        live_width=4.0, live_height=2.5)),
    "FOG": ("SMOKE", "Low Fog", "Fog creeping along the ground", dict(live_smoke_color=(0.75, 0.77, 0.8), live_fuel=0.6, live_burn_rate=0.2, live_buoyancy=0.5, live_dissipation=0.15, live_vorticity=1.0, live_cooling=8.0,
                                                                   live_smoke_amount=5.0, live_brightness=0.0, live_smoke_density=0.7, live_wind=(0.4, 0.0, 0.0),
                                                                   live_width=5.0, live_height=1.5)),
    "INCENSE": ("SMOKE", "Incense", "A thin thread of smoke that narrows above the glowing tip and curls", dict(emitter="TIP",
                  live_smoke_color=(0.75, 0.74, 0.72), live_solid_emitter=True, live_fuel=0.3, live_burn_rate=0.3, live_buoyancy=50.0, live_cooling=0.4,
                  live_dissipation=0.1, live_brightness=0.0, live_turbulence=0.0, live_vorticity=0.5, live_flame_vorticity=1.0, live_flame_life=0.1,
                  live_smoke_amount=1.5, live_smoke_weight=1.0, live_smoke_density=0.4, live_emit_noise=0.5, live_emit_noise_size=2.0,
                  live_emit_noise_speed=0.4, live_width=4.0, live_height=6.0)),
    "EXHAUST": ("SMOKE", "Exhaust Pipe", "Puffs of exhaust out of a pipe", dict(live_fuel=0.6, live_burn_rate=0.5, live_buoyancy=3.0, live_dissipation=1.0, live_cooling=4.0, live_smoke_amount=3.0,
                                                                             live_brightness=0.0, live_smoke_density=0.4, live_jet=(2.5, 0.0, 0.0), live_turbulence=1.5,
                                                                             live_width=2.5, live_height=2.5)),
    # ---- jets
    "CIGARETTE": ("SMOKE", "Cigarette Smoke", "A thin bluish wisp: it narrows above the glowing tip, stretches and curls", dict(emitter="TIP",
                  live_smoke_color=(0.6, 0.62, 0.68), live_solid_emitter=True, live_fuel=0.3, live_burn_rate=0.3, live_buoyancy=60.0, live_cooling=0.3,
                  live_dissipation=0.1, live_brightness=0.0, live_turbulence=0.0, live_vorticity=0.0, live_flame_vorticity=1.0, live_flame_life=0.1,
                  live_smoke_amount=2.0, live_smoke_weight=1.0, live_smoke_density=0.45, live_emit_noise=0.5, live_emit_noise_size=2.0,
                  live_emit_noise_speed=0.4, live_width=4.0, live_height=6.0)),
    "VOLCANO_ASH": ("SMOKE", "Volcano Ash Plume", "A towering plume of dark ash, glowing at the base, ash falling",
                    dict(look="INFERNO", live_smoke_color=(0.12, 0.11, 0.1), live_fuel=1.5, live_buoyancy=30.0, live_smoke_amount=6.0, live_smoke_density=1.5,
                         live_vorticity=6.0, live_dissipation=0.2, live_brightness=0.4, live_jet=(0.0, 0.0, 6.0), live_width=3.0, live_height=8.0,
                         live_particles="ASH", live_particle_rate=200.0)),
    "DRY_ICE": ("SMOKE", "Dry Ice Fog", "Cold white fog that spills over the rim of a bowl and creeps across the floor", dict(emitter="BOWL",
                live_smoke_color=(0.9, 0.92, 0.95), live_fuel=0.6, live_burn_rate=0.2, live_buoyancy=0.0, live_smoke_weight=66.0, live_cooling=8.0,
                live_smoke_amount=4.0, live_brightness=0.0, live_smoke_density=0.5, live_dissipation=0.45, live_vorticity=0.08, live_flame_vorticity=1.0, live_turbulence=1.5,
                live_turbulence_size=2.0, live_width=5.0, live_height=1.5)),
    "SANDSTORM": ("SMOKE", "Sandstorm", "Sand driven by a strong, gusty wind", dict(live_smoke_color=(0.62, 0.5, 0.35), live_fuel=0.8, live_burn_rate=0.3,
                  live_cooling=6.0, live_smoke_amount=4.0, live_brightness=0.0, live_smoke_density=0.8, live_dissipation=0.2,
                  live_wind=(4.0, 0.0, 0.0), live_turbulence=4.0, live_turbulence_size=3.0, live_width=4.0, live_height=3.5, live_buoyancy=2.5)),
    "TORNADO": ("SMOKE", "Tornado", "A spinning column of grey smoke, sucked in at the ground", dict(emitter="DISC", live_fuel=0.6, live_burn_rate=0.4, live_buoyancy=16.0, live_cooling=1.5, live_dissipation=0.4,
                live_smoke_amount=3.0, live_brightness=0.0, live_smoke_density=0.9, live_vorticity=1.0, live_smoke_color=(0.5, 0.48, 0.46), live_width=3.5, live_height=9.0,
                forces=[dict(kind="VORTEX", strength=6.0, falloff="TUBE", power=0.0, max_distance=1.8), dict(kind="LINE", full_height=True, reach=1.1, strength=-2.0, flow=8.0)])),
    "DUST_DEVIL": ("SMOKE", "Dust Devil", "A small, thin whirl of dust", dict(emitter="DISC", live_fuel=0.5, live_burn_rate=0.4, live_buoyancy=12.0, live_cooling=2.0,
                   live_smoke_amount=2.0, live_brightness=0.0, live_smoke_density=0.6, live_vorticity=1.5, live_smoke_color=(0.72, 0.6, 0.45), live_dissipation=0.6,
                   live_width=2.5, live_height=6.0, forces=[dict(kind="VORTEX", strength=5.0, falloff="TUBE", power=0.0, max_distance=1.6), dict(kind="LINE", full_height=True, reach=0.9, strength=-2.0, flow=7.0)])),
    "ROCKET": ("JET", "Rocket Engine", "Fire blasting down", dict(live_fuel=2.0, live_burn_rate=2.5, live_buoyancy=4.0, live_cooling=1.5, live_smoke_amount=1.5,
                                                               live_brightness=0.9, live_jet=(0.0, 0.0, -10.0), live_flame_color=YELLOW, live_width=2.0, live_height=5.0, live_particles="SPARKS", live_particle_rate=80.0, live_particle_size=0.004, live_particle_follow=3.0, live_particle_gravity=2.0)),
    "BURNER": ("JET", "Jet Burner", "Roaring flame shooting up", dict(FIRE_RAMP, live_fuel=1.5, live_burn_rate=2.0, live_cooling=1.5, live_smoke_amount=0.3, live_jet=(0.0, 0.0, 6.0),
                                                                    live_width=1.2, live_height=5.0)),
    "FLAMETHROWER": ("JET", "Flamethrower", "Stream of fire to the side", dict(FIRE_RAMP, live_fuel=2.0, live_burn_rate=1.2, live_buoyancy=6.0, live_flame_vorticity=10.0, live_cooling=1.0,
                                                                            live_smoke_amount=0.5, live_jet=(8.0, 0.0, 0.0), live_turbulence=1.5, live_width=3.0, live_height=3.0, live_particles="EMBERS", live_particle_rate=150.0, live_particle_follow=4.0)),
    "BLOWTORCH": ("JET", "Blowtorch", "Thin blue jet", dict(look="DEFAULT", live_fuel=1.0, live_burn_rate=3.0, live_vorticity=0.0, live_flame_vorticity=1.0, live_cooling=3.0,
                                                          live_smoke_amount=0.0, live_jet=(5.0, 0.0, 0.0), live_flame_color=BLUE, live_width=2.0, live_height=2.0, live_particles="SPARKS", live_particle_rate=60.0, live_particle_speed=2.0)),
    "AFTERBURNER": ("JET", "Afterburner", "Hot jet with a long flame", dict(live_fuel=2.0, live_burn_rate=1.5, live_buoyancy=2.0, live_cooling=0.8, live_smoke_amount=0.2,
                                                                          live_brightness=0.9, live_jet=(12.0, 0.0, 0.0), live_flame_color=YELLOW, live_width=3.0, live_height=2.0)),
    "FLARE": ("JET", "Gas Flare", "Tall flame on a stack, in the wind", dict(FIRE_RAMP, live_fuel=1.5, live_burn_rate=1.0, live_jet=(0.0, 0.0, 5.0), live_wind=(1.0, 0.0, 0.0),
                                                                           live_smoke_amount=1.5, live_turbulence=1.0, live_width=2.5, live_height=5.0)),
    "THRUSTER": ("JET", "Thruster", "Blue engine jet", dict(live_fuel=1.2, live_burn_rate=2.5, live_buoyancy=0.0, live_cooling=2.0, live_smoke_amount=0.0,
                                                          live_jet=(0.0, 0.0, -8.0), live_flame_color=CYAN, live_width=1.5, live_height=4.0)),
    "STEAM_JET": ("JET", "Steam Jet", "A fast hiss of white steam from a broken pipe", dict(live_smoke_color=(0.88, 0.9, 0.92), live_fuel=0.6, live_burn_rate=0.3,
                  live_cooling=5.0, live_brightness=0.0, live_smoke_amount=3.0, live_smoke_density=0.4, live_dissipation=1.2,
                  live_jet=(10.0, 0.0, 0.0), live_turbulence=2.0, live_width=4.0, live_height=3.5, live_buoyancy=8.0)),
    "DRAGON": ("JET", "Dragon Breath", "Wide cone of fire", dict(FIRE_RAMP, live_fuel=2.5, live_burn_rate=1.0, live_buoyancy=5.0, live_flame_vorticity=12.0, live_cooling=0.9,
                                                               live_smoke_amount=0.8, live_jet=(7.0, 0.0, 1.0), live_turbulence=2.5, live_expansion=0.4,
                                                               live_flame_color=DEEP, live_width=3.5, live_height=3.0, live_particles="EMBERS", live_particle_rate=200.0, live_particle_follow=4.0)),
    # ---- magic
    "GAS": ("MAGIC", "Blue Gas", "Clean blue gas flame", dict(look="DEFAULT", live_fuel=2.0, live_burn_rate=2.0, live_buoyancy=44.0, live_smoke_weight=0.7, live_dissipation=1.0, live_vorticity=4.0,
                                                            live_flame_vorticity=3.0, live_cooling=4.0, live_smoke_amount=0.0, live_brightness=2.0, live_smoke_density=0.2,
                                                            live_sharpness=0.8, live_flame_color=BLUE, live_width=1.0)),
    "GREEN": ("MAGIC", "Green Flame", "Chemical green fire", dict(live_buoyancy=30.0, live_smoke_amount=0.3, live_flame_color=GREEN, live_brightness=1.4)),
    "PURPLE": ("MAGIC", "Purple Magic", "Swirling purple fire", dict(live_buoyancy=26.0, live_flame_vorticity=14.0, live_turbulence=2.0, live_smoke_amount=0.2, live_flame_color=PURPLE, live_brightness=1.4)),
    "HELLFIRE": ("MAGIC", "Hellfire", "Dark red fire, black smoke", dict(look="INFERNO", live_fuel=2.0, live_flame_vorticity=12.0, live_smoke_amount=3.0, live_smoke_density=1.0, live_dissipation=0.8,
                                                                      live_flame_color=(1.0, 0.1, 0.02), live_width=2.0, live_height=5.0, live_particles="EMBERS", live_particle_rate=120.0)),
    "SPIRIT": ("MAGIC", "Spirit Fire", "Ghostly cyan flames", dict(live_fuel=0.9, live_burn_rate=0.8, live_buoyancy=30.0, live_flame_vorticity=10.0, live_cooling=1.6, live_smoke_amount=0.0,
                                                                 live_flame_color=CYAN, live_brightness=1.4)),
    "TOXIC": ("MAGIC", "Toxic Cloud", "Glowing green smoke", dict(live_fuel=0.8, live_burn_rate=0.5, live_buoyancy=8.0, live_dissipation=0.8, live_cooling=3.0, live_smoke_amount=3.0,
                                                                live_brightness=0.3, live_flame_color=GREEN, live_width=3.0, live_height=4.0)),
    "ICE_FIRE": ("MAGIC", "Ice Fire", "Pale blue-white flames", dict(live_buoyancy=30.0, live_flame_color=(0.6, 0.85, 1.0), live_smoke_amount=0.0, live_brightness=1.2, live_cooling=1.6)),
    "GOLD": ("MAGIC", "Golden Fire", "Bright yellow, calm", dict(live_flame_color=YELLOW, live_flame_vorticity=4.0, live_smoke_amount=0.2, live_brightness=1.0, live_particles="SPARKS", live_particle_rate=40.0, live_particle_speed=1.5, live_particle_gravity=1.0)),
    # ---- clouds: a thermal of white smoke that rises, cools and billows
    "ENERGY_BLAST": ("MAGIC", "Energy Blast", "A burst of blue energy throwing glowing motes",
                     dict(look="DEFAULT", live_flame_color=CYAN, live_brightness=3.0, live_fuel=1.5, live_burn_rate=2.0, live_emit_duration=0.15, live_expansion=2.5,
                          live_smoke_amount=0.0, live_width=4.0, live_height=4.0, live_particles="SPARKS", live_particle_rate=3000.0, live_particle_speed=6.0,
                          live_particle_spread=1.0, live_particle_gravity=0.0, live_particle_ground="NONE", live_particle_style="DOT",
                          live_particle_color_mode="CUSTOM", live_particle_color=(0.6, 0.95, 1.0), live_particle_color_end=(0.5, 0.2, 1.0),
                          live_particle_size=0.006, live_particle_size_end=0.2)),
    "FROST_BREATH": ("MAGIC", "Frost Breath", "An icy breath: cold mist that sinks, with ice flakes",
                     dict(look="DAYLIGHT", live_glow=False, live_smoke_color=(0.75, 0.88, 1.0), live_fuel=0.6, live_burn_rate=0.3, live_cooling=6.0, live_brightness=0.0, live_jet=(5.0, 0.0, 0.0),
                          live_smoke_weight=3.0, live_buoyancy=0.0, live_dissipation=0.8, live_smoke_amount=3.0, live_smoke_density=0.6, live_turbulence=2.0,
                          live_width=3.0, live_height=1.5, live_particles="ASH", live_particle_rate=150.0, live_particle_style="DOT",
                          live_particle_color_mode="CUSTOM", live_particle_color=(0.95, 0.98, 1.0), live_particle_color_end=(0.6, 0.8, 1.0))),
    "DARK_ENERGY": ("MAGIC", "Dark Energy", "Purple flames wrapped in black smoke", dict(look="INFERNO", live_flame_color=PURPLE, live_smoke_color=(0.05, 0.0, 0.08),
                    live_smoke_amount=3.0, live_smoke_density=1.2, live_brightness=1.2, live_flame_vorticity=14.0, live_vorticity=6.0, live_buoyancy=14.0,
                    live_width=2.5, live_height=5.0, live_particles="EMBERS", live_particle_rate=80.0, live_particle_color_mode="CUSTOM",
                    live_particle_color=(0.9, 0.5, 1.0), live_particle_color_end=(0.4, 0.0, 0.6))),
    "FAIRY_DUST": ("MAGIC", "Fairy Dust", "A soft glow that sheds floating, colour-changing motes",
                   dict(live_fuel=0.4, live_buoyancy=6.0, live_smoke_amount=0.0, live_brightness=0.8, live_flame_color=CYAN, live_flame_vorticity=3.0,
                        live_width=3.0, live_height=4.0,
                        live_particles="EMBERS", live_particle_rate=300.0, live_particle_speed=0.8, live_particle_life=3.0, live_particle_spread=1.0,
                        live_particle_gravity=-0.2, live_particle_flutter=4.0, live_particle_style="DOT", live_particle_color_mode="CUSTOM",
                        live_particle_color=(0.4, 0.95, 1.0), live_particle_color_end=(1.0, 0.3, 0.9), live_particle_brightness=0.6,
                        live_particle_size=0.006, live_particle_size_random=0.7, live_particle_size_end=0.1)),
    "PORTAL": ("MAGIC", "Magic Portal", "A ring of purple fire swirling around its middle", dict(emitter="RING", live_fuel=1.2, live_burn_rate=0.8, live_buoyancy=3.0,
               live_flame_vorticity=6.0, live_flame_life=0.8, live_cooling=0.8, live_smoke_amount=0.4, live_smoke_color=(0.3, 0.2, 0.4), live_flame_color=PURPLE,
               live_brightness=1.6, live_width=2.2, live_height=1.5,
               forces=[dict(kind="RING", size=1.0, reach=0.9, strength=-2.0, flow=16.0)])),
    "CUMULUS": ("CLOUD", "Cumulus Cloud", "A puffy fair-weather cloud", dict(PUFFY)),
    "CRISP_CUMULUS": ("CLOUD", "Crisp Cumulus", "Hard-edged cauliflower billows", dict(PUFFY, live_buoyancy=2.0, live_emit_duration=1.0, live_expansion=0.6,
                                                                                    live_vorticity=3.0, live_turbulence=2.0, live_turbulence_size=1.5, live_cooling=0.6)),
    "ERODED_CLOUD": ("CLOUD", "Eroded Cloud", "A puff whose edges are torn into wisps", dict(PUFFY, live_dissipation=0.3, live_turbulence=4.5,
                                                                                         live_turbulence_size=1.0)),
    "CUMULONIMBUS": ("CLOUD", "Cumulonimbus", "A tall tower of cloud", dict(CLOUDY, emitter="PUFFS", live_smoke_weight=0.0, live_buoyancy=9.0, live_emit_duration=3.0, live_cooling=0.8, live_width=1.6,
                                                                        live_height=5.0)),
    "THUNDERHEAD": ("CLOUD", "Thunderhead", "A dark storm tower", dict(CLOUDY, emitter="PUFFS", live_smoke_weight=0.0, live_smoke_color=(0.42, 0.44, 0.48), live_buoyancy=10.0, live_emit_duration=3.0,
                                                                    live_cooling=0.8, live_smoke_density=2.0, live_width=1.8, live_height=5.0)),
    "STRATUS": ("CLOUD", "Stratus Layer", "A flat grey sheet", dict(CLOUDY, emitter="SHEET", live_smoke_color=(0.8, 0.81, 0.83), live_buoyancy=1.0, live_emit_duration=0.0,
                                                                  live_wind=(0.6, 0.0, 0.0), live_smoke_amount=2.0, live_width=3.0, live_height=1.2)),
    "CIRRUS": ("CLOUD", "Cirrus Cloud", "Thin wisps stretched by the wind", dict(CLOUDY, emitter="SHEET", live_buoyancy=2.0, live_emit_duration=0.0, live_smoke_amount=1.2,
                                                                               live_smoke_density=0.5, live_wind=(2.5, 0.0, 0.0), live_turbulence=3.0, live_turbulence_size=6.0,
                                                                               live_width=3.0, live_height=4.0)),
    "FOG_BANK": ("CLOUD", "Fog Bank", "A thick wall of fog rolling in", dict(CLOUDY, emitter="GROUND_SHEET", live_buoyancy=0.5, live_emit_duration=0.0, live_smoke_weight=3.0,
                                                                          live_wind=(0.8, 0.0, 0.0), live_smoke_amount=3.0, live_width=3.0, live_height=1.0)),
    "STORM_FRONT": ("CLOUD", "Storm Front", "Dark clouds driven by a strong wind", dict(CLOUDY, live_smoke_color=(0.35, 0.37, 0.4), live_emit_duration=0.0,
                                                                                     live_buoyancy=4.0, live_wind=(2.0, 0.0, 0.0), live_turbulence=3.0, live_smoke_density=2.0,
                                                                                     live_width=3.0, live_height=2.5)),
    "CONTRAIL": ("CLOUD", "Aircraft Contrail", "A white trail behind a fast jet (animate the emitter, Follow Emitters on)",
                 dict(CLOUDY, live_emit_duration=0.0, live_buoyancy=0.5, live_jet=(-4.0, 0.0, 0.0), live_smoke_amount=0.8, live_smoke_density=0.6,
                      live_turbulence=1.0, live_emit_from="SURFACE", live_width=2.0, live_height=1.0)),
    "BILLOW_FOG": ("CLOUD", "Billow Fog", "Soft fog that swells and tumbles", dict(CLOUDY, live_buoyancy=2.0, live_emit_duration=0.0,
                                                                                live_smoke_amount=2.5, live_smoke_density=0.8, live_width=3.0, live_height=1.6)),
    # ---- liquids: a heavy fluid that falls and pools (no free surface, no droplets)
    "INK_DROP": ("LIQUID", "Ink Drop", "A drop of ink sinking and curling in water", dict(LIQUID, live_emit_duration=0.3, live_smoke_weight=25.0, live_vorticity=5.0,
                                                                                      live_smoke_color=(0.05, 0.05, 0.12), live_smoke_density=1.2)),
    "BLUE_INK": ("LIQUID", "Blue Ink", "Blue ink spreading in water", dict(LIQUID, live_emit_duration=0.6, live_smoke_weight=20.0, live_vorticity=6.0,
                                                                         live_turbulence=1.0, live_smoke_color=(0.05, 0.2, 0.8), live_smoke_density=1.0)),
    "BLOOD_WATER": ("LIQUID", "Blood In Water", "Red clouds sinking slowly", dict(LIQUID, live_emit_duration=1.0, live_smoke_weight=20.0, live_vorticity=4.0,
                                                                                live_turbulence=1.0, live_smoke_color=(0.45, 0.02, 0.02), live_smoke_density=1.0)),
    "MILK_WATER": ("LIQUID", "Milk In Water", "White milk billowing down", dict(LIQUID, live_emit_duration=1.0, live_smoke_weight=25.0, live_vorticity=5.0,
                                                                              live_smoke_color=(0.92, 0.92, 0.9), live_smoke_density=1.2)),
    "INK_STREAM": ("LIQUID", "Ink Stream", "A steady thread of ink", dict(LIQUID, live_smoke_weight=40.0, live_vorticity=3.0, live_smoke_color=(0.08, 0.05, 0.2),
                                                                       live_smoke_density=1.2)),
    "WATER_POUR": ("LIQUID", "Water Pour", "A stream of water hitting the ground", dict(LIQUID, live_smoke_color=(0.55, 0.7, 0.85), live_smoke_density=1.2)),
    "WATERFALL": ("LIQUID", "Waterfall", "A wide curtain of falling water (use a long, thin emitter)",
                  dict(LIQUID, live_smoke_color=(0.8, 0.87, 0.92), live_smoke_density=1.0, live_jet=(1.0, 0.0, 0.0), live_turbulence=1.5)),
    "WATER_JET": ("LIQUID", "Water Jet", "A hose aimed sideways", dict(LIQUID, live_jet=(5.0, 0.0, 1.0), live_smoke_color=(0.6, 0.75, 0.9), live_smoke_density=1.0)),
    "HONEY": ("LIQUID", "Honey Pour", "A slow, thick golden pour", dict(LIQUID, live_drag=3.0, live_vorticity=0.0, live_smoke_color=(0.8, 0.45, 0.05),
                                                                     live_smoke_density=3.0)),
    "PAINT": ("LIQUID", "Paint Pour", "Thick bright paint", dict(LIQUID, live_drag=1.5, live_vorticity=0.5, live_smoke_color=(0.9, 0.1, 0.3), live_smoke_density=3.0)),
    "MUD": ("LIQUID", "Mud Flow", "Brown mud sliding along the ground", dict(LIQUID, live_drag=2.0, live_jet=(2.0, 0.0, 0.0), live_smoke_color=(0.25, 0.16, 0.08),
                                                                          live_smoke_density=3.0)),
    "SLIME": ("LIQUID", "Slime", "Glowing green goo", dict(LIQUID, look="NIGHT", live_drag=2.5, live_fuel=1.0, live_burn_rate=0.4, live_brightness=0.4,
                                                        live_flame_color=GREEN, live_smoke_color=(0.15, 0.5, 0.05), live_smoke_density=2.0)),
    "LAVA": ("LIQUID", "Lava Flow", "Glowing molten rock", dict(LIQUID, look="INFERNO", live_drag=2.0, live_fuel=2.0, live_burn_rate=0.08, live_cooling=0.3, live_brightness=1.0,
                                                             live_flame_color=DEEP, live_smoke_color=(0.3, 0.06, 0.02), live_smoke_density=2.0, live_jet=(1.5, 0.0, 0.0))),
    "LAVA_FOUNTAIN": ("LIQUID", "Lava Fountain", "Glowing lava thrown up, falling back and pooling",
                      dict(LIQUID, look="INFERNO", live_drag=1.0, live_fuel=2.0, live_burn_rate=0.08, live_cooling=0.3, live_brightness=1.0, live_flame_color=DEEP,
                           live_smoke_color=(0.3, 0.06, 0.02), live_smoke_density=2.0, live_jet=(0.0, 0.0, 6.0), live_width=4.0, live_height=4.0,
                           live_particles="EMBERS", live_particle_rate=80.0, live_particle_speed=3.0, live_particle_gravity=6.0)),
    "MOLTEN_METAL": ("LIQUID", "Molten Metal", "A white-hot pour", dict(LIQUID, look="CINEMATIC", live_drag=0.5, live_fuel=2.0, live_burn_rate=0.1, live_cooling=0.5, live_brightness=1.4,
                                                                     live_flame_color=YELLOW, live_smoke_color=(0.2, 0.15, 0.12), live_smoke_density=1.5)),
    "DAM_BREAK": ("LIQUID", "Dam Break", "A block of water collapses and surges (use a box emitter on the ground)",
                  dict(LIQUID, live_emit_from="VOLUME", live_emit_duration=0.3, live_smoke_amount=12.0, live_smoke_color=(0.5, 0.65, 0.8),
                       live_smoke_density=1.2, live_width=8.0, live_height=2.0)),
}
PRESETS["EMBER_TORNADO"] = ("FIRE", "Ember Tornado", "A spinning column of embers over a low fire",
                            dict(PRESETS["FIRE_TORNADO"][3], live_fuel=0.6, live_particles="EMBERS", live_particle_rate=600.0, live_particle_follow=5.0,
                                 live_particle_life=4.0, live_particle_brightness=1.2, live_particle_size=0.008))
PARTICLE_KINDS = {
    "SPARKS": dict(live_particle_rate=150.0, live_particle_speed=4.0, live_particle_life=1.2, live_particle_follow=0.8, live_particle_gravity=9.8,
                   live_particle_flutter=0.0, live_particle_brightness=1.0, live_particle_streak=0.04, live_particle_size=0.008),
    "EMBERS": dict(live_particle_rate=40.0, live_particle_speed=0.6, live_particle_life=3.0, live_particle_follow=3.0, live_particle_gravity=0.4,
                   live_particle_flutter=3.0, live_particle_brightness=0.8, live_particle_streak=0.01, live_particle_size=0.012),
    "ASH": dict(live_particle_rate=60.0, live_particle_speed=0.4, live_particle_life=6.0, live_particle_follow=2.5, live_particle_gravity=0.25,
                live_particle_flutter=4.0, live_particle_brightness=1.0, live_particle_streak=0.0, live_particle_size=0.01,
                live_particle_bounce=0.05, live_particle_friction=0.9),
    "DEBRIS": dict(live_particle_rate=400.0, live_particle_speed=9.0, live_particle_life=4.0, live_particle_follow=0.15, live_particle_gravity=9.8,
                   live_particle_flutter=0.0, live_particle_brightness=1.0, live_particle_streak=0.0, live_particle_size=0.03,
                   live_particle_bounce=0.3, live_particle_friction=0.5),
}
for _k in ("SPARKS", "EMBERS"):
    PARTICLE_KINDS[_k].update(live_particle_bounce=0.35, live_particle_friction=0.3)
for _k in PARTICLE_KINDS:                   # picking a kind also resets the newer settings (a preset may change them after)
    PARTICLE_KINDS[_k] = dict(dict(live_particle_spread=0.5, live_particle_start_flow=1.0, live_particle_ground="BOX", live_particle_collide=True,
                                   live_particle_die=False, live_particle_trail_smoke=0.0, live_particle_trail_heat=0.0, live_particle_trail_fuel=0.0,
                                   live_particle_impact_sparks=0.0, live_particle_impact_scatter=0.5, live_particle_impact_smoke=0.0,
                                   live_particle_impact_fire=0.0, live_particle_impact_speed=1.0,
                                   live_particle_style="STREAK", live_particle_color_mode="KIND", live_particle_size_random=0.0,
                                   live_particle_size_end=1.0), **PARTICLE_KINDS[_k])
PARTICLE_GLOWS = ("SPARKS", "EMBERS")      # these glow; ash and debris are dark, lit bits


FILTER_PROPS = ("live_filter_sharpen", "live_filter_sharpen_what", "live_filter_dilate", "live_filter_dilate_what",
                "live_filter_motion_blur", "live_filter_modulation", "live_slice", "live_slice_from", "live_slice_to", "live_slice_soft")


def _filter_key(s):
    return tuple(getattr(s, k) for k in FILTER_PROPS)


FILTER_FIELDS = {"ALL": (1.0, 1.0, 1.0, 1.0), "SMOKE": (1.0, 0.0, 0.0, 0.0), "FIRE": (0.0, 1.0, 1.0, 1.0)}
FILTER_WHAT = [("ALL", "Smoke and Fire", "Both"), ("SMOKE", "Smoke", "Only the smoke density"),
               ("FIRE", "Fire", "Only the flames and the heat")]


def _pkeys(slot):
    return ("ppos", "pvel") if slot == 0 else (f"ppos{slot}", f"pvel{slot}")


def particle_systems(s):
    """[(slot, settings)] of the particle systems in use: slot 0 = the main settings, 1-3 = the extra systems of the scene"""
    out = [(0, s)] if s.live_particles != "NONE" else []
    extra = getattr(bpy.context.scene, "turbo_fire_psystems", ())
    for i, ps in enumerate(extra[:3]):
        if ps.live_particles != "NONE":
            out.append((i + 1, ps))
    return out


def _set_particle_kind(self, context):
    for k, v in PARTICLE_KINDS.get(self.live_particles, {}).items():
        setattr(self, k, v)


_PRESET_ITEMS = {}   # kept alive here: Blender needs the dynamic enum items to stay referenced


_PREVIEWS = {}


def _thumb(key):
    """Icon id of a preset's thumbnail (thumbs/<KEY>.png, made by promo/make_thumbs.py), 0 if there is none"""
    pc = _PREVIEWS.get("pc")
    if pc is None:
        return 0
    if key not in pc:
        path = os.path.join(os.path.dirname(__file__), "thumbs", f"{key}.png")
        if not os.path.isfile(path):
            return 0
        pc.load(key, path, "IMAGE")
    return pc[key].icon_id


def _preset_items(self, context):
    cat = self.live_preset_category
    if cat not in _PRESET_ITEMS:
        items = [(k, v) for k, v in PRESETS.items() if v[0] == cat]     # numbered by place in the category, as files store it
        _PRESET_ITEMS[cat] = [(k, v[1], v[2], _thumb(k), i) for i, (k, v) in enumerate(items)]
    return _PRESET_ITEMS[cat]


def _apply_preset(self, context):
    if self.live_preset not in PRESETS:
        return
    over = PRESETS[self.live_preset][3]
    for k, v in {**BASE, **over}.items():
        if k not in ("look", "after", "ramp", "forces", "emitter", "emitter_scale"):
            setattr(self, k, v)
    look = _preset_look(self.live_preset)
    _apply_look(self, look)
    for k, v in over.get("after", {}).items():                 # the preset's own changes to its look
        setattr(self, k, v)
    if "ramp" in over:
        _ramps(create=True)
        _set_ramp(_ramp_nodes()[0], over["ramp"])
    self["live_look"] = list(LOOKS).index(look)       # show it as picked, without applying it twice
    for name in list(SIMS):                           # the preset's own force objects
        dom = bpy.data.objects.get(name)
        if dom is not None:
            _reshape_auto_emitter(bpy.context, self, dom)
            _preset_forces(bpy.context, self, dom)
    _restart_all(self)


def _set_category(self, context):
    self.live_preset = _preset_items(self, context)[0][0]   # its first preset (also applies it)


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
    bl_label = "Live GPU Fire"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Turbo Fire"
    bl_order = 0

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        s = context.scene.turbo_fire
        domain = find_live_domain(context)
        col = layout.column()
        col.prop(s, "live_preset_category")
        row = col.row(align=True)
        row.prop(s, "live_preset")
        row.operator(TURBOFIRE_OT_live_restore_preset.bl_idname, text="", icon="LOOP_BACK")
        if _PREVIEWS.get("pc") is not None:
            layout.template_icon_view(s, "live_preset", show_labels=True, scale=5.0, scale_popup=4.0)
        layout.row().prop(s, "live_quality", expand=True)
        if domain is None:
            col = layout.column()
            col.prop(s, "live_width")
            col.prop(s, "live_height")
            layout.operator(TURBOFIRE_OT_live_start.bl_idname, icon="PLAY")
            return
        sim = SIMS.get(domain.name)
        playing = domain.name in _PLAYING
        if _fresh_selection(context) and context.active_object in _fresh_selection(context):
            layout.operator(TURBOFIRE_OT_live_start.bl_idname, text="New Live Fire from Selected", icon="ADD")
        if len([o for o in sc_objs(context) if o.get(LIVE_TAG)]) > 1:
            layout.label(text=domain.name, icon="OUTLINER_OB_VOLUME")
        row = layout.row(align=True)
        row.operator(TURBOFIRE_OT_live_play.bl_idname, text="Pause" if playing else "Play", icon="PAUSE" if playing else "PLAY")
        row.operator(TURBOFIRE_OT_live_step.bl_idname, text="", icon="FRAME_NEXT")
        row.operator(TURBOFIRE_OT_live_reset.bl_idname, icon="FILE_REFRESH")
        row.operator(TURBOFIRE_OT_live_frame.bl_idname, text="", icon="ZOOM_SELECTED")
        if sim:
            layout.label(text=f"Grid {sim.N[0]} x {sim.N[1]} x {sim.N[2]}, step {sim.frame}")
        sc = context.scene
        r0, r1 = _bake_range(sc)
        row = layout.row(align=True)
        row.operator(TURBOFIRE_OT_live_bake.bl_idname, icon="FILE_VOLUME", text=f"Bake to VDB (frames {r0}-{r1})")
        info = _resume_info(context, domain)
        if info is not None:                                  # a cancelled bake that can go on
            at = f"frame {info['frame']}" if info["frame"] <= info["r1"] else "loop"
            row.operator(TURBOFIRE_OT_live_bake.bl_idname, icon="PLAY", text=f"Resume ({at})").resume = True
        vols = [v for v in _baked_volumes(sc) if v.get(LIVE_TAG + "_baked") == domain.name]
        if vols:
            layout.prop(s, "live_show_bake", toggle=True, icon="PLAY" if s.live_show_bake else "HIDE_OFF")
            if vols[0].get(LIVE_TAG + "_hash") not in (None, _sim_hash(context)):
                layout.label(text="Settings changed since the bake: bake again", icon="ERROR")
        layout.operator(TURBOFIRE_OT_live_remove.bl_idname, icon="TRASH")


class _LiveSub:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Turbo Fire"
    bl_parent_id = "TURBOFIRE_PT_live"
    bl_options = {"DEFAULT_CLOSED"}
    props = ()

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def draw(self, context):
        self.layout.use_property_split = True
        self.layout.use_property_decorate = False
        col = self.layout.column()
        for p in self.props:
            self.draw_prop(context, col, context.scene.turbo_fire, p)

    def draw_prop(self, context, layout, s, p):
        layout.prop(s, p)


class TURBOFIRE_PT_live_sim(_LiveSub, bpy.types.Panel):
    bl_label = "Simulation"
    bl_options = set()

    def draw(self, context):
        domain = find_live_domain(context)
        if domain is not None and domain.get(LIVE_TAG + "_manual_box"):
            box = self.layout.box()
            box.label(text="Box edited by hand: kept as it is", icon="CUBE")
            box.operator(TURBOFIRE_OT_live_fit_box.bl_idname, icon="SHADING_BBOX")
        super().draw(context)

    def draw_prop(self, context, layout, s, p):
        if p in ("live_shred_heat", "live_shred_width", "live_shred_size") and s.live_shredding <= 0.0:
            layout = layout.column()
            layout.active = False
        if p in ("live_burst_gap", "live_burst_random", "live_bursts") and (s.live_emit_duration <= 0.0 or (p != "live_bursts" and s.live_bursts < 2)):
            layout = layout.column()
            layout.active = False
        domain = find_live_domain(context)
        if p in ("live_width", "live_height", "live_fit_path") and domain is not None and domain.get(LIVE_TAG + "_manual_box"):
            layout = layout.column()
            layout.active = False
        layout.prop(s, p)
    props = ("live_resolution", "live_width", "live_height", "live_follow", "live_follow_object", "live_fit_path", "live_closed_sides", "live_closed_top", "live_emit_from", "live_solid_emitter", "live_fuel", "live_burn_rate", "live_buoyancy", "live_smoke_weight", "live_drag", "live_dissipation", "live_vorticity",
             "live_flame_vorticity", "live_shredding", "live_shred_heat", "live_shred_width", "live_shred_size", "live_cooling", "live_flame_life", "live_smoke_amount", "live_expansion", "live_emit_duration", "live_bursts", "live_burst_gap", "live_burst_random", "live_emit_noise", "live_emit_noise_size", "live_emit_noise_speed", "live_sharpness", "live_limiter")


class TURBOFIRE_PT_live_forces(_LiveSub, bpy.types.Panel):
    bl_label = "Emitters, Forces & Colliders"
    props = ("live_wind", "live_turbulence", "live_turbulence_size", "live_jet", "live_jet_rotate")

    def draw(self, context):
        super().draw(context)
        domain = find_live_domain(context)
        cols = domain.get("colliders", [])
        row = self.layout.row(align=True)
        row.operator(TURBOFIRE_OT_live_colliders.bl_idname, icon="MOD_PHYSICS",
                     text=f"Colliders: {len(cols)}" if cols else "Use Selected as Colliders")
        if cols:
            row.operator(TURBOFIRE_OT_live_colliders.bl_idname, text="", icon="X").clear = True
        masks = domain.get("masks", [])
        row = self.layout.row(align=True)
        row.operator(TURBOFIRE_OT_live_colliders.bl_idname, icon="MOD_MASK",
                     text=f"Masks: {len(masks)}" if masks else "Use Selected as Masks").masks = True
        if masks:
            op = row.operator(TURBOFIRE_OT_live_colliders.bl_idname, text="", icon="X")
            op.clear, op.masks = True, True
        box = self.layout.box()
        box.label(text="Emitters", icon="MOD_PARTICLES")
        sim = SIMS.get(domain.name)
        surf = getattr(sim, "surf", None)
        for n in domain.get("emitters", []):
            row = box.row()
            eo = bpy.data.objects.get(n)
            if eo is not None:                                       # this emitter's own settings: fold out
                row.prop(eo.turbo_fire_emitter, "show_expanded", text="", emboss=False,
                         icon="TRIA_DOWN" if eo.turbo_fire_emitter.show_expanded else "TRIA_RIGHT")
            row.label(text=n, icon="MESH_DATA" if n in bpy.data.objects else "ERROR")
            row.operator(TURBOFIRE_OT_live_emitters.bl_idname, text="", icon="X", emboss=False).remove = n
            if surf is not None and n in sim.emitter_names:          # the emitter carries tf_ attributes (Geometry Nodes)
                names = surf.attr_names[sim.emitter_names.index(n)]
                if names:
                    box.label(text="Uses " + ", ".join(names), icon="GEOMETRY_NODES")
            if eo is not None and eo.turbo_fire_emitter.show_expanded:
                _draw_emitter_settings(box, eo)
        box.operator(TURBOFIRE_OT_live_emitters.bl_idname, icon="ADD")
        box.operator(TURBOFIRE_OT_live_emitter_nodes.bl_idname, icon="GEOMETRY_NODES")
        self.layout.label(text="Add Force:")
        row = self.layout.row(align=True)
        for k, t, i in (("LINE", "Line", "FORCE_FORCE"), ("EDDIES", "Eddies", "FORCE_VORTEX"), ("RING", "Ring", "MESH_CIRCLE"), ("FIELD", "Field", "FORCE_MAGNETIC")):
            row.operator(TURBOFIRE_OT_live_add_force.bl_idname, text=t, icon=i).kind = k
        row = self.layout.grid_flow(row_major=True, columns=3, even_columns=True, align=True)
        for k, t, i in (("WIND", "Wind", "FORCE_WIND"), ("VORTEX", "Vortex", "FORCE_VORTEX"), ("FORCE", "Force", "FORCE_FORCE"),
                        ("TURBULENCE", "Turbulence", "FORCE_TURBULENCE"), ("DRAG", "Drag", "FORCE_DRAG")):
            row.operator(TURBOFIRE_OT_live_add_field.bl_idname, text=t, icon=i).kind = k
        forces = [o for o in context.scene.objects if o.type == "EMPTY" and o.turbo_fire_force.kind != "NONE"]
        self.layout.prop(context.scene.turbo_fire, "live_field_collection")
        bfields = _field_objects(context.scene)
        for o in forces:
            box = self.layout.box()
            box.label(text=o.name, icon="FORCE_FORCE")
            if o == context.active_object or len(forces) + len(bfields) <= 2:
                _draw_force(box, o)
        for k, o in enumerate(bfields):
            box = self.layout.box()
            box.label(text=o.name + ("" if k < 8 else "  (only 8 are used)"), icon="FORCE_" + o.field.type)
            if o == context.active_object or len(forces) + len(bfields) <= 2:
                _draw_blender_field(box, o)


class TURBOFIRE_PT_live_look(_LiveSub, bpy.types.Panel):
    bl_label = "Look"
    bl_options = set()

    def draw(self, context):
        s = context.scene.turbo_fire
        lay = self.layout
        grid = lay.grid_flow(row_major=True, columns=4, even_columns=True, align=True)
        for k in LOOKS:
            grid.prop_enum(s, "live_look", k)
        rn = _ramp_nodes()
        col = lay.column()
        col.use_property_split = True
        col.use_property_decorate = False
        col.prop(s, "live_flame_mode")
        if s.live_flame_mode == "RAMP" and rn:
            col.template_color_ramp(bpy.data.node_groups[RAMP_GROUP].nodes["flame"], "color_ramp", expand=True)
            col.prop(s, "live_ramp_start")
            col.prop(s, "live_ramp_end")
        else:
            col.prop(s, "live_flame_color")
        col.prop(s, "live_flame_source")
        col.prop(s, "live_brightness")
        col.prop(s, "live_white_core")
        col.separator()
        col.prop(s, "live_smoke_mode")
        if s.live_smoke_mode != "FLAT" and rn:
            col.template_color_ramp(bpy.data.node_groups[RAMP_GROUP].nodes["smoke"], "color_ramp", expand=True)
        else:
            col.prop(s, "live_smoke_color")
        col.prop(s, "live_smoke_density")
        col.prop(s, "live_density_contrast")
        col.prop(s, "live_transmit")
        sub = col.column()
        sub.active = s.live_transmit > 0.0
        sub.prop(s, "live_transmit_color")
        col.prop(s, "live_emission_mask")
        sub = col.column()
        sub.active = s.live_emission_mask != "NONE"
        sub.prop(s, "live_emission_mask_amount")
        dom = find_live_domain(context)
        sim = SIMS.get(dom.name) if dom else None
        names = sim.emitter_names if sim else [n for n in (dom.get("emitters", []) if dom else [])]
        emitters = [bpy.data.objects[n] for n in names if n in bpy.data.objects]
        if emitters:
            box = col.box()
            box.label(text="Smoke Colour per Emitter", icon="COLOR")
            for o in emitters:
                row = box.row(align=True)
                row.prop(o, "turbo_fire_dye", text=o.name)
                sub = row.row(align=True)
                sub.active = o.turbo_fire_dye
                sub.prop(o, "turbo_fire_dye_color", text="")
        col.separator()
        col.prop(s, "live_scene_lights")
        used, dropped = _scene_lamps(s, _box(dom, sim) @ Vector((0.5, 0.5, 0.5))) if sim else ([], [])
        sub = col.column()
        sub.active = s.live_scene_lights
        sub.prop(s, "live_scene_gain")
        if s.live_scene_lights:
            sub.label(text="Lit by: " + ", ".join(o.name for o in used) if used else "No visible lamp: the key light is used",
                      icon="LIGHT")
        if s.live_scene_lights and dropped:
            sub.label(text="Not used (only 4): " + ", ".join(dropped), icon="INFO")
        if not used:
            col.operator(TURBOFIRE_OT_live_render_sun.bl_idname, icon="LIGHT_SUN")
        for p in ("live_light_intensity", "live_shadow", "live_ambient", "live_edge_fade", "live_ray_quality", "live_pixelate"):
            col.prop(s, p)
        sub = col.column()
        sub.active = not used
        sub.prop(s, "live_light_dir")
        col.prop(s, "live_toon")
        col.separator()
        col.prop(s, "live_eevee_preview")
        sub = col.column()
        sub.active = s.live_eevee_preview
        sub.prop(s, "live_preview_rate")


class TURBOFIRE_PT_live_glow(_LiveSub, bpy.types.Panel):
    bl_label = "Inner Glow"
    bl_parent_id = "TURBOFIRE_PT_live_look"
    bl_options = set()

    def draw_header(self, context):
        self.layout.prop(context.scene.turbo_fire, "live_glow", text="")

    def draw(self, context):
        s = context.scene.turbo_fire
        col = self.layout.column()
        col.use_property_split = True
        col.use_property_decorate = False
        col.active = s.live_glow
        for p in ("live_glow_strength", "live_glow_radius", "live_glow_detail"):
            col.prop(s, p)


class TURBOFIRE_PT_live_filters(_LiveSub, bpy.types.Panel):
    bl_label = "Volume Filters"
    bl_parent_id = "TURBOFIRE_PT_live_look"

    def draw(self, context):
        s = context.scene.turbo_fire
        self.props = ("live_filter_sharpen", "live_filter_sharpen_what", "live_filter_dilate", "live_filter_dilate_what",
                      "live_filter_motion_blur", "live_filter_modulation", "live_slice") + (
            ("live_slice_from", "live_slice_to", "live_slice_soft") if s.live_slice != "NONE" else ())
        super().draw(context)
        self.layout.label(text="Filters change what you see and bake, not the simulation", icon="INFO")


class TURBOFIRE_OT_live_frame(bpy.types.Operator):
    bl_idname = "turbo_fire.live_frame"
    bl_label = "Frame Fire"
    bl_description = "Bring the whole fire box into view"

    @classmethod
    def poll(cls, context):
        return find_live_domain(context) is not None

    def execute(self, context):
        dom = find_live_domain(context)
        pts = [dom.matrix_world @ Vector(c) for c in dom.bound_box]
        c = sum(pts, Vector()) / 8.0
        r = max((p - c).length for p in pts)
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                r3 = area.spaces.active.region_3d
                r3.view_location = c
                r3.view_distance = r * 2.4
                area.tag_redraw()
        return {"FINISHED"}


class TURBOFIRE_OT_live_restore_preset(bpy.types.Operator):
    bl_idname = "turbo_fire.live_restore_preset"
    bl_label = "Restore Preset"
    bl_description = "Set every setting back to the values of the current preset (and restart the fire)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.turbo_fire
        s.live_preset = s.live_preset                  # assigning runs the preset's update again
        return {"FINISHED"}


class TURBOFIRE_OT_live_psystem(bpy.types.Operator):
    bl_idname = "turbo_fire.live_psystem"
    bl_label = "Particle System"
    bl_description = "Add another particle system (up to 4 in all), or remove one"
    bl_options = {"REGISTER", "UNDO"}
    remove: bpy.props.IntProperty(default=-1, options={"SKIP_SAVE"})

    def execute(self, context):
        coll = context.scene.turbo_fire_psystems
        if self.remove >= 0:
            coll.remove(self.remove)
        elif len(coll) < 3:
            ps = coll.add()
            ps.live_particles = "ASH" if context.scene.turbo_fire.live_particles != "ASH" else "DEBRIS"
        _redraw()
        return {"FINISHED"}


class TURBOFIRE_PT_live_particles(_LiveSub, bpy.types.Panel):
    bl_label = "Particles"

    def draw(self, context):
        _draw_particles(self.layout, context.scene.turbo_fire)
        for i, ps in enumerate(context.scene.turbo_fire_psystems):
            box = self.layout.box()
            row = box.row()
            row.label(text=f"Particle System {i + 2}", icon="PARTICLES")
            row.operator(TURBOFIRE_OT_live_psystem.bl_idname, text="", icon="X", emboss=False).remove = i
            _draw_particles(box, ps)
        if len(context.scene.turbo_fire_psystems) < 3:
            self.layout.operator(TURBOFIRE_OT_live_psystem.bl_idname, text="Add Particle System", icon="ADD")


class TURBOFIRE_PT_live_advanced(_LiveSub, bpy.types.Panel):
    bl_label = "Advanced"
    props = ("live_speed", "live_timeline_play", "live_play_timeline", "live_substeps", "live_pressure_iterations", "live_adaptive", "live_bake_step", "live_bake_range",
             "live_bake_start", "live_bake_end", "live_loop", "live_loop_blend", "live_show_status", "live_box_gizmo", "live_box_symmetric")

    def draw_prop(self, context, layout, s, p):
        if p in ("live_bake_start", "live_bake_end") and not s.live_bake_range:
            layout = layout.column()
            layout.active = False
        layout.prop(s, p)


LIVE_PROPS = dict(
    live_resolution=bpy.props.IntProperty(name="Resolution", description="Voxels along the longest side (GPU). Restart to apply", default=128, min=16, soft_max=256),
    live_fuel=bpy.props.FloatProperty(name="Fuel", default=1.0, min=0.0, soft_max=3.0),
    live_burn_rate=bpy.props.FloatProperty(name="Burn Rate", description="How fast the fuel burns", default=1.6, min=0.0, soft_max=6.0),
    live_buoyancy=bpy.props.FloatProperty(name="Buoyancy", description="How fast hot gas rises", default=12.0, min=0.0, soft_max=60.0),
    live_smoke_weight=bpy.props.FloatProperty(name="Weight", description="How fast thick smoke sinks. High with no Buoyancy: a heavy fluid that falls and pools, "
                                              "like ink in water or a liquid", default=2.0, min=0.0, soft_max=400.0),
    live_dissipation=bpy.props.FloatProperty(name="Dissipation", description="How fast smoke fades away (per second). Low: thick billows that pile up. "
                                             "High: only fresh smoke stays, thin and wispy", default=1.0, min=0.0, soft_max=3.0),
    live_drag=bpy.props.FloatProperty(name="Drag", description="Slows every motion down: thick, slow fluids like honey or mud. 0 = none",
                                      default=0.0, min=0.0, soft_max=10.0),
    live_vorticity=bpy.props.FloatProperty(name="Vorticity", description="Small swirls in the smoke", default=2.0, min=0.0, soft_max=20.0),
    live_flame_vorticity=bpy.props.FloatProperty(name="Flame Swirl", description="Extra swirls inside the flames", default=8.0, min=0.0, soft_max=30.0),
    live_shredding=bpy.props.FloatProperty(name="Shredding", default=0.0, min=0.0, soft_max=20.0,
                                           description="Tears the hot gas into ragged tongues with fast, small gusts (0: off)"),
    live_shred_heat=bpy.props.FloatProperty(name="Shred From Heat", default=0.3, min=0.0, soft_max=2.0,
                                            description="Shredding starts in gas this hot (0: all the gas)"),
    live_shred_width=bpy.props.FloatProperty(name="Shred Heat Range", default=0.5, min=0.0, soft_max=2.0,
                                             description="Over how much heat shredding grows from nothing to full"),
    live_shred_size=bpy.props.FloatProperty(name="Shred Size", default=2.0, min=0.2, soft_max=8.0,
                                            description="Size of the shredding gusts (small: fine, torn edges)"),
    live_cooling=bpy.props.FloatProperty(name="Cooling", description="How fast the gas cools: shorter flames", default=1.2, min=0.0, soft_max=6.0),
    live_smoke_amount=bpy.props.FloatProperty(name="Smoke Amount", description="How much smoke the fire makes", default=1.0, min=0.0, soft_max=4.0),
    live_brightness=bpy.props.FloatProperty(name="Brightness", default=0.6, min=0.0, soft_max=10.0),
    live_flame_source=bpy.props.EnumProperty(name="Flame Colour From", default="TEMPERATURE", items=(
        ("TEMPERATURE", "Temperature", "Hot gas at the base takes the top of the colour ramp, cooler gas higher up its red part. Flames hide what is behind them: separate tongues"),
        ("FLAME", "Flame", "Classic: colour from the flame amount, every flame along the view adds up (a brighter, solid sheet)"))),
    live_flame_life=bpy.props.FloatProperty(name="Flame Life", default=0.3, min=0.02, soft_max=2.0, unit="TIME_ABSOLUTE",
                                            description="How long a flame keeps glowing after its fuel has burnt: longer gives taller tongues"),
    live_white_core=bpy.props.FloatProperty(name="White Core", default=0.3, min=0.0, max=1.0,
                                            description="How white the brightest flames turn. 0 keeps the flame colour even in the hottest parts, 1 burns them out to white"),
    live_smoke_density=bpy.props.FloatProperty(name="Smoke Density", default=0.5, min=0.0, soft_max=5.0),
    live_smoke_color=bpy.props.FloatVectorProperty(name="Smoke Color", subtype="COLOR", size=3, min=0.0, max=1.0, default=(0.42, 0.41, 0.4)),
    live_shadow=bpy.props.FloatProperty(name="Shadow", description="Smoke shades itself from the light (viewport). 0 = flat, no shadows",
                                        default=1.5, min=0.0, soft_max=8.0),
    live_ambient=bpy.props.FloatProperty(name="Ambient", description="Light inside the shadows (viewport)", default=0.12, min=0.0, max=1.0,
                                         subtype="FACTOR"),
    live_look=bpy.props.EnumProperty(name="Look", description="Lighting and colours of the fire (viewport; the bake material follows the colours)",
                                     items=[(k, v[0], v[1]) for k, v in LOOKS.items()], default="DEFAULT", update=_look_update),
    live_flame_mode=bpy.props.EnumProperty(name="Flame Coloring", items=[("COLOR", "Color", "One flame colour, darker where cooler"),
                                           ("RAMP", "Ramp", "Colour the flames by their heat with a colour ramp")],
                                           default="COLOR", update=_ensure_ramps),
    live_ramp_start=bpy.props.FloatProperty(name="Ramp Start", description="Heat at the left end of the flame ramp", default=0.1, min=0.0, max=1.0),
    live_ramp_end=bpy.props.FloatProperty(name="Ramp End", description="Heat at the right end of the flame ramp", default=1.0, min=0.0, max=1.0),
    live_smoke_mode=bpy.props.EnumProperty(name="Smoke Coloring", items=[("FLAT", "Flat", "One smoke colour"),
                                           ("TEMPERATURE", "Temperature", "Colour the smoke by its heat with a colour ramp"),
                                           ("DENSITY", "Density", "Colour the smoke by its thickness with a colour ramp")],
                                           default="FLAT", update=_ensure_ramps),
    live_glow=bpy.props.BoolProperty(name="Inner Glow", description="The fire lights its smoke from inside", default=True),
    live_glow_strength=bpy.props.FloatProperty(name="Strength", description="How brightly the fire lights its smoke", default=1.0, min=0.0,
                                               soft_max=5.0),
    live_glow_radius=bpy.props.FloatProperty(name="Radius", description="How far the fire's light reaches, in voxels at Mid quality",
                                             default=6.0, min=1.0, soft_max=20.0),
    live_glow_detail=bpy.props.FloatProperty(name="Detail", description="0: a soft glow around the fire. 1: only the hot smoke itself glows",
                                             default=0.3, min=0.0, max=1.0, subtype="FACTOR"),
    live_fit_path=bpy.props.BoolProperty(
        name="Fit Domain To Path", default=False,
        description="Restart sizes the box around the emitters at every frame of the scene, so it covers their whole animated path "
                    "(instead of moving with them)"),
    live_follow=bpy.props.BoolProperty(
        name="Follow Emitters", default=False,
        description=("The box moves along with its emitters (a meteor, a rocket, a running torch): the smoke stays where it was "
                     "made and trails behind. Kept in the bake")),
    live_density_contrast=bpy.props.FloatProperty(
        name="Density Contrast", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
        description="Thin smoke fades away and dense smoke stays: crisper, more defined smoke surfaces"),
    live_emission_mask=bpy.props.EnumProperty(
        name="Emission Mask", default="NONE",
        items=[("NONE", "None", "The fire glows everywhere it is"), ("DENSITY", "Density", "Glow only where the smoke is dense"),
               ("TEMPERATURE", "Temperature", "Glow only where it is hot"), ("FLAME", "Flame", "Glow only where fuel burns")],
        description="Limit the glow of the fire to parts of the volume"),
    live_emission_mask_amount=bpy.props.FloatProperty(name="Mask Amount", default=1.0, min=0.0, max=1.0, subtype="FACTOR",
                                                      description="How strongly the Emission Mask limits the glow"),
    live_transmit=bpy.props.FloatProperty(
        name="Transmitted Light", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
        description="Light that passes through thick smoke takes on the Transmitted Colour (like a sunset through smoke)"),
    live_transmit_color=bpy.props.FloatVectorProperty(name="Transmitted Colour", subtype="COLOR", size=3, min=0.0, max=1.0,
                                                      default=(1.0, 0.45, 0.15), description="The colour light takes on deep in the smoke"),
    live_filter_sharpen=bpy.props.FloatProperty(name="Sharpen", default=0.0, soft_min=-1.0, soft_max=1.0,
                                                description="Crisper detail. Negative values blur. A filter: the simulation itself doesn't change"),
    live_filter_dilate=bpy.props.IntProperty(name="Dilate", default=0, min=-4, max=4,
                                             description="Grow the smoke and fire by this many voxels. Negative values erode (thin) them"),
    live_filter_sharpen_what=bpy.props.EnumProperty(name="Sharpen What", items=FILTER_WHAT, default="ALL",
                                                    description="The fields Sharpen acts on"),
    live_filter_dilate_what=bpy.props.EnumProperty(name="Dilate What", items=FILTER_WHAT, default="ALL",
                                                   description="The fields Dilate acts on"),
    live_filter_motion_blur=bpy.props.FloatProperty(name="Motion Blur", default=0.0, min=0.0, max=4.0,
                                                    description="Smear smoke and fire along their motion over this many frames of shutter "
                                                                "(shown live and baked; for renders the velocity grid gives real motion blur too)"),
    live_filter_modulation=bpy.props.FloatProperty(name="Hot Smoke Thins", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
                                                   description="Post modulation: smoke thins out where it is hot, so flames show through"),
    live_slice=bpy.props.EnumProperty(name="Slice", default="NONE",
                                      items=[("NONE", "None", "Show the whole volume"), ("X", "X", "Keep a band along X"),
                                             ("Y", "Y", "Keep a band along Y"), ("Z", "Z", "Keep a band along Z")],
                                      description="Keep only a band of the volume: a cut-away look"),
    live_slice_from=bpy.props.FloatProperty(name="From", default=0.4, min=0.0, max=1.0, subtype="FACTOR"),
    live_slice_to=bpy.props.FloatProperty(name="To", default=0.6, min=0.0, max=1.0, subtype="FACTOR"),
    live_slice_soft=bpy.props.FloatProperty(name="Softness", default=0.02, min=0.0, max=0.5, subtype="FACTOR"),
    live_box_gizmo=bpy.props.BoolProperty(name="Box Handles", default=True, update=lambda self, context: _redraw(),
                                          description="Handles on the faces of the selected fire's box: drag one to move that side of the box"),
    live_emit_noise=bpy.props.FloatProperty(name="Emission Noise", default=1.0, min=0.0, max=1.0, subtype="FACTOR",
                                            description="The emitter gives off fuel in moving patches: a flickering fire. 0: the same everywhere, all the time"),
    live_emit_noise_size=bpy.props.FloatProperty(name="Noise Size", default=1.0, min=0.05, soft_max=5.0,
                                                 description="Size of the emission patches (1 = as before, larger: bigger tongues of fire)"),
    live_emit_noise_speed=bpy.props.FloatProperty(name="Noise Speed", default=1.0, min=0.0, soft_max=5.0,
                                                  description="How fast the emission patches move (0: they stand still)"),
    live_field_collection=bpy.props.PointerProperty(name="Field Collection", type=bpy.types.Collection,
                                                    description="Only the force fields in this collection move the fire. Empty: every Wind, Vortex, Force, "
                                                                "Turbulence and Drag field in the scene"),
    live_timeline_play=bpy.props.BoolProperty(name="Play With Timeline", default=True,
                                              description="Playing the timeline plays the live fire, one step per frame, and pausing it pauses the fire. "
                                                          "Play in the panel plays the timeline. Back at the first frame the fire starts again"),
    live_play_timeline=bpy.props.BoolProperty(name="Move Timeline", default=True,
                                              description="When the fire plays by itself (Play With Timeline off), move the timeline along with it: animated "
                                                          "emitters, Geometry Nodes simulation zones and Scene Time follow the fire. Restart goes back to the first frame"),
    live_box_symmetric=bpy.props.BoolProperty(name="Symmetric", default=True,
                                              description="Dragging an X or Y handle moves the opposite side too: the box grows around its centre. The top and bottom always move alone"),
    live_show_status=bpy.props.BoolProperty(name="Status Line", default=True, update=lambda self, context: _redraw(),
                                            description="Show at the bottom left of the 3D View whether the live fire plays (Esc pauses it)"),
    live_show_bake=bpy.props.BoolProperty(name="Baked Playback", default=True, update=_set_show_bake,
                                          description="Play the bake in the viewport with the live renderer: look changes show at once, "
                                                      "scrub the timeline both ways. Off: Blender's own volume display"),
    live_loop=bpy.props.BoolProperty(name="Seamless Loop", default=False,
                                     description="The bake loops: it simulates a little past the last frame and blends that into the first "
                                                 "frames, so the last frame flows into the first (game effects, backgrounds). Only the bake loops"),
    live_loop_blend=bpy.props.IntProperty(name="Loop Blend", default=24, min=2, soft_max=96,
                                          description="Frames over which the end blends into the start. Longer: a softer, less visible seam"),
    live_bake_step=bpy.props.IntProperty(name="Frame Step", default=1, min=1, soft_max=8,
                                         description="Write a VDB only every this many frames; the frames between hold the last one "
                                                     "(saves disk space for slow smoke). The simulation still runs every frame"),
    live_bake_range=bpy.props.BoolProperty(name="Custom Range", default=False,
                                           description="Write only the frames from Start to End. The fire still starts at the scene's first "
                                                       "frame, so it is already burning at Start. Off: the scene's frame range"),
    live_bake_start=bpy.props.IntProperty(name="Start", default=1, min=0,
                                          description="The first frame the bake writes (not before the scene's first frame)"),
    live_bake_end=bpy.props.IntProperty(name="End", default=250, min=0, description="The last frame the bake writes"),
    live_pixelate=bpy.props.IntProperty(name="Pixelate", default=0, min=0, max=32,
                                        description="Draw the fire in blocks of this many pixels: a retro, pixel-art look (viewport and sprites). 0 = off"),
    live_ray_quality=bpy.props.FloatProperty(name="Ray Quality", default=1.0, min=0.25, max=4.0,
                                             description="Samples along each ray through the fire: higher is smoother and slower (viewport and sprites)"),
    live_edge_fade=bpy.props.FloatProperty(
        name="Edge Fade", default=0.0, min=0.0, max=0.5, subtype="FACTOR",
        description="Smoke and fire fade out near the sides and the top of the domain, so they never end in a hard straight edge "
                    "(part of the box size). Kept in the bake"),
    live_scene_lights=bpy.props.BoolProperty(
        name="Scene Lights", default=True,
        description=("The up to 4 strongest visible lamps of the scene light the smoke in the viewport: their colour, strength, "
                     "distance, spot cone and shadows. Off, or with no lamp: the Light Direction key light")),
    live_scene_gain=bpy.props.FloatProperty(name="Scene Light Gain", description="Strength of the scene's lamps on the smoke (viewport)",
                                            default=1.0, min=0.0, soft_max=10.0),
    live_eevee_preview=bpy.props.BoolProperty(
        name="EEVEE Preview", default=False,
        description=("In Material Preview and Rendered shading, show the running fire as a Volume with the bake's material, "
                     "lit by the scene's lamps (colour, strength, shadows). Solid shading keeps the fast GPU drawing")),
    live_preview_rate=bpy.props.FloatProperty(name="Preview Rate", description="Updates of the EEVEE preview per second",
                                              default=10.0, min=1.0, max=30.0),
    live_light_intensity=bpy.props.FloatProperty(name="Light Intensity", description="How bright the light on the smoke is (viewport)",
                                                 default=1.0, min=0.0, soft_max=3.0),
    live_toon=bpy.props.IntProperty(name="Toon Steps", description="Light in a few flat bands, like a cartoon (viewport). 0 = off",
                                    default=0, min=0, max=8),
    live_light_dir=bpy.props.FloatVectorProperty(name="Light Direction", subtype="DIRECTION", size=3, default=(0.45, -0.55, 0.7),
                                                 description="Where the key light comes from (viewport) when no scene lamp lights the smoke"),
    live_expansion=bpy.props.FloatProperty(name="Expansion", description="Burning gas pushes outwards: a fireball. 0 for normal fire", default=0.0, min=0.0, soft_max=12.0),
    live_bursts=bpy.props.IntProperty(name="Bursts", default=1, min=1, soft_max=12,
                                      description="With Emit For: how many times the emitters go off (a chain of explosions, a cook-off)"),
    live_burst_gap=bpy.props.FloatProperty(name="Burst Gap", default=0.6, min=0.0, soft_max=3.0, subtype="TIME_ABSOLUTE", unit="TIME_ABSOLUTE",
                                           description="Seconds from one burst to the next"),
    live_burst_random=bpy.props.FloatProperty(name="Burst Random", default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                                              description="Each burst a little earlier or later, stronger or weaker"),
    live_emit_duration=bpy.props.FloatProperty(name="Emit For", description="Seconds the emitter gives off fuel. 0 = all the time; short for an explosion", default=0.0, min=0.0, soft_max=5.0, subtype="TIME_ABSOLUTE", unit="TIME_ABSOLUTE"),
    live_flame_color=bpy.props.FloatVectorProperty(name="Flame Color", subtype="COLOR", size=3, default=(1.0, 0.38, 0.05), min=0.0, max=1.0),
    live_preset_category=bpy.props.EnumProperty(name="Category", items=CATEGORIES, default="FIRE", update=_set_category,
                                                description="Kind of effect"),
    live_preset=bpy.props.EnumProperty(name="Preset", items=_preset_items, update=_apply_preset,
                                       description="Set all the settings below for this effect (and restart it)"),
    live_emit_from=bpy.props.EnumProperty(name="Emit From", items=[("SURFACE", "Surface", "Fuel comes off the surface of the mesh"),
                                          ("VOLUME", "Volume", "Fuel comes from the whole inside of the mesh (needs a closed mesh)")],
                                          default="SURFACE", description="Where the fuel comes from. Restart to apply"),
    live_adaptive=bpy.props.BoolProperty(name="Adaptive Height", default=True,
                                         description="Simulate only the part of the box that holds fire or smoke (from the floor up, with a margin). "
                                                     "Faster while the smoke has not reached the top; the result is nearly the same. "
                                                     "Not used with Follow Emitters or Closed Top"),
    live_closed_sides=bpy.props.BoolProperty(name="Closed Sides", default=False,
                                             description="The four sides of the box are walls: smoke piles up against them instead of leaving"),
    live_closed_top=bpy.props.BoolProperty(name="Closed Top", default=False,
                                           description="The top of the box is a ceiling: smoke gathers under it and spreads sideways"),
    live_solid_emitter=bpy.props.BoolProperty(name="Solid Emitters", default=False,
                                              description="The emitters are solid: the air flows around them and the fuel comes from a thin layer "
                                                          "on the outside. Smoke from a hot ball then meets above it and narrows as it speeds up. "
                                                          "Needs closed meshes. Restart to apply"),
    live_wind=bpy.props.FloatVectorProperty(name="Wind", description="Air movement in metres per second", subtype="VELOCITY", size=3,
                                            default=(0.0, 0.0, 0.0), soft_min=-20.0, soft_max=20.0),
    live_turbulence=bpy.props.FloatProperty(name="Turbulence", description="Random gusts that break up flames and smoke", default=0.0, min=0.0, soft_max=10.0),
    live_turbulence_size=bpy.props.FloatProperty(name="Turbulence Size", description="Size of the gusts, in voxels at Mid quality", default=8.0, min=1.0, soft_max=40.0),
    live_jet_rotate=bpy.props.BoolProperty(name="Jet Follows Rotation", default=False,
                                           description="The Jet is in the emitter's own axes: rotate the emitter to aim it (a flamethrower, a turning nozzle). "
                                                       "With several emitters the first one aims the jet"),
    live_jet=bpy.props.FloatVectorProperty(name="Jet", description="Fuel leaves the emitter with this velocity (metres per second): a burner, rocket or flamethrower. 0 = rises by itself",
                                           subtype="VELOCITY", size=3, default=(0.0, 0.0, 0.0), soft_min=-40.0, soft_max=40.0),
    live_particles=bpy.props.EnumProperty(name="Particles", items=[("NONE", "None", "No particles"), ("SPARKS", "Sparks", "Fast sparks that fall with gravity"),
                                          ("EMBERS", "Embers", "Glowing bits that drift with the hot air and flutter"),
                                          ("ASH", "Ash", "Grey flakes that float up with the smoke and drift down slowly"),
                                          ("DEBRIS", "Debris", "Dark chunks thrown out fast that fall and bounce (explosions)")], default="NONE",
                                          update=_set_particle_kind, description="Sparks or embers thrown off by the fire (picking one sets the values below)"),
    live_particle_rate=bpy.props.FloatProperty(name="Rate", description="New particles per second (a burst: also only while Emit For lasts)", default=150.0, min=0.0, soft_max=10000.0),
    live_particle_speed=bpy.props.FloatProperty(name="Speed", description="Launch speed, metres per second", default=4.0, min=0.0, soft_max=30.0),
    live_particle_life=bpy.props.FloatProperty(name="Life", description="Seconds a particle glows", default=1.2, min=0.05, soft_max=8.0),
    live_particle_follow=bpy.props.FloatProperty(name="Follow Flow", description="How strongly the hot air carries the particles", default=0.8, min=0.0, soft_max=10.0),
    live_particle_gravity=bpy.props.FloatProperty(name="Gravity", description="Pull down, metres per second squared", default=9.8, soft_min=-5.0, soft_max=20.0),
    live_particle_flutter=bpy.props.FloatProperty(name="Flutter", description="Random wobble (embers)", default=0.0, min=0.0, soft_max=10.0),
    live_particle_brightness=bpy.props.FloatProperty(name="Glow", default=1.0, min=0.0, soft_max=5.0,
                                                     description="How bright sparks and embers glow (ash and debris: how light they are)"),
    live_particle_trail_smoke=bpy.props.FloatProperty(name="Smoke Trail", default=0.0, min=0.0, soft_max=4.0,
                                                      description="Each particle leaves a thin line of smoke (0: none). Costs a little speed"),
    live_particle_trail_heat=bpy.props.FloatProperty(name="Heat Trail", default=0.0, min=0.0, soft_max=1.0,
                                                     description="Each particle heats the air it passes: it rises and glows a little (0: none)"),
    live_particle_trail_fuel=bpy.props.FloatProperty(name="Fuel Trail", default=0.0, min=0.0, soft_max=4.0,
                                                     description="Each particle leaves burning fuel: fire and smoke along its path, like burning debris (0: none)"),
    live_particle_impact_sparks=bpy.props.FloatProperty(name="Impact Sparks", default=0.0, min=0.0, max=8.0,
                                                        description="A particle that hits the ground or a collider throws this many new ones (on average). "
                                                                    "They are slower and live shorter. 0: none"),
    live_particle_impact_scatter=bpy.props.FloatProperty(name="Impact Scatter", default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                                                         description="Speed of the new particles, as a part of the speed of the hit"),
    live_particle_impact_smoke=bpy.props.FloatProperty(name="Impact Smoke", default=0.0, min=0.0, soft_max=2.0,
                                                       description="A puff of smoke where a particle hits (0: none)"),
    live_particle_impact_fire=bpy.props.FloatProperty(name="Impact Fire", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
                                                      description="A small flame where a particle hits (0: none)"),
    live_particle_impact_speed=bpy.props.FloatProperty(name="Min Impact Speed", default=1.0, min=0.0, soft_max=10.0, unit="VELOCITY",
                                                       description="Slower hits leave nothing: particles that only roll or settle do not count"),
    live_particle_spread=bpy.props.FloatProperty(name="Spread", default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                                                 description="Directions the particles are born with: 0 = straight up, 1 = every way"),
    live_particle_start_flow=bpy.props.FloatProperty(name="Start With Flow", default=1.0, min=0.0, max=1.0, subtype="FACTOR",
                                                     description="How much of the gas speed where a particle is born it starts with"),
    live_particle_ground=bpy.props.EnumProperty(name="Ground", default="BOX", items=[
        ("BOX", "Box Floor", "The particles bounce on the floor of the box"),
        ("HEIGHT", "At Height", "The particles bounce on a ground at Ground Height (world Z)"),
        ("NONE", "None", "No ground: the particles fall through")], description="Where the particles hit the ground"),
    live_particle_ground_height=bpy.props.FloatProperty(name="Ground Height", default=0.0, subtype="DISTANCE", unit="LENGTH",
                                                        description="World height of the ground the particles bounce on"),
    live_particle_collide=bpy.props.BoolProperty(name="Collide", default=True, description="The particles bounce off colliders"),
    live_particle_die=bpy.props.BoolProperty(name="Die On Hit", default=False, description="A particle dies when it hits the ground or a collider"),
    live_particle_color_mode=bpy.props.EnumProperty(name="Colour", default="KIND", items=[
        ("KIND", "Kind", "The colour of the kind: glowing sparks and embers, grey ash, dark debris"),
        ("CUSTOM", "Over Life", "From Start Colour when born to End Colour when it dies")], description="The colour of the particles"),
    live_particle_color=bpy.props.FloatVectorProperty(name="Start Colour", subtype="COLOR", size=3, min=0.0, soft_max=1.0, default=(1.0, 0.85, 0.5),
                                                      description="Colour of a particle when it is born"),
    live_particle_color_end=bpy.props.FloatVectorProperty(name="End Colour", subtype="COLOR", size=3, min=0.0, soft_max=1.0, default=(1.0, 0.2, 0.02),
                                                          description="Colour of a particle when it dies"),
    live_particle_style=bpy.props.EnumProperty(name="Style", default="STREAK", items=[
        ("STREAK", "Streaks", "Short lines along the motion"), ("DOT", "Dots", "Round dots, sized by Render Size")],
        description="How the particles are drawn in the viewport (the render always uses round points)"),
    live_particle_size_random=bpy.props.FloatProperty(name="Size Random", default=0.0, min=0.0, max=1.0, subtype="FACTOR",
                                                      description="Some particles are smaller, down to (1 - this) x Render Size"),
    live_particle_size_end=bpy.props.FloatProperty(name="Size At End", default=1.0, min=0.0, soft_max=3.0,
                                                   description="Size when the particle dies, x Render Size (it changes over its life)"),
    live_particle_bounce=bpy.props.FloatProperty(name="Bounce", default=0.35, min=0.0, max=1.0, subtype="FACTOR",
                                                 description="How much speed a particle keeps when it bounces off the ground or a collider"),
    live_particle_friction=bpy.props.FloatProperty(name="Friction", default=0.3, min=0.0, max=1.0, subtype="FACTOR",
                                                   description="How much sliding speed a particle loses on the ground or a collider"),
    live_particle_streak=bpy.props.FloatProperty(name="Streak", description="Viewport: length of the trail, in seconds of motion", default=0.04, min=0.0, soft_max=0.2),
    live_particle_size=bpy.props.FloatProperty(name="Render Size", description="Radius of the baked particles, in metres", default=0.008, min=0.0005, soft_max=0.05,
                                               subtype="DISTANCE", unit="LENGTH"),
    live_width=bpy.props.FloatProperty(name="Domain Width", description="Room beside the emitters, in emitter sizes. Restart to apply",
                                       default=1.5, min=0.2, soft_max=6.0),
    live_height=bpy.props.FloatProperty(name="Domain Height", description="Room above the emitters, in emitter sizes. Restart to apply",
                                        default=4.0, min=0.5, soft_max=12.0),
    live_follow_object=bpy.props.PointerProperty(name="Follow Object", type=bpy.types.Object,
                                                 description="With Follow Emitters: the box follows this object (animated, parented or "
                                                             "constrained) instead of the emitters. Empty: the emitters"),
    live_limiter=bpy.props.EnumProperty(name="Limiter", items=[
        ("CLAMP", "Clamp", "Cut the sharpening where it would make new highs or lows: crisp detail"),
        ("REVERT", "Revert", "Where the sharpening overshoots, keep the plain value there: smoother, fewer specks")],
        default="CLAMP", description="How the Sharpness correction is kept in bounds"),
    live_sharpness=bpy.props.FloatProperty(name="Sharpness", description="Keeps small detail in flames and smoke (MacCormack advection). 0 = softer, cheaper",
                                           default=1.0, min=0.0, max=1.0, subtype="FACTOR"),
    live_quality=bpy.props.EnumProperty(name="Quality", items=[("DRAFT", "Draft", "64 voxels"), ("MID", "Mid", "128 voxels"),
                                        ("HIGH", "High", "192 voxels"), ("ULTRA", "Ultra", "256 voxels")], default="MID", update=_set_quality,
                                        description="Grid resolution along the longest side of the domain"),
    live_speed=bpy.props.FloatProperty(name="Speed", description="Simulation time per step: 1 = real time at 24 fps", default=1.0, min=0.05, soft_max=3.0),
    live_substeps=bpy.props.IntProperty(name="Substeps", description="Steps per update: more is stabler and slower", default=4, min=1, max=8),
    live_pressure_iterations=bpy.props.IntProperty(name="Pressure Iterations", description="More keeps the flow tighter, costs speed", default=30, min=4, max=200),
)

PARTICLE_PROPS = ("live_particles", "live_particle_rate", "live_particle_speed", "live_particle_life", "live_particle_spread", "live_particle_start_flow",
                  "live_particle_follow", "live_particle_gravity", "live_particle_flutter",
                  "live_particle_ground", "live_particle_ground_height", "live_particle_collide", "live_particle_bounce", "live_particle_friction", "live_particle_die",
                  "live_particle_trail_smoke", "live_particle_trail_heat", "live_particle_trail_fuel",
                  "live_particle_impact_sparks", "live_particle_impact_scatter", "live_particle_impact_smoke", "live_particle_impact_fire",
                  "live_particle_impact_speed",
                  "live_particle_style", "live_particle_color_mode", "live_particle_color", "live_particle_color_end", "live_particle_brightness",
                  "live_particle_streak", "live_particle_size", "live_particle_size_random", "live_particle_size_end")
def _emit_on(s, t):
    """How strongly the emitters give off fuel at fire time t: 1 all the time without Emit For; with it, Bursts bursts of
    Emit For seconds, Burst Gap apart. Burst Random moves each burst in time and makes it stronger or weaker (the same every run)"""
    d = s.live_emit_duration
    if d <= 0.0:
        return 1.0
    gap, rnd = max(s.live_burst_gap, d), s.live_burst_random
    for k in range(max(1, s.live_bursts)):
        h = math.sin((k + 1) * 12.9898) * 43758.5453
        r1, r2 = h - math.floor(h), (h * 7.31) - math.floor(h * 7.31)
        start = k * gap + (0.0 if k == 0 else (r1 - 0.5) * gap * rnd)
        if start <= t < start + d:
            return 1.0 if k == 0 else max(0.1, 1.0 + (r2 - 0.5) * 1.6 * rnd)
    return 0.0


def _trails(ps):
    """does this particle system leave anything in the simulation"""
    return ps.live_particles != "NONE" and (ps.live_particle_trail_smoke > 0.0 or ps.live_particle_trail_heat > 0.0 or ps.live_particle_trail_fuel > 0.0
                                           or ps.live_particle_impact_smoke > 0.0 or ps.live_particle_impact_fire > 0.0)


PARTICLE_GROUPS = (("Spawn", ("live_particle_rate", "live_particle_speed", "live_particle_life", "live_particle_spread", "live_particle_start_flow")),
                   ("Motion", ("live_particle_follow", "live_particle_gravity", "live_particle_flutter")),
                   ("Collision", ("live_particle_ground", "live_particle_ground_height", "live_particle_collide", "live_particle_bounce", "live_particle_friction",
                                  "live_particle_die")),
                   ("Trail", ("live_particle_trail_smoke", "live_particle_trail_heat", "live_particle_trail_fuel")),
                   ("Impact", ("live_particle_impact_sparks", "live_particle_impact_scatter", "live_particle_impact_smoke", "live_particle_impact_fire",
                               "live_particle_impact_speed")),
                   ("Look", ("live_particle_style", "live_particle_color_mode", "live_particle_color", "live_particle_color_end", "live_particle_brightness",
                             "live_particle_streak", "live_particle_size", "live_particle_size_random", "live_particle_size_end")))


def _draw_particles(layout, ps):
    """The settings of one particle system, in groups; settings that do nothing now are greyed out"""
    col = layout.column()
    col.use_property_split = True
    col.use_property_decorate = False
    col.prop(ps, "live_particles")
    if ps.live_particles == "NONE":
        return
    off = {"live_particle_ground_height": ps.live_particle_ground != "HEIGHT",
           "live_particle_color": ps.live_particle_color_mode != "CUSTOM", "live_particle_color_end": ps.live_particle_color_mode != "CUSTOM",
           "live_particle_streak": ps.live_particle_style != "STREAK"}
    for title, props in PARTICLE_GROUPS:
        col.label(text=title)
        for p in props:
            row = col.row()
            row.active = not off.get(p, False)
            row.prop(ps, p)
# an extra particle system: the same settings (and names) as the main one, so one code path serves both
TurboFireParticles = type("TurboFireParticles", (bpy.types.PropertyGroup,), {"__annotations__": {k: LIVE_PROPS[k] for k in PARTICLE_PROPS}})

classes = (TurboFireForce, TurboFireEmitter, TURBOFIRE_GGT_domain_box, TURBOFIRE_OT_live_add_force, TURBOFIRE_OT_live_add_field, TURBOFIRE_OT_live_emitter_nodes, TURBOFIRE_PT_force, TURBOFIRE_OT_live_start, TURBOFIRE_OT_live_play, TURBOFIRE_OT_live_step, TURBOFIRE_OT_live_render_sun, TURBOFIRE_OT_live_fit_box, TURBOFIRE_OT_live_pause_all, TURBOFIRE_OT_live_reset, TURBOFIRE_OT_live_remove, TURBOFIRE_OT_live_bake, TURBOFIRE_OT_live_emitters,
           TURBOFIRE_OT_live_colliders, TURBOFIRE_PT_live, TURBOFIRE_PT_live_sim, TURBOFIRE_PT_live_forces, TURBOFIRE_PT_live_look, TURBOFIRE_PT_live_glow,
           TURBOFIRE_PT_live_filters, TURBOFIRE_OT_live_psystem, TURBOFIRE_OT_live_restore_preset, TURBOFIRE_OT_live_frame, TURBOFIRE_PT_live_particles, TURBOFIRE_PT_live_advanced)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    _PREVIEWS["pc"] = bpy.utils.previews.new()
    _PRESET_ITEMS.clear()
    bpy.types.Object.turbo_fire_force = bpy.props.PointerProperty(type=TurboFireForce)
    bpy.types.Object.turbo_fire_emitter = bpy.props.PointerProperty(type=TurboFireEmitter)
    bpy.utils.register_class(TurboFireParticles)
    bpy.types.Scene.turbo_fire_psystems = bpy.props.CollectionProperty(type=TurboFireParticles)
    bpy.types.Object.turbo_fire_dye = bpy.props.BoolProperty(
        name="Own Smoke Colour", description="This emitter gives its smoke its own colour (Turbo Fire live). Colours mix where the smoke meets")
    bpy.types.Object.turbo_fire_dye_color = bpy.props.FloatVectorProperty(
        name="Smoke Colour", subtype="COLOR", size=3, min=0.0, max=1.0, default=(0.9, 0.2, 0.6),
        description="The colour of this emitter's smoke")
    if _geom_update not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_geom_update)
    if _load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_load_post)
    for lst, fn in _TL_HANDLERS():
        if fn not in lst:
            lst.append(fn)
    bpy.app.timers.register(lambda: _load_post(None) and None, first_interval=0.5)   # enabled in an open file
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is not None:                                       # Esc pauses a playing fire (only while one plays: see the poll)
        for km_name, space in (("3D View", "VIEW_3D"), ("Screen", "EMPTY")):
            km = kc.keymaps.new(name=km_name, space_type=space)
            _KEYMAPS.append((km, km.keymap_items.new(TURBOFIRE_OT_live_pause_all.bl_idname, "ESC", "PRESS")))
    if not bpy.app.timers.is_registered(_preview_tick):
        bpy.app.timers.register(_preview_tick, first_interval=0.5, persistent=True)


def _TL_HANDLERS():
    h = bpy.app.handlers
    return ((h.animation_playback_pre, _playback_pre), (h.animation_playback_post, _playback_post), (h.frame_change_post, _frame_change))


def unregister():
    global _DRAW_HANDLE
    if _geom_update in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_geom_update)
    if _load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_load_post)
    for lst, fn in _TL_HANDLERS():
        if fn in lst:
            lst.remove(fn)
    del bpy.types.Object.turbo_fire_dye, bpy.types.Object.turbo_fire_dye_color, bpy.types.Object.turbo_fire_force
    del bpy.types.Object.turbo_fire_emitter
    del bpy.types.Scene.turbo_fire_psystems
    if _PREVIEWS.get("pc") is not None:
        bpy.utils.previews.remove(_PREVIEWS.pop("pc"))
    _PRESET_ITEMS.clear()
    bpy.utils.unregister_class(TurboFireParticles)
    _FIELDS.clear()
    _DUMMY.clear()
    _PLAYING.clear()
    if bpy.app.timers.is_registered(_preview_tick):
        bpy.app.timers.unregister(_preview_tick)
    if bpy.app.timers.is_registered(_box_check):
        bpy.app.timers.unregister(_box_check)
    for name in list(_PREVIEW):
        remove_preview(name)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if _DRAW_HANDLE is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLE, "WINDOW")
        _DRAW_HANDLE = None
    global _STATUS_HANDLE
    if _STATUS_HANDLE is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_STATUS_HANDLE, "WINDOW")
        _STATUS_HANDLE = None
    for km, kmi in _KEYMAPS:
        km.keymap_items.remove(kmi)
    _KEYMAPS.clear()
    _STEP_MS.clear()
    for sim in SIMS.values():
        sim.free()
    SIMS.clear()
    _SHADER_CACHE.clear()
    global _BOX, _PART
    _BOX = _PART = None
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
