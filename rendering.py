"""Cinematic ModernGL VFX renderer (procedural 3D meshes, noise particles, bloom) and CPU fallback."""
import math
import numpy as np
import pygame
import moderngl as gl

BG = (4, 10, 18)

# Mesh instance kind -> (mesh geometry, shader mode, translucent)
MESH_STYLE = {
    'rock': ('rock', 0, False),
    'water_orb': ('water_orb', 1, True),
    'ice': ('rock', 2, True),
    'lava': ('rock', 3, False),
    'mud_orb': ('water_orb', 4, True),
    'enemy_body': ('rock', 5, False),
    'enemy_core': ('water_orb', 6, False),
    'blast_core': ('water_orb', 7, True),
}
CPU_MESH_RGB = {
    'lava': (232, 92, 24),
    'ice': (190, 232, 255),
    'enemy_body': (62, 54, 78),
    'enemy_core': (255, 62, 92),
    'blast_core': (255, 180, 90),
}

# --- 3D Mesh Shader (Chiseled Earth Rocks & Translucent Undulating Water Orbs) ---
MESH_VERT = """#version 330
in vec3 position;
in vec3 normal;
uniform mat4 model_view;
uniform mat4 proj;
uniform int mesh_mode;   // 0 = earth rock, 1 = water orb
uniform float phase;
uniform float glow;
out vec3 v_normal;
out vec3 v_view_pos;
out vec3 v_local;
void main() {
    vec3 p = position;
    vec3 n = normal;
    if (mesh_mode == 1 || mesh_mode == 4 || mesh_mode == 7) {
        // Organic undulating liquid surface waves
        float w1 = sin(p.x * 5.2 + phase) * cos(p.y * 4.7 - phase * 0.8);
        float w2 = sin(p.z * 6.1 + phase * 1.3) * 0.5;
        float disp = (w1 + w2) * (0.045 + 0.025 * glow);
        p += n * disp;
        n = normalize(n + vec3(
            cos(p.x * 5.2 + phase) * 0.14,
            -sin(p.y * 4.7 - phase * 0.8) * 0.14,
            cos(p.z * 6.1 + phase * 1.3) * 0.12
        ));
    }
    v_local = p;
    vec4 view_pos = model_view * vec4(p, 1.0);
    v_view_pos = view_pos.xyz;
    v_normal = normalize(mat3(model_view) * n);
    gl_Position = proj * view_pos;
}
"""

MESH_FRAG = """#version 330
in vec3 v_normal;
in vec3 v_view_pos;
in vec3 v_local;
uniform int mesh_mode;
uniform vec3 base_color;
uniform float glow;
uniform float phase;
out vec4 color;
void main() {
    vec3 N = normalize(v_normal);
    vec3 V = normalize(-v_view_pos);
    vec3 L1 = normalize(vec3(0.55, 0.78, 0.82));
    vec3 L2 = normalize(vec3(-0.65, -0.30, 0.50));
    float ndv = max(dot(N, V), 0.0);
    float fresnel = pow(1.0 - ndv, 3.0);

    if (mesh_mode == 0) {
        // Chiseled granite/basalt with glowing amber energy veins when compressed
        float diff1 = max(dot(N, L1), 0.0);
        float diff2 = max(dot(N, L2), 0.0);
        vec3 H1 = normalize(L1 + V);
        float spec = pow(max(dot(N, H1), 0.0), 22.0) * 0.22;
        float strata = 0.84 + 0.16 * sin(v_local.y * 13.0 + v_local.x * 7.0);
        float vein = smoothstep(0.90, 0.99, abs(sin(v_local.x * 9.0 + v_local.z * 8.0) * cos(v_local.y * 10.0)));
        vec3 stone = base_color * strata * (0.28 + diff1 * 0.82 + diff2 * 0.24) + vec3(0.95, 0.88, 0.76) * spec;
        vec3 fissure = vec3(1.15, 0.68, 0.18) * vein * glow * 1.1;
        vec3 rim = vec3(0.85, 0.72, 0.50) * fresnel * (0.25 + 0.35 * glow);
        color = vec4(clamp(stone + fissure + rim, 0.0, 1.0), 1.0);
    } else if (mesh_mode == 2) {
        // Faceted translucent ice crystal
        vec3 H1 = normalize(L1 + V);
        float spec = pow(max(dot(N, H1), 0.0), 64.0) * 1.2;
        float facet = 0.6 + 0.4 * abs(dot(N, normalize(vec3(0.3, 0.8, 0.5))));
        vec3 body = mix(vec3(0.50, 0.78, 0.95), vec3(0.92, 0.98, 1.0), fresnel) * facet;
        vec3 lit = body * 0.85 + vec3(1.0) * spec + vec3(0.6, 0.9, 1.0) * fresnel * 0.6;
        float alpha = clamp(0.45 + fresnel * 0.45 + spec * 0.3, 0.4, 0.95);
        color = vec4(clamp(lit, 0.0, 1.0), alpha);
    } else if (mesh_mode == 3) {
        // Molten lava rock: dark cooling crust with flowing glowing cracks
        float diff1 = max(dot(N, L1), 0.0);
        vec3 q = v_local * 6.0;
        float n = sin(q.x + sin(q.y * 1.3 + phase) * 1.6) * sin(q.y + sin(q.z * 1.1 - phase * 0.8) * 1.6)
                * sin(q.z + sin(q.x * 1.2 + phase * 0.6) * 1.6);
        float crack = 1.0 - smoothstep(0.0, 0.22, abs(n));
        vec3 crust = base_color * (0.35 + diff1 * 0.7);
        vec3 molten = mix(vec3(1.0, 0.30, 0.04), vec3(1.0, 0.85, 0.35), crack * crack) * (0.7 + 0.3 * glow);
        vec3 rim = vec3(1.0, 0.45, 0.10) * fresnel * 0.6;
        color = vec4(clamp(mix(crust, molten, crack) + rim, 0.0, 1.0), 1.0);
    } else if (mesh_mode == 4) {
        // Glossy churning mud
        vec3 H1 = normalize(L1 + V);
        float spec = pow(max(dot(N, H1), 0.0), 40.0) * 0.5;
        float diff1 = max(dot(N, L1), 0.0);
        float swirl = 0.5 + 0.5 * sin(v_local.x * 9.0 + v_local.y * 6.0 + phase);
        vec3 body = base_color * (0.45 + diff1 * 0.8) * (0.85 + 0.3 * swirl);
        color = vec4(clamp(body + vec3(1.0, 0.92, 0.8) * spec + base_color * fresnel * 0.8, 0.0, 1.0), 0.92);
    } else if (mesh_mode == 5) {
        // Obsidian sentinel armor with crimson rim, hit flash & far atmospheric depth haze
        float diff1 = max(dot(N, L1), 0.0);
        float diff2 = max(dot(N, L2), 0.0);
        vec3 H1 = normalize(L1 + V);
        float spec = pow(max(dot(N, H1), 0.0), 48.0) * 0.65;
        vec3 armor = base_color * (0.32 + diff1 * 0.85 + diff2 * 0.35) + vec3(0.85, 0.80, 0.95) * spec;
        vec3 rim = vec3(1.0, 0.16, 0.32) * fresnel * (0.95 + 0.35 * sin(phase * 4.0));
        vec3 flash = vec3(1.0, 0.88, 0.72) * glow * 1.15;
        float depth_fog = clamp((-v_view_pos.z - 8.0) / 26.0, 0.0, 0.32);
        vec3 lit = mix(armor + rim + flash, vec3(0.08, 0.15, 0.26), depth_fog);
        color = vec4(clamp(lit, 0.0, 1.0), 1.0);
    } else if (mesh_mode == 6) {
        // Pulsing crimson energy core on the 3D sentinel
        float pulse = 0.75 + 0.25 * sin(phase * 6.0);
        vec3 core = mix(base_color * 0.9, vec3(1.0, 0.82, 0.68), pow(ndv, 2.2) * 0.75) * pulse;
        vec3 rim = vec3(1.0, 0.28, 0.45) * fresnel * 1.1;
        vec3 flash = vec3(1.0, 0.95, 0.85) * glow * 0.7;
        float depth_fog = clamp((-v_view_pos.z - 8.0) / 34.0, 0.0, 0.20);
        vec3 lit = mix(core + rim + flash, vec3(0.08, 0.15, 0.26), depth_fog);
        color = vec4(clamp(lit, 0.0, 1.0), 1.0);
    } else if (mesh_mode == 7) {
        // Incandescent 3D energy blast sphere with white-hot core and glowing Fresnel halo
        float ripple = 0.82 + 0.18 * sin(v_local.x * 12.0 + phase) * cos(v_local.y * 12.0 - phase);
        vec3 core = mix(base_color * 1.15, vec3(1.0, 0.98, 0.92), pow(ndv, 1.6) * 0.85) * ripple;
        vec3 halo = base_color * fresnel * 1.35;
        float alpha = clamp(0.62 + ndv * 0.30 + fresnel * 0.35, 0.55, 0.94);
        color = vec4(clamp(core + halo, 0.0, 1.0), alpha);
    } else {
        // Translucent reflective water orb with caustic shimmer & bright Fresnel rim
        vec3 H1 = normalize(L1 + V);
        vec3 H2 = normalize(L2 + V);
        float spec1 = pow(max(dot(N, H1), 0.0), 96.0) * 1.35;
        float spec2 = pow(max(dot(N, H2), 0.0), 32.0) * 0.45;
        float caustic = 0.5 + 0.5 * sin(v_local.x * 11.0 + phase * 1.4) * cos(v_local.y * 11.0 - phase);
        vec3 deep = base_color * 0.45;
        vec3 shallow = vec3(0.45, 0.92, 1.0);
        vec3 body = mix(deep, shallow, clamp(fresnel * 1.25 + caustic * 0.28, 0.0, 1.0));
        vec3 lit = body + vec3(1.0) * spec1 + vec3(0.7, 0.95, 1.0) * spec2;
        float alpha = clamp(0.32 + fresnel * 0.58 + spec1 * 0.35, 0.25, 0.92);
        color = vec4(clamp(lit, 0.0, 1.0), alpha);
    }
}
"""

# --- Procedural GPU Particle Shader ---
PARTICLE_VERT = """#version 330
in vec3 in_pos;
in vec4 in_color;
in float in_size;
in float in_age;
in float in_kind;
in float in_angle;
uniform mat4 view;
uniform mat4 proj;
uniform float vp_height;
out vec4 v_color;
out float v_age;
out float v_kind;
out float v_angle;
void main() {
    vec4 view_pos = view * vec4(in_pos, 1.0);
    gl_Position = proj * view_pos;
    float dist = max(0.35, -view_pos.z);
    // Grow slightly for flames/wind, shrink for sparks
    float growth = (in_kind < 0.5) ? (1.0 + in_age * 0.45) :
                   (in_kind < 1.5) ? (1.0 - in_age * 0.55) :
                   (in_kind < 2.5) ? (0.8 + in_age * 1.2) : 1.0;
    gl_PointSize = clamp((in_size * growth * vp_height * 0.95) / dist, 2.0, 145.0);
    v_color = in_color;
    v_age = in_age;
    v_kind = in_kind;
    v_angle = in_angle;
}
"""

PARTICLE_FRAG = """#version 330
in vec4 v_color;
in float v_age;
in float v_kind;
in float v_angle;
uniform float u_time;
out vec4 color;

float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash(i);
    float b = hash(i + vec2(1.0, 0.0));
    float c = hash(i + vec2(0.0, 1.0));
    float d = hash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
    float v = 0.0;
    float amp = 0.55;
    for (int i = 0; i < 3; i++) {
        v += amp * noise(p);
        p *= 2.08;
        amp *= 0.5;
    }
    return v;
}

void main() {
    vec2 uv = gl_PointCoord * 2.0 - 1.0;
    float r = length(uv);
    if (r > 1.0) discard;

    float fade = smoothstep(0.0, 0.14, v_age) * (1.0 - smoothstep(0.55, 1.0, v_age));
    vec3 col = v_color.rgb;
    float alpha = 0.0;

    if (v_kind < 0.5) {
        // FIRE FLAME: turbulent rising flame tongue with white-hot core -> orange -> crimson
        vec2 n_uv = uv * 2.4 + vec2(v_angle * 0.7, u_time * 3.8 + v_age * 2.2);
        float n = fbm(n_uv);
        // Taper top of flame slightly
        vec2 shaped = vec2(uv.x * (1.05 + max(0.0, -uv.y) * 0.55), uv.y);
        float d = length(shaped) + (n - 0.5) * 0.52;
        float core = 1.0 - smoothstep(0.0, 0.85, d);
        vec3 hot_col = vec3(1.55, 1.32, 0.88);
        vec3 mid_col = col;
        vec3 cool_col = vec3(0.95, 0.16, 0.03);
        col = mix(cool_col, mid_col, smoothstep(0.0, 0.55, core * (1.0 - v_age * 0.45)));
        col = mix(col, hot_col, smoothstep(0.62, 0.95, core * (1.0 - v_age * 0.7)));
        alpha = core * v_color.a * fade;
    } else if (v_kind < 1.5) {
        // SPARK / EMBER: bright flickering pinpoint with soft glow
        float flicker = 0.75 + 0.25 * sin(u_time * 28.0 + v_angle * 11.0);
        float core = exp(-r * r * 10.0) + 0.35 * (1.0 - smoothstep(0.0, 1.0, r));
        col *= (1.1 + 0.5 * exp(-r * r * 14.0)) * flicker;
        alpha = clamp(core, 0.0, 1.0) * v_color.a * fade;
    } else if (v_kind < 2.5) {
        // HEAT DISTORTION SHIMMER RING
        float ring = exp(-pow((r - (0.35 + v_age * 0.52)) * 7.5, 2.0));
        float wave = 0.65 + 0.35 * sin(atan(uv.y, uv.x) * 6.0 + u_time * 8.0);
        alpha = ring * wave * v_color.a * fade;
    } else if (v_kind < 3.5) {
        // AIR WIND STREAK: rotated aerodynamic ribbon wisp
        float ca = cos(v_angle), sa = sin(v_angle);
        vec2 rot = vec2(ca * uv.x - sa * uv.y, sa * uv.x + ca * uv.y);
        rot.y *= 3.2;  // elongated wind streak
        float d = length(rot);
        float n = 0.75 + 0.25 * noise(rot * 3.5 + u_time * 4.0);
        alpha = (1.0 - smoothstep(0.1, 1.0, d)) * n * v_color.a * fade;
    } else if (v_kind < 4.5) {
        // WATER DROPLET / FOAM GLINT
        float rim = smoothstep(0.45, 0.92, r) * (1.0 - smoothstep(0.92, 1.0, r));
        float glint = exp(-dot(uv - vec2(-0.32, -0.32), uv - vec2(-0.32, -0.32)) * 22.0);
        float body = (1.0 - smoothstep(0.55, 1.0, r)) * 0.58;
        col += vec3(0.75, 0.92, 1.0) * (glint * 0.9 + rim * 0.4);
        alpha = clamp(body + rim * 0.5 + glint * 0.7, 0.0, 1.0) * v_color.a * fade;
    } else {
        // EARTH DUST / ROCK SHARD
        float n = noise(uv * 3.2 + v_angle);
        float edge = 1.0 - smoothstep(0.35, 0.92, r + (n - 0.5) * 0.35);
        alpha = edge * v_color.a * fade;
    }

    if (alpha < 0.008) discard;
    color = vec4(col, alpha);
}
"""

# --- HUD / Fullscreen Quad & Separable Bloom Shaders ---
HUD_VERT = """#version 330
in vec2 pos;
uniform vec4 rect;
out vec2 uv;
void main() {
    uv = pos;
    gl_Position = vec4(rect.x + pos.x * rect.z, rect.y - pos.y * rect.w, 0.0, 1.0);
}
"""

HUD_FRAG = """#version 330
uniform sampler2D panel;
in vec2 uv;
out vec4 color;
void main() {
    color = texture(panel, uv);
}
"""

BLUR_VERT = """#version 330
in vec2 pos;
out vec2 uv;
void main() {
    uv = pos;
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
"""

BLUR_FRAG = """#version 330
uniform sampler2D src;
uniform vec2 texel_step;
in vec2 uv;
out vec4 color;
void main() {
    // 9-tap separable Gaussian blur
    vec4 sum = texture(src, uv) * 0.227027;
    sum += texture(src, uv + texel_step * 1.384615) * 0.316216;
    sum += texture(src, uv - texel_step * 1.384615) * 0.316216;
    sum += texture(src, uv + texel_step * 3.230769) * 0.070270;
    sum += texture(src, uv - texel_step * 3.230769) * 0.070270;
    color = sum;
}
"""


def _sphere_mesh(lat, lon):
    tris = []
    for i in range(lat):
        t0 = math.pi * i / lat
        t1 = math.pi * (i + 1) / lat
        y0, r0 = math.cos(t0), math.sin(t0)
        y1, r1 = math.cos(t1), math.sin(t1)
        for j in range(lon):
            p0 = 2.0 * math.pi * j / lon
            p1 = 2.0 * math.pi * (j + 1) / lon
            v00 = (r0 * math.cos(p0), y0, r0 * math.sin(p0))
            v10 = (r1 * math.cos(p0), y1, r1 * math.sin(p0))
            v11 = (r1 * math.cos(p1), y1, r1 * math.sin(p1))
            v01 = (r0 * math.cos(p1), y0, r0 * math.sin(p1))
            if i > 0:
                tris.extend((v00, v00, v10, v10, v01, v01))
            if i < lat - 1:
                tris.extend((v10, v10, v11, v11, v01, v01))
    return np.ascontiguousarray(np.array(tris, dtype='f4'))


def _rock_mesh(lat=8, lon=11):
    """Procedural chiseled 3D boulder mesh with flat faceted normals."""
    def displace(v):
        x, y, z = v
        d = (1.0
             + 0.20 * math.sin(x * 3.7 + y * 2.3) * math.cos(z * 3.1)
             + 0.12 * math.sin(y * 6.2 - z * 4.5)
             + 0.08 * math.cos(x * 8.1 + z * 7.4))
        return np.array([x * d, y * d * 0.88, z * d], dtype=np.float32)

    tris = []
    for i in range(lat):
        t0 = math.pi * i / lat
        t1 = math.pi * (i + 1) / lat
        y0, r0 = math.cos(t0), math.sin(t0)
        y1, r1 = math.cos(t1), math.sin(t1)
        for j in range(lon):
            p0 = 2.0 * math.pi * j / lon
            p1 = 2.0 * math.pi * (j + 1) / lon
            v00 = displace((r0 * math.cos(p0), y0, r0 * math.sin(p0)))
            v10 = displace((r1 * math.cos(p0), y1, r1 * math.sin(p0)))
            v11 = displace((r1 * math.cos(p1), y1, r1 * math.sin(p1)))
            v01 = displace((r0 * math.cos(p1), y0, r0 * math.sin(p1)))
            for a, b, c in (((v00, v10, v01),) if i > 0 else ()) + (((v10, v11, v01),) if i < lat - 1 else ()):
                n = np.cross(b - a, c - a)
                ln = float(np.linalg.norm(n))
                n = n / ln if ln > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
                tris.extend((a, n, b, n, c, n))
    return np.ascontiguousarray(np.array(tris, dtype='f4'))


def geometry(detail=20):
    """Build reusable procedural 3D meshes (chiseled rock and smooth water orb)."""
    lat = max(8, int(detail))
    lon = max(12, int(detail * 3 // 2))
    return {
        'rock': _rock_mesh(max(6, detail // 3), max(9, detail // 2)),
        'water_orb': _sphere_mesh(lat, lon),
    }


def camera_matrices(aspect):
    """Perspective camera at z=+4 looking down -Z, pixel-aligned with norm_to_world at z=0."""
    view = np.eye(4, dtype=np.float32)
    view[2, 3] = -4.0
    f = 2.0
    near, far = 0.2, 50.0
    proj = np.array([
        [f / max(0.2, aspect), 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, -(far + near) / (far - near), -2.0 * far * near / (far - near)],
        [0.0, 0.0, -1.0, 0.0],
    ], dtype=np.float32)
    return view, proj


def _model_matrix(pos, scale, rot):
    rx, ry, rz = rot
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = (mz @ my @ mx) * float(scale)
    m[:3, 3] = pos
    return m


def _project_point(pt, vp, view_rect):
    clip = vp @ np.array([pt[0], pt[1], pt[2], 1.0], dtype=np.float32)
    w = float(clip[3])
    if w <= 0.05:
        return None
    nx, ny = float(clip[0]) / w, float(clip[1]) / w
    sx = view_rect.left + (nx * 0.5 + 0.5) * view_rect.width
    sy = view_rect.top + (-ny * 0.5 + 0.5) * view_rect.height
    return sx, sy, w


class Software:
    label = 'CPU projection'

    def __init__(self, meshes, max_particles=3200):
        self.meshes = meshes
        self.max_particles = max_particles
        self._bg_src = None
        self._bg_scaled = None
        self._dots = {}

    def _dot(self, radius, color):
        """Cached circular particle sprite so drawing is a plain surface blit."""
        key = (radius, color)
        sprite = self._dots.get(key)
        if sprite is None:
            if len(self._dots) > 1024:
                self._dots.clear()
            sprite = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
            pygame.draw.circle(sprite, color, (radius, radius), radius)
            self._dots[key] = sprite
        return sprite

    def scene(self, particles, mesh_instances, size, background=None, viewport=None, time_sec=0.0,
              bg_stamp=None):
        surface = pygame.display.get_surface()
        surface.fill(BG)
        view = viewport or surface.get_rect()
        if background is not None:
            # Re-scaling the webcam frame every frame is expensive; only redo it when the frame changes.
            if self._bg_src is not background or self._bg_scaled is None or self._bg_scaled.get_size() != view.size:
                self._bg_src = background
                self._bg_scaled = (background if background.get_size() == view.size
                                   else pygame.transform.scale(background, view.size))
            surface.blit(self._bg_scaled, view)
        aspect = view.width / max(1, view.height)
        v_mat, p_mat = camera_matrices(aspect)
        vp = p_mat @ v_mat
        focal_px = float(p_mat[1, 1]) * view.height * 0.5

        # Draw 3D meshes (rocks & water orbs) sorted back-to-front
        ordered = sorted(mesh_instances, key=lambda m: float(m.pos[2]))
        for inst in ordered:
            proj = _project_point(inst.pos, vp, view)
            if proj is None:
                continue
            sx, sy, w = proj
            rad = max(3, int(round(inst.scale * focal_px / w)))
            ic = (int(round(sx)), int(round(sy)))
            rgb = CPU_MESH_RGB.get(inst.kind) or tuple(max(0, min(255, int(c * 255))) for c in inst.color)
            dark = tuple(max(0, int(c * 0.45)) for c in rgb)
            hi = tuple(min(255, int(c * 0.5 + 125)) for c in rgb)
            if MESH_STYLE[inst.kind][0] == 'rock':
                # Faceted polygon silhouette for rock
                pts = []
                for k in range(7):
                    ang = inst.rot[2] + k * (2.0 * math.pi / 7.0)
                    r_k = rad * (0.82 + 0.22 * math.sin(k * 2.4 + inst.phase))
                    pts.append((int(sx + math.cos(ang) * r_k), int(sy + math.sin(ang) * r_k)))
                pygame.draw.polygon(surface, rgb, pts)
                pygame.draw.polygon(surface, dark, pts, 2)
            else:
                pygame.draw.circle(surface, dark, ic, rad)
                pygame.draw.circle(surface, rgb, (ic[0] - rad // 10, ic[1] - rad // 10), max(2, int(rad * 0.88)))
                if rad >= 6:
                    pygame.draw.circle(surface, hi, (ic[0] - rad // 3, ic[1] - rad // 3), max(2, rad // 3))

        # Draw particles: project every point at once, then batch sprite blits (far cheaper than
        # one Python-side draw.circle per particle).
        if len(particles) > 0:
            pts = np.asarray(particles, dtype=np.float32)
            hom = pts[:, 0:3] @ vp[:3, :] + vp[3, :]
            w = hom[:, 3]
            near = w > 0.05
            if np.any(near):
                hom, pts, w = hom[near], pts[near], w[near]
                sx = view.left + (hom[:, 0] / w * 0.5 + 0.5) * view.width
                sy = view.top + (-hom[:, 1] / w * 0.5 + 0.5) * view.height
                inside = ((sx >= view.left) & (sx < view.right) & (sy >= view.top) & (sy < view.bottom)
                          & (w < 60.0))
                if np.any(inside):
                    sx, sy, w, pts = sx[inside], sy[inside], w[inside], pts[inside]
                    fade = np.clip((1.0 - pts[:, 8]) * 1.4, 0.0, 1.0)
                    rad = np.clip(np.round(pts[:, 7] * focal_px * 0.45 / w), 1, 24).astype(np.int32)
                    # Quantize colour so the sprite cache stays small and hit rates stay high.
                    col = np.clip(pts[:, 3:6] * (255.0 * fade)[:, None], 0, 255).astype(np.int32) // 24 * 24 + 12
                    groups = {}
                    for i in range(len(sx)):
                        key = (int(rad[i]), int(col[i, 0]), int(col[i, 1]), int(col[i, 2]))
                        bucket = groups.get(key)
                        if bucket is None:
                            groups[key] = bucket = []
                        bucket.append((int(sx[i]), int(sy[i])))
                    blits = []
                    for (r, cr, cg, cb), spots in groups.items():
                        sprite = self._dot(r, (cr, cg, cb))
                        blits.extend((sprite, pos) for pos in spots)
                    surface.blits(blits, doreturn=False)

    def panel(self, name, surface, location, size):
        pygame.display.get_surface().blit(surface, location)

    def close(self):
        pass


class GPU:
    label = 'OpenGL'

    def __init__(self, meshes, max_particles=3200):
        self.ctx = gl.create_context(require=330)
        self.max_particles = int(max_particles)

        # 3D mesh pipeline
        self.mesh_prog = self.ctx.program(vertex_shader=MESH_VERT, fragment_shader=MESH_FRAG)
        self.mesh_buffers = {}
        self.mesh_vaos = {}
        for kind, verts in meshes.items():
            buf = self.ctx.buffer(verts.tobytes())
            self.mesh_buffers[kind] = buf
            self.mesh_vaos[kind] = self.ctx.simple_vertex_array(self.mesh_prog, buf, 'position', 'normal')

        # GPU particle pipeline (dynamic VBO updated once per frame)
        self.part_prog = self.ctx.program(vertex_shader=PARTICLE_VERT, fragment_shader=PARTICLE_FRAG)
        self.part_vbo = self.ctx.buffer(reserve=self.max_particles * 11 * 4, dynamic=True)
        self.part_vao = self.ctx.vertex_array(
            self.part_prog,
            [(self.part_vbo, '3f 4f 1f 1f 1f 1f', 'in_pos', 'in_color', 'in_size', 'in_age', 'in_kind', 'in_angle')],
        )

        # HUD & background quad
        self.overlay = self.ctx.program(vertex_shader=HUD_VERT, fragment_shader=HUD_FRAG)
        self.quad = self.ctx.buffer(np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype='f4').tobytes())
        self.overlay_vao = self.ctx.simple_vertex_array(self.overlay, self.quad, 'pos')

        # Quarter-res separable bloom pipeline
        self.blur_prog = self.ctx.program(vertex_shader=BLUR_VERT, fragment_shader=BLUR_FRAG)
        self.blur_vao = self.ctx.simple_vertex_array(self.blur_prog, self.quad, 'pos')
        self.bloom_size = (0, 0)
        self.bloom_tex = [None, None]
        self.bloom_fbo = [None, None]

        self.textures = {}
        self.uploaded = {}
        self.stamps = {}

    def _ensure_bloom(self, view_size):
        bw = max(64, view_size[0] // 4)
        bh = max(64, view_size[1] // 4)
        if (bw, bh) == self.bloom_size:
            return
        for obj in (*self.bloom_fbo, *self.bloom_tex):
            if obj is not None:
                obj.release()
        self.bloom_size = (bw, bh)
        for i in range(2):
            tex = self.ctx.texture((bw, bh), 4, dtype='f1')
            tex.filter = (gl.LINEAR, gl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            self.bloom_tex[i] = tex
            self.bloom_fbo[i] = self.ctx.framebuffer(color_attachments=[tex])

    def scene(self, particles, mesh_instances, size, background=None, viewport=None, time_sec=0.0,
              bg_stamp=None):
        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, *size)
        self.ctx.clear(*(n / 255 for n in BG), depth=1.0)
        self.ctx.enable_only(gl.BLEND)

        view = viewport or pygame.Rect((0, 0), size)
        if background is not None:
            self.panel('background', background, view.topleft, size, view.size, stamp=bg_stamp)

        aspect = view.width / max(1, view.height)
        v_mat, p_mat = camera_matrices(aspect)
        vp_gl = (view.x, size[1] - view.bottom, *view.size)

        # 1. Procedural 3D meshes (opaque rocks first with depth test, then translucent water orbs)
        if mesh_instances:
            self.ctx.viewport = vp_gl
            self.mesh_prog['proj'].write(p_mat.T.copy().tobytes())

            opaque = [m for m in mesh_instances if not MESH_STYLE[m.kind][2]]
            clear = sorted((m for m in mesh_instances if MESH_STYLE[m.kind][2]), key=lambda m: float(m.pos[2]))

            for group, transparent in ((opaque, False), (clear, True)):
                if not group:
                    continue
                if transparent:
                    self.ctx.enable_only(gl.DEPTH_TEST | gl.BLEND)
                    self.ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
                else:
                    self.ctx.enable_only(gl.DEPTH_TEST)
                for inst in group:
                    mesh, mode, _ = MESH_STYLE[inst.kind]
                    mv = (v_mat @ _model_matrix(inst.pos, inst.scale, inst.rot)).astype(np.float32)
                    self.mesh_prog['mesh_mode'].value = mode
                    self.mesh_prog['model_view'].write(mv.T.copy().tobytes())
                    self.mesh_prog['base_color'].value = tuple(float(c) for c in inst.color)
                    self.mesh_prog['glow'].value = float(inst.glow)
                    self.mesh_prog['phase'].value = float(inst.phase)
                    self.mesh_vaos[mesh].render(gl.TRIANGLES)

        # 2. GPU Particle rendering + Quarter-Res Additive Bloom
        count = min(len(particles), self.max_particles)
        if count > 0:
            self.part_vbo.write(particles[:count].tobytes())
            self.part_prog['view'].write(v_mat.T.copy().tobytes())
            self.part_prog['proj'].write(p_mat.T.copy().tobytes())
            self.part_prog['u_time'].value = float(time_sec)

            # A. Quarter-res glow pass -> separable Gaussian blur
            self._ensure_bloom(view.size)
            bw, bh = self.bloom_size
            self.bloom_fbo[0].use()
            self.ctx.viewport = (0, 0, bw, bh)
            self.ctx.clear(0.0, 0.0, 0.0, 0.0)
            self.ctx.enable_only(gl.PROGRAM_POINT_SIZE | gl.BLEND)
            self.ctx.blend_func = gl.SRC_ALPHA, gl.ONE
            self.part_prog['vp_height'].value = float(bh) * 1.35
            self.part_vao.render(gl.POINTS, vertices=count)

            # Horizontal blur -> bloom_fbo[1]
            self.bloom_fbo[1].use()
            self.ctx.clear(0.0, 0.0, 0.0, 0.0)
            self.ctx.disable(gl.BLEND | gl.DEPTH_TEST)
            self.bloom_tex[0].use(0)
            self.blur_prog['texel_step'].value = (1.4 / bw, 0.0)
            self.blur_vao.render(gl.TRIANGLE_STRIP)

            # Vertical blur -> bloom_fbo[0]
            self.bloom_fbo[0].use()
            self.ctx.clear(0.0, 0.0, 0.0, 0.0)
            self.bloom_tex[1].use(0)
            self.blur_prog['texel_step'].value = (0.0, 1.4 / bh)
            self.blur_vao.render(gl.TRIANGLE_STRIP)

            # B. Main screen: crisp particles + additive bloom composite
            self.ctx.screen.use()
            self.ctx.viewport = vp_gl
            self.ctx.enable_only(gl.PROGRAM_POINT_SIZE | gl.BLEND)
            self.ctx.blend_func = gl.SRC_ALPHA, gl.ONE
            self.part_prog['vp_height'].value = float(view.height)
            self.part_vao.render(gl.POINTS, vertices=count)

            # Composite blurred bloom additively (OpenGL FBO texture is bottom-up)
            self.ctx.enable_only(gl.BLEND)
            self.ctx.blend_func = gl.ONE, gl.ONE
            self.bloom_tex[0].use(0)
            self.overlay['rect'].value = (-1.0, -1.0, 2.0, -2.0)
            self.overlay_vao.render(gl.TRIANGLE_STRIP)

        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, *size)
        self.ctx.enable_only(gl.BLEND)

    def panel(self, name, surface, location, size, draw_size=None, stamp=None):
        w, h = surface.get_size()
        channels = 3 if name == 'background' else 4
        tex = self.textures.get(name)
        if tex is None or tex.size != (w, h):
            if tex:
                tex.release()
            tex = self.textures[name] = self.ctx.texture((w, h), channels)
        if self.uploaded.get(name) is not surface or (stamp is not None and self.stamps.get(name) != stamp):
            tex.write(pygame.image.tostring(surface, 'RGB' if channels == 3 else 'RGBA'))
            self.uploaded[name] = surface
            self.stamps[name] = stamp
        tex.use()
        w, h = draw_size or (w, h)
        x, y = location
        self.overlay['rect'].value = (2 * x / size[0] - 1, 1 - 2 * y / size[1], 2 * w / size[0], 2 * h / size[1])
        self.ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
        self.overlay_vao.render(gl.TRIANGLE_STRIP)

    def close(self):
        objs = [
            *self.textures.values(),
            *self.mesh_vaos.values(),
            *self.mesh_buffers.values(),
            *(o for o in (*self.bloom_fbo, *self.bloom_tex) if o is not None),
            self.part_vao, self.part_vbo, self.part_prog,
            self.blur_vao, self.blur_prog,
            self.overlay_vao, self.quad, self.overlay,
            self.mesh_prog, self.ctx,
        ]
        for obj in objs:
            obj.release()
