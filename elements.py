"""Real-time elemental physics, GPU particle pool, merging, and combo elements for Elemental AR."""
from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np

ELEMENTS = ('FIRE', 'AIR', 'EARTH', 'WATER')

# Combining two different elements creates a new one (Avatar-inspired sub-bending)
COMBOS = {
    frozenset(('FIRE', 'EARTH')): 'LAVA',
    frozenset(('FIRE', 'WATER')): 'STEAM',
    frozenset(('FIRE', 'AIR')): 'LIGHTNING',
    frozenset(('WATER', 'AIR')): 'ICE',
    frozenset(('EARTH', 'AIR')): 'SAND',
    frozenset(('EARTH', 'WATER')): 'MUD',
}
# Keyboard presets 5..0 -> (left hand, right hand)
COMBO_PRESETS = (('FIRE', 'EARTH'), ('FIRE', 'WATER'), ('FIRE', 'AIR'),
                 ('WATER', 'AIR'), ('EARTH', 'AIR'), ('EARTH', 'WATER'))


def combine(a, b):
    """Same element -> mega version of itself. Different elements -> new combo element."""
    return a if a == b else COMBOS[frozenset((a, b))]


ELEMENT_INFO = {
    'FIRE':      ('FIRE',      (255, 138, 48),  'Fist, then open hand to blast  |  Or swipe fast'),
    'AIR':       ('AIR',       (186, 238, 255), 'Fist, then open hand to blast  |  Or swipe fast'),
    'EARTH':     ('EARTH',     (214, 174, 112), 'Fist, then open hand to hurl  |  Or swipe fast'),
    'WATER':     ('WATER',     (82, 206, 255),  'Fist, then open hand to blast  |  Or swipe fast'),
    'LAVA':      ('LAVA',      (255, 96, 32),   'Fire + Earth'),
    'STEAM':     ('STEAM',     (226, 232, 240), 'Fire + Water'),
    'LIGHTNING': ('LIGHTNING', (170, 180, 255), 'Fire + Air'),
    'ICE':       ('ICE',       (190, 236, 255), 'Water + Air'),
    'SAND':      ('SAND',      (236, 200, 130), 'Earth + Air'),
    'MUD':       ('MUD',       (168, 120, 72),  'Earth + Water'),
}

# Particle shader kind IDs
KIND_FLAME = 0.0
KIND_SPARK = 1.0
KIND_HEAT = 2.0
KIND_WIND = 3.0
KIND_WATER = 4.0
KIND_EARTH = 5.0

# Burst / trail style: kind, rgba, gravity, drag, size range, life range
STYLE = {
    'FIRE':      (KIND_SPARK, (1.40, 0.70, 0.15, 0.95), 0.8, 1.8, (.06, .18), (.25, .60)),
    'AIR':       (KIND_WIND,  (0.85, 0.96, 1.00, 0.72), 0.0, 1.4, (.14, .28), (.28, .52)),
    'EARTH':     (KIND_EARTH, (0.62, 0.52, 0.38, 0.85), -2.6, 1.1, (.08, .20), (.35, .75)),
    'WATER':     (KIND_WATER, (0.45, 0.88, 1.05, 0.85), -1.8, 1.2, (.07, .18), (.30, .65)),
    'LAVA':      (KIND_SPARK, (1.50, 0.45, 0.08, 1.00), -2.2, 1.2, (.06, .16), (.40, .90)),
    'STEAM':     (KIND_EARTH, (0.85, 0.88, 0.92, 0.35), 0.6, 1.0, (.25, .50), (.60, 1.2)),
    'LIGHTNING': (KIND_SPARK, (0.80, 0.85, 1.70, 1.00), 0.0, 2.5, (.04, .10), (.12, .30)),
    'ICE':       (KIND_WATER, (0.85, 0.97, 1.15, 0.90), -1.2, 1.0, (.05, .12), (.40, .90)),
    'SAND':      (KIND_EARTH, (0.95, 0.78, 0.45, 0.75), -0.6, 1.0, (.08, .20), (.40, .90)),
    'MUD':       (KIND_WATER, (0.55, 0.38, 0.20, 0.90), -2.4, 1.0, (.07, .18), (.40, .80)),
}
TRAIL = dict(STYLE)
TRAIL['FIRE'] = (KIND_FLAME, (1.50, 0.62, 0.14, 0.90), 0.9, 2.2, (.16, .32), (.18, .38))
TRAIL['LAVA'] = (KIND_FLAME, (1.45, 0.38, 0.05, 0.85), 0.6, 2.0, (.14, .28), (.20, .40))

PROJECTILE_MESH = {
    'EARTH': 'rock', 'LAVA': 'lava', 'ICE': 'ice', 'WATER': 'water_orb', 'MUD': 'mud_orb',
    'FIRE': 'blast_core', 'AIR': 'blast_core', 'LIGHTNING': 'blast_core',
    'STEAM': 'blast_core', 'SAND': 'blast_core',
}
MESH_COLOR = {'rock': (0.48, 0.42, 0.35), 'lava': (0.22, 0.07, 0.03), 'ice': (0.60, 0.85, 1.00),
              'water_orb': (0.18, 0.75, 1.00), 'mud_orb': (0.34, 0.22, 0.11), 'blast_core': (1.00, 0.55, 0.15)}
BLAST_CORE_COLOR = {
    'FIRE': (1.00, 0.46, 0.08),
    'AIR': (0.76, 0.96, 1.00),
    'LIGHTNING': (0.65, 0.74, 1.00),
    'STEAM': (0.90, 0.94, 0.98),
    'SAND': (0.96, 0.78, 0.42),
}
HEAVY = {'EARTH': 1.2, 'LAVA': 0.9, 'MUD': 1.0, 'ICE': 0.5}

MERGE_DIST = 1.25      # world units between palms to start fusing
MERGE_TIME = 0.40      # seconds of holding hands together to lock a fusion


def norm_to_world(u, v, aspect, z=0.0):
    """Map mirrored normalized camera coordinates (u, v) to 3D hand-plane world space."""
    return np.array([(u - 0.5) * 4.0 * aspect, (0.5 - v) * 4.0, z], dtype=np.float32)


def norm_dir_to_world(dx, dy, aspect):
    vec = np.array([dx * aspect, -dy, 0.0], dtype=np.float32)
    n = float(np.linalg.norm(vec))
    return vec / n if n > 1e-5 else np.array([0.0, 1.0, 0.0], dtype=np.float32)


@dataclass
class Projectile:
    element: str
    pos: np.ndarray
    vel: np.ndarray
    radius: float
    life: float
    max_life: float
    charge: float
    spin: float = 0.0
    mega: bool = False


@dataclass
class MeshInstance:
    kind: str          # 'rock', 'lava', 'ice', 'water_orb', 'mud_orb', 'enemy_body', 'enemy_core'
    pos: np.ndarray
    scale: float
    rot: tuple         # (rx, ry, rz)
    color: tuple       # base RGB 0..1
    glow: float = 0.0
    phase: float = 0.0


@dataclass
class Enemy:
    pos: np.ndarray
    home: np.ndarray
    radius: float = 0.88
    hp: float = 100.0
    max_hp: float = 100.0
    hit_flash: float = 0.0
    knockback: np.ndarray = None
    respawn_timer: float = 0.0
    hits: int = 0
    defeated: int = 0

    def __post_init__(self):
        if self.knockback is None:
            self.knockback = np.zeros(3, dtype=np.float32)

    @property
    def alive(self):
        return self.hp > 0.0 and self.respawn_timer <= 0.0


def world_to_uv(pos, aspect, radius=0.0):
    """Project a 3D world point to normalized viewport (u, v) and screen-height radius fraction."""
    d = 4.0 - float(pos[2])
    if d <= 0.2:
        return None
    ndc_x = (2.0 / max(0.2, aspect)) * float(pos[0]) / d
    ndc_y = 2.0 * float(pos[1]) / d
    return ndc_x * 0.5 + 0.5, -ndc_y * 0.5 + 0.5, float(radius) / d


class ElementalSystem:
    """Vectorized particle pool + procedural 3D meshes for base and combo elements."""

    def __init__(self, max_particles=3200, seed=42):
        self.max_particles = int(max_particles)
        self.rng = np.random.default_rng(seed)
        self.hand_elements = {'L': 0, 'R': 0}
        self.time = 0.0
        self.transition = 0.0
        self.quality = 1.0
        self.events = []
        self._emitters = {
            'FIRE': self._emit_fire, 'AIR': self._emit_air, 'EARTH': self._emit_earth,
            'WATER': self._emit_water, 'LAVA': self._emit_lava, 'STEAM': self._emit_steam,
            'ICE': self._emit_ice, 'SAND': self._emit_sand, 'MUD': self._emit_mud,
        }
        self.clear()

    # ----- element selection -------------------------------------------------
    @property
    def element(self):
        return ELEMENTS[self.hand_elements['L']]

    def hand_element(self, side):
        return ELEMENTS[self.hand_elements.get(side or 'L', 0)]

    def set_element(self, index, side=None):
        new_idx = index % len(ELEMENTS)
        changed = False
        for s in ((side,) if side else ('L', 'R')):
            if self.hand_elements[s] != new_idx:
                self.hand_elements[s] = new_idx
                changed = True
        if changed:
            self.transition = 1.0
        return changed

    def next_element(self, step=1, side=None):
        if side:
            return self.set_element(self.hand_elements[side] + step, side)
        return self.set_element(self.hand_elements['L'] + step)

    def set_pair(self, left, right):
        a = self.set_element(ELEMENTS.index(left), 'L')
        b = self.set_element(ELEMENTS.index(right), 'R')
        return a or b

    def fallback_element(self):
        return combine(self.hand_element('L'), self.hand_element('R'))

    # ----- state -------------------------------------------------------------
    def clear(self):
        n = self.max_particles
        self.pos = np.zeros((n, 3), dtype=np.float32)
        self.vel = np.zeros((n, 3), dtype=np.float32)
        self.color = np.zeros((n, 4), dtype=np.float32)
        self.size = np.zeros(n, dtype=np.float32)
        self.life = np.zeros(n, dtype=np.float32)
        self.max_life = np.ones(n, dtype=np.float32)
        self.kind = np.zeros(n, dtype=np.float32)
        self.angle = np.zeros(n, dtype=np.float32)
        self.drag = np.zeros(n, dtype=np.float32)
        self.gravity = np.zeros(n, dtype=np.float32)
        self.swirl = np.zeros(n, dtype=np.float32)
        self.anchor = np.zeros((n, 3), dtype=np.float32)
        self.cursor = 0
        self.projectiles = []
        self.meshes = []
        self._emit_carry = {}
        self.merge_cooldown = 0.0
        self.recoil = {}
        self.enemy_enabled = getattr(self, 'enemy_enabled', True)
        self.enemy = Enemy(
            pos=np.array([0.0, 0.45, -15.5], dtype=np.float32),
            home=np.array([0.0, 0.45, -15.5], dtype=np.float32),
            radius=0.95,
        )
        self._reset_merge()

    def enemy_screen_uv(self, aspect):
        return world_to_uv(self.enemy.pos, aspect, self.enemy.radius)

    def _reset_merge(self):
        self.merge_level = 0.0
        self.merge_locked = False
        self.merge_size = 0.6
        self.merge_grace = 0.0
        self.merge_center = np.zeros(3, dtype=np.float32)
        self.merge_element = None
        self.merge_ends = None

    @property
    def merge_ready(self):
        return self.merge_element is not None and (self.merge_locked or self.merge_level >= 0.5)

    # ----- spawning helpers --------------------------------------------------
    def _spawn(self, count, pos, vel, color, size, life, kind,
               drag=0.8, gravity=0.0, swirl=0.0, anchor=None, angle=None):
        count = int(count)
        if count <= 0:
            return
        n = self.max_particles
        count = min(count, n)
        idx = (np.arange(count) + self.cursor) % n
        self.cursor = int((self.cursor + count) % n)
        self.pos[idx] = pos
        self.vel[idx] = vel
        self.color[idx] = color
        self.size[idx] = size
        self.life[idx] = life
        self.max_life[idx] = np.maximum(life, 1e-3)
        self.kind[idx] = kind
        self.drag[idx] = drag
        self.gravity[idx] = gravity
        self.swirl[idx] = swirl
        self.anchor[idx] = pos if anchor is None else anchor
        if angle is None:
            self.angle[idx] = self.rng.uniform(0.0, 2.0 * pi, size=count).astype(np.float32)
        else:
            self.angle[idx] = angle

    def _rate_count(self, key, rate_per_sec, dt):
        val = self._emit_carry.get(key, 0.0) + rate_per_sec * dt * self.quality
        n = int(val)
        self._emit_carry[key] = val - n
        return n

    def _ball(self, n, radius):
        d = self.rng.normal(0.0, 1.0, (n, 3))
        d /= np.maximum(1e-6, np.linalg.norm(d, axis=1, keepdims=True))
        r = radius * self.rng.uniform(0.0, 1.0, (n, 1)) ** (1 / 3)
        return (d * r).astype(np.float32)

    def _tinted(self, n, rgba, jitter=0.15):
        col = np.tile(np.asarray(rgba, dtype=np.float32), (n, 1))
        col[:, :3] *= self.rng.uniform(1 - jitter, 1 + jitter, (n, 1)).astype(np.float32)
        return col

    def _style_spawn(self, elem, n, pos, vel, scale=1.0, style=STYLE, swirl=0.0, anchor=None):
        kind, rgba, grav, drag, (s0, s1), (l0, l1) = style[elem]
        self._spawn(n, pos, vel, self._tinted(n, rgba), self.rng.uniform(s0, s1, n) * scale,
                    self.rng.uniform(l0, l1, n), kind, drag=drag, gravity=grav, swirl=swirl, anchor=anchor)

    def _bolt(self, a, b, s=1.0):
        """Jagged lightning bolt from a to b, drawn as a dense line of short-lived sparks."""
        d = np.asarray(b, dtype=np.float32) - np.asarray(a, dtype=np.float32)
        length = float(np.linalg.norm(d))
        if length < 1e-3:
            return
        segs = 9
        pts = np.asarray(a, dtype=np.float32) + np.linspace(0, 1, segs + 1, dtype=np.float32)[:, None] * d
        perp = np.cross(d, (0.0, 0.0, 1.0))
        pn = float(np.linalg.norm(perp))
        perp = perp / pn if pn > 1e-5 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        jitter = self.rng.normal(0.0, 0.11 * length, segs + 1).astype(np.float32)
        jitter[0] = jitter[-1] = 0.0
        pts = pts + perp[None, :] * jitter[:, None]
        samples = max(2, int(5 * self.quality))
        t = np.linspace(0, 1, samples, endpoint=False, dtype=np.float32)
        line = (pts[:-1, None, :] + (pts[1:] - pts[:-1])[:, None, :] * t[None, :, None]).reshape(-1, 3)
        n = len(line)
        col = np.tile(np.array([1.0, 1.05, 1.9, 1.0], dtype=np.float32), (n, 1))
        self._spawn(n, line, np.zeros((n, 3), dtype=np.float32), col,
                    self.rng.uniform(0.05, 0.09, n) * (0.8 + 0.3 * s),
                    self.rng.uniform(0.06, 0.11, n), KIND_SPARK, drag=0.0)

    # ----- blasts (true 3D forward perspective into -Z depth) ----------------
    def _forward_direction(self, pos, dir_uv, aspect):
        """Compute a 3D forward velocity direction shooting deep into the screen (-Z)."""
        cam = np.array([0.0, 0.0, 4.0], dtype=np.float32)
        ray = pos - cam
        ray /= max(1e-5, float(np.linalg.norm(ray)))
        steer = np.array([dir_uv[0] * aspect * 0.26, -dir_uv[1] * 0.26, -0.45], dtype=np.float32)
        direction = ray + steer
        direction /= max(1e-5, float(np.linalg.norm(direction)))

        # Auto-aim toward the floating 3D Target Sentinel with a slight forward arc
        if self.enemy_enabled and self.enemy.alive:
            to_enemy = self.enemy.pos - pos
            dist = float(np.linalg.norm(to_enemy))
            if dist > 0.2:
                aim_vec = to_enemy / dist
                direction = direction * 0.25 + aim_vec * 0.75
                direction /= max(1e-5, float(np.linalg.norm(direction)))
        return direction.astype(np.float32)

    def _shockwave_ring(self, elem, pos, scale=1.0):
        """Sleek muzzle shockwave ring in front of the palm without obscuring the hand."""
        count = int(24 * self.quality)
        if count <= 0:
            return
        ang = np.linspace(0.0, 2.0 * pi, count, endpoint=False)
        ring = np.column_stack((np.cos(ang), np.sin(ang), np.zeros(count))).astype(np.float32)
        origin = pos + ring * (0.14 * scale)
        vel = ring * (2.4 * scale) + np.array([0.0, 0.0, -1.2], dtype=np.float32)
        kind, rgba = STYLE[elem][0], STYLE[elem][1]
        col = self._tinted(count, rgba, 0.12)
        col[:, 3] *= 0.62
        self._spawn(count, origin, vel, col,
                    np.full(count, 0.075 * scale, dtype=np.float32),
                    np.full(count, 0.22, dtype=np.float32), kind, drag=3.2)

    def launch(self, origin_uv, dir_uv, speed, charge, aspect, side=None, element=None, radius=None):
        """Launch a 3D forward elemental blast ahead of the palm into deep -Z space."""
        elem = element or self.hand_element(side)
        pos = norm_to_world(origin_uv[0], origin_uv[1], aspect, z=0.05)
        direction = self._forward_direction(pos, dir_uv, aspect)
        spawn_pos = pos + direction * 0.65
        spd = float(np.clip(13.5 + speed * 2.2, 14.5, 19.0))
        rad = radius if radius is not None else 0.30 + 0.14 * charge
        self.projectiles.append(Projectile(elem, spawn_pos.copy(), direction * spd, rad, 1.70, 1.70,
                                           charge, self.rng.uniform(4.0, 8.0), radius is not None))
        self._shockwave_ring(elem, pos + direction * 0.25, 1.05 if radius is not None else 0.85)
        self.recoil[side or 'L'] = 0.28
        self.events.append(('BLAST', elem))
        return elem

    def launch_merged(self, dir_uv, speed, aspect):
        """Launch the fused two-hand form as a giant 3D forward blast. Returns the element or None."""
        if not self.merge_ready:
            return None
        elem = self.merge_element
        direction = self._forward_direction(self.merge_center, dir_uv, aspect)
        spawn_pos = self.merge_center + direction * 0.70
        size = self.merge_size if self.merge_locked else 0.6
        rad = 0.38 + 0.28 * size
        spd = float(np.clip(12.5 + speed * 1.8, 13.5, 17.5))
        self.projectiles.append(Projectile(elem, spawn_pos.copy(), direction * spd, rad, 1.95, 1.95,
                                           1.0, self.rng.uniform(3.0, 6.0), True))
        self._shockwave_ring(elem, self.merge_center + direction * 0.25, 1.0 + 0.30 * size)
        self.recoil['L'] = 0.28
        self.recoil['R'] = 0.28
        self.events.append(('BLAST', elem))
        self._reset_merge()
        self.merge_cooldown = 0.7
        return elem

    def _burst(self, elem, pos, direction, charge, scale=1.0):
        count = int(48 * self.quality * (0.8 + 0.5 * charge) * scale)
        if count <= 0:
            return
        ang = self.rng.uniform(0, 2 * pi, count)
        if elem in ('AIR', 'SAND'):
            radial = np.column_stack((np.cos(ang), np.sin(ang), np.zeros(count))).astype(np.float32)
        else:
            radial = self._ball(count, 1.0)
            radial /= np.maximum(1e-4, np.linalg.norm(radial, axis=1, keepdims=True))
        vel = radial * self.rng.uniform(0.8, 2.4, (count, 1)).astype(np.float32) * scale ** 0.5 + direction * 2.0
        self._style_spawn(elem, count, pos + radial * 0.1 * scale, vel, scale ** 0.5,
                          swirl=2.0 if elem in ('AIR', 'SAND') else 0.0, anchor=pos)
        if elem == 'LIGHTNING':
            for _ in range(3):
                d = self._ball(1, 1.0)[0]
                self._bolt(pos, pos + d / max(1e-4, float(np.linalg.norm(d))) * 0.8 * scale, scale)

    # ----- base element emitters (pos, pose, size s, charge) -------------------
    def _emit_fire(self, key, palm, pose, intensity, charge, dt):
        compressed = pose in ('FIST', 'MEGA')
        spread = max(0.04, (0.11 if pose == 'FIST' else 0.22) * intensity)
        n_flames = self._rate_count((key, 'flame'), (190 if compressed else 220) * (0.85 + 0.45 * intensity), dt)
        if n_flames > 0:
            a = self.rng.uniform(0, 2 * pi, n_flames)
            r = self.rng.uniform(0.0, spread, n_flames) ** 0.7
            offset = np.column_stack((np.cos(a) * r, self.rng.uniform(-0.04, 0.08, n_flames), np.sin(a) * r)).astype(np.float32)
            if pose == 'MEGA':
                offset = self._ball(n_flames, spread * 1.2)
            up = self.rng.uniform(0.7, 1.85, n_flames) if not compressed else self.rng.uniform(-0.25, 0.65, n_flames)
            vel = np.column_stack((self.rng.normal(0.0, 0.28, n_flames), up * (0.9 + 0.35 * intensity),
                                   self.rng.normal(0.0, 0.28, n_flames))).astype(np.float32)
            hot = 0.45 + 0.55 * charge if compressed else 0.25 + 0.35 * charge
            col = np.empty((n_flames, 4), dtype=np.float32)
            col[:, 0] = 1.35 + 0.35 * hot
            col[:, 1] = 0.48 + 0.58 * hot * self.rng.uniform(0.65, 1.05, n_flames)
            col[:, 2] = 0.08 + 0.42 * hot * np.clip(1.0 - np.linalg.norm(offset, axis=1) / max(spread, 1e-4), 0, 1)
            col[:, 3] = 0.78
            sz = self.rng.uniform(0.18, 0.38, n_flames) * (0.20 + 0.95 * intensity)
            lf = self.rng.uniform(0.28, 0.58, n_flames) if not compressed else self.rng.uniform(0.18, 0.38, n_flames)
            self._spawn(n_flames, palm + offset, vel, col, sz, lf, KIND_FLAME,
                        drag=1.6, gravity=(1.1 if not compressed else 0.2),
                        swirl=(6.5 if compressed else 1.4), anchor=palm)

        n_sparks = self._rate_count((key, 'spark'), 75 * (0.8 + 0.5 * intensity + charge), dt)
        if n_sparks > 0:
            a = self.rng.uniform(0, 2 * pi, n_sparks)
            r = self.rng.uniform(0.02, max(0.05, spread * 1.4), n_sparks)
            offset = np.column_stack((np.cos(a) * r, self.rng.uniform(-0.02, 0.14, n_sparks), np.sin(a) * r)).astype(np.float32)
            vel = np.column_stack((np.cos(a) * self.rng.uniform(0.2, 0.85, n_sparks), self.rng.uniform(1.1, 2.5, n_sparks),
                                   np.sin(a) * self.rng.uniform(0.2, 0.85, n_sparks))).astype(np.float32)
            col = np.empty((n_sparks, 4), dtype=np.float32)
            col[:, 0] = 1.6
            col[:, 1] = self.rng.uniform(0.65, 1.15, n_sparks)
            col[:, 2] = self.rng.uniform(0.15, 0.45, n_sparks)
            col[:, 3] = 0.95
            self._spawn(n_sparks, palm + offset, vel, col, self.rng.uniform(0.035, 0.085, n_sparks),
                        self.rng.uniform(0.45, 1.05, n_sparks), KIND_SPARK, drag=0.9, gravity=0.55, swirl=2.2, anchor=palm)

        n_heat = self._rate_count((key, 'heat'), 16 * intensity, dt)
        if n_heat > 0:
            offset = np.column_stack((self.rng.normal(0.0, 0.07, n_heat), self.rng.uniform(0.05, 0.18, n_heat),
                                      self.rng.normal(0.0, 0.05, n_heat))).astype(np.float32)
            vel = np.tile([0.0, 0.95, 0.0], (n_heat, 1)).astype(np.float32)
            col = np.tile([1.0, 0.65, 0.35, 0.24], (n_heat, 1)).astype(np.float32)
            self._spawn(n_heat, palm + offset, vel, col, self.rng.uniform(0.28, 0.52, n_heat) * intensity,
                        self.rng.uniform(0.35, 0.65, n_heat), KIND_HEAT, drag=0.4, gravity=0.2)

    def _funnel(self, key, palm, compressed, intensity, charge, dt, rate, kind, rgba, swirl_k=1.0):
        n = self._rate_count(key, rate, dt)
        if n <= 0:
            return
        a = self.rng.uniform(0, 2 * pi, n)
        h = self.rng.uniform(-0.18, 0.55, n) * (0.65 if compressed else 1.15) * (0.25 + 0.75 * intensity)
        funnel_r = (0.10 + np.maximum(0.0, h + 0.18) * (0.35 if compressed else 0.72)) * intensity
        offset = np.column_stack((np.cos(a) * funnel_r, h, np.sin(a) * funnel_r)).astype(np.float32)
        tangent = np.column_stack((-np.sin(a), np.zeros(n), np.cos(a))).astype(np.float32)
        vel = tangent * ((2.8 if compressed else 2.0) * (1.0 + 0.35 * charge))
        vel[:, 1] = self.rng.uniform(0.45, 1.35, n) if not compressed else self.rng.uniform(-0.15, 0.45, n)
        sz = self.rng.uniform(0.14, 0.30, n) * (0.25 + 0.85 * intensity)
        self._spawn(n, palm + offset, vel, self._tinted(n, rgba, 0.12), sz, self.rng.uniform(0.32, 0.68, n),
                    kind, drag=0.7, gravity=0.15, swirl=(8.5 if compressed else 5.2) * swirl_k, anchor=palm)

    def _emit_air(self, key, palm, pose, intensity, charge, dt):
        self._funnel((key, 'wind'), palm, pose == 'FIST', intensity, charge, dt,
                     210 * (0.85 + 0.45 * intensity), KIND_WIND, (0.85, 0.98, 1.15, 0.52))

    def _rock_ring(self, key, center, count, radius, speed, scale, kind, color, glow, tilt=0.75):
        t = self.time
        for i in range(count):
            ang = t * speed + i * (2.0 * pi / count) + key
            elev = 0.14 * sin(t * 2.1 + i * 1.7)
            r_i = radius * (0.85 + 0.22 * sin(i * 2.3))
            offset = np.array([cos(ang) * r_i, elev + 0.08, sin(ang) * r_i * tilt], dtype=np.float32)
            self.meshes.append(MeshInstance(kind, center + offset, scale * (1.0 + 0.3 * (i % 3) / 2),
                                            (t * 1.4 + i, t * 1.1 + i * 0.7, t * 0.9), color, glow, float(i + key * 3)))

    def _emit_earth(self, key, palm, pose, intensity, charge, dt):
        compressed = pose == 'FIST'
        t = self.time
        hover = np.array([0.0, 0.16 + 0.05 * sin(t * 2.4 + key), 0.0], dtype=np.float32)
        main_scale = (0.21 if compressed else 0.27) * (0.20 + 1.00 * intensity)
        self.meshes.append(MeshInstance('rock', palm + hover, main_scale, (t * 0.55 + key, t * 0.85, t * 0.32),
                                        (0.46, 0.41, 0.35), 0.85 if compressed else 0.20 + 0.35 * charge, float(key)))
        orbit_r = min(1.1, (0.28 if compressed else 0.52) * intensity)
        self._rock_ring(key, palm, 5, orbit_r, 2.4 if compressed else 1.35,
                        0.075 * (0.20 + 0.90 * intensity), 'rock', (0.44, 0.38, 0.31), 0.75 if compressed else 0.12)
        n_dust = self._rate_count((key, 'dust'), 95 * (0.8 + 0.45 * intensity), dt)
        if n_dust > 0:
            a = self.rng.uniform(0, 2 * pi, n_dust)
            r = self.rng.uniform(0.05, max(0.09, orbit_r * 1.25), n_dust)
            offset = np.column_stack((np.cos(a) * r, self.rng.uniform(-0.22, 0.24, n_dust), np.sin(a) * r * 0.7)).astype(np.float32)
            vel = np.column_stack((-np.sin(a) * 0.55, self.rng.uniform(-0.15, 0.45, n_dust), np.cos(a) * 0.55)).astype(np.float32)
            self._spawn(n_dust, palm + offset, vel, self._tinted(n_dust, (0.66, 0.55, 0.40, 0.68), 0.25),
                        self.rng.uniform(0.06, 0.16, n_dust), self.rng.uniform(0.45, 0.95, n_dust),
                        KIND_EARTH, drag=1.1, gravity=-0.25, swirl=2.4, anchor=palm)

    def _ribbons(self, key, palm, compressed, intensity, dt, rate, rgba, foam_rgba):
        n = self._rate_count(key, rate, dt)
        if n <= 0:
            return
        t = self.time
        stream = self.rng.integers(0, 2, size=n)
        sign = np.where(stream == 0, 1.0, -1.0)
        phase = t * 3.4 * sign + stream * pi + self.rng.uniform(-0.35, 0.35, n)
        rad = ((0.24 if compressed else 0.46) + 0.06 * np.sin(phase * 2.0)) * intensity
        tilt = np.where(stream == 0, 0.55, -0.55)
        offset = np.column_stack((np.cos(phase) * rad, np.sin(phase) * rad * np.sin(tilt) + 0.10,
                                  np.sin(phase) * rad * np.cos(tilt))).astype(np.float32)
        vel = np.column_stack((-np.sin(phase) * sign * 1.45, np.cos(phase) * sign * np.sin(tilt) * 1.45,
                               np.cos(phase) * sign * np.cos(tilt) * 1.45)).astype(np.float32)
        foam = self.rng.uniform(0.0, 1.0, n) > 0.72
        col = np.where(foam[:, None], np.asarray(foam_rgba, np.float32), np.asarray(rgba, np.float32)).astype(np.float32)
        self._spawn(n, palm + offset, vel, col, self.rng.uniform(0.06, 0.16, n), self.rng.uniform(0.28, 0.58, n),
                    KIND_WATER, drag=1.1, gravity=-0.45, swirl=3.8, anchor=palm)

    def _drips(self, key, center, radius, rate, dt, rgba, kind=KIND_WATER, gravity=-2.2):
        n = self._rate_count(key, rate, dt)
        if n <= 0:
            return
        a = self.rng.uniform(0, 2 * pi, n)
        offset = np.column_stack((np.cos(a) * radius, self.rng.uniform(-0.08, 0.22, n), np.sin(a) * radius)).astype(np.float32)
        vel = np.column_stack((np.cos(a) * 0.75, self.rng.uniform(0.25, 0.95, n), np.sin(a) * 0.75)).astype(np.float32)
        self._spawn(n, center + offset, vel, self._tinted(n, rgba, 0.1), self.rng.uniform(0.04, 0.085, n),
                    self.rng.uniform(0.35, 0.72, n), kind, drag=0.6, gravity=gravity)

    def _emit_water(self, key, palm, pose, intensity, charge, dt):
        compressed = pose == 'FIST'
        t = self.time
        orb_scale = (0.19 if compressed else 0.28) * (0.20 + 1.00 * intensity)
        self.meshes.append(MeshInstance('water_orb', palm + np.array([0.0, 0.14 + 0.05 * sin(t * 3.0 + key), 0.0], np.float32),
                                        orb_scale, (t * 0.4, t * 0.9 + key, 0.25 * sin(t)), (0.14, 0.68, 0.95),
                                        0.95 if compressed else 0.55 + 0.3 * charge, t * 3.6 + key))
        self._ribbons((key, 'ribbon'), palm, compressed, intensity, dt, 190 * (0.85 + 0.45 * intensity),
                      (0.22, 0.78, 1.15, 0.65), (0.85, 0.98, 1.15, 0.85))
        self._drips((key, 'drop'), palm, orb_scale, 38 * intensity, dt, (0.62, 0.94, 1.15, 0.88))

    # ----- combo element emitters ---------------------------------------------
    def _emit_lava(self, key, c, pose, s, charge, dt):
        t = self.time
        self.meshes.append(MeshInstance('lava', c + np.array([0, 0.04 * sin(t * 2.0), 0], np.float32), 0.22 * s,
                                        (t * 0.4, t * 0.7, t * 0.3), MESH_COLOR['lava'], 0.85 + 0.15 * sin(t * 5.0), t))
        self._rock_ring(key, c, 4, min(1.3, 0.45 * s), 1.6, 0.07 * s, 'lava', MESH_COLOR['lava'], 0.9)
        n = self._rate_count((key, 'lflame'), 150 * s, dt)
        if n > 0:
            off = self._ball(n, 0.24 * s)
            vel = np.column_stack((self.rng.normal(0, .25, n), self.rng.uniform(0.5, 1.4, n), self.rng.normal(0, .25, n))).astype(np.float32)
            self._spawn(n, c + off, vel, self._tinted(n, (1.45, 0.38, 0.05, 0.8), 0.2),
                        self.rng.uniform(0.16, 0.32, n) * s ** 0.5, self.rng.uniform(0.25, 0.5, n), KIND_FLAME,
                        drag=1.6, gravity=0.9, swirl=1.5, anchor=c)
        self._drips((key, 'ldrip'), c, 0.2 * s, 35 * s, dt, (1.5, 0.5, 0.08, 1.0), KIND_SPARK, -2.8)

    def _emit_steam(self, key, c, pose, s, charge, dt):
        t = self.time
        self.meshes.append(MeshInstance('water_orb', c.copy(), 0.16 * s, (0, t, 0), (0.55, 0.75, 0.85), 1.0, t * 6.0))
        n = self._rate_count((key, 'puff'), 95 * s, dt)
        if n > 0:
            off = self._ball(n, 0.2 * s)
            vel = np.column_stack((self.rng.normal(0, .3, n), self.rng.uniform(0.6, 1.3, n), self.rng.normal(0, .3, n))).astype(np.float32)
            self._spawn(n, c + off, vel, self._tinted(n, (0.85, 0.88, 0.92, 0.30), 0.1),
                        self.rng.uniform(0.25, 0.55, n) * s ** 0.5, self.rng.uniform(0.8, 1.4, n), KIND_EARTH,
                        drag=0.9, gravity=0.3, swirl=1.2, anchor=c)
        n = self._rate_count((key, 'sheat'), 20 * s, dt)
        if n > 0:
            self._spawn(n, c + self._ball(n, 0.1 * s), np.tile([0, 0.8, 0], (n, 1)).astype(np.float32),
                        np.tile([0.9, 0.95, 1.0, 0.25], (n, 1)).astype(np.float32),
                        self.rng.uniform(0.3, 0.5, n) * s, self.rng.uniform(0.4, 0.7, n), KIND_HEAT, drag=0.4)
        self._drips((key, 'sdrop'), c, 0.16 * s, 20 * s, dt, (0.7, 0.92, 1.1, 0.8))

    def _emit_lightning(self, key, c, pose, s, charge, dt, ends=None):
        n = self._rate_count((key, 'lcore'), 140 * s, dt)
        if n > 0:
            self._spawn(n, c + self._ball(n, 0.14 * s), self.rng.normal(0, 0.4, (n, 3)).astype(np.float32),
                        self._tinted(n, (0.85, 0.9, 1.8, 1.0), 0.25), self.rng.uniform(0.05, 0.12, n),
                        self.rng.uniform(0.08, 0.22, n), KIND_SPARK, drag=3.0)
        n = self._rate_count((key, 'lhalo'), 14 * s, dt)
        if n > 0:
            self._spawn(n, c + self._ball(n, 0.05), np.zeros((n, 3), np.float32),
                        np.tile([0.6, 0.65, 1.4, 0.35], (n, 1)).astype(np.float32),
                        self.rng.uniform(0.3, 0.5, n) * s, self.rng.uniform(0.2, 0.4, n), KIND_HEAT)
        if ends is not None and self.rng.random() < 0.85:
            self._bolt(ends[0], ends[1], s)
        for _ in range(1 + int(s)):
            if self.rng.random() < 0.55 * self.quality:
                ang = self.rng.uniform(0, 2 * pi)
                d = np.array([cos(ang), sin(ang), self.rng.uniform(-0.3, 0.3)], dtype=np.float32)
                self._bolt(c, c + d * self.rng.uniform(0.45, 1.0) * s, s * 0.7)

    def _emit_ice(self, key, c, pose, s, charge, dt):
        t = self.time
        self.meshes.append(MeshInstance('ice', c.copy(), 0.22 * s, (t * 0.3, t * 0.5, 0.3), MESH_COLOR['ice'], 0.6, t))
        self._rock_ring(key, c, 6, min(1.3, 0.48 * s), 1.1, 0.07 * s, 'ice', MESH_COLOR['ice'], 0.6, tilt=0.9)
        n = self._rate_count((key, 'snow'), 70 * s, dt)
        if n > 0:
            self._spawn(n, c + self._ball(n, 0.6 * s), self.rng.normal(0, 0.25, (n, 3)).astype(np.float32),
                        np.tile([0.9, 0.97, 1.1, 0.8], (n, 1)).astype(np.float32), self.rng.uniform(0.035, 0.07, n),
                        self.rng.uniform(0.8, 1.4, n), KIND_WATER, drag=1.2, gravity=-0.35, swirl=1.5, anchor=c)
        self._funnel((key, 'frost'), c, True, s, 0.5, dt, 70 * s, KIND_WIND, (0.70, 0.90, 1.10, 0.40), 0.6)

    def _emit_sand(self, key, c, pose, s, charge, dt):
        self._funnel((key, 'sand'), c, False, s, 0.6, dt, 220 * s, KIND_EARTH, (0.95, 0.78, 0.45, 0.70))
        self._funnel((key, 'sandw'), c, False, s, 0.6, dt, 60 * s, KIND_WIND, (0.95, 0.82, 0.55, 0.40))
        self._rock_ring(key, c + np.array([0, 0.25 * s, 0], np.float32), 3, min(1.1, 0.35 * s), 3.2,
                        0.05 * s, 'rock', (0.62, 0.52, 0.36), 0.1)

    def _emit_mud(self, key, c, pose, s, charge, dt):
        t = self.time
        scale = 0.24 * s
        self.meshes.append(MeshInstance('mud_orb', c.copy(), scale, (t * 0.3, t * 0.6, 0), MESH_COLOR['mud_orb'], 0.7, t * 2.5))
        self._ribbons((key, 'mribbon'), c, False, s, dt, 150 * s, (0.55, 0.38, 0.20, 0.85), (0.72, 0.55, 0.32, 0.9))
        self._drips((key, 'mdrip'), c, scale, 30 * s, dt, (0.5, 0.34, 0.18, 0.9), gravity=-2.6)

    def _emit(self, elem, key, pos, pose, s, charge, dt, ends=None):
        if elem == 'LIGHTNING':
            self._emit_lightning(key, pos, pose, s, charge, dt, ends)
        else:
            self._emitters[elem](key, pos, pose, s, charge, dt)

    def _emit_flow(self, key, palm, center, elem, dt):
        """Energy streams pulled from each palm into the fused form."""
        n = self._rate_count((key, 'flow'), 70, dt)
        if n <= 0:
            return
        start = palm + (center - palm) * self.rng.uniform(0, .3, (n, 1)).astype(np.float32) + self.rng.normal(0, .05, (n, 3)).astype(np.float32)
        vel = (center - palm)[None, :] * self.rng.uniform(1.6, 2.6, (n, 1)).astype(np.float32)
        kind, rgba = STYLE[elem][0], STYLE[elem][1]
        self._spawn(n, start, vel, self._tinted(n, rgba), self.rng.uniform(0.06, 0.14, n),
                    self.rng.uniform(0.25, 0.42, n), kind, drag=0.5)

    # ----- fusion --------------------------------------------------------------
    def _update_merge(self, hands, dt):
        self.merge_cooldown = max(0.0, self.merge_cooldown - dt)
        active = [h for h in hands if h[3] != 'PEACE']
        if len(active) >= 2:
            (_, s0, p0, _, _, _), (_, s1, p1, _, _, _) = active[:2]
            dist = float(np.linalg.norm(p1 - p0))
            center = (p0 + p1) * 0.5 + np.array([0, 0.05, 0], np.float32)
            if self.merge_level <= 0.0 and not self.merge_locked:
                self.merge_center = center
            else:
                self.merge_center = self.merge_center + (center - self.merge_center) * min(1.0, dt * 18)
            self.merge_element = combine(self.hand_element(s0), self.hand_element(s1))
            self.merge_ends = (p0, p1)
            self.merge_grace = 0.0
            if self.merge_locked:
                target = float(np.clip(0.5 + 0.6 * dist, 0.6, 2.6))
                self.merge_size += (target - self.merge_size) * min(1.0, dt * 8)
            elif dist < MERGE_DIST and self.merge_cooldown <= 0.0:
                self.merge_level = min(1.0, self.merge_level + dt / MERGE_TIME)
                if self.merge_level >= 1.0:
                    self.merge_locked = True
                    self.merge_size = max(0.7, 0.5 + 0.6 * dist)
                    self.events.append(('COMBO', self.merge_element))
            else:
                self.merge_level = max(0.0, self.merge_level - dt * 2.5)
        elif self.merge_locked:
            self.merge_grace += dt
            self.merge_ends = None
            if self.merge_grace > 0.35:
                self._reset_merge()
        else:
            self.merge_level = max(0.0, self.merge_level - dt * 3.0)
            if self.merge_level <= 0.0:
                self.merge_element = None

    # ----- simulation ----------------------------------------------------------
    def step(self, dt, tracks, aspect, intensity=1.0, fallback_pos=None, fallback_pose='OPEN_PALM'):
        """Advance particles, fusion, projectiles and meshes by dt seconds."""
        dt = float(min(0.06, max(1e-4, dt)))
        self.time += dt
        self.transition = max(0.0, self.transition - dt * 2.8)
        self.meshes = []
        self.events = []
        for s in list(self.recoil):
            self.recoil[s] -= dt
            if self.recoil[s] <= 0.0:
                del self.recoil[s]

        hands = []
        for key, track in (tracks or {}).items():
            side = getattr(track, 'side', None) or ('L' if track.palm[0] < .5 else 'R')
            anchor = track.point if track.pose == 'PINCH' else track.palm
            prox = float(getattr(track, 'proximity', 1.0))
            hands.append((key, side, norm_to_world(anchor[0], anchor[1], aspect), track.pose, track.charge, prox))
        self._update_merge(hands, dt)
        fusing = self.merge_element is not None and (self.merge_locked or self.merge_level > 0.05)

        for key, side, palm, pose, charge, prox in hands:
            if pose == 'PEACE':
                continue
            elem = self.hand_element(side)
            palm_dim = 0.30 if self.recoil.get(side, 0.0) > 0.0 else 1.0
            self._emit(elem, key, palm, pose, intensity * (0.55 if self.merge_locked else 1.0) * palm_dim * prox,
                       charge, dt * palm_dim)
            if fusing:
                self._emit_flow(key, palm, self.merge_center, elem, dt)

        if fusing:
            avg_prox = max(0.35, sum(h[5] for h in hands) / max(1, len(hands)))
            s = (self.merge_size if self.merge_locked else max(0.3, 0.9 * self.merge_level)) * avg_prox
            base = self.merge_element in ELEMENTS
            self._emit(self.merge_element, 77, self.merge_center, 'MEGA' if base else 'OPEN_PALM',
                       min(2.6, s * (1.15 if base else 1.0)), 0.9, dt, ends=self.merge_ends)
        elif not hands and fallback_pos is not None:
            palm = norm_to_world(fallback_pos[0], fallback_pos[1], aspect)
            elem = self.fallback_element()
            self._emit(elem, 0, palm, fallback_pose, intensity, 0.4, dt)

        self._step_enemy(dt)
        self._step_projectiles(dt, aspect)
        self._integrate(dt)

    def _step_enemy(self, dt):
        if not self.enemy_enabled:
            return
        e = self.enemy
        e.hit_flash = max(0.0, e.hit_flash - dt * 3.8)
        e.knockback *= float(np.exp(-dt * 5.5))
        if e.respawn_timer > 0.0:
            e.respawn_timer -= dt
            if e.respawn_timer <= 0.0:
                nx = float(self.rng.uniform(-3.4, 3.4))
                ny = float(self.rng.uniform(-0.5, 1.5))
                nz = float(self.rng.uniform(-17.5, -13.5))
                e.home = np.array([nx, ny, nz], dtype=np.float32)
                e.pos = e.home.copy()
                e.hp = e.max_hp
                e.knockback = np.zeros(3, dtype=np.float32)
                e.hit_flash = 0.45
                self._burst('FIRE', e.pos, np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.7, scale=1.8)
            return

        t = self.time
        sway = np.array([
            2.2 * sin(t * 0.50),
            0.55 * sin(t * 0.95),
            0.9 * cos(t * 0.40),
        ], dtype=np.float32)
        e.pos = e.home + sway + e.knockback

        # Far-away armored 3D sentinel body + glowing crimson core + 3 orbiting shield plates
        self.meshes.append(MeshInstance(
            'enemy_body', e.pos.copy(), 0.68,
            (t * 0.45, t * 0.75, 0.25 * sin(t)),
            (0.16, 0.14, 0.20), e.hit_flash, t,
        ))
        self.meshes.append(MeshInstance(
            'enemy_core', e.pos + np.array([0.0, 0.0, 0.34], dtype=np.float32),
            0.32 + 0.04 * sin(t * 5.0),
            (t * 0.9, -t * 1.1, t * 0.6),
            (1.0, 0.18, 0.28), 0.7 + 0.3 * sin(t * 6.0) + e.hit_flash, t,
        ))
        for i in range(3):
            ang = t * 1.55 + i * (2.0 * pi / 3.0)
            off = np.array([cos(ang) * 1.05, 0.22 * sin(t * 2.0 + i), sin(ang) * 0.70], dtype=np.float32)
            self.meshes.append(MeshInstance(
                'enemy_body', e.pos + off, 0.22,
                (t * 1.3 + i, t * 1.1, ang),
                (0.22, 0.18, 0.26), e.hit_flash * 0.85, t + i,
            ))

        n_aura = self._rate_count(('enemy', 'aura'), 32, dt)
        if n_aura > 0:
            off = self._ball(n_aura, 0.75)
            vel = np.column_stack((self.rng.normal(0, .25, n_aura), self.rng.uniform(0.3, 1.1, n_aura),
                                   self.rng.normal(0, .25, n_aura))).astype(np.float32)
            self._spawn(n_aura, e.pos + off, vel, self._tinted(n_aura, (1.1, 0.18, 0.35, 0.65), 0.2),
                        self.rng.uniform(0.12, 0.26, n_aura), self.rng.uniform(0.35, 0.75, n_aura),
                        KIND_SPARK, drag=1.1, gravity=0.35, swirl=2.2, anchor=e.pos)

    def _hit_enemy(self, prev, cur, proj):
        """Segment-to-sphere 3D collision check against the floating enemy."""
        if not self.enemy_enabled or not self.enemy.alive:
            return False
        e = self.enemy
        seg = cur - prev
        seg_len2 = float(np.dot(seg, seg))
        if seg_len2 < 1e-6:
            closest = cur
        else:
            u = max(0.0, min(1.0, float(np.dot(e.pos - prev, seg)) / seg_len2))
            closest = prev + seg * u
        hit_r = e.radius + proj.radius * 1.15
        if float(np.linalg.norm(closest - e.pos)) > hit_r:
            return False

        dmg = (82.0 if proj.mega else 36.0) * (0.85 + 0.3 * proj.charge)
        e.hp = max(0.0, e.hp - dmg)
        e.hit_flash = 1.0
        e.hits += 1
        pdir = proj.vel / max(1e-4, float(np.linalg.norm(proj.vel)))
        e.knockback += pdir * (2.2 if proj.mega else 1.15)
        self._burst(proj.element, closest, -pdir, 1.0, scale=2.8 if proj.mega else 2.0)
        if e.hp <= 0.0:
            e.defeated += 1
            e.respawn_timer = 1.25
            self._burst(proj.element, e.pos, np.array([0.0, 0.2, 0.5], dtype=np.float32), 1.0, scale=3.6)
            n_sh = int(55 * self.quality)
            if n_sh > 0:
                radial = self._ball(n_sh, 1.0)
                radial /= np.maximum(1e-4, np.linalg.norm(radial, axis=1, keepdims=True))
                self._spawn(n_sh, e.pos + radial * 0.3, radial * self.rng.uniform(2.0, 5.5, (n_sh, 1)).astype(np.float32),
                            self._tinted(n_sh, (1.4, 0.28, 0.42, 0.95), 0.2),
                            self.rng.uniform(0.14, 0.34, n_sh), self.rng.uniform(0.5, 1.1, n_sh),
                            KIND_SPARK, drag=1.4, gravity=-1.8)
            self.events.append(('DEFEAT', proj.element))
        else:
            self.events.append(('HIT', proj.element))
        return True

    def _step_projectiles(self, dt, aspect):
        alive = []
        for proj in self.projectiles:
            prev = proj.pos.copy()
            proj.life -= dt
            if self.enemy_enabled and self.enemy.alive:
                to_enemy = self.enemy.pos - proj.pos
                dist = float(np.linalg.norm(to_enemy))
                if dist > 1e-4:
                    spd = max(12.0, float(np.linalg.norm(proj.vel)))
                    desired = (to_enemy / dist) * spd
                    proj.vel = proj.vel + (desired - proj.vel) * min(1.0, dt * 9.0)
                    proj.vel = (proj.vel / max(1e-5, float(np.linalg.norm(proj.vel)))) * spd
            else:
                proj.vel[1] -= HEAVY.get(proj.element, 0.0) * 0.45 * dt
            proj.pos = proj.pos + proj.vel * dt

            if self._hit_enemy(prev, proj.pos, proj):
                continue

            mesh = PROJECTILE_MESH.get(proj.element)
            if mesh:
                mcol = BLAST_CORE_COLOR.get(proj.element, MESH_COLOR[mesh])
                mscale = proj.radius * (0.85 if mesh == 'blast_core' else (0.9 if 'orb' in mesh else 1.0))
                self.meshes.append(MeshInstance(mesh, proj.pos.copy(), mscale,
                                                (self.time * proj.spin, self.time * proj.spin * 0.7, 0.4),
                                                mcol, 0.95, self.time * 6.5))
            r = proj.radius
            near_dim = 0.75 if float(proj.pos[2]) > -2.5 else 1.0
            n_trail = max(3, int(14 * self.quality * (1.0 + r * 2.0)))
            jitter = self.rng.normal(0.0, r * 0.30, (n_trail, 3)).astype(np.float32)
            tvel = -proj.vel * 0.12 + self.rng.normal(0.0, 0.30, (n_trail, 3)).astype(np.float32)
            self._style_spawn(proj.element, n_trail, proj.pos + jitter, tvel, (0.9 + r) * near_dim, style=TRAIL,
                              swirl=5.0 if proj.element in ('AIR', 'SAND') else 0.0, anchor=proj.pos)
            # Glowing comet core along the forward streak
            n_core = max(2, int(7 * self.quality * (1.0 + r * 2.2)))
            kind, rgba = TRAIL[proj.element][0], TRAIL[proj.element][1]
            self._spawn(n_core, proj.pos + self._ball(n_core, r * 0.40), proj.vel * 0.25,
                        self._tinted(n_core, rgba), self.rng.uniform(0.50, 0.95, n_core) * r * near_dim,
                        self.rng.uniform(0.10, 0.22, n_core), kind, drag=2.0, swirl=6.0, anchor=proj.pos)
            if proj.element == 'LIGHTNING':
                self._bolt(prev - proj.vel * 0.04, proj.pos, 1.0 + r)
                if self.rng.random() < 0.5:
                    d = self._ball(1, 1.0)[0]
                    self._bolt(proj.pos, proj.pos + d / max(1e-4, float(np.linalg.norm(d))) * (0.4 + r), r)
            depth_scale = max(1.0, (4.0 - float(proj.pos[2])) / 4.0)
            out = (proj.pos[2] < -28.0 or abs(proj.pos[0]) > 2.4 * aspect * depth_scale
                   or abs(proj.pos[1]) > 2.4 * depth_scale)
            if proj.life > 0.0 and not out:
                alive.append(proj)
            else:
                d = proj.vel / max(1e-4, float(np.linalg.norm(proj.vel)))
                self._burst(proj.element, proj.pos, d, proj.charge, 1.6 if proj.mega else 1.0)
        self.projectiles = alive

    def _integrate(self, dt):
        alive = self.life > 0.0
        if not np.any(alive):
            return
        self.life[alive] -= dt
        alive = self.life > 0.0
        if not np.any(alive):
            return
        pos = self.pos[alive]
        vel = self.vel[alive]
        vel *= np.exp(-self.drag[alive] * dt)[:, None]
        vel[:, 1] += self.gravity[alive] * dt
        sw = self.swirl[alive]
        if np.any(sw != 0.0):
            rel = pos - self.anchor[alive]
            vel[:, 0] += -rel[:, 2] * sw * dt
            vel[:, 2] += rel[:, 0] * sw * dt
        t = self.time * 3.1
        vel[:, 0] += np.sin(pos[:, 1] * 4.5 + t) * 0.55 * dt
        vel[:, 2] += np.cos(pos[:, 0] * 4.5 - t) * 0.55 * dt
        pos += vel * dt
        self.pos[alive] = pos
        self.vel[alive] = vel
        self.angle[alive] += dt * (1.8 + 0.35 * np.abs(sw))

    def pack_particles(self):
        """Return contiguous float32 (N, 11) array for GPU upload: pos(3), color(4), size, age, kind, angle."""
        alive = self.life > 0.0
        count = int(np.count_nonzero(alive))
        if count == 0:
            return np.empty((0, 11), dtype=np.float32)
        age = 1.0 - np.clip(self.life[alive] / self.max_life[alive], 0.0, 1.0)
        data = np.empty((count, 11), dtype=np.float32)
        data[:, 0:3] = self.pos[alive]
        data[:, 3:7] = self.color[alive]
        data[:, 7] = self.size[alive]
        data[:, 8] = age
        data[:, 9] = self.kind[alive]
        data[:, 10] = self.angle[alive]
        return data
