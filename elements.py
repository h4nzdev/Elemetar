"""Real-time elemental physics, GPU particle pool, merging, and combo elements for Elemental AR."""
from dataclasses import dataclass
from math import atan2, cos, pi, sin

import numpy as np

ELEMENTS = ('FIRE', 'AIR', 'EARTH', 'WATER', 'TELEKINESIS')

# Combining two different elements creates a new one (Avatar-inspired sub-bending)
COMBOS = {
    frozenset(('FIRE', 'EARTH')): 'LAVA',
    frozenset(('FIRE', 'WATER')): 'STEAM',
    frozenset(('FIRE', 'AIR')): 'LIGHTNING',
    frozenset(('WATER', 'AIR')): 'ICE',
    frozenset(('EARTH', 'AIR')): 'SAND',
    frozenset(('EARTH', 'WATER')): 'MUD',
    frozenset(('TELEKINESIS', 'FIRE')): 'PLASMA',
    frozenset(('TELEKINESIS', 'AIR')): 'GRAVITY',
    frozenset(('TELEKINESIS', 'EARTH')): 'METAL',
    frozenset(('TELEKINESIS', 'WATER')): 'TIDE',
}
# Keyboard presets 5..0 -> (left hand, right hand)
COMBO_PRESETS = (('FIRE', 'EARTH'), ('FIRE', 'WATER'), ('FIRE', 'AIR'),
                 ('WATER', 'AIR'), ('EARTH', 'AIR'), ('EARTH', 'WATER'))


def combine(a, b):
    """Same element -> mega version of itself. Different elements -> new combo element."""
    return a if a == b else COMBOS[frozenset((a, b))]


# Which base element breaks each elemental sentinel (rock-paper-scissors cycle)
WEAKNESS = {'FIRE': 'WATER', 'WATER': 'EARTH', 'EARTH': 'AIR', 'AIR': 'FIRE'}
COMBO_PARTS = {combo: tuple(parts) for parts, combo in COMBOS.items()}


def element_strong_against(element, weakness):
    """True when an attack element can break a sentinel of the given weakness."""
    return element == weakness or weakness in COMBO_PARTS.get(element, ())


def has_telekinesis(element):
    """True for Telekinesis itself and every fusion built on it."""
    return element == 'TELEKINESIS' or 'TELEKINESIS' in COMBO_PARTS.get(element, ())


MAX_WAVE_MONSTERS = 1  # one monster at a time; the challenge is how fast the next one comes

# Two monster types: a heavy brute and a lean stalker, alternating wave by wave.
MONSTER_TYPES = {
    'BRUTE':   {'hp': 130.0, 'radius': 1.05, 'scale': 1.00, 'sway': 1.0, 'attack': 5.4, 'horns': True},
    'STALKER': {'hp': 80.0, 'radius': 0.78, 'scale': 0.70, 'sway': 1.7, 'attack': 3.4, 'horns': False},
}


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
    'TELEKINESIS': ('TELEKINESIS', (196, 156, 255), 'Mind over matter: orbit and hurl debris'),
    'PLASMA':    ('PLASMA',    (236, 168, 255), 'Telekinesis + Fire'),
    'GRAVITY':   ('GRAVITY',   (138, 118, 226), 'Telekinesis + Air'),
    'METAL':     ('METAL',     (198, 208, 224), 'Telekinesis + Earth'),
    'TIDE':      ('TIDE',      (120, 168, 255), 'Telekinesis + Water'),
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
    'TELEKINESIS': (KIND_SPARK, (0.72, 0.52, 1.35, 0.90), 0.0, 1.6, (.05, .12), (.30, .65)),
    'PLASMA':    (KIND_SPARK, (1.30, 0.95, 1.70, 1.00), 0.2, 2.2, (.04, .10), (.18, .40)),
    'GRAVITY':   (KIND_WIND,  (0.42, 0.30, 0.80, 0.70), 0.0, 1.6, (.10, .22), (.30, .60)),
    'METAL':     (KIND_EARTH, (0.72, 0.76, 0.88, 0.85), -1.8, 1.2, (.06, .15), (.35, .70)),
    'TIDE':      (KIND_WATER, (0.40, 0.62, 1.25, 0.88), -1.4, 1.1, (.06, .16), (.35, .70)),
}
TRAIL = dict(STYLE)
TRAIL['FIRE'] = (KIND_FLAME, (1.50, 0.62, 0.14, 0.90), 0.9, 2.2, (.16, .32), (.18, .38))
TRAIL['LAVA'] = (KIND_FLAME, (1.45, 0.38, 0.05, 0.85), 0.6, 2.0, (.14, .28), (.20, .40))

PROJECTILE_MESH = {
    'EARTH': 'rock', 'LAVA': 'lava', 'ICE': 'ice', 'WATER': 'water_orb', 'MUD': 'mud_orb',
    'FIRE': 'blast_core', 'AIR': 'blast_core', 'LIGHTNING': 'blast_core',
    'STEAM': 'blast_core', 'SAND': 'blast_core', 'TELEKINESIS': 'rock',
    'PLASMA': 'blast_core', 'GRAVITY': 'rock', 'METAL': 'rock', 'TIDE': 'water_orb',
}
MESH_COLOR = {'rock': (0.48, 0.42, 0.35), 'lava': (0.22, 0.07, 0.03), 'ice': (0.60, 0.85, 1.00),
              'water_orb': (0.18, 0.75, 1.00), 'mud_orb': (0.34, 0.22, 0.11), 'blast_core': (1.00, 0.55, 0.15)}
BLAST_CORE_COLOR = {
    'FIRE': (1.00, 0.46, 0.08),
    'AIR': (0.76, 0.96, 1.00),
    'LIGHTNING': (0.65, 0.74, 1.00),
    'STEAM': (0.90, 0.94, 0.98),
    'SAND': (0.96, 0.78, 0.42),
    'TELEKINESIS': (0.70, 0.52, 1.05),
    'PLASMA': (0.86, 0.72, 1.20),
    'GRAVITY': (0.34, 0.24, 0.62),
    'METAL': (0.66, 0.72, 0.84),
    'TIDE': (0.36, 0.60, 1.10),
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


ROOT, CHEST, HEAD, HAND_L, HAND_R, KNEE_L, FOOT_L, KNEE_R, FOOT_R = range(9)
GRAB_JOINTS = (HEAD, CHEST, HAND_L, HAND_R, KNEE_L, KNEE_R)

# Rest pose of the nine-point body in local space (y up, +z toward the visitor), times scale.
RAGDOLL_OFFSETS = np.array([
    (0.00, 0.00, 0.00),    # ROOT / pelvis
    (0.00, 0.44, 0.02),    # CHEST
    (0.00, 0.84, 0.06),    # HEAD
    (-0.62, 0.32, 0.08),   # HAND_L
    (0.62, 0.32, 0.08),    # HAND_R
    (-0.22, -0.44, 0.00),  # KNEE_L
    (-0.26, -0.90, 0.12),  # FOOT_L
    (0.22, -0.44, 0.00),   # KNEE_R
    (0.26, -0.90, 0.12),   # FOOT_R
], dtype=np.float32)

# (joint a, joint b, limb thickness) — the seven-bone skeleton, plus the two shin segments.
RAGDOLL_BONES = (
    (ROOT, CHEST, 0.42),
    (CHEST, HEAD, 0.30),
    (CHEST, HAND_L, 0.15),
    (CHEST, HAND_R, 0.15),
    (ROOT, KNEE_L, 0.21),
    (KNEE_L, FOOT_L, 0.14),
    (ROOT, KNEE_R, 0.21),
    (KNEE_R, FOOT_R, 0.14),
)


class Ragdoll:
    """Floppy verlet body: the monster is a puppet of joints, not a floating statuette.

    Every joint is grabbable, so Telekinesis can hold a wrist and let the rest of the body
    dangle, then fling it into the floor. Floor and wall hits report their impact speed so the
    caller can turn momentum into damage.
    """

    GRAVITY = 7.0
    FLOOR_Y = -0.62
    X_LIMIT = 2.9
    Z_MIN, Z_MAX = -17.4, -2.6   # a grabbed body is dragged right up to the visitor
    MAX_SPEED = 20.0

    def __init__(self, pos, scale=1.0, rng=None):
        self.scale = float(scale)
        self.rng = rng
        self.offsets = RAGDOLL_OFFSETS * self.scale
        self.rest = np.array([float(np.linalg.norm(self.offsets[b] - self.offsets[a]))
                              for a, b, _ in RAGDOLL_BONES], dtype=np.float32)
        # The pelvis is far heavier than the limbs: it is the body's anchor, and the limbs
        # must not be able to drag it to the floor while it is standing.
        self.weight = np.ones(len(RAGDOLL_OFFSETS), dtype=np.float32)
        self.weight[ROOT] = 0.12
        self.rest_spine = float(np.linalg.norm(self.offsets[CHEST] - self.offsets[ROOT]))
        self.rest_neck = float(np.linalg.norm(self.offsets[HEAD] - self.offsets[CHEST]))
        self.teleport(pos)

    def teleport(self, pos):
        self.p = np.asarray(pos, dtype=np.float32) + self.offsets
        self.v = np.zeros((len(RAGDOLL_OFFSETS), 3), dtype=np.float32)

    def center(self):
        """Chest position: the point the HUD reticle, hit tests and camera-facing markers use."""
        return self.p[CHEST].copy()

    def speed(self, joint):
        return float(np.linalg.norm(self.v[joint]))

    def step(self, dt, home=None, grabbed=-1, target=None):
        """Advance the body, returning [(world_pos, impact_speed), …] for hard collisions."""
        dt = float(min(0.06, max(1e-4, dt)))
        sub = max(1, min(8, int(np.ceil(dt / 0.0085))))
        h = dt / sub
        impacts = []
        for _ in range(sub):
            self._integrate(h, home, grabbed)
            for _ in range(3):
                self._solve()
            if grabbed >= 0 and target is not None:
                self._pin(grabbed, target, h)
            elif home is not None:
                # Servo the pelvis after the solver, otherwise the weight of two dangling legs
                # wins the constraint tug-of-war and the body lies down.
                drift = np.asarray(home, dtype=np.float32) - self.p[ROOT]
                gap = float(np.linalg.norm(drift))
                if gap > 1e-4:
                    if gap > 0.6:
                        # Far from its post: it limps back at walking pace instead of snapping.
                        self.p[ROOT] += drift * min(1.0, (2.8 * h) / gap)
                    else:
                        # Small corrections are stiff, so the weight of the legs cannot sink it.
                        self.p[ROOT] += drift * min(0.5, 20.0 * h)
                # Muscle tone: the torso tries to stay upright on its own. Only while standing —
                # a grabbed, thrown or dead body is a free ragdoll and flops completely.
                up = np.array((0.0, 1.0, 0.0), dtype=np.float32)
                self.p[CHEST] += (self.p[ROOT] + up * self.rest_spine - self.p[CHEST]) * 0.30
                self.p[HEAD] += (self.p[CHEST] + up * self.rest_neck - self.p[HEAD]) * 0.30
                # Arms hang out to the sides instead of folding across the belly.
                for joint, sign in ((HAND_L, -1.0), (HAND_R, 1.0)):
                    hang = self.p[ROOT] + np.array((sign * 0.42, -0.38, 0.08), np.float32) * self.scale
                    self.p[joint] += (hang - self.p[joint]) * 0.06
            self._collide(impacts)
        return impacts

    def _integrate(self, h, home, grabbed):
        if grabbed < 0:
            self.v[:, 1] -= self.GRAVITY * h
            if home is not None:
                # While it is on its feet the pelvis is held up by the monster's own effort;
                # the limbs still hang and swing on real gravity, which is what makes the
                # body read as floppy. Position-servo the pelvis (not a velocity spring) so
                # the weight of two dangling legs cannot drag it to the floor.
                self.v[ROOT, 1] += self.GRAVITY * h
        if self.rng is not None:
            # Uncanny twitch: the body is never quite still.
            self.v[HEAD] += self.rng.normal(0.0, 0.9, 3).astype(np.float32) * h
            self.v[HAND_L] += self.rng.normal(0.0, 0.7, 3).astype(np.float32) * h
            self.v[HAND_R] += self.rng.normal(0.0, 0.7, 3).astype(np.float32) * h
        self.v *= float(np.exp(-h * (2.0 if grabbed >= 0 else 1.2)))
        np.clip(self.v, -self.MAX_SPEED, self.MAX_SPEED, out=self.v)
        self.p += self.v * h

    def _solve(self):
        p, w = self.p, self.weight
        for k, (a, b, _) in enumerate(RAGDOLL_BONES):
            d = p[b] - p[a]
            dist = float(np.linalg.norm(d))
            if dist < 1e-5:
                continue
            corr = (dist - self.rest[k]) / dist * 0.9
            share = w[a] + w[b]
            p[a] += d * corr * (w[a] / share)
            p[b] -= d * corr * (w[b] / share)

    def _pin(self, joint, target, h):
        target = np.asarray(target, dtype=np.float32)
        prev = self.p[joint].copy()
        self.p[joint] = target
        self.v[joint] = np.clip((target - prev) / max(1e-4, h), -self.MAX_SPEED, self.MAX_SPEED)

    def _collide(self, impacts):
        p, v = self.p, self.v
        for k in range(len(p)):
            if p[k, 1] < self.FLOOR_Y:
                if -v[k, 1] > 1.4:
                    impacts.append((p[k].copy(), float(-v[k, 1])))
                p[k, 1] = self.FLOOR_Y
                v[k, 1] = abs(v[k, 1]) * 0.20
                v[k, 0] *= 0.72
                v[k, 2] *= 0.72
            for axis, lo, hi, bounce in ((0, -self.X_LIMIT, self.X_LIMIT, 0.35),
                                         (2, self.Z_MIN, self.Z_MAX, 0.30)):
                if p[k, axis] < lo:
                    if -v[k, axis] > 1.4:
                        impacts.append((p[k].copy(), float(-v[k, axis])))
                    p[k, axis] = lo
                    v[k, axis] = abs(v[k, axis]) * bounce
                elif p[k, axis] > hi:
                    if v[k, axis] > 1.4:
                        impacts.append((p[k].copy(), float(v[k, axis])))
                    p[k, axis] = hi
                    v[k, axis] = -abs(v[k, axis]) * bounce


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
    weakness: str = 'WATER'
    attack_timer: float = 3.2
    attack_charge: float = 0.0
    kind: str = 'BRUTE'
    scale: float = 1.0
    sway: float = 1.0
    body: object = None
    corpse_time: float = 0.0
    impact_cd: float = 0.0     # throttle so one flop cannot deal damage per frame
    active: float = 0.0        # seconds of "in motion": only moving bodies hurt on impact

    def __post_init__(self):
        if self.knockback is None:
            self.knockback = np.zeros(3, dtype=np.float32)
        if self.body is None:
            self.body = Ragdoll(self.pos, self.scale)

    @property
    def alive(self):
        return self.hp > 0.0 and self.respawn_timer <= 0.0


@dataclass
class EnemyShot:
    pos: np.ndarray
    vel: np.ndarray
    radius: float = 0.30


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

    def __init__(self, max_particles=3200, seed=42, enemies=1):
        self.max_particles = int(max_particles)
        self.wave_size = max(1, min(MAX_WAVE_MONSTERS, int(enemies)))
        self.enemy_count = self.wave_size
        self.max_enemy_shots = 4
        self.max_special = 100.0
        self.enemy_attacks = True   # False = monsters only drift, they never charge or fire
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
            'TELEKINESIS': self._emit_telekinesis, 'PLASMA': self._emit_plasma,
            'GRAVITY': self._emit_gravity, 'METAL': self._emit_metal, 'TIDE': self._emit_tide,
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
        self.enemy_attacks = getattr(self, 'enemy_attacks', True)
        self.enemies = []
        self.enemy_shots = []
        self.global_attack_cd = 1.4
        self.wave = 1
        self.wave_timer = 0.0
        self.pending = self.wave_size
        self.spawn_timer = 0.0
        self._spawn_monster()
        self.grabbed = None
        self.grab_side = None
        self.grab_joint = -1
        self.grab_target = None
        self.grab_cd = 0.0
        self.grab_candidate = None
        self.grab_candidate_side = None
        self.grab_dwell = 0.0
        self.player_hp = 100.0
        self.player_max_hp = 100.0
        self.player_down = 0.0
        self.game_over = False
        self.defeated_total = 0
        self.special_charge = 0.0
        self.special_flash = 0.0
        self._reset_merge()

    @property
    def spawn_delay(self):
        """Seconds from this kill to the next monster: 3.0, 2.5, 2.0, 1.5, 1.0, 0.5 …"""
        return max(0.5, 3.0 - 0.5 * (self.wave - 1))

    def _new_enemy(self, slot=0, size=1, kind='BRUTE'):
        """Spawn one monster far in depth with a random elemental weakness."""
        spec = MONSTER_TYPES[kind]
        x = (slot - (size - 1) * 0.5) * 2.7
        pos = np.array([x, 0.45 + (0.55 if slot % 2 else 0.0), -15.5 - (slot // 2) * 1.8],
                       dtype=np.float32)
        return Enemy(pos=pos, home=pos.copy(), radius=spec['radius'], hp=spec['hp'], max_hp=spec['hp'],
                     weakness=str(self.rng.choice(ELEMENTS)), kind=kind, scale=spec['scale'],
                     sway=spec['sway'], attack_timer=spec['attack'] * float(self.rng.uniform(0.9, 1.4)))

    def _spawn_monster(self):
        """Add this wave's single monster; brutes and stalkers alternate by wave."""
        if self.pending <= 0:
            return
        slot = len(self.enemies)
        order = ('BRUTE', 'STALKER') if self.wave % 2 else ('STALKER', 'BRUTE')
        e = self._new_enemy(slot, self.wave_size, order[min(slot, len(order) - 1)])
        self.enemies.append(e)
        self.pending -= 1
        self.events.append(('SPAWN', e.kind))
        if self.pending > 0:
            self.spawn_timer = self.spawn_delay

    @property
    def enemy(self):
        """The lead sentinel, kept for the HUD and single-target helpers."""
        return self.enemies[0]

    @property
    def special_ready(self):
        return self.special_charge >= self.max_special

    def _nearest_enemy(self, pos):
        alive = [e for e in self.enemies if e.alive and e is not self.grabbed]
        if not alive:
            alive = [e for e in self.enemies if e.alive]
        if not alive:
            return None
        return min(alive, key=lambda e: float(np.linalg.norm(e.pos - pos)))

    def _next_wave(self):
        """Start the next wave: one monster, arriving on an ever shorter countdown."""
        self.wave += 1
        self.enemies = []
        self.enemy_shots = []
        self.wave_timer = 0.0
        self.pending = self.wave_size
        self.spawn_timer = 0.0
        self.events.append(('WAVE', str(self.wave)))
        self._spawn_monster()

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

        # Auto-aim toward the closest floating sentinel with a slight forward arc
        target = self._nearest_enemy(pos) if self.enemy_enabled else None
        if target is not None:
            to_enemy = target.pos - pos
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
        if self.grabbed is not None and (side is None or side == self.grab_side):
            self._release_grab()   # blasting while holding a monster hurls it into the arena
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

    # ----- telekinesis and its fusions -----------------------------------------
    def _emit_telekinesis(self, key, palm, pose, s, charge, dt):
        """Nothing but a glowing violet ball on the palm: no crystal, no debris, no orb mesh.

        Every orb mesh in the renderer uses the undulating water shader, so the glow is built
        purely from additive round particles anchored to the hand.
        """
        compressed = pose in ('FIST', 'MEGA')
        radius = (0.13 if compressed else 0.21) * (0.35 + 0.9 * s)
        n = self._rate_count((key, 'tk'), 980 * (0.8 + 0.4 * s), dt)
        if n <= 0:
            return
        radial = self._ball(n, 1.0)
        # Denser in the middle than at the rim, so it reads as a soft glowing sphere.
        spread = radius * (0.2 + 0.8 * self.rng.random((n, 1)) ** 1.5)
        self._spawn(n, palm + radial * spread, radial.astype(np.float32) * 0.4,
                    self._tinted(n, (0.62, 0.36, 1.20, 0.80), 0.14),
                    self.rng.uniform(0.09, 0.19, n) * (0.7 + 0.5 * s),
                    self.rng.uniform(0.16, 0.30, n),
                    KIND_SPARK, drag=2.4, gravity=0.0, swirl=1.1, anchor=palm)

    def _emit_plasma(self, key, c, pose, s, charge, dt):
        t = self.time
        self.meshes.append(MeshInstance('blast_core', c.copy(), 0.16 * s, (t, t * 0.7, 0.3),
                                        BLAST_CORE_COLOR['PLASMA'], 1.0, t * 7.0))
        n = self._rate_count((key, 'pl'), 130 * s, dt)
        if n > 0:
            off = self._ball(n, 0.15 * s)
            vel = self.rng.normal(0.0, 0.9, (n, 3)).astype(np.float32)
            self._spawn(n, c + off, vel, self._tinted(n, (1.25, 0.90, 1.55, 1.0), 0.2),
                        self.rng.uniform(0.04, 0.10, n), self.rng.uniform(0.15, 0.35, n),
                        KIND_SPARK, drag=2.6, swirl=3.0, anchor=c)
        if self.rng.random() < 0.7:
            self._bolt(c, c + self._ball(1, 1.0)[0] * 0.6, s)

    def _emit_gravity(self, key, c, pose, s, charge, dt):
        t = self.time
        self.meshes.append(MeshInstance('rock', c.copy(), 0.15 * s, (t * 0.4, t, 0.0),
                                        BLAST_CORE_COLOR['GRAVITY'], 1.0, t * 5.0))
        self._rock_ring(key, c, 5, min(1.2, 0.42 * s), -1.8, 0.06 * s, 'rock', (0.42, 0.34, 0.60), 0.45)
        n = self._rate_count((key, 'gr'), 110 * s, dt)
        if n > 0:
            off = self._ball(n, 0.55 * s)
            vel = (-off * 3.4).astype(np.float32)
            self._spawn(n, c + off, vel, self._tinted(n, (0.45, 0.34, 0.85, 0.65), 0.2),
                        self.rng.uniform(0.05, 0.12, n), self.rng.uniform(0.30, 0.60, n),
                        KIND_WIND, drag=0.4, swirl=5.5, anchor=c)

    def _emit_metal(self, key, c, pose, s, charge, dt):
        t = self.time
        self.meshes.append(MeshInstance('rock', c + np.array([0.0, 0.14, 0.0], np.float32), 0.20 * s,
                                        (t * 0.8, t * 1.1, t * 0.4), MESH_COLOR['rock'], 0.7, t))
        self._rock_ring(key, c, 5, min(1.15, 0.40 * s), 2.9, 0.06 * s, 'rock', (0.66, 0.71, 0.84), 0.7)
        n = self._rate_count((key, 'mt'), 80 * s, dt)
        if n > 0:
            offset = self._ball(n, 0.25 * s)
            vel = np.column_stack((self.rng.normal(0, .3, n), self.rng.uniform(0.3, 1.1, n),
                                   self.rng.normal(0, .3, n))).astype(np.float32)
            self._spawn(n, c + offset, vel, self._tinted(n, (0.72, 0.78, 0.92, 0.9), 0.15),
                        self.rng.uniform(0.04, 0.09, n), self.rng.uniform(0.25, 0.5, n),
                        KIND_SPARK, drag=1.4, gravity=0.4, swirl=3.5, anchor=c)

    def _emit_tide(self, key, c, pose, s, charge, dt):
        t = self.time
        self.meshes.append(MeshInstance('water_orb', c.copy(), 0.18 * s, (t * 0.5, t * 0.9, 0.2),
                                        BLAST_CORE_COLOR['TIDE'], 0.95, t * 6.0))
        self._ribbons((key, 'tr'), c, False, s, dt, 150 * s, (0.34, 0.58, 1.25, 0.8), (0.72, 0.88, 1.20, 0.85))
        self._drips((key, 'td'), c, 0.18 * s, 26 * s, dt, (0.48, 0.70, 1.15, 0.85))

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

    # ----- telekinetic grab ----------------------------------------------------
    def _update_grab(self, hands, aspect, dt):
        """A Telekinesis hand seizes whichever limb it hovers over: no special pose needed.

        Acquisition uses each joint's screen position and a short dwell so the grab is stable
        on live tracking, where strict fist/pinch heuristics often fail.
        """
        self.grab_cd = max(0.0, self.grab_cd - dt)
        if self.grabbed is not None:
            e = self.grabbed
            hand = next((h for h in hands if h[1] == self.grab_side), None)
            if self.game_over or not e.alive or hand is None or hand[3] == 'PEACE':
                self._release_grab()
                return
            # The grabbed joint is pinned to the palm; everything else dangles from it.
            self.grab_target = norm_to_world(hand[6][0], hand[6][1], aspect, z=-3.0)
            e.hit_flash = max(e.hit_flash, 0.18)
            return
        if self.grab_cd > 0.0 or self.game_over:
            self.grab_candidate = None
            self.grab_dwell = 0.0
            return

        best, best_side, best_joint, best_d = None, None, -1, 1.0
        for _key, side, _palm, pose, _charge, _prox, uv in hands:
            if pose == 'PEACE' or not has_telekinesis(self.hand_element(side)):
                continue
            for e in self.enemies:
                if not e.alive:
                    continue
                for joint in GRAB_JOINTS:
                    proj = world_to_uv(e.body.p[joint], aspect, 0.16 * e.scale)
                    if proj is None:
                        continue
                    reach = min(0.30, max(0.16, proj[2] * 2.4))
                    d = float(np.hypot(proj[0] - uv[0], proj[1] - uv[1]))
                    if d < reach and d < best_d:
                        best, best_side, best_joint, best_d = e, side, joint, d

        if best is None or (best, best_joint) != self.grab_candidate:
            self.grab_candidate = (best, best_joint) if best is not None else None
            self.grab_candidate_side = best_side
            self.grab_dwell = 0.0
            return
        self.grab_candidate_side = best_side
        self.grab_dwell += dt
        if self.grab_dwell >= 0.20:
            self.grabbed = best
            self.grab_side = best_side
            self.grab_joint = best_joint
            best.active = max(best.active, 1.0)
            self.grab_target = best.body.p[best_joint].copy()
            self.grab_candidate = None
            self.grab_candidate_side = None
            self.grab_dwell = 0.0
            self.grab_cd = 0.4
            self.events.append(('GRAB', best_side))

    def _release_grab(self, slam=True):
        """Let go: the body keeps the swing it had, so a hard yank hurls it into the floor."""
        e = self.grabbed
        joint = self.grab_joint
        self.grabbed = None
        self.grab_side = None
        self.grab_joint = -1
        self.grab_target = None
        self.grab_cd = 0.6
        self.grab_candidate = None
        self.grab_candidate_side = None
        self.grab_dwell = 0.0
        if e is None or not e.alive:
            return
        if slam:
            hold = e.body.v[joint].copy() if 0 <= joint < len(e.body.p) else np.zeros(3, np.float32)
            speed = float(np.linalg.norm(hold))
            # Throw the limb along the drag and add the slam, then let impacts do real damage.
            e.body.v += hold * 0.8 + np.array([0.0, -5.0, 2.0], dtype=np.float32)
            e.hit_flash = 1.0
            e.active = 1.6
            self._burst('TELEKINESIS', e.pos, np.array([0.0, 0.4, 1.0], dtype=np.float32), 1.0, scale=2.0)
            e.hp = max(0.0, e.hp - (14.0 + min(26.0, speed * 3.5)))
            for other in self.enemies:
                if other is e or not other.alive:
                    continue
                if float(np.linalg.norm(other.pos - e.pos)) < 2.4:
                    other.hp = max(0.0, other.hp - 35.0)
                    other.hit_flash = 1.0
                    other.knockback += np.array([0.0, 0.0, 1.5], dtype=np.float32)
                    if other.hp <= 0.0:
                        self._defeat(other, 'TELEKINESIS', award=False)
            self.special_charge = min(self.max_special, self.special_charge + 8.0)
            self.events.append(('SLAM', 'TELEKINESIS'))
            if e.hp <= 0.0:
                self._defeat(e, 'TELEKINESIS', award=False)
                return
        # It limps back toward its post rather than snapping there instantly.
        e.knockback = np.zeros(3, dtype=np.float32)

    # ----- fusion --------------------------------------------------------------
    def _update_merge(self, hands, dt):
        self.merge_cooldown = max(0.0, self.merge_cooldown - dt)
        active = [h for h in hands if h[3] != 'PEACE']
        if len(active) >= 2:
            (_, s0, p0, _, _, _, _), (_, s1, p1, _, _, _, _) = active[:2]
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
            hands.append((key, side, norm_to_world(anchor[0], anchor[1], aspect), track.pose, track.charge,
                          prox, track.palm))
        self._update_merge(hands, dt)
        self._update_grab(hands, aspect, dt)
        fusing = self.merge_element is not None and (self.merge_locked or self.merge_level > 0.05)

        for key, side, palm, pose, charge, prox, _uv in hands:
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
        self._step_enemy_shots(dt)
        self._integrate(dt)

    def _step_enemy(self, dt):
        self.special_flash = max(0.0, self.special_flash - dt * 1.6)
        if not self.enemy_enabled:
            return
        if self.game_over:
            for e in self.enemies:
                e.hit_flash = max(0.0, e.hit_flash - dt * 3.8)
            return
        self.player_down = max(0.0, self.player_down - dt)
        self.global_attack_cd = max(0.0, self.global_attack_cd - dt)
        if self.pending > 0:
            self.spawn_timer -= dt
            if self.spawn_timer <= 0.0:
                self._spawn_monster()
        alive = []
        for i, e in enumerate(self.enemies):
            if self._step_sentinel(e, i, dt):
                alive.append(e)
        if not alive:
            self.grabbed = None
            self.grab_side = None
            self.grab_joint = -1
            self.grab_target = None
            if self.pending <= 0:
                self.wave_timer = max(0.0, self.wave_timer - dt)
                if self.wave_timer <= 0.0:
                    self._next_wave()
            return
        self._step_enemy_aura(alive, dt)
        self._step_enemy_attack(alive, dt)

    def _step_sentinel(self, e, i, dt):
        """Advance one monster's ragdoll. Returns True while it is alive and targetable."""
        e.hit_flash = max(0.0, e.hit_flash - dt * 3.8)
        if not e.alive:
            # Corpses stay in the arena: limp, heavy, and briefly still twitching.
            if e.corpse_time > 0.0:
                e.corpse_time = max(0.0, e.corpse_time - dt)
                e.body.step(dt, None)
                e.pos = e.body.center()
                self._monster_meshes(e, i, dim=0.8)
            return False
        grabbed = e is self.grabbed
        if grabbed:
            # Held in telekinesis by one limb: it cannot charge an attack, it just dangles.
            e.attack_charge = 0.0
            e.attack_timer = max(e.attack_timer, 1.0)
        else:
            e.attack_timer -= dt
        e.impact_cd = max(0.0, e.impact_cd - dt)
        e.active = max(0.0, e.active - dt)
        if float(np.any(e.knockback)):
            e.body.v += e.knockback
            e.knockback = np.zeros(3, dtype=np.float32)
        joint = self.grab_joint if grabbed else -1
        # A body that was just flung keeps real gravity until it has settled.
        home = None if (grabbed or e.active > 0.0) else e.home
        impacts = e.body.step(dt, home, joint, self.grab_target if grabbed else None)
        e.pos = e.body.center()
        self._monster_meshes(e, i)
        if impacts and (grabbed or e.active > 0.0) and e.impact_cd <= 0.0:
            pos, speed = max(impacts, key=lambda q: q[1])
            # Momentum is damage: a body swung hard into the floor or a wall actually hurts.
            if speed > 3.6:
                dmg = min(70.0, (speed - 3.6) * 16.0)
                e.hp = max(0.0, e.hp - dmg)
                e.hit_flash = 1.0
                e.impact_cd = 0.25
                self._burst('TELEKINESIS', pos, np.array([0.0, 0.5, 0.7], dtype=np.float32),
                            0.9, scale=1.4)
                self.special_charge = min(self.max_special, self.special_charge + 2.0)
                self.events.append(('SLAM', 'IMPACT'))
                if e.hp <= 0.0:
                    self._defeat(e, 'TELEKINESIS')
                    return False
        return True

    def _monster_meshes(self, e, i, dim=1.0):
        """Draw the ragdoll as lumpy bone segments, so a limb reads as a floppy limb."""
        t = self.time
        s = e.scale
        p = e.body.p
        glow = (e.hit_flash + (0.75 if e is self.grabbed else 0.0)) * dim
        for k, (a, b, thick) in enumerate(RAGDOLL_BONES):
            pa, pb = p[a], p[b]
            d = pb - pa
            span = float(np.linalg.norm(d))
            roll = atan2(float(d[1]), float(d[0])) if span > 1e-4 else 0.0
            lumps = 4 if thick > 0.32 else 3 if thick > 0.18 else 2
            for j in range(lumps):
                f = (j + 0.5) / lumps
                self.meshes.append(MeshInstance(
                    'enemy_body', (pa + d * f).astype(np.float32),
                    thick * s * (1.0 - 0.18 * j) * dim,
                    (t * 0.5 + k + j * 0.3, t * 0.4 + j, roll), (0.14, 0.12, 0.18), glow, t + k + j))
        head = p[HEAD]
        self.meshes.append(MeshInstance('enemy_body', head.copy(), 0.34 * s * dim,
                                        (t * 0.6 + i, t * 1.15, 0.2 * sin(t * 1.7 + i)),
                                        (0.18, 0.12, 0.22), glow, t + i))
        eye = 1.1 + e.hit_flash + (1.3 if e.attack_charge > 0.0 else 0.0) + (0.5 if e is self.grabbed else 0.0)
        for k, sx in enumerate((-0.13 * s, 0.13 * s)):
            self.meshes.append(MeshInstance(
                'enemy_core', head + np.array([sx, 0.03 * s, 0.20 * s], dtype=np.float32),
                0.075 * s + (0.02 if e.attack_charge > 0.0 else 0.0),
                (t * 2.0, t * 1.3, 0.0), (1.0, 0.16, 0.26), eye * dim, t + k))
        if MONSTER_TYPES[e.kind]['horns']:
            for k, sx in enumerate((-0.22 * s, 0.22 * s)):
                self.meshes.append(MeshInstance(
                    'enemy_body', head + np.array([sx, 0.26 * s, 0.0], dtype=np.float32),
                    0.11 * s * dim, (t * 1.4 + k, t * 0.9, 0.25 * k),
                    (0.24, 0.16, 0.28), glow, t + k))

    def _step_enemy_aura(self, alive, dt):
        n = self._rate_count(('enemy', 'aura'), 34, dt)
        if n <= 0 or not alive:
            return
        e = alive[int(self.rng.integers(0, len(alive)))]
        off = self._ball(n, 0.75)
        vel = np.column_stack((self.rng.normal(0, .25, n), self.rng.uniform(0.3, 1.1, n),
                               self.rng.normal(0, .25, n))).astype(np.float32)
        self._spawn(n, e.pos + off, vel, self._tinted(n, (1.1, 0.18, 0.35, 0.65), 0.2),
                    self.rng.uniform(0.12, 0.26, n), self.rng.uniform(0.35, 0.75, n),
                    KIND_SPARK, drag=1.1, gravity=0.35, swirl=2.2, anchor=e.pos)

    def _step_enemy_attack(self, alive, dt):
        """One attacker at a time, with a cooldown and a hard cap on bolts in flight."""
        if not self.enemy_attacks:
            for e in self.enemies:
                e.attack_charge = 0.0
            self.enemy_shots = []
            return
        alive = [e for e in alive if e is not self.grabbed]
        if not alive:
            return
        charging = [e for e in alive if e.attack_charge > 0.0]
        if charging:
            e = charging[0]
            e.attack_charge = max(0.0, e.attack_charge - dt)
            if e.attack_charge <= 0.0:
                self._enemy_cast(e)
                self.global_attack_cd = 2.0 * float(self.rng.uniform(0.9, 1.2))
        elif self.global_attack_cd <= 0.0 and len(self.enemy_shots) < self.max_enemy_shots:
            ready = [e for e in alive if e.attack_timer <= 0.0]
            if ready:
                e = min(ready, key=lambda q: q.attack_timer)
                e.attack_charge = 0.9
                e.attack_timer = MONSTER_TYPES[e.kind]['attack'] * float(self.rng.uniform(0.85, 1.2))
                self.events.append(('ENEMY_CHARGE', e.weakness))

    def _enemy_cast(self, e):
        """Fire an enemy bolt from the sentinel toward the visitor camera."""
        if len(self.enemy_shots) >= self.max_enemy_shots:
            return
        target = np.array([0.0, 0.10, 4.0], dtype=np.float32)
        d = target - e.pos
        d /= max(1e-5, float(np.linalg.norm(d)))
        self.enemy_shots.append(EnemyShot(e.pos + d * 0.95, d * 7.4))
        n = int(26 * self.quality)
        if n > 0:
            radial = self._ball(n, 1.0)
            self._spawn(n, e.pos + d * 0.95 + radial * 0.15,
                        radial * self.rng.uniform(1.0, 2.4, (n, 1)).astype(np.float32) + d * 2.0,
                        self._tinted(n, (1.5, 0.20, 0.34, 0.95), 0.2),
                        self.rng.uniform(0.08, 0.18, n), self.rng.uniform(0.30, 0.60, n),
                        KIND_SPARK, drag=1.5, gravity=0.2, swirl=2.6)
        self.events.append(('ENEMY_FIRE', e.weakness))

    def _player_hit(self, shot):
        """An enemy bolt reached the visitor: drain vitality and burst at the lens."""
        self.player_hp = max(0.0, self.player_hp - 18.0)
        n = int(34 * self.quality)
        if n > 0:
            radial = self._ball(n, 1.0)
            self._spawn(n, np.array([shot.pos[0], shot.pos[1], 3.5], dtype=np.float32),
                        radial * self.rng.uniform(1.5, 4.0, (n, 1)).astype(np.float32),
                        self._tinted(n, (1.4, 0.22, 0.30, 0.95), 0.2),
                        self.rng.uniform(0.10, 0.26, n), self.rng.uniform(0.30, 0.70, n),
                        KIND_SPARK, drag=1.6, gravity=0.4)
        self.events.append(('PLAYER_HIT', 'IMPACT'))
        self.special_charge = max(0.0, self.special_charge - 6.0)
        if self.player_hp <= 0.0 and not self.game_over:
            self.game_over = True
            self.player_down = 1.5
            self.enemy_shots = []
            self.events.append(('GAME_OVER', 'KO'))

    def _step_enemy_shots(self, dt):
        """Advance enemy bolts, let player blasts intercept them, and resolve lens hits."""
        if not self.enemy_shots:
            return
        if self.player_down > 0.0:
            self.enemy_shots = []
            return
        destroyed = set()
        remain = []
        for shot in self.enemy_shots:
            shot.pos = shot.pos + shot.vel * dt
            blocked = False
            for proj in self.projectiles:
                if id(proj) in destroyed:
                    continue
                if float(np.linalg.norm(proj.pos - shot.pos)) < proj.radius + shot.radius + 0.35:
                    destroyed.add(id(proj))
                    d = shot.vel / max(1e-5, float(np.linalg.norm(shot.vel)))
                    self._burst(proj.element, shot.pos, d, 0.8, scale=1.6)
                    self.events.append(('BLOCK', proj.element))
                    blocked = True
                    break
            if blocked:
                continue
            if shot.pos[2] >= 2.8:
                self._player_hit(shot)
                continue
            self.meshes.append(MeshInstance('blast_core', shot.pos.copy(), shot.radius,
                                            (self.time * 5.0, self.time * 4.0, 0.3),
                                            (1.0, 0.16, 0.26), 1.0, self.time * 7.0))
            n = max(3, int(10 * self.quality))
            jitter = self.rng.normal(0.0, shot.radius * 0.4, (n, 3)).astype(np.float32)
            self._spawn(n, shot.pos + jitter, -shot.vel * 0.15 + self.rng.normal(0.0, 0.3, (n, 3)).astype(np.float32),
                        self._tinted(n, (1.4, 0.18, 0.30, 0.85), 0.2),
                        self.rng.uniform(0.07, 0.16, n), self.rng.uniform(0.12, 0.28, n),
                        KIND_SPARK, drag=2.0, swirl=4.0, anchor=shot.pos)
            remain.append(shot)
        if destroyed:
            self.projectiles = [p for p in self.projectiles if id(p) not in destroyed]
        self.enemy_shots = remain
    def _hit_enemy(self, prev, cur, proj):
        """Segment-to-sphere 3D collision check against every living sentinel."""
        if not self.enemy_enabled:
            return False
        seg = cur - prev
        seg_len2 = float(np.dot(seg, seg))
        pdir = proj.vel / max(1e-4, float(np.linalg.norm(proj.vel)))
        for e in self.enemies:
            if not e.alive:
                continue
            if seg_len2 < 1e-6:
                closest = cur
            else:
                u = max(0.0, min(1.0, float(np.dot(e.pos - prev, seg)) / seg_len2))
                closest = prev + seg * u
            if float(np.linalg.norm(closest - e.pos)) > e.radius + proj.radius * 1.15:
                continue
            if not element_strong_against(proj.element, e.weakness):
                e.hit_flash = max(e.hit_flash, 0.22)
                self._burst(proj.element, closest, -pdir, 0.5, scale=1.0)
                self.events.append(('RESIST', e.weakness))
                return True
            dmg = (82.0 if proj.mega else 36.0) * (0.85 + 0.3 * proj.charge)
            e.hp = max(0.0, e.hp - dmg)
            e.hit_flash = 1.0
            e.hits += 1
            e.knockback += pdir * (2.2 if proj.mega else 1.15)
            e.active = max(e.active, 0.8)
            self._burst(proj.element, closest, -pdir, 1.0, scale=2.8 if proj.mega else 2.0)
            if e.hp <= 0.0:
                self._defeat(e, proj.element)
            else:
                self.special_charge = min(self.max_special, self.special_charge + 6.0)
                self.events.append(('HIT', proj.element))
            return True
        return False

    def _defeat(self, e, elem, award=True):
        """Shatter one sentinel and queue its respawn; also feeds the SPECIAL meter."""
        e.defeated += 1
        e.hp = 0.0
        e.respawn_timer = 0.0
        # The body does not vanish: it goes limp where it died and keeps falling.
        e.corpse_time = 1.8
        e.body.v += np.array([0.0, 1.6, 0.8], dtype=np.float32)
        self.defeated_total += 1
        if award:
            self.special_charge = min(self.max_special, self.special_charge + 30.0)
        self.enemy_shots = []
        self._burst(elem, e.pos, np.array([0.0, 0.2, 0.5], dtype=np.float32), 1.0, scale=3.0)
        n_sh = int(55 * self.quality)
        if n_sh > 0:
            radial = self._ball(n_sh, 1.0)
            radial /= np.maximum(1e-4, np.linalg.norm(radial, axis=1, keepdims=True))
            self._spawn(n_sh, e.pos + radial * 0.3, radial * self.rng.uniform(2.0, 5.5, (n_sh, 1)).astype(np.float32),
                        self._tinted(n_sh, (1.4, 0.28, 0.42, 0.95), 0.2),
                        self.rng.uniform(0.14, 0.34, n_sh), self.rng.uniform(0.5, 1.1, n_sh),
                        KIND_SPARK, drag=1.4, gravity=-1.8)
        self.events.append(('DEFEAT', elem))
        if self.pending <= 0 and not any(other.alive for other in self.enemies):
            # One monster per wave: the wait for the next one shrinks every wave.
            self.wave_timer = self.spawn_delay

    def trigger_special(self):
        """Spend a full SPECIAL meter on a telekinetic singularity that hits every sentinel."""
        if self.game_over or not self.enemy_enabled or not self.special_ready:
            return None
        self.special_charge = 0.0
        self.special_flash = 1.0
        self.enemy_shots = []
        alive = [e for e in self.enemies if e.alive]
        centre = (np.mean([e.pos for e in alive], axis=0).astype(np.float32)
                  if alive else np.zeros(3, dtype=np.float32))
        n = int(60 * self.quality)
        if n > 0:
            radial = self._ball(n, 1.0)
            self._spawn(n, centre + radial * 0.4, radial * 4.5,
                        self._tinted(n, (0.80, 0.60, 1.45, 0.95), 0.2),
                        self.rng.uniform(0.08, 0.20, n), self.rng.uniform(0.35, 0.80, n),
                        KIND_SPARK, drag=1.5, gravity=0.0, swirl=6.0)
        for e in alive:
            e.hp = max(0.0, e.hp - 55.0)
            e.hit_flash = 1.0
            e.knockback -= np.array([0.0, 0.0, 1.2], dtype=np.float32)
            self._burst('TELEKINESIS', e.pos, np.array([0.0, 0.3, 1.0], dtype=np.float32), 1.0, scale=1.6)
            if e.hp <= 0.0:
                self._defeat(e, 'TELEKINESIS', award=False)
        self.events.append(('SPECIAL', 'TELEKINESIS'))
        return 'TELEKINESIS'

    def _step_projectiles(self, dt, aspect):
        alive = []
        for proj in self.projectiles:
            prev = proj.pos.copy()
            proj.life -= dt
            target = self._nearest_enemy(proj.pos) if self.enemy_enabled else None
            if target is not None:
                to_enemy = target.pos - proj.pos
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
