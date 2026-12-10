"""Gesture controller for Elemental AR. Camera coordinates are mirrored normalized image coordinates."""
from dataclasses import dataclass, field
from itertools import permutations
from math import exp

import numpy as np


def hand_features(points, aspect):
    p = np.asarray(points)
    if p.shape != (21, 2) or not np.isfinite(p).all():
        return None
    metric = p * [aspect, 1]
    length = np.linalg.norm
    palm_w = length(metric[5] - metric[17])
    if palm_w < .015:
        return None
    ratio = length(metric[4] - metric[8]) / palm_w
    extended = True
    straight = []
    margins = []   # positive when the finger is straight, negative when it is folded
    for base, joint, tip in [(2, 3, 4), (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]:
        a, b = metric[joint] - metric[base], metric[tip] - metric[joint]
        denom = length(a) * length(b)
        align = float(np.dot(a, b) / denom) if denom > 1e-9 else 0.0
        aligned = align > .55
        straight.append(aligned)
        extended &= aligned
        margins.append((align - .55) / .45)

    # Palm center in normalized image coordinates (stable anchor for elemental effects)
    palm_center = p[[0, 5, 9, 13, 17]].mean(axis=0)

    # Peace sign: index & middle raised and straight; ring & pinky curled
    raised = all(straight[i] and metric[tip, 1] < metric[joint, 1] - .10 * palm_w
                 for i, joint, tip in ((1, 6, 8), (2, 10, 12)))
    curled_rp = all(not straight[i] or length(metric[tip] - metric[0]) < length(metric[joint] - metric[0])
                    for i, joint, tip in ((3, 14, 16), (4, 18, 20)))
    tips = (p[8] + p[12]) / 2 if raised and curled_rp else None

    # Closed fist: all four non-thumb fingers curled close to the wrist/palm
    curled_all = all(
        (not straight[i] and length(metric[tip] - metric[0]) < length(metric[joint] - metric[0]) * 1.25)
        or length(metric[tip] - metric[0]) < length(metric[base] - metric[0]) * 1.25
        for i, base, joint, tip in ((1, 5, 6, 8), (2, 9, 10, 12), (3, 13, 14, 16), (4, 17, 18, 20))
    )
    palm_len = length(metric[9] - metric[0])
    real_fist = curled_all and not extended and tips is None and palm_len > .35 * palm_w
    open_release = sum(straight[1:]) >= 2 and not real_fist

    # Pose confidence: how clearly the geometry supports each pose, so the controller can ignore
    # ambiguous frames instead of hard-committing to whichever flag happened to win.
    open_conf = float(np.clip(min(margins[1:]), 0.0, 1.0))
    fist_conf = float(np.clip(-max(margins[1:]), 0.0, 1.0))
    # Release clarity looks only at the fingers that are actually extended, so a partially opened
    # fist still fires while a hand hovering on the straightness threshold does not.
    raised_margins = [m for m in margins[1:] if m > 0.0]
    release_conf = float(np.clip(min(raised_margins), 0.0, 1.0)) if raised_margins else 0.0
    peace_parts = []
    for i, joint, tip in ((1, 6, 8), (2, 10, 12)):
        rise = (metric[joint, 1] - .10 * palm_w - metric[tip, 1]) / (.10 * palm_w)
        peace_parts.append(min(rise, margins[i] * 2.0))
    for i, joint, tip in ((3, 14, 16), (4, 18, 20)):
        curl = (length(metric[joint] - metric[0]) - length(metric[tip] - metric[0])) / palm_w
        if not straight[i]:
            curl = max(curl, .30)   # a folded finger belongs to the peace sign
        peace_parts.append(curl / .30)
    peace_conf = float(np.clip(min(peace_parts), 0.0, 1.0))

    # Aim direction: wrist -> middle knuckle (where the fingers point), image coordinates
    aim = p[9] - p[0]
    n = float(np.linalg.norm(aim * [aspect, 1]))
    aim = aim / max(1e-5, float(np.linalg.norm(aim))) if n > 1e-5 else np.array([0.0, -1.0])

    return (metric[0], (p[4] + p[8]) / 2, ratio, extended, tips, palm_center, real_fist, aim, palm_w,
            open_release, open_conf, fist_conf, peace_conf, release_conf)


@dataclass
class Track:
    wrist: np.ndarray
    point: np.ndarray
    born: float
    palm: np.ndarray = None
    velocity: np.ndarray = None
    side: str | None = None
    pinched: bool = False
    pose_since: float | None = None
    energy_point: np.ndarray | None = None
    open_palm: bool = False
    fist: bool = False
    peace: bool = False
    pose: str = 'NEUTRAL'
    charge: float = 0.0
    release_since: float | None = None
    cast_origin: np.ndarray | None = None
    last_swipe: float = -10.0
    last_peace: float = -10.0
    last_fist: float = -10.0
    fist_charge: float = 0.0
    proximity: float = 1.0
    pose_conf: float = 0.0
    ambiguous: bool = False
    history: list = field(default_factory=list)
    palm_history: list = field(default_factory=list)

    def __post_init__(self):
        if self.palm is None:
            self.palm = self.point.copy()
        if self.velocity is None:
            self.velocity = np.zeros(2, dtype=float)


class Controller:
    timeout = .25
    peace_hold = .18
    peace_cooldown = .90
    swipe_cooldown = .40
    release_window = .55     # fist -> open hand within this time fires a release blast
    release_charge = .16
    pose_margin = .25        # minimum pose confidence before a gesture may commit or fire

    def __init__(self, enter=.25, release=.40):
        self.enter, self.release = enter, release
        self.reset()

    def reset(self):
        self.center = np.array([.5, .5])
        self.scale = 1.
        self.yaw = self.pitch = 0.
        self.intensity = 1.0
        self.spread_active = False
        self.last = float('-inf')
        self.clear('IDLE')

    def clear(self, state):
        self.state = state
        self.tracks = {}
        self.active = ()
        self.casts = []
        self.swipes = []
        self.switch_events = 0
        self.switch_sides = []
        self.palm_since = None
        self.palm_fired = False
        self.spread_active = False

    def move(self, center):
        self.center = np.clip(center, .06, .94)

    def zoom(self, scale):
        self.scale = float(np.clip(scale, .5, 2.5))

    def expire(self, now):
        if self.tracks and now - self.last > self.timeout:
            self.clear('LOST')

    def _check_blast(self, track, stamp, aspect, palm_raw, aim, palm_w, open_release, release_conf):
        """Require fist -> open hand release so moving hands or fusing never blasts randomly."""
        if track.peace or track.pinched or stamp - track.last_swipe < self.swipe_cooldown:
            return None
        if (open_release and release_conf >= self.pose_margin
                and stamp - track.last_fist <= self.release_window
                and track.fist_charge >= self.release_charge):
            return tuple(track.palm), (0.0, 0.0), 2.2, max(.65, track.fist_charge), track.side
        return None

    def update(self, hands, stamp, aspect):
        self.casts = []
        self.swipes = []
        self.switch_events = 0
        self.switch_sides = []
        if stamp <= self.last:
            return
        prev_last = self.last
        self.expire(stamp)
        dt = max(1e-3, min(.15, stamp - prev_last)) if prev_last > float('-inf') else .033
        alpha = 1 - exp(-dt / .045)
        vel_alpha = 1 - exp(-dt / .055)
        prox_alpha = 1 - exp(-dt / .12)
        self.last = stamp
        features = [f for p in hands if (f := hand_features(p, aspect)) is not None][:2]
        if not features:
            self.clear('LOST' if self.tracks or self.state == 'LOST' else 'IDLE')
            return

        # Pick the least total wrist travel. Reject ambiguous assignments at crossings.
        old = self.tracks
        pairs = []
        n = min(len(old), len(features))
        if n:
            for ids in permutations(sorted(old), n):
                for indices in permutations(range(len(features)), n):
                    mapping = tuple(sorted(zip(indices, ids)))
                    cost = sum(np.linalg.norm(features[i][0] - old[k].wrist) for i, k in mapping)
                    pairs.append((cost, mapping))
        options = sorted(set(pairs))
        matched = {}
        # A lone hand may move far between frames during a fast swipe; keep its identity.
        limit = .60 if len(old) == 1 and len(features) == 1 else .36
        if options and (len(options) == 1 or options[1][0] - options[0][0] > .035):
            matched = {i: k for i, k in options[0][1]
                       if np.linalg.norm(features[i][0] - old[k].wrist) < limit}

        self.tracks = {}
        for i, (wrist, point, ratio, extended, tips, palm_center, fist, aim, palm_w, open_release,
                open_conf, fist_conf, peace_conf, release_conf) in enumerate(features):
            key = matched.get(i, max(old, default=-1) + 1 + i)
            is_new = key not in old
            track = old.get(key) or Track(wrist, point, stamp, palm=palm_center.copy())
            prev_palm = track.palm.copy()
            track.wrist = wrist
            track.point = track.point + alpha * (point - track.point)
            track.palm = palm_center.copy() if is_new else track.palm + alpha * (palm_center - track.palm)
            track.history.append((stamp, palm_center.copy()))
            track.history = [h for h in track.history if stamp - h[0] <= .25]
            track.palm_history.append((stamp, float(palm_w)))
            track.palm_history = [h for h in track.palm_history if stamp - h[0] <= .22]

            if is_new:
                track.velocity = np.zeros(2, dtype=float)
            else:
                inst_vel = (track.palm - prev_palm) / dt
                track.velocity = track.velocity + vel_alpha * (inst_vel - track.velocity)

            target_prox = float(np.clip((palm_w - 0.025) / 0.105, 0.35, 1.15))
            track.proximity = target_prox if is_new else track.proximity + prox_alpha * (target_prox - track.proximity)

            # A real closed fist never gets hijacked by thumb-index pinch proximity
            track.pinched = (not fist) and (ratio < (self.release if track.pinched else self.enter))
            track.open_palm = extended and not track.pinched
            track.fist = fist
            pinch_conf = float(np.clip(
                (self.enter - ratio) / max(1e-3, self.enter) if track.pinched
                else (ratio - self.release) / .4, 0.0, 1.0))

            # Peace sign hold switches this hand's element; also keeps the legacy cast trigger
            if tips is None or track.pinched:
                track.pose_since = None
                track.peace = False
                if track.energy_point is not None and track.release_since is None:
                    track.release_since = stamp
                    track.cast_origin = track.energy_point
                track.energy_point = None
                if track.release_since is not None and stamp - track.release_since >= .07:
                    self.casts.append(tuple(track.cast_origin))
                    track.release_since = None
            else:
                track.release_since = None
                if track.pose_since is None:
                    track.pose_since = stamp
                elif stamp - track.pose_since >= .12:
                    track.energy_point = tips if track.energy_point is None else track.energy_point + alpha * (tips - track.energy_point)
                if stamp - track.pose_since >= self.peace_hold:
                    # Only a clearly read peace sign may switch elements; ambiguous frames hold off.
                    track.peace = peace_conf >= self.pose_margin
                    if track.peace and stamp - track.last_peace >= self.peace_cooldown:
                        self.switch_events += 1
                        self.switch_sides.append(track.side or ('L' if track.palm[0] < .5 else 'R'))
                        track.last_peace = stamp

            # Commit a pose only when the geometry clearly supports it. A low-confidence frame keeps
            # the previous pose so the CV does not have to guess between near-tied gestures.
            if track.peace:
                raw_pose, raw_conf = 'PEACE', peace_conf
            elif track.pinched:
                raw_pose, raw_conf = 'PINCH', pinch_conf
            elif track.fist:
                raw_pose, raw_conf = 'FIST', fist_conf
            elif track.open_palm:
                raw_pose, raw_conf = 'OPEN_PALM', open_conf
            else:
                raw_pose, raw_conf = 'NEUTRAL', 1.0
            track.ambiguous = raw_pose != track.pose and raw_conf < self.pose_margin
            if not track.ambiguous:
                track.pose = raw_pose
                track.pose_conf = raw_conf

            # Charge builds quickly while the fist is held
            if track.fist:
                track.charge = min(1.0, track.charge + dt * 1.6)
                track.last_fist = stamp
                track.fist_charge = max(track.fist_charge, track.charge)
            else:
                if track.open_palm or track.pinched:
                    track.charge = max(0.25, track.charge - dt * 0.45)
                else:
                    track.charge = max(0.0, track.charge - dt * 0.9)
                if stamp - track.last_fist > self.release_window:
                    track.fist_charge = 0.0

            if not is_new and stamp - track.born >= .06:
                blast = self._check_blast(track, stamp, aspect, palm_center, aim, palm_w, open_release,
                                          release_conf)
                if blast is not None:
                    self.swipes.append(blast)
                    track.last_swipe = stamp
                    track.history = [(stamp, palm_center.copy())]
                    track.palm_history = [(stamp, float(palm_w))]
                    track.charge = max(0.15, track.charge * 0.35)
                    track.fist_charge = 0.0
                    track.last_fist = -10.0

            self.tracks[key] = track

        self._assign_sides()

        # Two-hand spread intensity
        track_list = list(self.tracks.values())
        if len(track_list) == 2:
            d = float(np.linalg.norm((track_list[0].palm - track_list[1].palm) * [aspect, 1.0]))
            target_intensity = float(np.clip(0.65 + d * 2.1, 0.7, 2.35))
            self.intensity += alpha * (target_intensity - self.intensity)
            self.spread_active = d > 0.28
        else:
            self.intensity += alpha * (1.0 - self.intensity)
            self.spread_active = False

        # Preserve pinch-drag, two-hand pinch-scale, and open-palm reset semantics
        ids = tuple(sorted(k for k, t in self.tracks.items() if t.pinched and stamp - t.born >= .055))
        if ids:
            self.palm_since = None
            self.palm_fired = False
            if len(ids) == 2:
                a, b = (self.tracks[k].point for k in ids)
                distance = np.linalg.norm((a - b) * [aspect, 1])
                if ids != self.active:
                    if distance < .06:
                        self.active = ()
                        self.state = 'HOVER'
                        return
                    self.baseline = distance
                    self.start_scale = self.scale
                self.zoom(self.start_scale * distance / self.baseline)
                self.state = 'SCALING'
            else:
                point = self.tracks[ids[0]].point
                if ids != self.active:
                    self.offset = self.center - point
                self.move(point + self.offset)
                self.state = 'GRABBED'
        else:
            self.state = 'HOVER'
            palm = len(features) == 1 and features[0][3] and not next(iter(self.tracks.values())).pinched
            if not palm or not matched:
                self.palm_since = None
                self.palm_fired = False
            if palm:
                if self.palm_since is None:
                    self.palm_since = stamp
                if not self.palm_fired and stamp - self.palm_since >= .30:
                    self.move([.5, .5])
                    self.zoom(1.)
                    self.yaw = self.pitch = 0.
                    self.palm_fired = True
        self.active = ids

    def _assign_sides(self):
        """Give each new hand a stable 'L' or 'R' identity (mirrored view: screen left = your left)."""
        fresh = sorted((k for k, t in self.tracks.items() if t.side is None),
                       key=lambda k: self.tracks[k].palm[0])
        if not fresh:
            return
        taken = {t.side for t in self.tracks.values() if t.side}
        free = [s for s in ('L', 'R') if s not in taken]
        if len(fresh) >= 2 and len(free) == 2:
            self.tracks[fresh[0]].side = 'L'
            self.tracks[fresh[1]].side = 'R'
            return
        for k in fresh:
            guess = 'L' if self.tracks[k].palm[0] < .5 else 'R'
            if len(free) == 1:
                side = free.pop()
            elif guess in free:
                side = guess
                free.remove(guess)
            else:
                side = guess
            self.tracks[k].side = side
