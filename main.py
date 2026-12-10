"""ELEMENTAL AR — Real-time interactive element bending over a live OpenCV webcam feed."""
import argparse
from time import monotonic

import numpy as np
import pygame as pg

from audio import SoundFX
from camera import Camera, Observation
from elements import (COMBO_PRESETS, ELEMENT_INFO, ELEMENTS, ElementalSystem, has_telekinesis,
                      world_to_uv)
from gestures import Controller
from rendering import GPU, Software, geometry

COMBO_KEYS = (pg.K_5, pg.K_6, pg.K_7, pg.K_8, pg.K_9, pg.K_0)
BG_MODES = ('Camera', 'Magical', 'Void')
MAGIC_CACHE = {}
MAGIC_FRAME = {}
MAGIC_INTERVAL = 1 / 24  # repaint the drifting motes at 24 Hz instead of every frame
HURT_FLASH = {}
GAME_OVER_DIM = {}

PALE = (212, 226, 236)
DIM = (140, 162, 178)
AMBER = (248, 196, 108)


def open_window(meshes, max_particles, software, fullscreen, size):
    flags = pg.FULLSCREEN if fullscreen else pg.RESIZABLE
    if fullscreen:
        size = pg.display.get_desktop_sizes()[0]
    if not software:
        try:
            pg.display.gl_set_attribute(pg.GL_CONTEXT_MAJOR_VERSION, 3)
            pg.display.gl_set_attribute(pg.GL_CONTEXT_MINOR_VERSION, 3)
            pg.display.gl_set_attribute(pg.GL_CONTEXT_PROFILE_MASK, pg.GL_CONTEXT_PROFILE_CORE)
            pg.display.gl_set_attribute(pg.GL_DEPTH_SIZE, 24)
            pg.display.set_mode(size, flags | pg.OPENGL | pg.DOUBLEBUF)
            return GPU(meshes, max_particles)
        except Exception as exc:
            print(f'OpenGL unavailable ({exc}). Using CPU projection.', flush=True)
            pg.display.quit()
            pg.display.init()
    pg.display.set_mode(size, flags)
    return Software(meshes, max_particles)


def mythic_backdrop(size, time_sec):
    """Procedurally painted starlit arcane backdrop with drifting motes, at half window resolution."""
    w = max(320, size[0] // 2)
    h = max(200, size[1] // 2)
    key = (w, h)
    base = MAGIC_CACHE.get(key)
    if base is None:
        yy, xx = np.mgrid[0:h, 0:w]
        u = xx / max(1, w - 1)
        v = yy / max(1, h - 1)
        # Deep astral gradient with violet and teal nebula bloom
        r = 10.0 + 26.0 * v + 34.0 * np.exp(-(((u - 0.50) ** 2) * 7.0 + ((v - 0.35) ** 2) * 12.0))
        g = 8.0 + 16.0 * v + 20.0 * np.exp(-(((u - 0.42) ** 2) * 9.0 + ((v - 0.62) ** 2) * 10.0))
        b = 36.0 + 62.0 * v + 50.0 * np.exp(-(((u - 0.62) ** 2) * 6.0 + ((v - 0.45) ** 2) * 9.0))
        band = np.exp(-((v - (0.56 + 0.10 * np.sin(u * 5.5))) ** 2) * 90.0)
        r += 46.0 * band
        g += 8.0 * band
        b += 78.0 * band
        rgb = np.stack((r, g, b), axis=-1)
        rng = np.random.default_rng(11)
        n_star = max(70, (w * h) // 2200)
        sx = rng.integers(0, w, n_star)
        sy = rng.integers(0, h, n_star)
        bright = rng.uniform(110.0, 255.0, n_star)
        for i in range(n_star):
            rgb[sy[i], sx[i]] += bright[i] * np.array([0.80, 0.86, 1.0])
        base = pg.surfarray.make_surface(np.transpose(np.clip(rgb, 0, 255).astype(np.uint8), (1, 0, 2)))
        MAGIC_CACHE[key] = base
    # Reuse one surface per size so the renderer can skip re-uploading it, and only repaint motes
    # a few times a second instead of redrawing the whole starfield every frame.
    state = MAGIC_FRAME.get(key)
    if state is None:
        state = MAGIC_FRAME[key] = [pg.Surface((w, h)), -1.0]
    surf, stamp = state
    if time_sec - stamp < MAGIC_INTERVAL:
        return surf
    state[1] = time_sec
    surf.blit(base, (0, 0))
    t = time_sec
    for i in range(26):
        px = int((0.5 + 0.44 * np.sin(t * 0.21 + i * 2.37)) * w)
        py = int((0.5 + 0.40 * np.sin(t * 0.17 + i * 1.71)) * h)
        col = (150 + (i * 13) % 90, 190, 255)
        pg.draw.circle(surf, col, (px, py), 1 + (i % 3))
    return surf


def vitality_panel(face, hp_frac, down):
    w, h = 196, 38
    surf = pg.Surface((w, h), pg.SRCALPHA)
    pg.draw.rect(surf, (6, 12, 22, 180), (0, 0, w, h), border_radius=6)
    down = down or hp_frac <= 0.0
    words = 'SYSTEM DOWN' if down else 'VITALITY'
    color = (255, 120, 120) if down else PALE
    surf.blit(face.render(words, True, color), (12, 4))
    bar = pg.Rect(12, 26, w - 24, 6)
    pg.draw.rect(surf, (40, 50, 64), bar, border_radius=3)
    frac = max(0.0, min(1.0, hp_frac))
    if frac > 0.0:
        col = (110, 230, 150) if frac > 0.5 else (250, 200, 90) if frac > 0.25 else (255, 92, 100)
        pg.draw.rect(surf, col, (bar.x, bar.y, max(2, int(bar.width * frac)), bar.height), border_radius=3)
    return surf


def special_panel(face, charge, ready):
    w, h = 196, 32
    surf = pg.Surface((w, h), pg.SRCALPHA)
    pg.draw.rect(surf, (6, 12, 22, 180), (0, 0, w, h), border_radius=6)
    words = 'SPECIAL READY' if ready else 'SPECIAL'
    color = (226, 206, 255) if ready else DIM
    surf.blit(face.render(words, True, color), (12, 4))
    bar = pg.Rect(12, 22, w - 24, 5)
    pg.draw.rect(surf, (40, 50, 64), bar, border_radius=2)
    frac = max(0.0, min(1.0, charge))
    if frac > 0.0:
        col = (196, 156, 255) if ready else (120, 104, 190)
        pg.draw.rect(surf, col, (bar.x, bar.y, max(2, int(bar.width * frac)), bar.height), border_radius=2)
    return surf


def hand_ring(color, tight=False):
    surf = pg.Surface((37, 37), pg.SRCALPHA)
    c = (18, 18)
    r = 10 if tight else 15
    pg.draw.circle(surf, (4, 10, 18, 170), c, r + 2, 4)
    pg.draw.circle(surf, (*color, 215), c, r, 2)
    pg.draw.circle(surf, (*color, 240), c, 3)
    return surf


def enemy_reticle(hp_frac, radius_px, flashed):
    rad = max(16, min(90, int(radius_px)))
    bar_w = max(54, min(100, rad * 2 + 12))
    w = max(bar_w + 16, rad * 2 + 24)
    h = rad * 2 + 34
    cx, cy = w // 2, h - rad - 10
    surf = pg.Surface((w, h), pg.SRCALPHA)
    ring_col = (255, 224, 150, 210) if flashed else (255, 76, 102, 165)
    # Minimal corner arcs / ticks around the floating 3D target
    pg.draw.circle(surf, ring_col, (cx, cy), rad, 1)
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        p0 = (cx + dx * (rad - 5), cy + dy * (rad - 5))
        p1 = (cx + dx * (rad + 5), cy + dy * (rad + 5))
        pg.draw.line(surf, ring_col, p0, p1, 2)
    # Thin HP bar centered above the reticle
    bx = (w - bar_w) // 2
    by = cy - rad - 14
    pg.draw.rect(surf, (10, 14, 22, 190), (bx - 1, by - 1, bar_w + 2, 7), border_radius=3)
    fill_w = max(0, int(round(bar_w * max(0.0, min(1.0, hp_frac)))))
    if fill_w > 0:
        fill_col = (255, 220, 140, 235) if flashed else (255, 72, 104, 235)
        pg.draw.rect(surf, fill_col, (bx, by, fill_w, 5), border_radius=2)
    return surf, (cx, cy)


def run(args):
    pg.display.init()
    pg.font.init()
    max_particles = 1500 if args.low else 3200
    meshes = geometry(12 if args.low else 20)
    controller = Controller(args.pinch_enter, args.pinch_release)
    sfx = SoundFX(enabled=not args.mute)

    clock = pg.time.Clock()
    font = pg.font.SysFont('consolas', 16)
    title = pg.font.SysFont('segoeui', 34, bold=True)
    over_font = pg.font.SysFont('segoeui', 64, bold=True)
    camera = None
    renderer = None
    fullscreen = False
    window_size = (1120, 700)
    show_preview = True
    bg_index = 0
    hurt_until = 0.0
    labels = {}
    rings = {
        elem: (hand_ring(ELEMENT_INFO[elem][1], False), hand_ring(ELEMENT_INFO[elem][1], True))
        for elem in ELEMENTS
    }
    camera_surface = None
    preview_rgb = None
    preview_stamp = None
    mouse_uv = [0.5, 0.55]
    mouse_down = 0
    mouse_drag_start = None
    banner_text = ''
    banner_color = AMBER
    banner_until = 0.0
    fps_smooth = 60.0
    special_hold = 0.0
    last = monotonic()
    running = True

    try:
        renderer = open_window(meshes, max_particles, args.cpu, False, window_size)
        # The CPU projection path costs real time per particle, so give it a much smaller budget.
        cpu_mode = isinstance(renderer, Software)
        if cpu_mode:
            max_particles = 700 if args.low else 1200
        # One monster at a time; each kill starts the shrinking countdown to the next one.
        system = ElementalSystem(max_particles=max_particles, enemies=1)
        system.enemy_attacks = not getattr(args, 'no_attack', False)
        quality_floor = 0.3 if cpu_mode else 0.45
        pg.display.set_caption('ELEMENTAL AR | Interactive Element Bending')
        if not args.mouse:
            camera = Camera(args.camera, args.confidence)
            camera.start()

        while running:
            now = monotonic()
            dt, last = min(0.06, now - last), now
            w, h = pg.display.get_window_size()
            if min(w, h) < 1:
                pg.event.pump()
                clock.tick(15)
                continue
            size = (w, h)
            obs = camera.latest if camera else Observation('Mouse mode')
            fresh = bool(obs.stamp and now - obs.stamp <= controller.timeout)

            if obs.status.startswith('Camera unavailable'):
                camera_surface = None
                preview_rgb = None
            elif obs.preview is not None and preview_stamp != obs.stamp:
                preview_rgb = obs.preview
                camera_surface = pg.image.frombuffer(preview_rgb, preview_rgb.shape[1::-1], 'RGB')
                preview_stamp = obs.stamp

            view = pg.Rect((0, 0), size)
            background = None
            bg_stamp = None
            if show_preview:
                if bg_index == 0 and camera_surface is not None:
                    background = camera_surface
                    bg_stamp = preview_stamp
                    view = background.get_rect().fit(view)
                elif bg_index == 1:
                    background = mythic_backdrop(size, system.time)
                    bg_stamp = int(system.time / MAGIC_INTERVAL)
                # bg_index == 2 (Void) leaves only the elements and the target on a dark field

            aspect = view.width / max(1, view.height)

            if fresh:
                controller.update(obs.hands, obs.stamp, obs.aspect)
            controller.expire(now)

            # Peace sign switches the element of the hand making it
            switched = False
            for side in controller.switch_sides:
                switched |= system.next_element(1, side)
            if switched:
                sfx.play('SWITCH')

            # Swipe or fist-release -> blast. While fused, either hand launches the giant form.
            if not system.game_over:
                for origin_uv, dir_uv, speed, charge, side in controller.swipes:
                    elem = system.launch_merged(dir_uv, speed, aspect)
                    if elem is None:
                        elem = system.launch(origin_uv, dir_uv, speed, charge, aspect, side=side)
                    sfx.play_blast(elem)

            # SPECIAL: hold both fists (or press Q) once the meter is full.
            dual_fist = fresh and len(controller.tracks) >= 2 and all(
                t.pose == 'FIST' for t in controller.tracks.values())
            special_hold = special_hold + dt if dual_fist else 0.0
            if not system.game_over and system.special_ready and special_hold >= 0.45:
                special_hold = 0.0
                if system.trigger_special():
                    sfx.play('COMBO')
                    banner_text, banner_color, banner_until = ('SINGULARITY!',
                                                               ELEMENT_INFO['TELEKINESIS'][1], now + 1.0)

            for event in pg.event.get():
                if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                    running = False
                elif event.type == pg.KEYDOWN:
                    if event.key == pg.K_f:
                        if not fullscreen:
                            window_size = size
                        fullscreen = not fullscreen
                        renderer.close()
                        renderer = None
                        renderer = open_window(meshes, max_particles, args.cpu, fullscreen, window_size)
                        pg.display.set_caption('ELEMENTAL AR | Interactive Element Bending')
                        size = pg.display.get_window_size()
                    elif event.key == pg.K_r:
                        controller.reset()
                        system.clear()
                    elif event.key == pg.K_p:
                        show_preview = not show_preview
                    elif event.key == pg.K_b:
                        bg_index = (bg_index + 1) % len(BG_MODES)
                    elif event.key == pg.K_m:
                        sfx.toggle_mute()
                    elif event.key == pg.K_e:
                        system.enemy_enabled = not system.enemy_enabled
                    elif event.key == pg.K_a:
                        system.enemy_attacks = not system.enemy_attacks
                        system.enemy_shots = []
                        banner_text = 'MONSTERS PASSIVE' if not system.enemy_attacks else 'MONSTERS ATTACKING'
                        banner_color = PALE if not system.enemy_attacks else AMBER
                        banner_until = now + 1.4
                    elif event.key == pg.K_SPACE and not system.game_over:
                        elem = system.launch_merged((0.0, 0.0), 2.4, aspect)
                        if elem is not None:
                            sfx.play_blast(elem)
                        elif fresh and controller.tracks:
                            for tr in controller.tracks.values():
                                elem = system.launch(tuple(tr.palm), (0.0, 0.0), 2.4, max(0.7, tr.charge),
                                                     aspect, side=tr.side)
                                sfx.play_blast(elem)
                        else:
                            elem = system.fallback_element()
                            mega = elem not in ELEMENTS
                            system.launch(mouse_uv, (0.0, 0.0), 2.4, 0.85, aspect, element=elem,
                                          radius=0.32 + 0.28 * controller.intensity if mega else None)
                            sfx.play_blast(elem)
                    elif event.key == pg.K_q and not system.game_over:
                        if system.trigger_special():
                            sfx.play('COMBO')
                    elif event.key in (pg.K_LEFT, pg.K_RIGHT, pg.K_TAB):
                        side = {pg.K_LEFT: 'L', pg.K_RIGHT: 'R'}.get(event.key)
                        if system.next_element(1, side):
                            sfx.play('SWITCH')
                    elif pg.K_1 <= event.key <= pg.K_4:
                        if system.set_element(event.key - pg.K_1):
                            sfx.play('SWITCH')
                    elif event.key in COMBO_KEYS:
                        if system.set_pair(*COMBO_PRESETS[COMBO_KEYS.index(event.key)]):
                            sfx.play('SWITCH')
                elif event.type == pg.MOUSEBUTTONDOWN:
                    if event.button in (1, 3):
                        mouse_down = event.button
                        mouse_drag_start = event.pos
                elif event.type == pg.MOUSEMOTION:
                    u = max(0.02, min(0.98, (event.pos[0] - view.left) / max(1, view.width)))
                    v = max(0.02, min(0.98, (event.pos[1] - view.top) / max(1, view.height)))
                    mouse_uv = [u, v]
                elif event.type == pg.MOUSEBUTTONUP and event.button == mouse_down:
                    if mouse_down == 1 and mouse_drag_start is not None and not system.game_over:
                        dx = (event.pos[0] - mouse_drag_start[0]) / max(1, view.width)
                        dy = (event.pos[1] - mouse_drag_start[1]) / max(1, view.height)
                        direction = (dx, dy) if (dx * dx + dy * dy) ** 0.5 > 0.04 else (0.0, -1.0)
                        elem = system.fallback_element()
                        mega = elem not in ELEMENTS
                        system.launch(mouse_uv, direction, 2.2, 0.85, aspect, element=elem,
                                      radius=0.25 + 0.3 * controller.intensity if mega else None)
                        sfx.play_blast(elem)
                    mouse_down = 0
                    mouse_drag_start = None
                elif event.type == pg.MOUSEWHEEL:
                    controller.intensity = float(max(0.6, min(2.3, controller.intensity + event.y * 0.14)))

            if not running:
                break

            # Adaptive particle quality to protect 60 FPS target
            cur_fps = clock.get_fps()
            if cur_fps > 1.0:
                fps_smooth += 0.06 * (cur_fps - fps_smooth)
                if fps_smooth < 42.0:
                    system.quality = max(quality_floor, system.quality - dt * 0.35)
                elif fps_smooth > 54.0:
                    system.quality = min(1.0, system.quality + dt * 0.15)

            use_mouse = (camera is None) or (obs.status.startswith('Camera unavailable'))
            fallback_pos = mouse_uv if use_mouse else None
            fallback_pose = 'FIST' if mouse_down == 3 else 'OPEN_PALM'
            active_tracks = controller.tracks if fresh else {}

            system.step(dt, active_tracks, aspect, intensity=controller.intensity,
                        fallback_pos=fallback_pos, fallback_pose=fallback_pose)
            for kind, name in system.events:
                if kind in ('COMBO', 'HIT', 'DEFEAT', 'RESIST', 'ALERT'):
                    sfx.play(kind)
                elif kind == 'WAVE':
                    sfx.play('ALERT')
                elif kind in ('GRAB', 'SPAWN'):
                    sfx.play('SWITCH')
                elif kind == 'SLAM':
                    sfx.play('HIT')
                elif kind == 'ENEMY_CHARGE':
                    sfx.play('ALERT')
                elif kind == 'PLAYER_HIT':
                    hurt_until = now + 0.35
                    sfx.play('HIT')
                elif kind == 'GAME_OVER':
                    hurt_until = now + 1.2
                    sfx.play('DEFEAT')
                elif kind == 'SPECIAL':
                    sfx.play('COMBO')
                    banner_text, banner_color, banner_until = ('SINGULARITY!',
                                                               ELEMENT_INFO['TELEKINESIS'][1], now + 1.2)
                if kind == 'WAVE':
                    banner_text, banner_color, banner_until = (f'WAVE {name}  |  {len(system.enemies)} MONSTERS',
                                                               (196, 156, 255), now + 1.3)
                elif kind == 'SPAWN':
                    banner_text, banner_color, banner_until = (f'{name} INCOMING',
                                                               ELEMENT_INFO['TELEKINESIS'][1], now + 0.8)
                elif kind == 'GRAB':
                    banner_text, banner_color, banner_until = ('TELEKINETIC GRAB  |  Release to slam',
                                                               ELEMENT_INFO['TELEKINESIS'][1], now + 1.0)
                elif kind == 'SLAM':
                    banner_text, banner_color, banner_until = 'SLAM!', ELEMENT_INFO['TELEKINESIS'][1], now + 0.7
                elif kind == 'DEFEAT':
                    banner_text, banner_color, banner_until = 'MONSTER SHATTERED!', (255, 110, 130), now + 0.85
                elif kind == 'HIT':
                    banner_text, banner_color, banner_until = 'DIRECT HIT!', AMBER, now + 0.55
                elif kind == 'RESIST':
                    weak = name if name in ELEMENT_INFO else system.enemy.weakness
                    banner_text, banner_color, banner_until = f'RESISTED  |  STRIKE WITH {weak}', ELEMENT_INFO[weak][1], now + 0.8
                elif kind == 'ENEMY_CHARGE' and now >= banner_until:
                    banner_text, banner_color, banner_until = 'INCOMING ATTACK!', (255, 110, 130), now + 0.7
                elif kind == 'BLOCK':
                    banner_text, banner_color, banner_until = 'SHOT BLOCKED!', AMBER, now + 0.5
                elif kind == 'GAME_OVER':
                    banner_text, banner_color, banner_until = 'VITALITY LOST  |  GAME OVER', (255, 92, 100), now + 2.4
                elif kind == 'COMBO':
                    banner_text, banner_color, banner_until = f'{name} FUSED!', ELEMENT_INFO[name][1], now + 0.75
                elif kind == 'BLAST' and now >= banner_until:
                    banner_text, banner_color, banner_until = f'{name} BLAST!', ELEMENT_INFO[name][1], now + 0.55
            particles = system.pack_particles()
            renderer.scene(particles, system.meshes, size, background, view, time_sec=system.time,
                           bg_stamp=bg_stamp)

            if now < hurt_until:
                alpha = int(140 * max(0.0, (hurt_until - now) / 0.9)) // 20 * 20
                fkey = (size, alpha)
                flash = HURT_FLASH.get(fkey)
                if flash is None:
                    if len(HURT_FLASH) > 16:
                        HURT_FLASH.clear()
                    flash = HURT_FLASH[fkey] = pg.Surface(size, pg.SRCALPHA)
                    flash.fill((196, 28, 44, alpha))
                renderer.panel('hurt', flash, (0, 0), size)

            if system.enemy_enabled:
                for idx, foe in enumerate(system.enemies):
                    if not foe.alive:
                        continue
                    proj_e = world_to_uv(foe.pos, aspect, foe.radius)
                    if proj_e is None:
                        continue
                    eu, ev, er_norm = proj_e
                    if not (-0.2 < eu < 1.2 and -0.2 < ev < 1.2):
                        continue
                    er_px = max(14, min(80, int(er_norm * view.height * 0.52)))
                    hp_pct = int(round(100 * foe.hp / foe.max_hp))
                    flashed = foe.hit_flash > 0.25
                    ekey = (hp_pct, er_px // 4, flashed)
                    slot = f'enemy_hud{idx}'
                    if labels.get(slot, (None,))[0] != ekey:
                        labels[slot] = ekey, enemy_reticle(hp_pct / 100.0, er_px, flashed)
                    esurf, (ecx, ecy) = labels[slot][1]
                    ex = view.x + round(eu * view.width) - ecx
                    ey = view.y + round(ev * view.height) - ecy
                    renderer.panel(slot, esurf, (ex, ey), size)
                    weak = foe.weakness
                    wtext = f'WEAK TO {weak}'
                    wslot = f'weak{idx}'
                    if labels.get(wslot, (None,))[0] != wtext:
                        labels[wslot] = wtext, font.render(wtext, True, ELEMENT_INFO[weak][1], (4, 10, 18))
                    wsurf = labels[wslot][1]
                    renderer.panel(wslot, wsurf,
                                   (view.x + round(eu * view.width) - wsurf.get_width() // 2,
                                    ey + esurf.get_height() + 8), size)

            if system.enemy_enabled:
                hp_key = (int(round(system.player_hp)), system.game_over)
                if labels.get('vitality', (None,))[0] != hp_key:
                    labels['vitality'] = hp_key, vitality_panel(
                        font, system.player_hp / max(1.0, system.player_max_hp), system.game_over)
                renderer.panel('vitality', labels['vitality'][1], (20, 82), size)
                sp_key = (int(round(system.special_charge)), system.special_ready)
                if labels.get('special', (None,))[0] != sp_key:
                    labels['special'] = sp_key, special_panel(
                        font, system.special_charge / max(1.0, system.max_special), system.special_ready)
                renderer.panel('special', labels['special'][1], (20, 126), size)

            def label(slot, face, words, color, pos, boxed=True):
                key = (words, color)
                if slot not in labels or labels[slot][0] != key:
                    surf = face.render(words, True, color, (4, 10, 18)) if boxed else face.render(words, True, color)
                    labels[slot] = key, surf
                renderer.panel(slot, labels[slot][1], pos, size)

            # Per-hand element tag under each palm, plus a ring while pinching or switching
            if fresh:
                for slot, track in enumerate(controller.tracks.values()):
                    hand_elem = system.hand_element(track.side)
                    px = view.x + round(track.palm[0] * view.width)
                    py = view.y + round(track.palm[1] * view.height)
                    if track.pose in ('PINCH', 'PEACE'):
                        ring_open, ring_tight = rings[hand_elem]
                        pt = track.point if track.pose == 'PINCH' else track.palm
                        ring = ring_tight if track.pose == 'PINCH' else ring_open
                        loc = ring.get_rect(center=(view.x + round(pt[0] * view.width),
                                                    view.y + round(pt[1] * view.height)))
                        renderer.panel(f'hand{slot}', ring, loc.topleft, size)
                    tag = labels.get(f'tag{slot}')
                    tw = tag[1].get_width() if tag else 40
                    label(f'tag{slot}', font, hand_elem, ELEMENT_INFO[hand_elem][1],
                          (px - tw // 2, py + 46), boxed=False)

            fused = system.merge_element if system.merge_locked else None
            left, right = system.hand_element('L'), system.hand_element('R')
            if fused:
                big = fused in ELEMENTS
                title_text = f'MEGA {fused}' if big else fused
                title_color = ELEMENT_INFO[fused][1]
            elif use_mouse and left != right:
                fused_preview = system.fallback_element()
                title_text, title_color = fused_preview, ELEMENT_INFO[fused_preview][1]
            else:
                title_text = left if left == right else f'{left}  +  {right}'
                title_color = ELEMENT_INFO[left][1]
            label('title', title, title_text, title_color, (20, 10))

            if obs.status == 'Tracking':
                if not fresh:
                    status = 'Waiting for camera'
                elif not controller.tracks:
                    status = 'Raise a hand to bend'
                else:
                    poses = ' + '.join(t.pose.replace('_', ' ').title() for t in controller.tracks.values())
                    status = f'{len(controller.tracks)} hand{"s" if len(controller.tracks) > 1 else ""}   ·   {poses}'
                    if fused:
                        status += f'   ·   Fused x{system.merge_size:.1f}'
                    elif system.merge_level > 0.05:
                        status += f'   ·   Fusing {int(system.merge_level * 100)}%'
            else:
                status = obs.status
            if system.enemy_enabled:
                living = sum(1 for e in system.enemies if e.alive)
                status += (f'   ·   Wave {system.wave}   ·   Monsters {living}'
                           f'   ·   KO {system.defeated_total}')
                if system.pending > 0 and not system.game_over:
                    status += f'   ·   Next monster in {system.spawn_timer:.1f}s'
                elif not living and not system.game_over:
                    status += f'   ·   Next monster in {system.wave_timer:.1f}s'
                if not system.enemy_attacks:
                    status += '   ·   PASSIVE'
                if system.grabbed is not None:
                    status += '   ·   TELEKINETIC GRAB'
                elif any(has_telekinesis(system.hand_element(s)) for s in ('L', 'R')):
                    status += '   ·   TK GRAB: point at a monster'
                status += ('   ·   SPECIAL READY' if system.special_ready
                           else f'   ·   Special {int(system.special_charge)}%')
            label('status', font, status, PALE, (20, 56))
            if now < banner_until and banner_text:
                bkey = (banner_text, banner_color)
                if labels.get('banner', (None,))[0] != bkey:
                    labels['banner'] = bkey, title.render(banner_text, True, banner_color, (4, 10, 18))
                bsurf = labels['banner'][1]
                renderer.panel('banner', bsurf, ((size[0] - bsurf.get_width()) // 2, 4), size)

            # Gesture hints only: no key or settings list on screen for visitors.
            bottom_hint = ''
            hint_color = title_color
            if fused:
                info = ELEMENT_INFO[fused]
                recipe = '' if fused in ELEMENTS else f'{info[2]}  |  '
                bottom_hint = f'{recipe}Spread hands to grow it  |  Fist, then open hand, to launch'
                hint_color = info[1]
            elif not use_mouse:
                bottom_hint = ('Fist, then open hand: blast  |  Palms together: fuse  |  '
                               'Hover a Telekinesis hand over a monster to grab, drop it to slam')
                hint_color = ELEMENT_INFO[left][1]
            if bottom_hint:
                # Brighten the element tint so the hint stays readable over the camera feed.
                hint_color = tuple(min(255, int(c * 0.35 + 255 * 0.65)) for c in hint_color)
                label('hint0', font, bottom_hint, hint_color, (20, size[1] - 58))
            perf = f'{renderer.label}  /  {clock.get_fps():.0f} FPS  /  {len(particles)} pts'
            if obs.engine:
                perf += f'  /  {obs.engine}'
            if fresh:
                perf += f'  /  {obs.infer_ms:.0f} ms'
            label('perf', font, perf, DIM, (20, size[1] - 32))

            if system.game_over:
                dim = GAME_OVER_DIM.get(size)
                if dim is None:
                    GAME_OVER_DIM.clear()
                    dim = GAME_OVER_DIM[size] = pg.Surface(size, pg.SRCALPHA)
                    dim.fill((3, 6, 12, 172))
                renderer.panel('over_dim', dim, (0, 0), size)
                okey = system.defeated_total
                if labels.get('over_text', (None,))[0] != okey:
                    head = over_font.render('GAME OVER', True, (255, 108, 128), (6, 8, 16))
                    sub = font.render(f'Sentinels shattered: {okey}', True, PALE, (6, 8, 16))
                    labels['over_text'] = okey, (head, sub)
                head, sub = labels['over_text'][1]
                renderer.panel('over_head', head, ((size[0] - head.get_width()) // 2, size[1] // 2 - 68), size)
                renderer.panel('over_sub', sub, ((size[0] - sub.get_width()) // 2, size[1] // 2 + 14), size)

            pg.display.flip()
            clock.tick(60)
    finally:
        if camera:
            camera.close()
        if renderer:
            renderer.close()
        sfx.close()
        pg.quit()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--mouse', action='store_true', help='Skip camera initialization')
    parser.add_argument('--cpu', action='store_true', help='Use software 3D projection')
    parser.add_argument('--low', action='store_true', help='Lower particle budget and mesh detail')
    parser.add_argument('--mute', action='store_true', help='Disable sound effects')
    parser.add_argument('--no-attack', action='store_true',
                        help='Monsters never charge or fire (toggle live with A)')
    parser.add_argument('--confidence', type=float, default=.55)
    parser.add_argument('--pinch-enter', type=float, default=.25)
    parser.add_argument('--pinch-release', type=float, default=.40)
    args = parser.parse_args()
    if not 0 < args.confidence <= 1 or not 0 < args.pinch_enter < args.pinch_release:
        parser.error('Confidence must be in (0, 1] and 0 < pinch-enter < pinch-release.')
    run(args)
