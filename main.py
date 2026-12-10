"""ELEMENTAL AR — Real-time interactive element bending over a live OpenCV webcam feed."""
import argparse
from time import monotonic

import pygame as pg

from audio import SoundFX
from camera import Camera, Observation
from elements import COMBO_PRESETS, ELEMENT_INFO, ELEMENTS, ElementalSystem
from gestures import Controller
from rendering import GPU, Software, geometry

COMBO_KEYS = (pg.K_5, pg.K_6, pg.K_7, pg.K_8, pg.K_9, pg.K_0)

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
    system = ElementalSystem(max_particles=max_particles)
    sfx = SoundFX(enabled=not args.mute)

    clock = pg.time.Clock()
    font = pg.font.SysFont('consolas', 15)
    title = pg.font.SysFont('segoeui', 34, bold=True)
    camera = None
    renderer = None
    fullscreen = False
    window_size = (1120, 700)
    show_preview = True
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
    last = monotonic()
    running = True

    try:
        renderer = open_window(meshes, max_particles, args.cpu, False, window_size)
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
            reset_rect = pg.Rect(max(0, w - 114), 16, 98, 28)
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
            if show_preview and camera_surface is not None:
                background = camera_surface
                view = background.get_rect().fit(view)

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
            for origin_uv, dir_uv, speed, charge, side in controller.swipes:
                elem = system.launch_merged(dir_uv, speed, aspect)
                if elem is None:
                    elem = system.launch(origin_uv, dir_uv, speed, charge, aspect, side=side)
                sfx.play_blast(elem)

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
                    elif event.key == pg.K_m:
                        sfx.toggle_mute()
                    elif event.key == pg.K_e:
                        system.enemy_enabled = not system.enemy_enabled
                    elif event.key == pg.K_SPACE:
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
                    if event.button == 1 and reset_rect.collidepoint(event.pos):
                        controller.reset()
                        system.clear()
                    elif event.button in (1, 3):
                        mouse_down = event.button
                        mouse_drag_start = event.pos
                elif event.type == pg.MOUSEMOTION:
                    u = max(0.02, min(0.98, (event.pos[0] - view.left) / max(1, view.width)))
                    v = max(0.02, min(0.98, (event.pos[1] - view.top) / max(1, view.height)))
                    mouse_uv = [u, v]
                elif event.type == pg.MOUSEBUTTONUP and event.button == mouse_down:
                    if mouse_down == 1 and mouse_drag_start is not None:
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
                    system.quality = max(0.45, system.quality - dt * 0.25)
                elif fps_smooth > 54.0:
                    system.quality = min(1.0, system.quality + dt * 0.15)

            use_mouse = (camera is None) or (obs.status.startswith('Camera unavailable'))
            fallback_pos = mouse_uv if use_mouse else None
            fallback_pose = 'FIST' if mouse_down == 3 else 'OPEN_PALM'
            active_tracks = controller.tracks if fresh else {}

            system.step(dt, active_tracks, aspect, intensity=controller.intensity,
                        fallback_pos=fallback_pos, fallback_pose=fallback_pose)
            for kind, name in system.events:
                if kind in ('COMBO', 'HIT', 'DEFEAT'):
                    sfx.play(kind)
                if kind == 'DEFEAT':
                    banner_text, banner_color, banner_until = 'TARGET SHATTERED!', (255, 110, 130), now + 0.85
                elif kind == 'HIT':
                    banner_text, banner_color, banner_until = 'DIRECT HIT!', AMBER, now + 0.55
                elif kind == 'COMBO':
                    banner_text, banner_color, banner_until = f'{name} FUSED!', ELEMENT_INFO[name][1], now + 0.75
                elif kind == 'BLAST' and now >= banner_until:
                    banner_text, banner_color, banner_until = f'{name} BLAST!', ELEMENT_INFO[name][1], now + 0.55
            particles = system.pack_particles()
            renderer.scene(particles, system.meshes, size, background, view, time_sec=system.time)

            if system.enemy_enabled and system.enemy.alive:
                proj_e = system.enemy_screen_uv(aspect)
                if proj_e is not None:
                    eu, ev, er_norm = proj_e
                    if -0.2 < eu < 1.2 and -0.2 < ev < 1.2:
                        er_px = max(16, min(90, int(er_norm * view.height * 0.52)))
                        hp_pct = int(round(100 * system.enemy.hp / system.enemy.max_hp))
                        flashed = system.enemy.hit_flash > 0.25
                        ekey = (hp_pct, er_px // 4, flashed)
                        if labels.get('enemy_hud', (None,))[0] != ekey:
                            labels['enemy_hud'] = (ekey, enemy_reticle(hp_pct / 100.0, er_px, flashed))
                        esurf, (ecx, ecy) = labels['enemy_hud'][1]
                        ex = view.x + round(eu * view.width) - ecx
                        ey = view.y + round(ev * view.height) - ecy
                        renderer.panel('enemy_hud', esurf, (ex, ey), size)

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
                    status = f'{len(controller.tracks)} hand{"s" if len(controller.tracks) > 1 else ""}  /  {poses}'
                    if fused:
                        status += f'  /  Fused  x{system.merge_size:.1f}'
                    elif system.merge_level > 0.05:
                        status += f'  /  Fusing {int(system.merge_level * 100)}%'
            else:
                status = obs.status
            if system.enemy_enabled:
                dist_m = max(1, int(round(4.0 - float(system.enemy.pos[2]))))
                status += f'   |   Target {dist_m}m   KO {system.enemy.defeated}' if system.enemy.defeated else f'   |   Target {dist_m}m'
            label('status', font, status, PALE, (20, 56))
            label('reset', font, '[ Reset ]', AMBER, reset_rect.topleft)
            if now < banner_until and banner_text:
                bkey = (banner_text, banner_color)
                if labels.get('banner', (None,))[0] != bkey:
                    labels['banner'] = bkey, title.render(banner_text, True, banner_color, (4, 10, 18))
                bsurf = labels['banner'][1]
                renderer.panel('banner', bsurf, ((size[0] - bsurf.get_width()) // 2, 16), size)

            if use_mouse:
                bottom_hint = 'Move mouse  |  Right-hold charge  |  Click or Space to blast in 3D  |  Keys 5-0 combos'
                hint_color = title_color
            elif fused:
                info = ELEMENT_INFO[fused]
                recipe = '' if fused in ELEMENTS else f'{info[2]}  |  '
                bottom_hint = f'{recipe}Spread hands to grow it  |  Fist -> open hand (or Space) to launch'
                hint_color = info[1]
            else:
                bottom_hint = 'Close fist, then open hand to blast (or Space)  |  Bring both palms together to fuse'
                hint_color = ELEMENT_INFO[left][1]
            label('hint0', font, bottom_hint, hint_color, (20, size[1] - 58))
            perf = f'{renderer.label}  /  {clock.get_fps():.0f} FPS  /  {len(particles)} pts'
            if fresh:
                perf += f'  /  {obs.infer_ms:.0f} ms'
            perf += '   |   Space Blast   Peace switch   1-4 / 5-0   E Target   F   P   M'
            label('perf', font, perf, DIM, (20, size[1] - 32))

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
    parser.add_argument('--confidence', type=float, default=.55)
    parser.add_argument('--pinch-enter', type=float, default=.25)
    parser.add_argument('--pinch-release', type=float, default=.40)
    args = parser.parse_args()
    if not 0 < args.confidence <= 1 or not 0 < args.pinch_enter < args.pinch_release:
        parser.error('Confidence must be in (0, 1] and 0 < pinch-enter < pinch-release.')
    run(args)
