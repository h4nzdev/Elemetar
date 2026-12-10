import os
import unittest
import numpy as np

from audio import SoundFX
from elements import (COMBOS, COMBO_PRESETS, ELEMENTS, FOOT_L, GRAB_JOINTS, HEAD, RAGDOLL_BONES,
                      ROOT, ElementalSystem, EnemyShot, Ragdoll, combine)
from gestures import Controller
from rendering import Software, geometry


def make_hand(cx=.5, cy=.5, pose='OPEN_PALM'):
    p = np.zeros((21, 2), dtype=float)
    p[0] = [cx, cy + .12]
    # Knuckles across palm
    p[5] = [cx - .05, cy]
    p[9] = [cx - .015, cy - .01]
    p[13] = [cx + .02, cy]
    p[17] = [cx + .05, cy + .01]
    # Thumb
    p[1] = [cx - .06, cy + .08]
    p[2] = [cx - .08, cy + .04]
    p[3] = [cx - .10, cy + .01]
    p[4] = [cx - .12, cy - .02]

    for idx, base in enumerate((5, 9, 13, 17)):
        bx, by = p[base]
        curled = (pose == 'FIST') or (pose == 'PEACE' and idx >= 2)
        if curled:
            p[base + 1] = [bx, by - .02]
            p[base + 2] = [bx, by + .02]
            p[base + 3] = [bx, by + .05]
        else:
            p[base + 1] = [bx, by - .04]
            p[base + 2] = [bx, by - .08]
            p[base + 3] = [bx, by - .12]
    return p


class ElementalTests(unittest.TestCase):
    def test_fist_peace_swipe_and_spread(self):
        c = Controller()
        # 1. Fist builds charge
        fist = make_hand(.5, .5, 'FIST')
        c.update([fist], 0.0, 4/3)
        c.update([fist], 0.25, 4/3)
        track = next(iter(c.tracks.values()))
        self.assertEqual(track.pose, 'FIST')
        self.assertGreater(track.charge, 0.2)

        # 2. Moving an open palm quickly does NOT accidentally blast; fist -> open DOES blast
        c.update([make_hand(.62, .48, 'OPEN_PALM')], 0.30, 4/3)
        self.assertEqual(len(c.swipes), 1)   # fired from releasing the fist above!
        c.update([make_hand(.80, .44, 'OPEN_PALM')], 0.36, 4/3)
        self.assertFalse(c.swipes)           # fast open-palm move alone does not blast

        # 3. Peace sign held >= 0.18s triggers one element switch with cooldown
        peace = make_hand(.5, .5, 'PEACE')
        c.update([peace], 0.50, 4/3)
        self.assertEqual(c.switch_events, 0)
        c.update([peace], 0.72, 4/3)
        self.assertEqual(c.switch_events, 1)
        c.update([peace], 0.85, 4/3)
        self.assertEqual(c.switch_events, 0)

        # 4. Two hands spreading increases intensity
        c.update([make_hand(.2, .5, 'OPEN_PALM'), make_hand(.8, .5, 'OPEN_PALM')], 1.0, 4/3)
        c.update([make_hand(.15, .5, 'OPEN_PALM'), make_hand(.85, .5, 'OPEN_PALM')], 1.1, 4/3)
        self.assertTrue(c.spread_active)
        self.assertGreater(c.intensity, 1.1)

    def test_all_four_elements_and_graceful_decay(self):
        c = Controller()
        sys = ElementalSystem(max_particles=1500)
        palm = make_hand(.5, .5, 'OPEN_PALM')
        c.update([palm], 0.0, 4/3)
        c.update([palm], 0.05, 4/3)

        for idx, elem in enumerate(ELEMENTS):
            sys.set_element(idx)
            self.assertEqual(sys.element, elem)
            for _ in range(6):
                sys.step(0.03, c.tracks, 4/3, intensity=1.2)
            pts = sys.pack_particles()
            self.assertGreater(len(pts), 20, f'{elem} emitted too few particles')
            if elem == 'EARTH':
                self.assertTrue(any(m.kind == 'rock' for m in sys.meshes))
            elif elem == 'WATER':
                self.assertTrue(any(m.kind == 'water_orb' for m in sys.meshes))
            sys.launch((.5, .5), (1.0, -0.3), 2.5, 0.9, 4/3)
            self.assertGreaterEqual(len(sys.projectiles), 1)

        # When target is off and hands disappear, particles decay gracefully to 0
        sys.enemy_enabled = False
        for _ in range(60):
            sys.step(0.05, {}, 4/3)
        self.assertEqual(len(sys.pack_particles()), 0)

    def test_fist_release_blast_and_slow_moves_ignored(self):
        c = Controller()
        fist = make_hand(.5, .5, 'FIST')
        for t in (0.0, 0.1, 0.2, 0.3):
            c.update([fist], t, 4/3)
        self.assertFalse(c.swipes)
        c.update([make_hand(.5, .5, 'OPEN_PALM')], 0.36, 4/3)
        self.assertEqual(len(c.swipes), 1)
        origin, direction, speed, charge, side = c.swipes[0]
        self.assertEqual(direction, (0.0, 0.0))  # fires straight forward through palm
        self.assertEqual(side, 'R')
        # Slow drift does not fire
        c2 = Controller()
        for i in range(10):
            c2.update([make_hand(.4 + i * .004, .5, 'OPEN_PALM')], i * .04, 4/3)
            self.assertFalse(c2.swipes)

    def test_per_hand_switch_fusion_combo_and_mega_launch(self):
        c = Controller()
        c.update([make_hand(.3, .5), make_hand(.7, .5)], 0.0, 4/3)
        sides = {t.side for t in c.tracks.values()}
        self.assertEqual(sides, {'L', 'R'})

        sys = ElementalSystem(max_particles=2000)
        sys.set_pair('FIRE', 'EARTH')
        # Hands far apart: no fusion
        for i in range(10):
            sys.step(0.03, c.tracks, 4/3)
        self.assertFalse(sys.merge_locked)

        # Bring hands together and hold -> LAVA fusion
        t = 0.05
        for i in range(30):
            c.update([make_hand(.46, .5), make_hand(.54, .5)], t, 4/3)
            sys.step(0.03, c.tracks, 4/3)
            t += 0.03
        self.assertTrue(sys.merge_locked)
        self.assertEqual(sys.merge_element, 'LAVA')
        self.assertTrue(any(m.kind == 'lava' for m in sys.meshes))

        # Spread hands apart while fused -> fused form grows
        small = sys.merge_size
        for i in range(20):
            c.update([make_hand(.2, .5), make_hand(.8, .5)], t, 4/3)
            sys.step(0.03, c.tracks, 4/3)
            t += 0.03
        self.assertTrue(sys.merge_locked)
        self.assertGreater(sys.merge_size, small + 0.5)

        # Launch the giant blast
        self.assertEqual(sys.launch_merged((1.0, 0.0), 2.0, 4/3), 'LAVA')
        self.assertTrue(sys.projectiles[-1].mega)
        self.assertFalse(sys.merge_locked)

        # Same element on both hands -> mega version of that element
        self.assertEqual(combine('WATER', 'WATER'), 'WATER')
        self.assertEqual(combine('AIR', 'FIRE'), 'LIGHTNING')

    def test_all_combo_elements_emit(self):
        sys = ElementalSystem(max_particles=2500)
        for left, right in COMBO_PRESETS:
            sys.clear()
            sys.set_pair(left, right)
            for _ in range(8):
                sys.step(0.03, {}, 4/3, intensity=1.3, fallback_pos=(.5, .5))
            self.assertGreater(len(sys.pack_particles()), 15, combine(left, right))
            sys.launch((.5, .5), (1, 0), 2, 1, 4/3, element=combine(left, right), radius=0.6)
            for _ in range(5):
                sys.step(0.03, {}, 4/3)

    def test_3d_forward_blast_and_enemy_hit_defeat(self):
        sys = ElementalSystem(max_particles=2000)
        sys.step(0.03, {}, 4/3)
        self.assertTrue(sys.enemy.alive)
        self.assertLessEqual(sys.enemy.pos[2], -13.0)
        self.assertTrue(any(m.kind == 'enemy_body' for m in sys.meshes))
        self.assertTrue(any(m.kind == 'enemy_core' for m in sys.meshes))

        # Sentinel weaknesses only break to their strong element
        sys.enemy.weakness = 'FIRE'

        # Even from a far corner, blasts curve in 3D and auto-hit the distant Target Sentinel
        sys.launch((0.12, 0.85), (0.0, 0.0), 2.5, 1.0, 4/3, element='FIRE')
        self.assertLess(sys.projectiles[-1].pos[2], -0.2)
        self.assertLess(sys.projectiles[-1].vel[2], -10.0)

        seen_events = []
        for _ in range(60):
            sys.step(0.025, {}, 4/3)
            seen_events.extend(k for k, _ in sys.events)
        self.assertIn('HIT', seen_events)
        self.assertLess(sys.enemy.hp, sys.enemy.max_hp)

        # Follow-up mega blast defeats the enemy and triggers respawn far in depth
        while sys.enemy.alive:
            p = sys.enemy_screen_uv(4/3)
            sys.launch((p[0], p[1]), (0.0, 0.0), 2.5, 1.0, 4/3, element=sys.enemy.weakness, radius=0.65)
            for _ in range(60):
                sys.step(0.025, {}, 4/3)
                seen_events.extend(k for k, _ in sys.events)
                if not sys.enemy.alive:
                    break
        self.assertIn('DEFEAT', seen_events)
        self.assertGreaterEqual(sys.enemy.defeated, 1)

        # One monster at a time: the next wave arrives 3.0 s later, far in the background.
        for _ in range(85):
            sys.step(0.04, {}, 4/3)
        self.assertTrue(sys.enemy.alive)
        self.assertLessEqual(sys.enemy.pos[2], -12.0)
        self.assertEqual(sys.enemy.hp, sys.enemy.max_hp)
        self.assertEqual(sys.wave, 2)

    def test_enemy_weakness_resists_and_counterattacks(self):
        sys = ElementalSystem(max_particles=2000)
        sys.enemy.weakness = 'WATER'
        hp0 = sys.enemy.hp
        seen = []
        sys.launch((.5, .5), (0.0, 0.0), 2.0, 1.0, 4/3, element='FIRE')
        for _ in range(90):
            sys.step(0.03, {}, 4/3)
            seen.extend(k for k, _ in sys.events)
        self.assertIn('RESIST', seen)
        self.assertEqual(sys.enemy.hp, hp0)

        # The matching weak element damages the sentinel
        sys.launch((.5, .5), (0.0, 0.0), 2.0, 1.0, 4/3, element='WATER')
        for _ in range(90):
            sys.step(0.03, {}, 4/3)
        self.assertLess(sys.enemy.hp, hp0)

        # The sentinel counterattacks and drains visitor vitality
        sys.clear()
        start_hp = sys.player_hp
        for _ in range(400):
            sys.step(0.04, {}, 4/3)
            if sys.player_hp < start_hp:
                break
        self.assertLess(sys.player_hp, start_hp)
        self.assertTrue(sys.enemy_shots or sys.player_hp < start_hp)

    def test_real_fist_never_pinched_and_forward_push_blasts(self):
        # 1. Real closed fist where thumb tip touches curled index tip must be FIST (not PINCH)
        c = Controller()
        fist = make_hand(.5, .5, 'FIST')
        fist[4] = fist[8] + np.array([.002, .002])  # thumb touching curled index
        c.update([fist], 0.0, 4/3)
        c.update([fist], 0.14, 4/3)
        tr = next(iter(c.tracks.values()))
        self.assertEqual(tr.pose, 'FIST')
        self.assertFalse(tr.pinched)
        c.update([make_hand(.5, .5, 'OPEN_PALM')], 0.22, 4/3)
        self.assertEqual(len(c.swipes), 1)

        # 2. Pushing open palm forward WITHOUT closing fist first does NOT accidentally blast
        c2 = Controller()
        small_hand = make_hand(.5, .5, 'OPEN_PALM')
        c2.update([small_hand], 0.0, 4/3)
        c2.update([small_hand], 0.08, 4/3)
        big_hand = (small_hand - .5) * 1.35 + .5
        c2.update([big_hand], 0.18, 4/3)
        self.assertFalse(c2.swipes)

        # 3. Every element blast emits a 3D mesh and ('BLAST', elem) event
        #    and dimmed recoil + FIST + low intensity never raises ValueError
        sys = ElementalSystem(max_particles=2000)
        c_rec = Controller()
        fist = make_hand(.5, .5, 'FIST')
        c_rec.update([fist], 0.0, 4/3)
        c_rec.update([fist], 0.12, 4/3)
        for idx, elem in enumerate(ELEMENTS):
            sys.set_element(idx)
            sys.recoil['R'] = 0.28
            for _ in range(8):
                sys.step(0.03, c_rec.tracks, 4/3, intensity=0.55)
        for elem in ('FIRE', 'AIR', 'EARTH', 'WATER', 'LAVA', 'LIGHTNING', 'ICE', 'STEAM', 'SAND', 'MUD'):
            sys.clear()
            sys.launch((.5, .5), (0.0, 0.0), 2.2, 0.8, 4/3, element=elem)
            self.assertIn(('BLAST', elem), sys.events)
            sys.step(0.02, {}, 4/3)
            self.assertTrue(len(sys.meshes) >= 1, f'{elem} blast missing 3D mesh')

    def test_far_hand_scales_elements_smaller(self):
        c_far = Controller()
        far_hand = (make_hand(.5, .5, 'OPEN_PALM') - .5) * 0.42 + .5
        c_far.update([far_hand], 0.0, 4/3)
        c_far.update([far_hand], 0.05, 4/3)
        tr_far = next(iter(c_far.tracks.values()))
        self.assertLess(tr_far.proximity, 0.5)

        c_close = Controller()
        close_hand = make_hand(.5, .5, 'OPEN_PALM')
        c_close.update([close_hand], 0.0, 4/3)
        c_close.update([close_hand], 0.05, 4/3)
        tr_close = next(iter(c_close.tracks.values()))
        self.assertGreaterEqual(tr_close.proximity, 0.95)

        sys = ElementalSystem(max_particles=2000)
        sys.enemy_enabled = False
        sys.set_element(ELEMENTS.index('EARTH'))
        sys.step(0.03, c_far.tracks, 4/3)
        far_rock = max(m.scale for m in sys.meshes if m.kind == 'rock')
        sys.step(0.03, c_close.tracks, 4/3)
        close_rock = max(m.scale for m in sys.meshes if m.kind == 'rock')
        self.assertLess(far_rock, close_rock * 0.7)

        # Low proximity + FIST + recoil never raises across all 4 base elements
        c_far.update([(make_hand(.5, .5, 'FIST') - .5) * 0.42 + .5], 0.10, 4/3)
        for idx in range(len(ELEMENTS)):
            sys.set_element(idx)
            sys.recoil['R'] = 0.28
            for _ in range(6):
                sys.step(0.03, c_far.tracks, 4/3)

    def test_telekinesis_and_its_fusions(self):
        sys = ElementalSystem(max_particles=1600, enemies=2)
        sys.enemy_enabled = False
        sys.set_element(ELEMENTS.index('TELEKINESIS'))
        for _ in range(10):
            sys.step(0.03, {}, 4/3, intensity=1.2, fallback_pos=(.5, .5))
        self.assertGreater(len(sys.pack_particles()), 60)
        # Nothing but the purple glow: no crystal, no debris ring, no water-shader orb.
        self.assertFalse(any(m.kind in ('water_orb', 'blast_core', 'rock', 'ice', 'lava', 'mud_orb')
                             for m in sys.meshes))
        pts = sys.pack_particles()
        self.assertGreater(float(pts[:, 5].mean()), float(pts[:, 3].mean()))   # blue > red
        self.assertGreater(float(pts[:, 3].mean()), float(pts[:, 4].mean()))   # red > green
        for elem, parts in (('PLASMA', ('TELEKINESIS', 'FIRE')), ('GRAVITY', ('TELEKINESIS', 'AIR')),
                            ('METAL', ('TELEKINESIS', 'EARTH')), ('TIDE', ('TELEKINESIS', 'WATER'))):
            self.assertIn(elem, COMBOS.values())
            self.assertEqual(combine(*parts), elem)
            sys.launch((.5, .5), (0.0, 0.0), 2.0, .8, 4/3, element=elem)
            self.assertIn(('BLAST', elem), sys.events)

    def test_special_meter_and_game_over(self):
        sys = ElementalSystem(max_particles=1200, enemies=3)
        sys.step(0.03, {}, 4/3)
        self.assertIsNone(sys.trigger_special())
        sys.special_charge = sys.max_special
        self.assertTrue(sys.special_ready)
        self.assertEqual(sys.trigger_special(), 'TELEKINESIS')
        self.assertFalse(sys.special_ready)
        self.assertTrue(all(e.hp < e.max_hp for e in sys.enemies))
        self.assertIn(('SPECIAL', 'TELEKINESIS'), sys.events)

        sys.player_hp = 10.0
        sys._player_hit(EnemyShot(np.zeros(3, np.float32), np.zeros(3, np.float32)))
        self.assertTrue(sys.game_over)
        self.assertIn('GAME_OVER', [k for k, _ in sys.events])
        for _ in range(30):
            sys.step(0.04, {}, 4/3)
        self.assertTrue(sys.game_over)
        sys.clear()
        self.assertFalse(sys.game_over)
        self.assertEqual(sys.player_hp, sys.player_max_hp)
        self.assertTrue(all(e.alive for e in sys.enemies))

    def test_waves_arrive_one_at_a_time_with_shrinking_delay(self):
        sys = ElementalSystem(max_particles=1200, enemies=2)   # always one monster, even if asked for two
        self.assertEqual((sys.wave, len(sys.enemies), sys.pending), (1, 1, 0))
        self.assertEqual(sys.enemies[0].kind, 'BRUTE')
        sys.step(0.03, {}, 4/3)
        kinds = [m.kind for m in sys.meshes]
        self.assertEqual(kinds.count('enemy_core'), 2)         # two glowing eyes
        self.assertGreaterEqual(kinds.count('enemy_body'), 4)  # body, head, two horns

        # Killing the only monster starts the wave-1 countdown: 3.0 s, then one new monster.
        sys._defeat(sys.enemies[0], 'FIRE')
        self.assertAlmostEqual(sys.wave_timer, 3.0, places=2)
        for _ in range(30):                                     # 0.9 s later nothing has spawned
            sys.step(0.03, {}, 4/3)
        self.assertEqual((sys.wave, len(sys.enemies)), (1, 1))

        seen = []
        for _ in range(80):                                     # 2.4 s more: wave 2 arrives
            sys.step(0.03, {}, 4/3)
            seen.extend(k for k, _ in sys.events)
        self.assertEqual((sys.wave, len(sys.enemies)), (2, 1))
        self.assertEqual(sys.enemies[0].kind, 'STALKER')
        self.assertIn('WAVE', seen)
        self.assertAlmostEqual(sys.spawn_delay, 2.5, places=2)

    def test_ragdoll_stands_and_never_hurts_itself(self):
        sys = ElementalSystem(max_particles=800, enemies=1)
        sys.enemy_attacks = False
        e = sys.enemy
        hp0 = e.hp
        for _ in range(120):                                # 3.6 s of idle flailing
            sys.step(0.03, {}, 4/3)
        self.assertEqual(e.hp, hp0)                         # dangling limbs are not damage
        self.assertGreater(float(e.body.p[ROOT][1]), 0.2)   # pelvis stays up on its legs
        self.assertLess(float(e.body.p[FOOT_L][1]), 0.0)
        for k, (a, b, _) in enumerate(RAGDOLL_BONES):
            span = float(np.linalg.norm(e.body.p[b] - e.body.p[a]))
            self.assertAlmostEqual(span, float(e.body.rest[k]), delta=0.18)

    def test_corpse_collapses_and_stays_in_the_arena(self):
        sys = ElementalSystem(max_particles=800, enemies=1)
        e = sys.enemy
        head_y = float(e.body.p[HEAD][1])
        sys._defeat(e, 'FIRE')
        self.assertFalse(e.alive)
        self.assertGreater(e.corpse_time, 0.0)
        for _ in range(40):
            sys.step(0.03, {}, 4/3)
        self.assertLess(float(e.body.p[HEAD][1]), head_y - 0.2)   # it drops limp where it died
        self.assertTrue(any(m.kind == 'enemy_body' for m in sys.meshes))

    def test_monsters_can_be_made_passive(self):
        sys = ElementalSystem(max_particles=800, enemies=1)
        sys.enemy_attacks = False
        for _ in range(200):
            sys.step(0.05, {}, 4/3)
        self.assertEqual(sys.enemy_shots, [])
        self.assertFalse(any(e.attack_charge > 0.0 for e in sys.enemies))
        self.assertNotIn('ENEMY_CHARGE', [k for k, _ in sys.events])
        self.assertEqual(sys.player_hp, sys.player_max_hp)

        sys.enemy_attacks = True
        seen = []
        for _ in range(400):
            sys.step(0.05, {}, 4/3)
            seen.extend(k for k, _ in sys.events)
        self.assertIn('ENEMY_CHARGE', seen)

    def test_telekinesis_grab_and_slam(self):
        c = Controller()
        palm = make_hand(.5, .5)
        palm[4] = palm[8] + np.array([.004, .004])   # thumb + index pinch
        c.update([palm], 0.0, 4/3)
        c.update([palm], 0.10, 4/3)
        self.assertEqual(next(iter(c.tracks.values())).pose, 'PINCH')

        sys = ElementalSystem(max_particles=1200, enemies=2)
        sys.set_element(ELEMENTS.index('TELEKINESIS'))
        far_z = sys.enemy.pos[2]
        for _ in range(10):                                 # a short dwell locks the grab
            sys.step(0.03, c.tracks, 4/3)
        self.assertIs(sys.grabbed, sys.enemy)
        self.assertIn(sys.grab_joint, GRAB_JOINTS)          # a limb, not the whole body
        for _ in range(10):
            sys.step(0.03, c.tracks, 4/3)
        self.assertGreater(sys.enemy.pos[2], far_z + 5.0)   # dragged toward the visitor

        hp0 = sys.enemy.hp
        c.update([], 0.50, 4/3)                             # hand leaves the frame -> slam
        sys.step(0.03, c.tracks, 4/3)
        self.assertIsNone(sys.grabbed)
        self.assertLess(sys.enemy.hp, hp0)
        self.assertIn('SLAM', [k for k, _ in sys.events])
        for _ in range(30):                                 # the thrown body really hits the floor
            sys.step(0.03, c.tracks, 4/3)
        self.assertLessEqual(float(np.min(sys.enemy.body.p[:, 1])), Ragdoll.FLOOR_Y + 0.05)
        self.assertGreater(hp0 - sys.enemy.hp, 20.0)        # momentum, not a flat slam number

        # No fist or pinch needed: an open palm hovering over a monster grabs it too.
        c2 = Controller()
        open_hand = make_hand(.5, .5)
        c2.update([open_hand], 0.0, 4/3)
        sys2 = ElementalSystem(max_particles=800, enemies=2)
        sys2.set_element(ELEMENTS.index('TELEKINESIS'))
        for _ in range(10):
            sys2.step(0.03, c2.tracks, 4/3)
        self.assertIs(sys2.grabbed, sys2.enemy)

    def test_cpu_fallback_and_audio_init(self):
        os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
        import pygame as pg
        pg.display.init()
        try:
            pg.display.set_mode((640, 480))
            meshes = geometry(12)
            renderer = Software(meshes, 1200)
            sys = ElementalSystem(max_particles=1200)
            bg = pg.Surface((640, 480))
            bg.fill((12, 18, 28))
            for idx in range(len(ELEMENTS)):
                sys.set_element(idx)
                sys.step(0.033, {}, 4/3, intensity=1.1, fallback_pos=(.5, .5))
                renderer.scene(sys.pack_particles(), sys.meshes, (640, 480), bg,
                               pg.Rect(0, 0, 640, 480), time_sec=sys.time)
            renderer.close()
        finally:
            pg.display.quit()

        # Audio initializes or degrades cleanly without raising
        sfx = SoundFX(enabled=False)
        sfx.play('FIRE')
        sfx.close()
