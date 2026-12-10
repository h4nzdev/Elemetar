import unittest
import numpy as np
from gestures import Controller, hand_features
from training import Training


def hand(x, ratio=.12):
    p = np.tile([x, .5], (21, 1))
    p[5, 0] -= .05
    p[17, 0] += .05
    p[4, 0] += .1 * ratio
    return p


class Gestures(unittest.TestCase):
    def setUp(self):
        self.c = Controller()

    def frame(self, t, *hands):
        self.c.update(hands, t, 4/3)

    def test_ratio_and_invalid(self):
        self.assertAlmostEqual(hand_features(hand(.5, .3), 4/3)[2], .3)
        for p in [np.zeros((21, 2)), [], np.full((21, 2), np.nan)]:
            self.assertIsNone(hand_features(p, 4/3))

    def test_grab_hysteresis_and_stale(self):
        self.frame(0, hand(.3))
        self.frame(.08, hand(.3))
        self.assertEqual(self.c.state, 'GRABBED')
        np.testing.assert_allclose(self.c.center, [.5, .5])
        self.frame(.15, hand(.37, .32))
        self.assertGreater(self.c.center[0], .53)
        self.assertEqual(self.c.state, 'GRABBED')
        self.frame(.22, hand(.37, .45))
        self.assertEqual(self.c.state, 'HOVER')
        self.c.expire(.50)
        self.assertEqual(self.c.state, 'LOST')
        pos = self.c.center.copy()
        self.frame(.55, hand(.75))
        self.frame(.63, hand(.75))
        np.testing.assert_allclose(self.c.center, pos)

    def test_two_hands_and_order_swap(self):
        self.frame(0, hand(.43), hand(.57))
        self.frame(.10, hand(.57), hand(.43))
        self.assertEqual(self.c.state, 'SCALING')
        self.assertEqual(self.c.scale, 1.)
        self.frame(.2, hand(.31), hand(.69))
        self.frame(.3, hand(.2), hand(.8))
        self.assertEqual(self.c.scale, 2.5)
        pos = self.c.center.copy()
        self.frame(.4, hand(.8))
        self.assertEqual(self.c.state, 'GRABBED')
        np.testing.assert_allclose(self.c.center, pos)
        self.c.reset()
        self.assertFalse(self.c.active)
        self.assertEqual(self.c.scale, 1.)

    def test_open_palm_once_per_hold(self):
        palm = hand(.4, 1.2)
        for i in (1, 5, 9, 13, 17):
            palm[i:i+4, 0] = .2 + .02*i
            palm[i:i+4, 1] = [.5, .46, .42, .38]
        self.c.zoom(2)
        for t in (0, .1, .2):
            self.frame(t, palm)
        self.assertEqual(self.c.scale, 2)
        self.frame(.31, palm)
        self.assertTrue(self.c.tracks[0].open_palm)
        self.assertEqual(self.c.scale, 1)
        self.c.zoom(1.5)
        self.frame(.4, palm)
        self.assertEqual(self.c.scale, 1.5)

    def test_blue_pose_hold_release_and_loss(self):
        pose = hand(.5, 1.2)
        for base in (5, 9, 13, 17):
            pose[base:base+4, 0] = .3 + base*.012
            pose[base:base+4, 1] = [.55, .49, .43, .37] if base < 13 else [.55, .49, .52, .56]
        self.frame(0, pose)
        self.assertIsNone(self.c.tracks[0].energy_point)
        self.frame(.14, pose)
        self.assertFalse(self.c.tracks[0].open_palm)
        np.testing.assert_allclose(self.c.tracks[0].energy_point, (pose[8]+pose[12])/2)
        pose[12] = pose[9]
        self.frame(.20, pose)
        self.assertIsNone(self.c.tracks[0].energy_point)
        self.assertFalse(self.c.casts)
        self.frame(.28, pose)
        self.assertEqual(len(self.c.casts), 1)
        self.frame(.33, pose)
        self.assertFalse(self.c.casts)
        self.c.expire(.60)
        self.assertFalse(self.c.tracks)

    def test_seal_hit_miss_and_respawn(self):
        game = Training()
        tx, ty = game.target
        game.cast((tx, ty+.25))
        game.advance(.30, (800, 600))
        self.assertEqual(game.hits, 1)
        self.assertNotEqual(game.target, game.impact)
        game.advance(.5, (800, 600))
        game.cast((.02, .5))
        game.advance(.5, (800, 600))
        self.assertEqual(game.hits, 1)
        self.assertFalse(game.bolts)
