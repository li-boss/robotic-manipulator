import math
import unittest

import numpy as np

import manipulation_guided as g


def pose(tilt_deg, centre_mm):
    t = math.radians(tilt_deg)
    m = np.eye(4)
    m[:3, :3] = [[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]]
    m[:3, 3] = np.asarray(centre_mm, float) / 1000
    return m


CFG = dict(table_z_mm=0., block_size_mm=[30., 30., 30.], release_gap_mm=2., max_position_error_mm=8., max_direction_error_deg=8.)


def tilted_centre(tilt, bottom=2.):
    # 中心高度使最低角离桌 bottom 毫米
    t = math.radians(tilt)
    return [0, 250, bottom + 15 * math.cos(t) + 15 * math.sin(t)]


class PlaceTiltTests(unittest.TestCase):
    """用户2026-12-18：放置时方块倾斜≤12°可接受，最低角离桌须在释放间隙±3毫米内。"""

    def test_constant(self):
        self.assertEqual(g.PLACE_TILT_TOLERANCE_DEG, 12)

    def test_flat_unchanged(self):
        ok, info = g.release_ok(CFG, pose(0, [0, 250, 17]), [0, 250])
        self.assertTrue(ok)
        self.assertTrue(info['flat'])
        self.assertAlmostEqual(info['bottom_mm'], 2, places=6)
        self.assertFalse(g.release_ok(CFG, pose(0, [0, 250, 21]), [0, 250])[0], '平放中心偏高4毫米仍拒绝')

    def test_tilt_within_limit_uses_lowest_corner(self):
        ok, info = g.release_ok(CFG, pose(10, tilted_centre(10)), [0, 250])
        self.assertTrue(ok)
        self.assertFalse(info['flat'])
        self.assertAlmostEqual(info['tilt_deg'], 10, places=6)
        self.assertAlmostEqual(info['bottom_mm'], 2, places=6)
        self.assertFalse(g.release_ok(CFG, pose(10, tilted_centre(10, 6)), [0, 250])[0], '最低角离桌6毫米超出')
        self.assertFalse(g.release_ok(CFG, pose(10, tilted_centre(10, -2)), [0, 250])[0], '最低角低于桌面')

    def test_tilt_over_limit_rejected(self):
        self.assertFalse(g.release_ok(CFG, pose(13, tilted_centre(13)), [0, 250])[0])

    def test_horizontal_position_still_limited(self):
        c = tilted_centre(10)
        c[0] += 9
        self.assertFalse(g.release_ok(CFG, pose(10, c), [0, 250])[0])


if __name__ == '__main__':
    unittest.main()
