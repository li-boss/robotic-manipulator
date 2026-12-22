import math
import unittest

import numpy as np

import manipulation_geometry as mg


class TargetCorrectionTests(unittest.TestCase):
    def test_none_leaves_coordinates_unchanged(self):
        self.assertIn('target_correction', mg.defaults())
        np.testing.assert_allclose(mg.apply_correction(dict(target_correction=None), [30, 250]), [30, 250])
        np.testing.assert_allclose(mg.apply_correction({}, [30, 250]), [30, 250])

    def test_positive_yaw_moves_left_and_radial_pushes_out(self):
        cfg = dict(target_correction=dict(yaw_deg=3.5, radial_mm=8, source='test'))
        x, y = mg.apply_correction(cfg, [0, 250])
        self.assertLess(x, -15, '正转角往底座视角左侧（-x）移动')
        self.assertAlmostEqual(math.hypot(x, y), 258, places=6)
        self.assertAlmostEqual(math.degrees(math.atan2(y, x)), 93.5, places=6)

    def test_radial_side_tapers_with_azimuth(self):
        # 用户12-17：侧面实测夹在方块外侧，外推量正前方8毫米、侧面0，30°～70°之间线性过渡。
        cfg = dict(target_correction=dict(yaw_deg=0, radial_mm=8, radial_side_mm=0, source='test'))
        for off, expected in ((0, 8), (-25, 8), (30, 8), (50, 4), (-50, 4), (70, 0), (-90, 0), (120, 0)):
            a = math.radians(90 + off)
            xy = [220 * math.cos(a), 220 * math.sin(a)]
            self.assertAlmostEqual(math.hypot(*mg.apply_correction(cfg, xy)), 220 + expected, places=6, msg=off)
        # 未配置 radial_side_mm：各方向同为 radial_mm（与12-04行为一致）
        same = dict(target_correction=dict(yaw_deg=0, radial_mm=8))
        self.assertAlmostEqual(math.hypot(*mg.apply_correction(same, [-206, 70])), math.hypot(-206, 70) + 8, places=6)
        self.assertEqual(mg.target_correction(same)['radial_side_mm'], 8)

    def test_limits_and_format(self):
        for bad in (dict(yaw_deg=9), dict(radial_mm=-31), dict(yaw_deg='3'), dict(yaw_deg=float('nan')),
                    dict(yaw_deg=1, extra=1), dict(radial_side_mm=31), dict(radial_side_mm=True), [1, 2]):
            with self.assertRaises(ValueError, msg=bad):
                mg.target_correction(dict(target_correction=bad))


if __name__ == '__main__':
    unittest.main()
