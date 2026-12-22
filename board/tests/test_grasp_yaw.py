"""取物阶段夹取方向放宽（用户2026-12-15）：先给对齐方块边的候选，用完才给偏转候选；夹持后只用对齐方向。不连接机械臂。"""
import unittest
from unittest import mock

import manipulation_guided
from manipulation_ik import ALIGNED_OFFSETS, FREE_GRASP_OFFSETS


class GraspYawTests(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def fake(robot, xyz, yaw, tilt, reference, current, held_wrist=None, offsets=None):
            self.calls.append(offsets)
            return [dict(q=[90, 90, 90, 90, offsets[0] % 170 + 1], score=float(offsets[0]), error_mm=0.)]

        self.search = manipulation_guided.GuidedSearch.__new__(manipulation_guided.GuidedSearch)
        self.search.candidate_cache = {}
        self.search.robot = None
        self.patch = mock.patch.object(manipulation_guided, 'candidates', fake)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    def test_free_offsets_cover_every_15_degrees_off_the_block_edges(self):
        self.assertEqual(ALIGNED_OFFSETS, (0, 90, 180, 270))
        self.assertEqual(sorted(ALIGNED_OFFSETS + FREE_GRASP_OFFSETS), list(range(0, 360, 15)))

    def test_aligned_candidates_come_first_and_free_ones_are_computed_only_when_needed(self):
        options = self.search.options([0, 250, 20], 10., 0, [90] * 5, [90] * 5, None)
        first = next(options)
        self.assertEqual(self.calls, [ALIGNED_OFFSETS], '对齐候选可用时不计算偏转候选')
        self.assertEqual(first['score'], 0.)
        rest = list(options)
        self.assertEqual(self.calls, [ALIGNED_OFFSETS, FREE_GRASP_OFFSETS])
        self.assertEqual(len(rest), 1)

    def test_held_block_keeps_aligned_directions_only(self):
        self.assertEqual(len(list(self.search.options([0, 250, 20], 10., 0, [90] * 5, [90] * 5, 90))), 1)
        # 夹持后手腕固定，只求解夹爪当前朝向（偏转0°），不计算偏转候选
        self.assertEqual(self.calls, [(0,)])


if __name__ == '__main__':
    unittest.main()
