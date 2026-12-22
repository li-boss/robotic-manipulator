"""电脑端规划 + 开发板轻量核对（不重放碰撞）：本机回环地址上的测试服务、合成数据、假舵机；不连接机械臂。"""
import copy
import importlib.util
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_cad_manipulation as cad_tests
from test_manipulation import StatefulFake
import test_manipulation_guided as guided_tests
teaching_fixture = guided_tests.teaching_fixture
from manipulation_geometry import build_plan
from manipulation_reference import build_reference
from pc_planner import PcPlanner, PlannerUnavailable, PlanningRejected

SERVER_FILE = Path(__file__).resolve().parents[2] / 'pc/block_vision/plan_server.py'


def start_server():
    spec = importlib.util.spec_from_file_location('plan_server_under_test', SERVER_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.Handler.log_message = lambda *a: None
    server = module.ThreadingHTTPServer(('127.0.0.1', 0), module.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, 'http://127.0.0.1:%d' % server.server_address[1]


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server, cls.url = start_server()
        cls.cfg, cls.arms, _, _ = cad_tests.case()
        cls.reference = build_reference(cls.cfg, cls.arms, teaching_fixture(cls.cfg))

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_health_and_plan_round_trip(self):
        client = PcPlanner(self.url)
        self.assertTrue(client.health()['hardware'] is False)
        target = cad_tests.target_at(self.cfg, [0, 260], 0)
        plan, info = client.plan(self.cfg, self.arms, target, False, self.reference)
        local = build_plan(self.cfg, self.arms, target, False, reference=self.reference)
        for key in ('steps', 'initial_angles', 'duration_ms', 'calibration_version', 'reference'):
            self.assertEqual(plan[key], local[key], key)
        self.assertIn('round_trip_seconds', info)

    def test_identical_requests_are_computed_once_even_in_parallel(self):
        # 用户12-11：分类各颜色并行预取，之后的预览直接取用同一结果。
        from concurrent.futures import ThreadPoolExecutor
        client = PcPlanner(self.url)
        target = cad_tests.target_at(self.cfg, [0, 260], 0)
        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(lambda _: client.plan(self.cfg, self.arms, target, False, self.reference), range(3)))
        self.assertEqual(sorted(info['cached'] for _, info in results), [False, True, True])
        self.assertTrue(all(plan == results[0][0] for plan, _ in results))
        # 不同输入不会命中缓存；规划未通过的结论同样复用（同一份代码的确定性判定）。
        other = dict(target, block_size_id='other')
        for _ in range(2):
            with self.assertRaises(PlanningRejected):
                client.plan(self.cfg, self.arms, other, False, self.reference)

    def test_version_mismatch_and_absent_service_fall_back(self):
        client = PcPlanner(self.url)
        client.digest = '0' * 64
        with self.assertRaisesRegex(PlannerUnavailable, '不一致'):
            client.plan(self.cfg, self.arms, cad_tests.target_at(self.cfg, [0, 260], 0), False, self.reference)
        closed = PcPlanner('http://127.0.0.1:9', health_timeout=.5)
        with self.assertRaises(PlannerUnavailable):
            closed.plan(self.cfg, self.arms, {}, False, self.reference)

    def test_planning_failure_is_reported_not_retried(self):
        target = cad_tests.target_at(self.cfg, [0, 260], 0)
        target['block_size_id'] = 'other'
        with self.assertRaises(PlanningRejected):
            PcPlanner(self.url).plan(self.cfg, self.arms, target, False, self.reference)


class TaskTests(guided_tests.GuidedTaskTests):
    """沿用九点任务测试的假设备环境，只验证计算来源切换；从不下发运动。"""

    def setUp(self):
        super().setUp()
        self.ros_calls = []
        self.task.planner = SimpleNamespace(request=lambda request: self.ros_calls.append(request) or (_ for _ in ()).throw(AssertionError('不应请求ROS2')))

    def preview(self):
        target = self.prepare()
        return self.task.preview(dict(target=target, scene_confirmed=True, dry_run=False))

    def test_pc_plan_is_used_without_board_replay_or_ros_recompute(self):
        server, url = start_server()
        try:
            self.task.pc_planner = PcPlanner(url)
            self.preview()
        finally:
            server.shutdown()
            server.server_close()
        plan = self.c.pending['parameters']['plan']
        self.assertEqual(plan['planner']['source'], 'pc')
        self.assertFalse(plan['planner']['verified_on_board'])
        self.assertEqual(self.ros_calls, [])
        self.assertEqual(StatefulFake.calls, [])

    def fallback(self, fake):
        self.task.pc_planner = fake
        self.task.planner = None
        self.preview()
        plan = self.c.pending['parameters']['plan']
        self.assertEqual(plan['planner']['source'], 'board')
        self.assertEqual(StatefulFake.calls, [])
        return plan

    def test_unavailable_pc_falls_back_to_board(self):
        plan = self.fallback(PcPlanner('http://127.0.0.1:9', health_timeout=.5))
        self.assertIn('无法连接', plan['planner']['reason'])

    def tampered(self, change):
        def plan(cfg, arms, target, require_path, reference):
            value = copy.deepcopy(build_plan(cfg, arms, target, require_path, reference=reference))
            change(value)
            return value, dict(round_trip_seconds=0)
        return SimpleNamespace(plan=plan)

    def test_out_of_range_pc_plan_is_discarded(self):
        def bad(value):
            value['steps'][1]['joints'][0][1] = 181
        plan = self.fallback(self.tampered(bad))
        self.assertIn('格式核对未通过', plan['planner']['reason'])

    def test_pc_plan_with_wrong_start_or_version_is_discarded(self):
        def start(value):
            value['initial_angles'] = [90, 90, 90, 90, 90, 90]
        self.assertIn('起点', self.fallback(self.tampered(start))['planner']['reason'])
        def version(value):
            value['calibration_version'] = '0' * 64
        self.assertIn('版本', self.fallback(self.tampered(version))['planner']['reason'])

    def test_pc_rejection_is_final_and_creates_no_plan(self):
        def rejected(*args):
            raise PlanningRejected('接近抓取：测试拒绝')
        self.task.pc_planner = SimpleNamespace(plan=rejected)
        with self.assertRaisesRegex(ValueError, '电脑端规划未通过'):
            self.preview()
        self.assertIsNone(self.c.pending)
        self.assertEqual(StatefulFake.calls, [])


# 只运行本文件新增的任务测试，不重复继承来的九点任务测试。
for _name in [n for n in dir(guided_tests.GuidedTaskTests) if n.startswith('test_')]:
    if getattr(TaskTests, _name) is getattr(guided_tests.GuidedTaskTests, _name):
        setattr(TaskTests, _name, None)


class FastRejectTests(unittest.TestCase):
    def test_unreachable_grasp_is_rejected_quickly_with_distance(self):
        cfg, arms, _, _ = cad_tests.case()
        reference = build_reference(cfg, arms, teaching_fixture(cfg))
        from manipulation_guided import GuidedSearch
        target = cad_tests.target_at(cfg, [0, 260], 0)
        with patch.object(GuidedSearch, 'grasp_endpoints', return_value=([], ['CAD连杆、相机或夹爪包络接近桌面'])), \
                patch.object(GuidedSearch, 'move', side_effect=AssertionError('预检失败后不应搜索路径')):
            started = time.monotonic()
            with self.assertRaisesRegex(ValueError, '距底座约260毫米.*快速预检'):
                build_plan(cfg, arms, target, False, reference=reference)
        self.assertLess(time.monotonic() - started, 5)

    def test_precheck_never_rejects_a_plan_the_search_accepts(self):
        cfg, arms, _, _ = cad_tests.case()
        reference = build_reference(cfg, arms, teaching_fixture(cfg))
        from manipulation_guided import GuidedSearch
        from manipulation_geometry import locate
        for xy in ([0, 245], [0, 260], [-15, 270], [20, 250]):
            target = cad_tests.target_at(cfg, xy, 0)
            try:
                build_plan(cfg, arms, target, False, reference=reference)
            except ValueError:
                continue
            search = GuidedSearch(cfg, arms, reference)
            search.located = locate(cfg, target)
            self.assertTrue(search.grasp_endpoints(search.located, first=True)[0], xy)


if __name__ == '__main__':
    unittest.main()


class PlannerStatusTests(unittest.TestCase):
    """网页“规划运算”指示：只读探测，结果缓存，避免每次轮询都连 Mac。"""

    def test_unreachable_is_reported_and_cached(self):
        from pc_planner import PcPlanner
        planner = PcPlanner('http://127.0.0.1:1')
        first = planner.status()
        self.assertFalse(first['available'])
        self.assertIn('无法连接', first['reason'])
        with patch.object(planner, 'health', side_effect=AssertionError('缓存期内不应再次探测')):
            self.assertIs(planner.status(), first)

    def test_mismatched_code_is_not_available(self):
        from pc_planner import PcPlanner
        planner = PcPlanner('http://127.0.0.1:1')
        with patch.object(planner, '_call', return_value=dict(service='jjt_pc_planner', code_sha256='0' * 64)):
            self.assertIn('不一致', planner.status()['reason'])
