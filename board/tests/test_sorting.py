"""方块分类扫描识别：合成相机 + 假舵机，不连接机械臂。"""
import base64
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

import simulate
import sorting
from manipulation_geometry import camera_pose
from test_dynamic_manipulation import dynamic_case

SCAN = [50, 70, 90, 110, 130]
OBSERVE = [90, 80, 35, 10, 90, 90]


def render(cfg, angles, scene=simulate.DEFAULT_SORT_SCENE):
    image = np.full((480, 640, 3), (44, 37, 29), np.uint8)
    simulate.draw_sort_scene(image, cfg, angles, scene)
    return image


def block_detections(cfg, angles, scene=simulate.DEFAULT_SORT_SCENE, labels=None):
    """按真实位置投影出方块顶面四角，模拟一个准确的识别模型。"""
    k, d, r, t = camera_pose(cfg, angles[:5])
    found = []
    for color, xy, yaw in scene['blocks']:
        world = simulate._square(xy, yaw, 15, cfg['table_z_mm'] + 30)
        if not np.all((r @ world.T + t[:, None])[2] > 1):
            continue
        px = cv2.projectPoints(world, cv2.Rodrigues(r)[0], t, k, d)[0].reshape(-1, 2)
        if np.all((px >= 1) & (px < [639, 479])):
            found.append(dict(corners=px.tolist(), score=.9, label=(labels or {}).get(color, color)))
    return found


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.arms, _, _ = dynamic_case(OBSERVE)

    def frames(self, scene=simulate.DEFAULT_SORT_SCENE):
        out = []
        for j1 in SCAN:
            angles = [j1] + OBSERVE[1:]
            meta = dict(id=f'{j1:032x}', image_size=[640, 480],
                        joints=[dict(id=i, angle=v, read_ok=True) for i, v in enumerate(angles, 1)])
            out.append(dict(frame_id=meta['id'], joint1=j1, meta=meta, markers=sorting.detect_markers(render(self.cfg, angles, scene)),
                            detections=block_detections(self.cfg, angles, scene)))
        return out

    def test_bins_and_blocks_located_from_several_views(self):
        result = sorting.merge(self.cfg, self.frames(), .5)
        self.assertTrue(result['complete'], result)
        for identifier, xy, _ in simulate.DEFAULT_SORT_SCENE['bins']:
            found = result['bins'][str(identifier)]
            self.assertLess(np.linalg.norm(np.subtract(found['xy_mm'], xy)), 3, (identifier, found))
            self.assertGreaterEqual(len(found['views']), 2)
        for color, xy, _ in simulate.DEFAULT_SORT_SCENE['blocks']:
            self.assertLess(np.linalg.norm(np.subtract(result['blocks'][color]['xy_mm'], xy)), 3, color)
        pairs = {p['color']: p for p in result['pairs']}
        self.assertEqual(pairs['red']['bin_id'], 90)
        self.assertEqual(pairs['green']['bin_id'], 93)
        self.assertIn('distance_mm', pairs['blue'])

    def test_missing_bin_and_block_are_reported(self):
        scene = dict(bins=simulate.DEFAULT_SORT_SCENE['bins'][1:], blocks=simulate.DEFAULT_SORT_SCENE['blocks'][:3])
        result = sorting.merge(self.cfg, self.frames(scene), .5)
        self.assertFalse(result['complete'])
        self.assertEqual(result['missing_bins'], [90])
        self.assertEqual(result['missing_blocks'], ['green'])

    def test_unknown_labels_and_low_scores_are_ignored(self):
        frames = self.frames()
        for f in frames:
            for d in f['detections']:
                if d['label'] == 'red':
                    d['label'] = 'purple'
                if d['label'] == 'blue':
                    d['score'] = .2
        result = sorting.merge(self.cfg, frames, .5)
        self.assertNotIn('red', result['blocks'])
        self.assertNotIn('blue', result['blocks'])
        self.assertTrue(any('purple' in w for w in result['warnings']))

    def test_isolated_worker_matches_in_process_detection(self):
        import subprocess
        import sys
        angles = [90] + OBSERVE[1:]
        jpeg = cv2.imencode('.jpg', render(self.cfg, angles), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        run = subprocess.run([sys.executable, '-B', str(Path(sorting.__file__).with_name('marker_worker.py'))],
                             input=json.dumps(dict(jpegs=[base64.b64encode(jpeg).decode()])), text=True,
                             capture_output=True, timeout=60, cwd=Path(sorting.__file__).parent)
        self.assertEqual(run.returncode, 0, run.stderr)
        found = json.loads(run.stdout)['result'][0]
        self.assertEqual(sorted(i for i, _ in found), [90, 91, 92, 93])

    def test_color_names(self):
        for label, color in (('red', 'red'), ('红色', 'red'), ('Yellow', 'yellow'), ('蓝', 'blue'),
                             ('green_block', 'green'), ('orange', None), (None, None)):
            self.assertEqual(sorting.normalize_color(label), color, label)

    def test_scan_angles_are_strict(self):
        self.assertEqual(sorting.scan_angles(self.arms, [130, 50, 90]), [50, 90, 130])
        for bad in ([], [90, 90], [90.5], [5], [True], list(range(20, 160, 10))):   # 14个，超过每个姿态最多13个
            with self.assertRaises(ValueError, msg=str(bad)):
                sorting.scan_angles(self.arms, bad)


class SessionTests(unittest.TestCase):
    """模式会话 + 扫描任务；假舵机，从不下发实机运动。"""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix='sort_test_')
        self.demo = simulate.application(Path(self.folder.name), sort_scene=True)
        self.camera = self.demo.camera
        self.thread = threading.Thread(target=self.camera.capture, daemon=True)
        self.thread.start()
        self.modes = self.demo.modes
        simulate.SimFake.max_delay_ms = 20

    def tearDown(self):
        self.camera.stop.set()
        self.thread.join(2)
        simulate.SimFake.max_delay_ms = 400
        self.folder.cleanup()

    def arm(self, **extra):
        fields = dict(dict(kind='block_sort', observe_state_id='2' * 32, near_state_id=None, scan_angles=SCAN, scan_motion_ms=600,
                           max_actions=1, expires_minutes=5), **extra)
        offer = self.modes.preview(fields)
        self.assertEqual([s['joints'] for s in offer['plan']['scan']['steps'] if s['capture']], [[[1, a]] for a in SCAN])
        self.assertTrue(offer['plan']['scan']['collision']['ok'])
        return self.modes.arm(dict(token=offer['token'], confirmed=True))['session']['id']

    def wait(self, job_id):
        for _ in range(200):
            job = self.demo.control.job
            if job['id'] == job_id and job['status'] != 'running':
                return job
            time.sleep(.05)
        self.fail('扫描任务未结束')

    def scan(self, session):
        request = self.modes.start_sort(dict(session_id=session))['session']['grasp_request']['id']
        started = self.modes.api_sort_scan(dict(session_id=session, request_id=request))
        job = self.wait(started['job']['id'])
        self.assertEqual(job['status'], 'completed', job)
        return request

    def voice_session(self, sort=True):
        """语音会话（用户2026-12-15：可开启“垃圾分拣”，观察姿态就是语音的“观察姿态”按钮）。"""
        fields = dict(kind='voice_control', vertical_state_id='0' * 32, observe_state_id='2' * 32, servo_motion_ms=800,
                      grasp_enabled=False, sort_enabled=sort, max_actions=3, expires_minutes=5,
                      **(dict(sort_near_state_id=None, sort_scan_angles=SCAN, sort_scan_motion_ms=600) if sort else {}))
        offer = self.modes.preview(fields)
        return offer, self.modes.arm(dict(token=offer['token'], confirmed=True))['session']['id']

    def test_voice_garbage_sorting_runs_one_full_scan_inside_the_voice_session(self):
        offer, session = self.voice_session()
        sort = offer['plan']['sort']
        self.assertEqual([s['joints'] for s in sort['scan']['steps'] if s['capture']], [[[1, a]] for a in SCAN])
        self.assertEqual(sort['observe_state']['id'], '2' * 32)
        self.assertTrue(sort['conditions'].startswith('每说一次“垃圾分拣”'))
        self.assertIn('垃圾分拣', offer['plan']['conditions'])
        mode = self.modes.api_mode()
        self.assertEqual(mode['sort']['scan_angles'], SCAN)
        request = self.modes.api_voice_sort(dict(session_id=session, text='开启垃圾分拣'))['request_id']
        with self.assertRaisesRegex(ValueError, '分类扫描请求'):
            self.modes.api_block_frame(dict(session_id=session, request_id=request))
        with self.assertRaisesRegex(ValueError, '还没结束'):
            self.modes.api_voice_sort(dict(session_id=session, text='开启垃圾分拣'))
        simulate.SimFake.calls.clear()
        started = self.modes.api_sort_scan(dict(session_id=session, request_id=request))
        self.assertEqual(self.wait(started['job']['id'])['status'], 'completed')
        self.assertEqual(simulate.SimFake.calls, [[(1, a)] for a in SCAN] + [[(1, 90)]])
        frames = self.modes.api_sort_frames(dict(session_id=session, request_id=request))['frames']
        self.assertEqual([f['joint1'] for f in frames], SCAN)
        self.assertEqual(self.modes.api_mode()['used'], 1, '一次扫描及其分类计入语音会话1次')

    def test_voice_session_without_sorting_rejects_the_command(self):
        offer, session = self.voice_session(sort=False)
        self.assertIsNone(offer['plan']['sort'])
        with self.assertRaisesRegex(ValueError, '没有开启垃圾分拣'):
            self.modes.api_voice_sort(dict(session_id=session, text='开启垃圾分拣'))
        self.assertIsNone(self.modes.session['grasp_request'])

    def test_scan_rotates_only_joint1_and_locates_everything(self):
        session = self.arm()
        simulate.SimFake.calls.clear()
        request = self.scan(session)
        self.assertEqual(simulate.SimFake.calls, [[(1, a)] for a in SCAN] + [[(1, 90)]])
        frames = self.modes.api_sort_frames(dict(session_id=session, request_id=request))['frames']
        self.assertEqual([f['joint1'] for f in frames], SCAN)
        submitted = []
        for f in frames:
            angles = [r['angle'] for r in f['joints']]
            self.assertEqual(angles[0], f['joint1'])
            submitted.append(dict(frame_id=f['frame_id'], detections=block_detections(self.camera.cfg, angles)))
        response = self.modes.api_sort_detections(dict(session_id=session, request_id=request, frames=submitted))
        result = response['result']
        self.assertTrue(result['complete'], result)
        for color, xy, _ in simulate.DEFAULT_SORT_SCENE['blocks']:
            self.assertLess(np.linalg.norm(np.subtract(result['blocks'][color]['xy_mm'], xy)), 4, color)
        self.assertEqual([p['bin_id'] for p in response['sorting']], [93, 92, 91, 90], '按离基座由近到远')
        progress = self.wait_sorted()
        self.assertTrue(all(i['status'] in ('done', 'plan_failed') for i in progress['items']), progress)
        status = self.modes.status()
        self.assertIsNone(status['session'], '唯一一次扫描及分类完成后会话按次数结束')

    def wait_sorted(self):
        for _ in range(3000):
            s = self.modes.session
            progress = s and s.get('sort_progress')
            if s is None or (progress and progress.get('finished_at')):
                return progress or self.last_progress
            self.last_progress = progress
            time.sleep(.1)
        self.fail('分类未结束')

    def test_matched_colors_are_picked_and_placed_on_their_bins(self):
        # 模拟配置（无九点引导）只在部分位置有解：黄色放在可规划处，红色放在本配置无解处，验证“规划未通过只跳过”。
        scene = dict(bins=[(91, [-67, 251], 0), (90, [-150, 225], 10), (92, [70, 295], 20)],
                     blocks=[('red', [-20, 300], 0), ('yellow', [0, 260], 0)])
        self.camera.sort_scene = json.loads(json.dumps(scene))
        # 标记定位精度另有几何测试；这里把91号桶坐标固定为本模拟配置有解的点，避免亚毫米误差落到无解处。
        original = sorting.merge

        def exact(*args):
            result = original(*args)
            result['bins']['91']['xy_mm'] = [-67.0, 251.0]
            for pair in result['pairs']:
                if pair['bin_id'] == 91:
                    pair['bin_xy_mm'] = [-67.0, 251.0]
            return result
        sorting.merge = exact
        self.addCleanup(setattr, sorting, 'merge', original)
        session = self.arm()
        request = self.scan(session)
        frames = self.modes.api_sort_frames(dict(session_id=session, request_id=request))['frames']
        submitted = [dict(frame_id=f['frame_id'], detections=block_detections(self.camera.cfg, [r['angle'] for r in f['joints']], scene))
                     for f in frames]
        simulate.SimFake.calls.clear()
        original_return = self.modes._sort_return

        def sagging(*args):
            # 模拟12-04实测：起点5号读成89°时计划不含“返回观察姿态”，放完停在桶上方（1号155°、2号52°、3号63°）。
            # 应按观察姿态按钮逐关节回位，再夹下一个。
            simulate.SimFake.values[:3] = [155, 52, 63]
            return original_return(*args)
        self.modes._sort_return = sagging
        response = self.modes.api_sort_detections(dict(session_id=session, request_id=request, frames=submitted))
        # 黄色离基座更近，先夹。
        self.assertEqual([(p['color'], p['bin_id']) for p in response['sorting']], [('yellow', 91), ('red', 90)])
        progress = self.wait_sorted()
        items = {i['color']: i for i in progress['items']}
        self.assertEqual(items['red']['status'], 'plan_failed', items)
        self.assertEqual(items['yellow']['status'], 'done', items)
        job = self.demo.control.manipulation_jobs[items['yellow']['job']]
        plan = job['parameters']['plan']
        self.assertEqual(plan['target']['destination_kind'], 'table_xy')
        self.assertLess(np.linalg.norm(np.subtract(plan['target']['xyz_mm'][:2], [0, 260])), 4)
        self.assertEqual(plan['target']['destination_xy_mm'], [-67.0, 251.0])
        self.assertEqual(plan['initial_angles'], OBSERVE, '用户12-11：起点是观察姿态按钮的整数目标')
        self.assertEqual(job['parameters']['target']['_start_pose_id'], '2' * 32)
        self.assertEqual(plan['steps'][-1]['label'], '返回观察姿态')
        self.assertTrue(any(s['label'] == '释放方块' for s in plan['steps']))
        self.assertIn('已按观察姿态按钮回位', items['yellow']['message'])
        state = next(x for x in self.demo.control.states.status()['states'] if x['id'] == '2' * 32)
        back = [[(j, OBSERVE[j - 1])] for j in state['order'] if j in (1, 2, 3)]
        self.assertTrue(all(c in simulate.SimFake.calls for c in back), '按观察姿态按钮顺序逐关节回位')
        self.assertNotIn('不在观察姿态', items['red']['message'], '纠正后继续夹下一个')
        self.assertIsNone(self.modes.status()['session'])

    def test_scan_target_cannot_be_injected_from_web_preview(self):
        cfg = self.demo.manipulation.load()
        with self.assertRaisesRegex(ValueError, '内部字段'):
            self.demo.manipulation.preview(dict(target=dict(source='vision', frame_id='0' * 32, _start_frame_id='1' * 32)))

    def test_failed_freeze_is_retried_without_extra_motion(self):
        session = self.arm()
        original = self.demo.manipulation.snapshot
        failures = iter([True, True, False] + [False] * 20)

        def flaky(min_sequence=None, tolerance=0):
            self.assertEqual(tolerance, 1, '用户12-11：扫描冻结允许前后读数相差1°')
            if next(failures):
                raise ValueError('六关节读取不完整，禁止执行或保存；未重试')
            return original(min_sequence=min_sequence, tolerance=tolerance)
        self.demo.manipulation.snapshot = flaky
        simulate.SimFake.calls.clear()
        request = self.scan(session)
        self.assertEqual(simulate.SimFake.calls, [[(1, a)] for a in SCAN] + [[(1, 90)]], '重拍不增加任何转动')
        frames = self.modes.api_sort_frames(dict(session_id=session, request_id=request))
        self.assertEqual([f['joint1'] for f in frames['frames']], SCAN)
        self.assertTrue(any('第3次才拍到' in w for w in frames['warnings']), frames['warnings'])

    def test_scan_first_returns_to_observe_pose_like_the_button(self):
        session = self.arm(max_actions=2)
        simulate.SimFake.values[1] = 95      # 2号离开观察姿态（80°）
        simulate.SimFake.values[5] = 40      # 夹爪也不在按钮目标
        simulate.SimFake.calls.clear()
        self.scan(session)
        state = next(x for x in self.demo.control.states.status()['states'] if x['id'] == '2' * 32)
        moved = [(j, state['angles'][j - 1]) for j in state['order'] if j in (2, 6)]
        # 只有不在1°内的关节按按钮顺序逐个回位，然后才开始扫描转1号。
        self.assertEqual(simulate.SimFake.calls[:2], [[m] for m in moved])
        self.assertEqual(simulate.SimFake.calls[2:], [[(1, a)] for a in SCAN] + [[(1, 90)]])

    def test_near_pose_is_scanned_too_and_arm_returns_to_observe(self):
        offer = self.modes.preview(dict(kind='block_sort', observe_state_id='2' * 32, near_state_id='3' * 32,
                                        scan_angles=[10, 90, 170], near_scan_angles=[20, 100, 160], scan_motion_ms=600,
                                        max_actions=1, expires_minutes=5))
        collision = offer['plan']['scan']['collision']
        # 用户2026-12-15：近距离姿态单独一组角度（与观察姿态错开），预览中按姿态列出
        self.assertEqual([v['scan_angles'] for v in offer['plan']['scan']['views']], [[10, 90, 170], [20, 100, 160]])
        self.assertEqual([c['view'] for c in collision['views']], ['模拟观察姿态', '模拟近距离观察'])
        # 碰撞余量按用户2026-12-11要求减半（约4.9毫米）后，近距离姿态的扫描转动也通过模型检查；
        # 若模型判为接近底座，仍按12月4日用户实测确认只提示不拒绝。
        self.assertTrue(collision['views'][0]['ok'])
        self.assertTrue(collision['views'][1]['ok'] or collision['views'][1].get('advisory'))
        session = self.modes.arm(dict(token=offer['token'], confirmed=True))['session']['id']
        simulate.SimFake.calls.clear()
        request = self.scan(session)
        near = [90, 100, 10, 10, 90, 90]
        expected = [[(1, a)] for a in (10, 90, 170)]                       # 观察姿态下扫描
        expected += [[(j, near[j - 1])] for j in (3, 2, 1)]                # 按近距离姿态按钮顺序到位（4、5、6号已在位跳过）
        expected += [[(1, a)] for a in (20, 100, 160)]                      # 近距离姿态下按其单独的角度扫描
        expected += [[(j, OBSERVE[j - 1])] for j in (1, 3, 2)]             # 回到观察姿态：1号先回、2号最后（用户12-15，先动2号会碰底座）
        self.assertEqual(simulate.SimFake.calls, expected)
        back = [x['joints'][0][0] for x in offer['plan']['scan']['steps'] if x['label'].startswith('回到')]
        self.assertEqual(back[0], 1)
        self.assertEqual(back[-1], 2)
        self.assertEqual(sorted(back), [1, 2, 3, 4, 5, 6])
        frames = self.modes.api_sort_frames(dict(session_id=session, request_id=request))['frames']
        self.assertEqual([(f['view_name'], f['joint1']) for f in frames],
                         [('模拟观察姿态', a) for a in (10, 90, 170)] + [('模拟近距离观察', a) for a in (20, 100, 160)])
        self.assertEqual([r['angle'] for r in frames[-1]['joints']][1:5], near[1:5], '近距离帧的六关节读数原样保存')

    def test_near_scan_angles_default_and_are_strict(self):
        # 默认0～180°每20°；本测试配置1号为10～170°，0°超出配置即整次拒绝（不截断）
        with self.assertRaises(ValueError):
            self.modes.preview(dict(kind='block_sort', observe_state_id='2' * 32, near_state_id='3' * 32, scan_angles=SCAN,
                                    max_actions=1))
        offer = self.modes.preview(dict(kind='block_sort', observe_state_id='2' * 32, near_state_id='3' * 32, scan_angles=SCAN,
                                        near_scan_angles=list(range(20, 161, 20)) + [170, 10], max_actions=1))
        self.assertEqual(offer['plan']['scan']['near_angles'], [10, 20, 40, 60, 80, 100, 120, 140, 160, 170])
        with self.assertRaises(ValueError):          # 最多13个
            self.modes.preview(dict(kind='block_sort', observe_state_id='2' * 32, near_state_id='3' * 32, scan_angles=SCAN,
                                    near_scan_angles=list(range(10, 171, 12)), max_actions=1))
        offer = self.modes.preview(dict(kind='block_sort', observe_state_id='2' * 32, near_state_id='3' * 32, scan_angles=SCAN,
                                        near_scan_angles=list(range(10, 171, 15)) + [165, 170], max_actions=1))
        self.assertEqual(len(offer['plan']['scan']['near_angles']), 13)

    def test_one_failed_read_on_arrival_does_not_stop_scan(self):
        session = self.arm()
        original = self.demo.control.read_rows
        state = dict(n=0)

        def flaky(config, allow_failed=False):
            rows = original(config, allow_failed=True)
            state['n'] += 1
            if state['n'] == 2:      # 第2次读取（到观察姿态后的到位核对）1号失败一次
                rows = [dict(r, read_ok=False, angle=None, error='I2C') if r['id'] == 1 else r for r in rows]
            return rows
        self.demo.control.read_rows = flaky
        simulate.SimFake.calls.clear()
        self.scan(session)
        self.assertEqual([c for c in simulate.SimFake.calls if c[0][0] == 1][:len(SCAN)], [[(1, a)] for a in SCAN])

    def test_all_arrival_reads_failing_still_scans(self):
        session = self.arm()
        original = self.demo.control.read_rows
        state = dict(n=0)

        def flaky(config, allow_failed=False):
            rows = original(config, allow_failed=True)
            state['n'] += 1
            if 2 <= state['n'] <= 6:   # 到位核对的全部重读都失败（1～5号）
                rows = [dict(r, read_ok=False, angle=None, error='I2C') if r['id'] <= 5 else r for r in rows]
            if not allow_failed and not all(r['read_ok'] for r in rows):
                raise ValueError('六关节读取不完整，禁止执行或保存；未重试')
            return rows
        self.demo.control.read_rows = flaky
        request = self.scan(session)
        frames = self.modes.api_sort_frames(dict(session_id=session, request_id=request))
        self.assertTrue(frames['frames'], '读不到关节不停止扫描')
        self.assertTrue(any('仍失败' in w for w in frames['warnings']), frames['warnings'])

    def test_arm_off_observe_pose_stops_before_any_pick(self):
        # 用户12-11：起点为观察姿态按钮，执行前成功读取的关节须与按钮相差不超过3°，否则不运动并停止分类。
        session = self.arm()
        request = self.scan(session)
        frames = self.modes.api_sort_frames(dict(session_id=session, request_id=request))['frames']
        submitted = [dict(frame_id=f['frame_id'], detections=block_detections(self.camera.cfg, [r['angle'] for r in f['joints']]))
                     for f in frames]
        simulate.SimFake.values[1] = OBSERVE[1] + 5
        simulate.SimFake.calls.clear()
        self.modes.api_sort_detections(dict(session_id=session, request_id=request, frames=submitted))
        items = self.wait_sorted()['items']
        self.assertIn('不在观察姿态', items[0]['message'])
        self.assertEqual(simulate.SimFake.calls, [], '起点不符时不下发任何运动')
        self.assertTrue(all(i['status'] != 'done' for i in items), items)

    def test_frames_can_be_fetched_incrementally(self):
        session = self.arm()
        request = self.scan(session)
        part = self.modes.api_sort_frames(dict(session_id=session, request_id=request, since=3))
        self.assertTrue(part['done'])
        self.assertEqual([f['joint1'] for f in part['frames']], SCAN[3:])
        with self.assertRaisesRegex(ValueError, 'since'):
            self.modes.api_sort_frames(dict(session_id=session, request_id=request, since=-1))

    def test_freeze_tolerates_one_degree_and_keeps_later_reading(self):
        manipulation = self.demo.manipulation
        base = manipulation.control.read_rows(manipulation.control.config())
        shifted = [dict(r) for r in base];shifted[1]['angle'] += 1
        far = [dict(r) for r in base];far[1]['angle'] += 2
        for after, ok in ((shifted, True), (far, False)):
            reads = iter([base, after])
            original = manipulation.control.read_rows
            manipulation.control.read_rows = lambda *a, **k: next(reads)
            try:
                with manipulation.control.hardware():
                    if ok:
                        meta, _ = manipulation.snapshot(tolerance=1)
                        self.assertEqual(meta['joints'], shifted, '定位用拍完后那次读数')
                        self.assertEqual(meta['joints_before'], base)
                    else:
                        with self.assertRaisesRegex(ValueError, '超过1°'):
                            manipulation.snapshot(tolerance=1)
            finally:
                manipulation.control.read_rows = original

    def test_stale_page_without_near_field_is_rejected(self):
        with self.assertRaisesRegex(ValueError, '刷新页面'):
            self.modes.preview(dict(kind='block_sort', observe_state_id='2' * 32, scan_angles=SCAN, max_actions=1))

    def test_already_at_observe_pose_scans_without_extra_motion(self):
        session = self.arm()
        simulate.SimFake.calls.clear()
        self.scan(session)
        self.assertEqual(simulate.SimFake.calls[0], [(1, SCAN[0])])

    def test_extra_fields_or_missing_frames_are_rejected(self):
        session = self.arm(max_actions=2)
        request = self.scan(session)
        frames = self.modes.api_sort_frames(dict(session_id=session, request_id=request))['frames']
        bad = [dict(frame_id=f['frame_id'], detections=[dict(corners=[[1, 1]] * 4, score=.9, label='red', joints=[90] * 6)])
               for f in frames]
        with self.assertRaisesRegex(ValueError, '协议外'):
            self.modes.api_sort_detections(dict(session_id=session, request_id=request, frames=bad))
        request = self.scan(session)
        frames = self.modes.api_sort_frames(dict(session_id=session, request_id=request))['frames']
        with self.assertRaisesRegex(ValueError, '每一帧'):
            self.modes.api_sort_detections(dict(session_id=session, request_id=request,
                                                frames=[dict(frame_id=frames[0]['frame_id'], detections=[])]))

    def test_scan_only_starts_on_click_without_pc_and_does_not_sort(self):
        # 用户12-04：只扫描（标定用）不需要电脑端识别程序；点击即扫描，扫完只保存帧，不识别、不分类。
        session = self.arm(scan_only=True, max_actions=2)
        self.assertTrue(self.modes.session['plan']['scan_only'])
        simulate.SimFake.calls.clear()
        state = self.modes.start_sort(dict(session_id=session))['session']
        job = self.wait(self.demo.control.job['id'])
        self.assertEqual(job['status'], 'completed', job)
        self.assertEqual(simulate.SimFake.calls, [[(1, a)] for a in SCAN] + [[(1, 90)]], '只转1号并回到观察姿态')
        s = self.modes.session
        self.assertIsNone(s['grasp_request'])
        self.assertEqual(s['last_result']['status'], 'scanned')
        self.assertIn(f'已保存{len(SCAN)}帧', s['last_result']['message'])
        self.assertIsNone(s.get('sort_progress'), '只扫描不分类')
        self.assertEqual(s['used'], 1)
        logged = [json.loads(l) for l in Path(self.demo.control.log).read_text().splitlines() if 'sort_scan_only_frames' in l]
        self.assertEqual([f['joint1'] for f in logged[-1]['frames']], SCAN, '帧编号记入日志供离线标定')
        with self.assertRaisesRegex(ValueError, '只扫描模式'):
            self.modes.api_sort_scan(dict(session_id=session, request_id=state['grasp_request']['id']))
        # 第二次点击同样直接扫描，用完次数后会话结束
        self.modes.start_sort(dict(session_id=session))
        self.assertEqual(self.wait(self.demo.control.job['id'])['status'], 'completed')
        self.assertIsNone(self.modes.status()['session'])

    def test_scan_only_must_be_boolean(self):
        with self.assertRaisesRegex(ValueError, 'scan_only'):
            self.modes.preview(dict(kind='block_sort', observe_state_id='2' * 32, near_state_id=None, scan_angles=SCAN,
                                    max_actions=1, expires_minutes=5, scan_only='yes'))

    def test_scan_needs_click_and_matching_request(self):
        session = self.arm()
        with self.assertRaisesRegex(ValueError, '没有待处理'):
            self.modes.api_sort_scan(dict(session_id=session, request_id='0' * 32))
        self.modes.start_sort(dict(session_id=session))
        with self.assertRaisesRegex(ValueError, '编号不符'):
            self.modes.api_sort_scan(dict(session_id=session, request_id='0' * 32))


if __name__ == '__main__':
    unittest.main()
