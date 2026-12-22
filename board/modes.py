"""电脑端识别模块的接入点：自动方块识别抓取模式、表情/手势跳舞模式。

授权方式（AGENTS.md“网页开启模式授权”一节）：
  * 用户在 /modes 页面先“预览”，看到本次会话的全部限制（任务类型、放置点、最多次数、
    有效期；跳舞则是每套动作的全部关节目标与用时），再点“开启模式”——这一次点击就是
    对本会话内有限次数动作的授权。
  * 会话开启前，电脑端的运动请求一律拒绝；会话超时、用完次数、任一运动失败、用户关闭
    或电脑端请求停止，会话立即结束。
  * 每次抓取仍走原抓放流程：冻结画面与真实读数 → 定位 → 完整路径检查 → 硬件锁/版本/去重 →
    Controller.write。电脑端只提交“图像里方块在哪”或“要跳哪一套”，从不提交关节角度。
"""
import base64
import hashlib
import json
import math
import secrets
import threading
import time

import arm
from dance import PATTERNS, build_routine, load_routines
from paths import BOARD, WEB
from saved_states import checked as checked_state
import sorting
from robot_model import COLLISION_MARGIN_DEG

API_VERSION = 1
KINDS = {'block_grasp': '方块识别自动抓取', 'gesture_dance': '表情手势跳舞', 'voice_control': '语音控制',
         'block_sort': '方块分类'}
VOICE_POSES = {'vertical': '竖直姿态', 'observe': '观察姿态'}
GRASP_KINDS = ('block_grasp', 'voice_control')
SORT_KINDS = ('block_sort', 'voice_control')   # 用户2026-12-15：语音“垃圾分拣”在语音会话内做一次分类扫描
MAX_CONSECUTIVE_PLAN_FAILURES = 5
GRASP_REQUEST_TIMEOUT_S = 30        # 点击“开始识别夹取”后电脑端须在此时间内冻结画面，否则本次作废
GRASP_REQUEST_STAGE_TIMEOUT_S = 120  # 冻结后须在此时间内提交识别结果或报告未找到
SORT_SCAN_TIMEOUT_S = 120            # 分类扫描（运动+拍照）最长用时
SORT_FRAME_ATTEMPTS = 5              # 冻结画面/起点最多5次（只读取，不运动）；用户12-04：读不到关节不要紧，继续执行
SORT_FRAME_RETRY_S = .4
SORT_FREEZE_RETRY_S = .1           # 用户12-18：扫描冻结一帧时读关节失败，约0.1秒后只读重读（原0.4秒且再等两帧新画面，约停1秒）
SORT_PAIR_TIMEOUT_S = 240            # 分类时每个颜色（冻结起点+规划+执行）最长用时
SORT_ALREADY_SORTED_MM = 30          # 方块中心离对应垃圾桶中心不超过此值，视为已分好，不移动
SORT_FREEZE_TOLERANCE = 1            # 用户12-11：扫描冻结前后读数允许相差1°（舵机读数跳动），定位用拍完后那次
SORT_SCAN_MOTION_MS = 600            # 用户12-11：扫描转动更流畅（每步默认600 ms、停稳150 ms）
SORT_SCAN_SETTLE_MS = 150
SORT_OBSERVE_TOLERANCE = 3           # 用户12-03实测：放完回观察姿态后2号读数差2°（负载/回差），分类判定观察姿态放宽到3°


def _int(fields, key, default, low, high, name):
    value = fields.get(key, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name}须为{low}～{high}的整数')
    return value


def _hex32(value, name):
    if not isinstance(value, str) or len(value) != 32 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError(f'{name}须为32位小写十六进制字符串')
    return value


def segment_rows(q0, q1, joints, lag):
    """同批下发一段的采样：五个关节线性插值 + 按发送顺序每关节滞后 lag（占用时比例）的包络。"""
    q0, q1 = [float(v) for v in q0[:5]], [float(v) for v in q1[:5]]
    order = [j - 1 for j in joints if j <= 5]
    span = max(abs(a - b) for a, b in zip(q0, q1))
    if span == 0:
        return []
    count = max(1, int(math.ceil(span / .25)))
    rows = [[a + (b - a) * n / count for a, b in zip(q0, q1)] for n in range(count + 1)]
    total = 1 + lag * max(len(order) - 1, 0)
    for n in range(count + len(order)):
        t = total * n / max(1, count + len(order) - 1)
        rows.append([q0[j] + min(max(t - order.index(j) * lag, 0), 1) * (q1[j] - q0[j]) if j in order else q0[j]
                     for j in range(5)])
    return rows


def detection_to_target(detection, image_size, frame_id, task_mode, destination, block_size_id):
    """把电脑端的方块检测结果转换成抓放模块的统一目标结构（source='vision'）。

    detection 两种写法（像素坐标，原图分辨率，原点左上角）：
      1) corners: 顶面四个角，沿轮廓顺序（顺/逆时针均可）；第1→第2角那条边作为夹取方向参考。
         可选 center: 顶面中心；省略时取两条对角线交点。（推荐，旋转/透视都准）
      2) bbox: [left, top, right, bottom]，可选 angle_deg: 顶面某条边在图像中的方向（度，
         0=水平向右，顺时针为正）；省略按 0。可选 center；省略取框中心。
    """
    if not isinstance(detection, dict):
        raise ValueError('detection 必须是对象')

    def point(value, name):
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or not all(arm.number(v) for v in value)):
            raise ValueError(name + '须为[u, v]两个有限数值')
        return [float(value[0]), float(value[1])]

    corners = detection.get('corners')
    if corners is not None:
        if not isinstance(corners, list) or len(corners) != 4:
            raise ValueError('corners 须为顶面4个角点')
        corners = [point(c, f'第{i + 1}个角点') for i, c in enumerate(corners)]
        if detection.get('center') is not None:
            center = point(detection['center'], 'center')
        else:
            (x1, y1), (x2, y2), (x3, y3), (x4, y4) = corners
            den = (x1 - x3) * (y2 - y4) - (y1 - y3) * (x2 - x4)
            if abs(den) < 1e-9:
                raise ValueError('四个角点退化，无法求顶面中心')
            t = ((x1 - x2) * (y2 - y4) - (y1 - y2) * (x2 - x4)) / den
            center = [x1 + t * (x3 - x1), y1 + t * (y3 - y1)]
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        bbox = [min(xs) - 2, min(ys) - 2, max(xs) + 2, max(ys) + 2]
        edge = [corners[0], corners[1]]
    elif detection.get('bbox') is not None:
        box = detection['bbox']
        if not isinstance(box, list) or len(box) != 4 or not all(arm.number(v) for v in box):
            raise ValueError('bbox 须为[left, top, right, bottom]')
        left, top, right, bottom = map(float, box)
        if right - left < 4 or bottom - top < 4:
            raise ValueError('bbox 过小')
        center = point(detection['center'], 'center') if detection.get('center') is not None else [(left + right) / 2, (top + bottom) / 2]
        angle = detection.get('angle_deg', 0)
        if not arm.number(angle):
            raise ValueError('angle_deg 须为有限数值')
        half = min(right - left, bottom - top) / 4
        dx, dy = half * math.cos(math.radians(angle)), half * math.sin(math.radians(angle))
        edge = [[center[0] - dx, center[1] - dy], [center[0] + dx, center[1] + dy]]
        bbox = [left, top, right, bottom]
    else:
        raise ValueError('detection 需要 corners 或 bbox')
    w, h = image_size
    bbox = [max(0.0, bbox[0]), max(0.0, bbox[1]), min(w - 1.0, bbox[2]), min(h - 1.0, bbox[3])]
    target = dict(source='vision', task_mode=task_mode, frame_id=frame_id, image_size=list(image_size),
                  block_size_id=block_size_id, bbox=bbox, center_px=center, edge_px=edge)
    if corners is not None:
        target['outline_px'] = corners
    if task_mode == 'pick_place':
        target['destination'] = dict(kind='fixed', name=destination)
    return target


class Modes:
    def __init__(self, demo):
        self.demo, self.control, self.manipulation = demo, demo.control, demo.manipulation
        self.dances_path = demo.data_dir / 'dances.json'
        self.session = None
        self.offer = None
        self.history = []
        self.control.modes = self
        self.collision_cache = {}
        self.last_sort = None
        self.collision_lock = threading.Lock()
        self.web_stop = None
        self.control.extra_audit_paths.extend([BOARD / 'modes.py', BOARD / 'dance.py', BOARD / 'sorting.py',
                                               BOARD / 'marker_worker.py', WEB / 'modes.html', WEB / 'modes_ui.js'])
        if self.dances_path.exists():
            self.control.extra_audit_paths.append(self.dances_path)

    # ------------------------------------------------------------------ 网页
    def status(self):
        with self.control.lock:
            self._sync()
            routines = load_routines(self.dances_path)['routines']
            cfg = self.manipulation.load()
            return dict(kinds=KINDS, patterns=PATTERNS, routines=routines, session=self._public(),
                        destinations=sorted((cfg.get('destinations') or {}).keys()),
                        saved_states=self.control.states.status()['states'],
                        mode='real' if self.control.real else 'simulation', history=self.history[-10:], last_sort=self.last_sort,
                        busy=self.control.busy)

    def _plan(self, fields):
        kind = fields.get('kind')
        if kind not in KINDS:
            raise ValueError('未知模式')
        expires_min = _int(fields, 'expires_minutes', 10, 1, 60, '有效期(分钟)')
        arms = self.control.config()
        if self.control.real and arms.get('hardware_ready') is not True:
            raise ValueError('实机未就绪（arm_config.json 的 hardware_ready 不是 true），拒绝开启')
        if kind == 'block_grasp':
            grasp = self._grasp_settings(fields)
            # 只夹取并抬升结束时保持夹持，无法连续抓第二块。
            max_actions = 1 if grasp['task_mode'] == 'pickup' else _int(fields, 'max_actions', 3, 1, 20, '最多抓取次数')
            return dict(kind=kind, **grasp, max_actions=max_actions, expires_minutes=expires_min,
                        conditions='每次由电脑端识别结果在新冻结画面上定位，并完整检查路径后自动执行；'
                                   '桌面只放待抓方块，放置点保持空；任一步失败立即结束会话，不重试、不复位、不松爪。')
        if kind == 'voice_control':
            return self._voice_plan(fields, arms, expires_min)
        if kind == 'block_sort':
            return self._sort_plan(fields, arms, expires_min)
        base = self._state(arms, fields.get('base_state_id'), '跳舞起始姿态')
        routines = self._routines(arms, base, fields.get('routines'))
        return dict(kind=kind, base_state=base, routines=routines,
                    max_actions=_int(fields, 'max_actions', 10, 1, 30, '最多跳舞次数'),
                    cooldown_s=_int(fields, 'cooldown_s', 3, 0, 60, '两次之间最短间隔(秒)'),
                    expires_minutes=expires_min,
                    conditions='每套动作先回到起始姿态（已到位的关节跳过；其余全部同批在300 ms内到位，读数不全或模型检查不通过则不运动、本次失败），再按列出的整数目标摆动；'
                               '运动中不回读，周围留出摆动空间；失败立即结束会话，不重试、不复位、不松爪。')

    def _grasp_settings(self, fields):
        """方块识别抓取的会话参数（自动抓取模式与语音模式共用）。"""
        task_mode = fields.get('task_mode', 'pick_place')
        if task_mode not in ('pick_place', 'pickup'):
            raise ValueError('任务类型须为 pick_place 或 pickup')
        cfg = self.manipulation.load()
        destination = fields.get('destination')
        if task_mode == 'pick_place' and destination not in (cfg.get('destinations') or {}):
            raise ValueError('请选择一个已保存的固定放置点（在框选抓放页面保存）')
        score = fields.get('min_score', 0.5)
        if not arm.number(score) or not 0 <= score <= 1:
            raise ValueError('min_score 须为0～1')
        ready = self.manipulation.status()['execution_readiness']
        if not ready['ready']:
            raise ValueError('抓放配置未就绪：' + '；'.join(i['reason'] for i in ready['issues']))
        return dict(task_mode=task_mode, destination=destination if task_mode == 'pick_place' else None,
                    destination_xy_mm=(cfg['destinations'][destination] if task_mode == 'pick_place' else None),
                    min_score=float(score), block_size_id=cfg['block_size_id'])

    def _state(self, arms, state_id, label):
        state = next((s for s in self.control.states.status()['states'] if s['id'] == state_id), None)
        if state is None:
            raise ValueError(f'请选择一个已保存的姿态按钮作为{label}')
        return dict(checked_state(arms, state), id=state['id'])

    def _routines(self, arms, base, names):
        available = load_routines(self.dances_path)['routines']
        names = names or sorted(available)
        if not isinstance(names, list) or not names or any(n not in available for n in names):
            raise ValueError('跳舞动作须从 dances.json 的 routines 中选择')
        routines = {}
        for n in names:
            try:
                routines[n] = build_routine(arms, base, n, available[n])
            except ValueError as exc:
                raise ValueError(f'动作“{n}”从起始姿态“{base["name"]}”出发不能执行：{exc}；请换起始姿态或修改 dances.json') from None
            check = self.check_collision(routines[n])
            if check['checked'] and not check['ok']:
                raise ValueError(f'动作“{n}”从起始姿态“{base["name"]}”出发：{check["error"]}')
        return routines

    def _voice_plan(self, fields, arms, expires_min):
        """语音控制会话（用户11-19）：列出语音可触发的全部动作及其参数。"""
        vertical = self._state(arms, fields.get('vertical_state_id'), '语音“竖直姿态”')
        observe = self._state(arms, fields.get('observe_state_id'), '语音“观察姿态”')
        routines = self._routines(arms, vertical, fields.get('routines'))
        servo_ms, servo_settle = arm.timing(dict(arms, motion_ms=fields.get('servo_motion_ms')))
        limits = {}
        for joint in range(1, 7):
            pair = (arms.get('joint_limits') or {}).get(str(joint))
            try:
                limits[str(joint)] = [arm.angle(arms, joint, pair[0]), arm.angle(arms, joint, pair[1])]
            except (TypeError, ValueError, IndexError):
                continue      # 未配置范围的关节不能用语音转动
        if not limits:
            raise ValueError('arm_config.json 没有任何已配置范围的关节，语音不能转动舵机')
        grasp_enabled = fields.get('grasp_enabled', True)
        if type(grasp_enabled) is not bool:
            raise ValueError('grasp_enabled 须为 true 或 false')
        grasp = self._grasp_settings(fields) if grasp_enabled else None
        sort_enabled = fields.get('sort_enabled', False)
        if type(sort_enabled) is not bool:
            raise ValueError('sort_enabled 须为 true 或 false')
        sort = self._voice_sort_plan(fields, arms, expires_min) if sort_enabled else None
        return dict(kind='voice_control', poses=dict(vertical=vertical, observe=observe), base_state=vertical,
                    routines=routines, cooldown_s=_int(fields, 'cooldown_s', 3, 0, 60, '两次跳舞之间最短间隔(秒)'),
                    servo=dict(motion_ms=servo_ms, settle_ms=servo_settle, limits=limits), grasp=grasp, sort=sort,
                    max_actions=_int(fields, 'max_actions', 20, 1, 50, '最多动作次数'), expires_minutes=expires_min,
                    conditions='每句语音经识别与分类后最多触发一次以上列出的动作：调整到所列竖直/观察姿态（按所列顺序逐关节）；'
                               '把说出的一个舵机转到说出的整数角度（必须在所列范围内，超出即拒绝，不截断）；'
                               '跳所列舞蹈（先在300 ms内同时回到竖直，已到位跳过）；'
                               + ('抓方块（每次重新冻结画面、识别、完整检查路径后执行）；' if grasp else '')
                               + ('垃圾分拣（每说一次做一次完整扫描与分类，步骤与限制见下方“垃圾分拣”）；' if sort else '')
                               + '表情/手势识别触发的跳舞同样计入次数。舵机与姿态调整不做碰撞检查，与网页手动调整相同，周围须留出空间；'
                                 '任一动作失败立即结束会话，不重试、不复位、不松爪。')

    def _voice_sort_plan(self, fields, arms, expires_min):
        """语音“垃圾分拣”（用户2026-12-15）：与方块分类会话相同的扫描与分类计划；观察姿态就是语音会话的“观察姿态”按钮。
        每说一次“垃圾分拣”等同在分类会话里点一次“开始分类扫描”，一次扫描及其分类计入语音会话1次。"""
        mapped = dict(observe_state_id=fields.get('observe_state_id'), near_state_id=fields.get('sort_near_state_id') or '',
                      scan_only=False)
        for key in ('scan_angles', 'near_scan_angles', 'scan_motion_ms', 'scan_settle_ms', 'min_score'):
            if 'sort_' + key in fields:
                mapped[key] = fields['sort_' + key]
        plan = self._sort_plan(mapped, arms, expires_min)
        for key in ('kind', 'max_actions', 'expires_minutes'):
            plan.pop(key)
        plan['conditions'] = plan['conditions'].replace('每点一次“开始分类扫描”', '每说一次“垃圾分拣”', 1)
        return plan

    def preview(self, fields):
        """生成本次会话的完整参数供用户核对；不运动。"""
        with self.control.lock:
            self.control.idle()
            plan = self._plan(fields)
            audit = self.control.audit(dict(operation='mode_preview', kind=plan['kind'], moves=0))
            self.offer = dict(token=secrets.token_urlsafe(24), expires=time.monotonic() + 120, plan=plan, audit=audit,
                              fields={k: v for k, v in fields.items() if k != 'csrf'})
            return dict(token=self.offer['token'], expires_in=120, plan=plan,
                        mode='real' if self.control.real else 'simulation')

    def arm(self, fields):
        """用户点击“开启模式”：授权本会话内的有限次数动作。"""
        with self.control.lock:
            offer = self.offer
            if not offer or fields.get('token') != offer['token'] or fields.get('confirmed') is not True:
                raise ValueError('请先预览本次模式参数并勾选确认')
            self.offer = None
            if time.monotonic() > offer['expires']:
                raise ValueError('预览已过期，请重新预览')
            plan = self._plan(offer['fields'])
            if plan != offer['plan']:
                raise ValueError('预览后配置或姿态已变化，请重新预览')
            audit = self.control.audit(dict(operation='mode_arm', kind=plan['kind'], moves=0))
            if audit['hashes'] != offer['audit']['hashes']:
                raise ValueError('规则、代码或配置已变化，请重新预览')
            now = time.time()
            self.session = dict(id=secrets.token_hex(16), kind=plan['kind'], plan=plan, audit_hashes=audit['hashes'],
                                armed_at=now, expires_at=now + 60 * plan['expires_minutes'], used=0,
                                last_action_at=0, plan_failures=0, jobs=[], status='armed',
                                message={'block_grasp': '等待点击“开始识别夹取”', 'block_sort': '等待点击“开始分类扫描”',
                                         'voice_control': '等待语音指令'}.get(plan['kind'], '等待电脑端请求'),
                                grasp_request=None, last_result=None, grasps=0)
            self.control.record('mode_armed', dict(session=self.session['id'], plan=plan))
            return dict(session=self._public())

    def disarm(self, fields=None, source='web', reason=None):
        with self.control.lock:
            if self.session is None:
                return dict(session=None, message='当前没有开启的模式')
            if source == 'pc' and (fields or {}).get('session_id') not in (None, self.session['id']):
                raise ValueError('会话编号不符')
            ended = self.session
            self.session = None
            ended.update(status='ended', ended_at=time.time(),
                         message=reason or ('网页关闭模式' if source == 'web' else '电脑端请求停止'))
            self.history.append({k: ended[k] for k in ('id', 'kind', 'used', 'status', 'message')})
            if ended.get('last_scan') or ended.get('sort_progress'):
                # 会话按次数结束后网页仍能看到最后一次分类的扫描结果与进度（只读显示）。
                self.last_sort = dict(session=ended['id'], ended_at=ended['ended_at'], message=ended['message'],
                                      last_result=ended.get('last_result'), last_scan=ended.get('last_scan'),
                                      sort_progress=ended.get('sort_progress'))
            self.control.record('mode_ended', dict(session=ended['id'], used=ended['used'], reason=ended['message']))
            return dict(session=None, message=ended['message'] + '；已下发的运动无法撤回，不是硬件急停')

    # ------------------------------------------------------------------ 网页跳舞预设按钮
    def check_collision(self, routine):
        """用抓放的CAD碰撞模型检查：起始姿态 → 每一拍（同批下发线性插值 + 20 ms发送滞后包络）。

        到起始姿态一步从执行时的实际读数出发，在 run_dance 中单独检查（check_start_move）。
        结果按动作、模型与配置缓存。模型为CAD估计，未实测；不代表实机轨迹已验证。"""
        cfg = self.manipulation.load()
        if cfg.get('cad') is None:
            return dict(checked=False, ok=None, note='未配置CAD碰撞模型，没有做碰撞检查')
        from manipulation_geometry import ManipulationRobot, calibration_version
        arms = self.control.config()
        key = hashlib.sha256(json.dumps([routine['sha256'], calibration_version(cfg), arms], sort_keys=True).encode()).hexdigest()
        with self.collision_lock:
            if key in self.collision_cache:
                return self.collision_cache[key]
            started = time.monotonic()
            robot = ManipulationRobot(cfg, arms)
            margin = robot._cad_reach * math.radians(COLLISION_MARGIN_DEG)
            lag = robot.SEND_GAP_MS / max(1, min(s['motion_ms'] for s in routine['steps']))
            state = [float(v) for v in routine['base_state']['angles'][:5]]
            samples = 0
            result = None
            beats = [s for s in routine['steps'] if not s['label'].startswith('到起始姿态')]
            try:
                robot.collision(state, None, margin)
                for index, step in enumerate(beats, 1):
                    q0 = list(state)
                    for j, v in step['joints']:
                        if j <= 5:
                            state[j - 1] = float(v)
                    rows = segment_rows(q0, state, [j for j, _ in step['joints']], lag)
                    if not rows:
                        continue
                    samples += len(rows)
                    try:
                        robot.collision_samples(rows, None, margin)
                    except ValueError as exc:
                        raise ValueError(f'第{index}拍（{step["label"]}）模型碰撞检查未通过：{exc}') from None
                result = dict(checked=True, ok=True, samples=samples, note='CAD模型碰撞检查通过（模型估计，未实测）')
            except ValueError as exc:
                result = dict(checked=True, ok=False, samples=samples, error=str(exc))
            result['seconds'] = round(time.monotonic() - started, 2)
            if len(self.collision_cache) > 64:
                self.collision_cache.clear()
            self.collision_cache[key] = result
            return result

    def check_start_move(self, current, joints, motion_ms):
        """从执行时的实际读数到起始姿态、同批下发的模型碰撞检查（线性插值 + 发送滞后包络）。返回错误文字或 None。"""
        cfg = self.manipulation.load()
        if cfg.get('cad') is None:
            return '未配置CAD碰撞模型'
        from manipulation_geometry import ManipulationRobot
        robot = ManipulationRobot(cfg, self.control.config())
        margin = robot._cad_reach * math.radians(COLLISION_MARGIN_DEG)
        q1 = list(current)
        for j, v in joints:
            if j <= 5:
                q1[j - 1] = float(v)
        try:
            robot.collision([float(v) for v in current], None, margin)
            rows = segment_rows(current, q1, [j for j, _ in joints], robot.SEND_GAP_MS / max(1, motion_ms))
            if rows:
                robot.collision_samples(rows, None, margin)
        except ValueError as exc:
            return str(exc)
        return None

    def _move_to_start(self, controller, p, index, step, base_cfg):
        """用户11-13：跳舞前回到起始姿态。已到位（±1°）的关节跳过；全部到位则不等待直接开始第一拍；
        其余关节同批在300 ms内到位，读数不全或模型检查不通过则不运动并报错。"""
        rows = self.control.read_rows(base_cfg, allow_failed=True)
        known = {r['id']: r['angle'] for r in rows if r['read_ok']}
        need = [[j, v] for j, v in step['joints'] if j not in known or abs(known[j] - v) > 1]
        if not need:
            self.control.record('dance_start_pose', dict(id=p['token'], start_move='already_there', readings=rows))
            return
        missing = [j for j in range(1, 6) if j not in known]
        error = f'{missing}号关节读取失败，无法检查回到竖直的路径' if missing else None
        if error is None and any(j <= 5 for j, _ in need):
            error = self.check_start_move([float(known[j]) for j in range(1, 6)], need, step['motion_ms'])
        self.control.record('dance_start_pose', dict(id=p['token'], start_move='sync' if error is None else 'refused',
                                                     reason=error, readings=rows, joints=need))
        if error is not None:
            # 用户11-13要求全部关节同步回到竖直，不再逐关节；同步路径不能确认时不运动。
            raise ValueError('未开始跳舞（未运动）：' + error + '；请先用“' + step['label'].split('：')[-1] + '”姿态按钮回到起始姿态再试')
        controller.config = dict(base_cfg, motion_ms=step['motion_ms'], settle_ms=step['settle_ms'])
        self.control.record('sending', dict(id=p['token'], step=index, joints=need, operation='dance'))
        self.control.note_motion(need, arm.START_MOVE_MS)
        try:
            controller.write([tuple(pair) for pair in need], retries=arm.MAX_WRITE_RETRIES, start_move=True)
        finally:
            for retry in getattr(controller, 'last_retries', []):
                self.control.record('write_retry', dict(id=p['token'], step=index, **retry))
        with self.control.lock:
            for joint, value in need:
                self.control.commanded[str(joint)] = value

    def _web_routine(self, fields):
        name = fields.get('routine')
        available = load_routines(self.dances_path)['routines']
        if name not in available:
            raise ValueError('未知跳舞预设：' + str(name))
        states = self.control.states.status()
        state = next((x for x in states['states'] if x['id'] == fields.get('state_id')), None)
        if state is None:
            raise ValueError('请选择一个已保存的姿态按钮作为跳舞起始姿态')
        arms = self.control.config()
        base = dict(checked_state(arms, state), id=state['id'])
        try:
            routine = build_routine(arms, base, name, available[name])
        except ValueError as exc:
            raise ValueError(f'“{available[name].get("label", name)}”从起始姿态“{base["name"]}”出发不能执行：{exc}；请换起始姿态或修改 dances.json') from None
        return routine, states['sha256']

    def warm_dance_checks(self):
        """服务启动后在后台预先做各跳舞预设 × 各姿态按钮的模型碰撞检查并缓存（纯计算，不运动），
        让网页卡片和“开始跳舞”不用等首次20～30秒的检查。不合法的组合直接跳过。"""
        try:
            names = list(load_routines(self.dances_path)['routines'])
            states = [s['id'] for s in self.control.states.status()['states']]
        except Exception:
            return
        for state_id in states:
            for name in names:
                try:
                    with self.control.lock:
                        routine, _ = self._web_routine(dict(routine=name, state_id=state_id))
                    self.check_collision(routine)
                except Exception:
                    continue

    def dance_presets(self):
        with self.control.lock:
            return dict(routines=load_routines(self.dances_path)['routines'], patterns=PATTERNS,
                        mode='real' if self.control.real else 'simulation')

    def dance_preview(self, fields):
        """生成网页跳舞按钮显示的完整计划与模型碰撞检查；不运动。"""
        with self.control.lock:
            routine, states_sha = self._web_routine(fields)
        check = self.check_collision(routine)
        return dict(routine=routine, states_sha256=states_sha, collision=check,
                    mode='real' if self.control.real else 'simulation')

    def dance_start(self, fields):
        """用户点击卡片上的“开始跳舞”：即本次授权卡片列出的这一套动作。"""
        request_id = _hex32(fields.get('request_id'), 'request_id')
        if fields.get('confirmed') is not True:
            raise ValueError('请点击显示本次全部参数的跳舞按钮')
        with self.control.lock:
            routine, states_sha = self._web_routine(fields)
        check = self.check_collision(routine)
        with self.control.lock:
            if request_id in self.control.direct_jobs:
                job = self.control.direct_jobs[request_id]
                if job['parameters'].get('routine_sha256') != fields.get('routine_sha256'):
                    raise ValueError('请求编号已经绑定其他参数')
                return dict(job=job, duplicate=True)
            again, again_sha = self._web_routine(fields)
            if again != routine or again_sha != states_sha or states_sha != fields.get('states_sha256'):
                raise ValueError('姿态按钮或跳舞配置已变化，请刷新页面重新核对')
            if routine['sha256'] != fields.get('routine_sha256'):
                raise ValueError('按钮显示的动作与当前配置不同，请刷新页面重新核对')
            if check['checked'] and not check['ok']:
                raise ValueError(check['error'])
            self._sync()
            if self.session is not None:
                raise ValueError('识别模式正在开启中，请先在 /modes 关闭模式再用按钮跳舞')
            self.control.idle()
            arms = self.control.config()
            if self.control.real and arms.get('hardware_ready') is not True:
                raise ValueError('实机未就绪，拒绝运动')
            args = dict(operation='dance', session=None, source='web_button', routine=routine['name'],
                        routine_sha256=routine['sha256'], states_sha256=states_sha, collision=check,
                        steps=routine['steps'], moves=len(routine['steps']))
            audit = self.control.audit(args)
            self.web_stop = None
            result = self.control._start_direct(request_id, args, audit)
            return dict(job={k: result['job'].get(k) for k in ('id', 'status', 'total')}, routine=routine['name'],
                        duration_ms=routine['duration_ms'])

    def dance_stop(self, fields):
        """停止网页按钮跳舞的后续拍子；已下发的那一拍无法撤回。"""
        with self.control.lock:
            job = self.control.job
            if not (self.control.busy and job and job['parameters'].get('operation') == 'dance'
                    and job['parameters'].get('session') is None):
                return dict(stopped=False, message='当前没有正在进行的按钮跳舞')
            self.web_stop = job['id']
            return dict(stopped=True, message='已请求停止：当前这一拍结束后不再下发；已发出的指令无法撤回')

    # ------------------------------------------------------------------ 内部
    def _public(self):
        s = self.session
        if s is None:
            return None
        out = {k: s[k] for k in ('id', 'kind', 'used', 'status', 'message', 'jobs')}
        request = s.get('grasp_request')
        out.update(grasp_request=request and dict({k: request[k] for k in ('id', 'stage', 'clicked_at')}, task=request.get('task')),
                   last_result=s.get('last_result'), last_scan=s.get('last_scan'), sort_progress=s.get('sort_progress'))
        out.update(max_actions=s['plan']['max_actions'], expires_in=max(0, int(s['expires_at'] - time.time())),
                   plan=s['plan'])
        return out

    def _sync(self):
        """检查会话是否过期、次数用完或上一个动作失败；需要时结束会话。"""
        s = self.session
        if s is None:
            return
        request = s.get('grasp_request')
        if request and time.time() > request['deadline']:
            self._finish_request(s, request['id'], 'expired',
                                 '电脑端没有在规定时间内完成识别（程序未运行或已退出？），本次未执行，可再点一次')
        job = self.control.job
        if job and job.get('id') in s['jobs'] and job.get('status') in ('failed', 'unknown'):
            self.disarm(reason='动作执行失败，会话已结束：' + str(job.get('error') or job.get('message')))
        elif time.time() > s['expires_at']:
            self.disarm(reason='会话已到有效期')
        elif s['used'] >= s['plan']['max_actions'] and not self.control.busy and not s.get('grasp_request'):
            self.disarm(reason='已用完本次会话的动作次数')

    def _session(self, fields, kind, allow_used_up=False):
        kinds = (kind,) if isinstance(kind, str) else tuple(kind)
        wanted = '或'.join(KINDS[k] for k in kinds)
        self._sync()
        s = self.session
        if s is None:
            raise ValueError('模式未开启：请先在网页 /modes 上开启' + wanted)
        if s['kind'] not in kinds:
            raise ValueError('当前开启的是' + KINDS[s['kind']] + '，不是' + wanted)
        if fields.get('session_id') != s['id']:
            raise ValueError('会话编号不符（会话可能已重开），请重新读取 /api/v1/mode')
        if s['used'] >= s['plan']['max_actions'] and not allow_used_up:
            raise ValueError('本会话动作次数已用完')
        audit = self.control.audit(dict(operation='mode_check', kind=kind, moves=0))
        # 冻结画面等新证据文件会加入审计清单；只比较开启时已存在的规则/代码/配置文件。
        if any(audit['hashes'].get(path) != digest for path, digest in s['audit_hashes'].items()):
            self.disarm(reason='规则、代码或配置在会话期间变化')
            raise ValueError('规则、代码或配置在会话期间变化，会话已结束')
        return s

    # ------------------------------------------------------------------ 识别夹取开始按钮
    def start_grasp(self, fields):
        """网页“开始识别夹取”：允许电脑端做一次完整的冻结→识别→提交（每次点击只一次，不自动重试）。不运动。"""
        with self.control.lock:
            s = self._session(fields, 'block_grasp')
            if s.get('grasp_request'):
                raise ValueError('上一次识别夹取还没结束，请等它完成')
            if self.control.busy:
                raise ValueError('机械臂正在执行动作，请等它结束')
            now = time.time()
            s['grasp_request'] = dict(id=secrets.token_hex(16), stage='waiting_pc', clicked_at=now,
                                      deadline=now + GRASP_REQUEST_TIMEOUT_S, task='grasp')
            s['message'] = '已点击开始识别夹取，等待电脑端冻结画面并识别……'
            self.control.record('mode_grasp_request', dict(session=s['id'], request=s['grasp_request']['id']))
            return dict(session=self._public())

    def _request(self, s, fields, stages, task=None):
        request = s.get('grasp_request')
        if request is None:
            raise ValueError('没有待处理的识别夹取：请在网页 /modes 点击“开始识别夹取”')
        if fields.get('request_id') != request['id']:
            raise ValueError('识别夹取编号不符（该次可能已结束），请等待下一次点击')
        if request['stage'] not in stages:
            raise ValueError('该次识别夹取已在进行或已结束，不能重复提交')
        if task is not None and request.get('task') != task:
            raise ValueError('该编号是' + {'grasp': '抓方块', 'sort': '分类扫描'}.get(request.get('task'), '其他') + '请求，不能用于本接口')
        return request

    def _finish_request(self, s, request_id, status, message):
        request = s.get('grasp_request')
        if request is None or request['id'] != request_id:
            return
        s['grasp_request'] = None
        s['last_result'] = dict(request_id=request_id, status=status, message=str(message)[:300], at=time.time())
        s['message'] = message if status != 'started' else s['message']
        self.control.record('mode_grasp_result', dict(session=s['id'], request=request_id, status=status,
                                                      message=str(message)[:300]))

    def api_block_report(self, fields):
        """电脑端报告本次未提交的原因（没找到方块、识别服务出错、冻结失败等），本次结束。不运动。"""
        with self.control.lock:
            s = self._session(fields, GRASP_KINDS + ('block_sort',), allow_used_up=True)
            request = self._request(s, fields, ('waiting_pc', 'frozen', 'scanned'))
            message = fields.get('message')
            if not isinstance(message, str) or not message.strip():
                raise ValueError('message 须为非空字符串')
            self._finish_request(s, request['id'], 'not_submitted', '本次未执行：' + message.strip()[:280])
            return dict(session=self._public())

    # ------------------------------------------------------------------ 电脑端 API
    def api_health(self):
        return dict(service='mechanical-arm-board', api_version=API_VERSION,
                    mode='real' if self.control.real else 'simulation', camera=self.demo.camera.status(),
                    busy=self.control.busy)

    def api_mode(self):
        with self.control.lock:
            self._sync()
            s = self.session
            if s is None:
                return dict(armed=False, kind=None, session_id=None, busy=self.control.busy)
            public = self._public()
            out = dict(armed=True, kind=s['kind'], session_id=s['id'], used=s['used'], max_actions=public['max_actions'],
                       expires_in=public['expires_in'], busy=self.control.busy, message=s['message'])
            if s['kind'] == 'gesture_dance':
                out.update(routines=sorted(s['plan']['routines']), cooldown_s=s['plan']['cooldown_s'])
            elif s['kind'] == 'voice_control':
                plan, request = s['plan'], s.get('grasp_request')
                out.update(routines=sorted(plan['routines']), cooldown_s=plan['cooldown_s'],
                           poses={k: v['name'] for k, v in plan['poses'].items()}, servo=plan['servo'],
                           grasp=plan['grasp'] and dict(task_mode=plan['grasp']['task_mode'],
                                                        min_score=plan['grasp']['min_score'],
                                                        destination=plan['grasp']['destination']),
                           sort=plan.get('sort') and dict(min_score=plan['sort']['min_score'],
                                                          scan_angles=plan['sort']['scan']['angles'],
                                                          near_scan_angles=plan['sort']['scan'].get('near_angles', []),
                                                          bins=plan['sort']['bins']),
                           sort_progress=s.get('sort_progress'),
                           grasp_request=request['id'] if request and request['stage'] == 'waiting_pc' else None,
                           request_task=request.get('task') if request else None,
                           retry_of=request.get('retry_of') if request else None)
            elif s['kind'] == 'block_sort':
                request = s.get('grasp_request')
                out.update(min_score=s['plan']['min_score'], scan_angles=s['plan']['scan']['angles'],
                           near_scan_angles=s['plan']['scan'].get('near_angles', []),
                           bins=s['plan']['bins'], sort_progress=s.get('sort_progress'),
                           grasp_request=request['id'] if request and request['stage'] == 'waiting_pc' else None,
                           retry_of=request.get('retry_of') if request else None)
            else:
                request = s.get('grasp_request')
                out.update(task_mode=s['plan']['task_mode'], min_score=s['plan']['min_score'],
                           grasp_request=request['id'] if request and request['stage'] == 'waiting_pc' else None)
            return out

    def api_job(self):
        with self.control.lock:
            self._sync()
            job = self.control.job
            if not job:
                return dict(job=None, busy=self.control.busy)
            return dict(busy=self.control.busy, job={k: job.get(k) for k in
                        ('id', 'status', 'sent', 'total', 'message', 'error', 'note')})

    def api_snapshot(self):
        """最新一帧 JPEG（不冻结、不读舵机），供电脑端预览或用开发板摄像头做手势识别。"""
        with self.demo.camera.condition:
            if not self.demo.camera.status()['connected']:
                raise ValueError('摄像头未连接')
            return bytes(self.demo.camera.jpeg)

    def api_block_frame(self, fields):
        """冻结一帧：读取六关节真实读数 + 当前画面，返回给电脑端识别。不运动。"""
        with self.control.lock:
            s = self._session(fields, GRASP_KINDS)
            request = self._request(s, fields, ('waiting_pc',), 'grasp')
            request.update(stage='freezing', deadline=time.time() + GRASP_REQUEST_STAGE_TIMEOUT_S)
            s['message'] = '正在冻结画面……'
        try:
            captured = self.manipulation.capture({})
        except Exception as exc:
            with self.control.lock:
                self._finish_request(s, request['id'], 'failed', '本次未执行：冻结画面失败：' + str(exc))
            raise
        with self.control.lock:
            if s.get('grasp_request') is request:
                request.update(stage='frozen', frame_id=captured['id'])
                s['message'] = '画面已冻结，电脑端正在识别……'
        return {k: captured[k] for k in ('id', 'image_size', 'captured_at', 'joints', 'jpeg_base64')} | dict(frame_id=captured['id'])

    def api_block_target(self, fields):
        """提交识别结果：定位 → 完整规划 → 自动执行（会话授权）。返回本次任务编号。"""
        with self.control.lock:
            s = self._session(fields, GRASP_KINDS)
            request = self._request(s, fields, ('frozen',), 'grasp')
            plan = self._grasp_plan(s)
            frame_id = _hex32(fields.get('frame_id'), 'frame_id')
            try:
                if frame_id != request.get('frame_id'):
                    raise ValueError('提交的画面不是本次点击后冻结的那一帧')
                detection = fields.get('detection')
                score = (detection or {}).get('score', 1.0)
                if not arm.number(score) or score < plan['min_score']:
                    raise ValueError(f'检测置信度{score!r}低于本会话下限{plan["min_score"]}，未规划')
                meta = self.manipulation.evidence(frame_id)
                target = detection_to_target(detection, meta['image_size'], frame_id, plan['task_mode'],
                                             plan['destination'], plan['block_size_id'])
            except Exception as exc:
                self._finish_request(s, request['id'], 'rejected', '本次未执行：' + str(exc))
                raise
            request.update(stage='planning', deadline=time.time() + 600)
            s['message'] = '已识别到方块，开发板正在规划路径……'
        try:
            preview = self.manipulation.preview(dict(target=target))
        except Exception as exc:
            with self.control.lock:
                if self.session is s:
                    s['plan_failures'] += 1
                    self._finish_request(s, request['id'], 'plan_failed', '本次未执行，规划未通过：' + str(exc))
                    if s['plan_failures'] >= MAX_CONSECUTIVE_PLAN_FAILURES:
                        self.disarm(reason=f'连续{MAX_CONSECUTIVE_PLAN_FAILURES}次规划未通过')
            raise
        with self.control.lock:
            if self.session is not s:
                self.control.pending = None
                raise ValueError('规划期间会话已结束，未执行')
            try:
                self._session(fields, GRASP_KINDS)
            except Exception as exc:
                self._finish_request(s, request['id'], 'rejected', '本次未执行：' + str(exc))
                raise
            token = preview['token']
            self.control.record('mode_execute', dict(session=s['id'], token=token, kind=s['kind'],
                                                     detection=detection, target=target))
            try:
                result = self.control.execute(dict(token=token, confirmed=True))
            except Exception as exc:
                self._finish_request(s, request['id'], 'failed', '本次未执行：' + str(exc))
                raise
            s['used'] += 1
            s['grasps'] = s.get('grasps', 0) + 1
            s['plan_failures'] = 0
            s['jobs'].append(token)
            s['last_action_at'] = time.time()
            s['message'] = f'第{s["used"]}次抓取已开始执行'
            self._finish_request(s, request['id'], 'started', f'第{s["used"]}次抓取已开始执行（结果见上方会话状态）')
            steps = preview['parameters']['plan']['steps']
            return dict(job=result['job'] and {k: result['job'].get(k) for k in ('id', 'status')},
                        target=preview['parameters']['plan']['target'], steps=len(steps),
                        warnings=preview['parameters']['plan'].get('warnings', []), used=s['used'])

    # ------------------------------------------------------------------ 方块分类：扫描识别（用户12-03）
    def _sort_plan(self, fields, arms, expires_min):
        """方块分类会话：观察姿态下只转1号关节扫描（目标、用时全部列出），识别垃圾桶标记与方块，再自动逐个分类。"""
        cfg = self.manipulation.load()
        from cad_geometry import dynamic_capture
        if not dynamic_capture(cfg):
            raise ValueError('方块分类需要随臂定位配置（joint_snapshot_v1）')
        ready = self.manipulation.status()['execution_readiness']
        if not ready['ready']:
            raise ValueError('抓放配置未就绪：' + '；'.join(i['reason'] for i in ready['issues']))
        if 'near_state_id' not in fields:
            # 用户12-04实测：部署前打开、未刷新的旧页面没有近距离姿态，悄悄只扫了观察姿态。新页面总会带这一项（不用时为空）。
            raise ValueError('页面版本过旧（没有“近距离观察姿态”一项），请刷新页面（Cmd+R）后重新开启')
        observe = self._state(arms, fields.get('observe_state_id'), '观察姿态')
        views = [observe]
        # 用户12-03：固定观察姿态只能看到离底座约227毫米以外；可再选一个近距离观察姿态，两个姿态都转1号扫描。
        if fields.get('near_state_id'):
            near = self._state(arms, fields.get('near_state_id'), '近距离观察姿态')
            if near['id'] == observe['id']:
                raise ValueError('近距离观察姿态须与观察姿态不同')
            views.append(near)
        angles = sorting.scan_angles(arms, fields.get('scan_angles', list(range(10, 171, 20))))
        # 用户2026-12-15：两个姿态用同一组角度时接缝在同一方位，桶标记恰在接缝处会两个姿态都被画面边缘切掉。
        # 近距离姿态单独一组角度。用户同日再测：每20°时标记（约占14～19°方位）仍可能在相邻两帧都被左右切掉，
        # 一帧只覆盖约31～40°方位，按用户要求默认0～180°每15°一个（13帧）。
        near_angles = (sorting.scan_angles(arms, fields.get('near_scan_angles', list(range(0, 181, 15))))
                       if len(views) > 1 else [])
        motion_ms, settle_ms = arm.timing(dict(arms, motion_ms=fields.get('scan_motion_ms', SORT_SCAN_MOTION_MS),
                                               settle_ms=fields.get('scan_settle_ms', SORT_SCAN_SETTLE_MS)))
        steps, sweeps = [], []
        for index, view in enumerate(views):
            steps += self._pose_steps(arms, view, '到' + view['name'])
            view_angles = angles if index == 0 else near_angles
            steps += sorting.scan_steps(view['angles'], view_angles, motion_ms, settle_ms, view=index, name=view['name'])
            sweep = self.check_scan_sweep(view['angles'], view_angles, motion_ms)
            sweep['view'] = view['name']
            if sweep['checked'] and not sweep['ok']:
                if index == 0:
                    raise ValueError(f'在“{view["name"]}”下扫描转动的模型碰撞检查未通过：' + sweep['error'])
                # 用户2026-12-04：近距离观察姿态（90,100,10,10,90,90）转1号已由用户实测确认无碰撞，
                # 模型（原约10毫米余量，2026-12-11减半）判为接近底座时，近距离姿态的模型结果只提示、不拒绝，预览中如实列出。
                sweep['error'] += '（模型估计；近距离姿态按用户实测确认执行，未据此拒绝）'
                sweep['advisory'] = True
            sweeps.append(sweep)
        # 扫描结束回到观察姿态（分类的起点与每块放完后的回位都以它为准）。
        # 用户2026-12-15：近距离姿态扫到1号最左后按观察按钮顺序先动2号，实机会碰到底座。
        # 从近距离姿态回观察姿态时改为1号先回、2号最后动，其余关节保持按钮顺序。
        back = None if len(views) == 1 else [1] + [j for j in observe['order'] if j not in (1, 2)] + [2]
        steps += self._pose_steps(arms, observe, '回到' + observe['name'], back)
        sweep = dict(sweeps[0], views=sweeps)
        score = fields.get('min_score', 0.5)
        if not arm.number(score) or not 0 <= score <= 1:
            raise ValueError('min_score 须为0～1')
        scan_only = fields.get('scan_only', False)
        if not isinstance(scan_only, bool):
            raise ValueError('scan_only 须为 true 或 false')
        return dict(kind='block_sort', observe_state=observe, scan_only=scan_only,
                    scan=dict(angles=angles, near_angles=near_angles, motion_ms=motion_ms, settle_ms=settle_ms, steps=steps,
                              collision=sweep,
                              views=[dict(id=v['id'], name=v['name'], angles=v['angles'],
                                          scan_angles=angles if i == 0 else near_angles) for i, v in enumerate(views)]),
                    bins=[dict(color=c, name=sorting.COLOR_CN[c], id=i) for c, i in sorting.BINS.items()],
                    min_score=float(score), block_size_id=cfg['block_size_id'],
                    max_actions=_int(fields, 'max_actions', 5, 1, 20, '最多扫描次数'), expires_minutes=expires_min,
                    conditions='每点一次“开始分类扫描”做一次扫描：对每个扫描姿态（观察姿态，以及选了的话近距离观察姿态），'
                               '先按该姿态按钮的顺序和用时逐关节到位（与目标相差不超过1°的关节跳过；与点姿态按钮相同，'
                               '姿态之间的切换不做碰撞检查，周围须留出空间），再只转1号关节依次到所列角度、每个角度停稳后冻结一帧'
                               '（含六关节真实读数）；全部扫完后按观察姿态按钮的目标与用时回到观察姿态（从近距离姿态回来时1号先回、2号最后动）。开发板识别90～93号标记，电脑端只提交方块像素位置与颜色。'
                               '识别完成后自动分类：方块和对应垃圾桶（红→90、黄→91、蓝→92、绿→93）都找到的颜色，'
                               '按方块离基座由近到远逐个按随臂抓放规则完整规划（扫描帧定位方块、标记换算的桶中心为放置点、全路径碰撞扫掠），'
                               '把方块夹起放到桶上；每块放完按观察姿态按钮逐关节回到观察姿态（1°内跳过，同姿态按钮、不做碰撞检查）。各颜色以观察姿态按钮的整数目标为共同起点，扫描识别后立即在电脑端并行规划，执行前读数与按钮相差不超过3°才执行，超过即停止分类。扫描冻结允许拍照前后读数相差1°。'
                               '某个颜色规划未通过只跳过它；已在桶上（30毫米内）的不移动。其他方块和桶未作为障碍建模，请彼此留出间距。'
                               '一次扫描及其分类合计1次。任一运动失败立即结束会话，不重试、不复位、不松爪。'
                    if not scan_only else
                               '只扫描（用户2026-12-04要求，用于标定数据采集）：每点一次“开始分类扫描”，开发板直接开始一次扫描，不需要电脑端程序：'
                               '对每个扫描姿态先按该姿态按钮的顺序和用时逐关节到位（与目标相差不超过1°的关节跳过；与点姿态按钮相同，'
                               '姿态之间的切换不做碰撞检查，周围须留出空间），再只转1号关节依次到所列角度、每个角度停稳后冻结一帧'
                               '（含六关节真实读数）；全部扫完后按观察姿态按钮的目标与用时回到观察姿态（从近距离姿态回来时1号先回、2号最后动）。扫完只保存画面和读数，不识别方块、不分类、'
                               '不做其他运动。每次扫描计1次。任一运动失败立即结束会话，不重试、不复位、不松爪。')

    @staticmethod
    def _pose_steps(arms, state, title, order=None):
        """与点姿态按钮相同：按按钮顺序逐关节、按钮用时；执行时与目标相差不超过1°的关节跳过。
        order 只能是按钮六个关节的另一种排列（近距离姿态回观察时用），目标与用时不变。"""
        if order is not None and sorted(order) != sorted(state['order']):
            raise ValueError('回位顺序须为姿态按钮全部关节的排列')
        settle = arm.timing(dict(arms, motion_ms=state['motion_ms']))[1]
        return [dict(label=f'{title}：{j}号→{state["angles"][j - 1]}°', joints=[[j, state['angles'][j - 1]]],
                     motion_ms=state['motion_ms'], settle_ms=settle, capture=False, skip_close=True,
                     pose=dict(id=state['id'], angles=state['angles'])) for j in (order or state['order'])]

    def check_scan_sweep(self, observe, angles, motion_ms):
        """观察姿态下1号关节在扫描范围内整段转动的模型碰撞检查（含观察姿态本身的1号角度）。"""
        cfg = self.manipulation.load()
        if cfg.get('cad') is None:
            return dict(checked=False, ok=None, note='未配置CAD碰撞模型，没有做碰撞检查')
        from manipulation_geometry import ManipulationRobot
        robot = ManipulationRobot(cfg, self.control.config())
        margin = robot._cad_reach * math.radians(COLLISION_MARGIN_DEG)
        low, high = min(angles + [observe[0]]), max(angles + [observe[0]])
        q0 = [float(low)] + [float(v) for v in observe[1:5]]
        q1 = [float(high)] + q0[1:]
        try:
            robot.collision(q0, None, margin)
            robot.collision_samples(segment_rows(q0, q1, [1], robot.SEND_GAP_MS / max(1, motion_ms)), None, margin)
        except ValueError as exc:
            return dict(checked=True, ok=False, error=f'1号在{low}～{high}°之间转动：{exc}')
        return dict(checked=True, ok=True, range=[low, high], note='CAD模型碰撞检查通过（模型估计，未实测）')

    def start_sort(self, fields):
        """网页“开始分类扫描”：允许电脑端请求一次扫描（每次点击只一次，不自动重试）。本身不运动。"""
        with self.control.lock:
            s = self._session(fields, 'block_sort')
            if s.get('grasp_request'):
                raise ValueError('上一次扫描还没结束，请等它完成')
            if self.control.busy:
                raise ValueError('机械臂正在执行动作，请等它结束')
            now = time.time()
            s['grasp_request'] = dict(id=secrets.token_hex(16), stage='waiting_pc', clicked_at=now,
                                      deadline=now + GRASP_REQUEST_TIMEOUT_S, task='sort')
            s['message'] = '已点击开始分类扫描，等待电脑端程序……'
            self.control.record('mode_sort_request', dict(session=s['id'], request=s['grasp_request']['id'],
                                                          scan_only=bool(s['plan'].get('scan_only'))))
            if s['plan'].get('scan_only'):
                # 用户12-04：只扫描模式不需要电脑端识别程序，点击即由开发板开始本次扫描。
                request = s['grasp_request']
                try:
                    self._start_scan(s, request)
                except Exception as exc:
                    self._finish_request(s, request['id'], 'rejected', '本次未扫描：' + str(exc))
                    raise
            return dict(session=self._public())

    def _at_observe(self, rows, observe, tolerance=SORT_OBSERVE_TOLERANCE):
        """1～5号读数须齐全且与观察姿态相差不超过容差（分类为3°）；返回不符的说明或 None。"""
        bad = []
        for joint in range(1, 6):
            row = rows[joint - 1]
            if not row.get('read_ok'):
                bad.append(f'{joint}号读取失败')
            elif abs(row['angle'] - observe[joint - 1]) > tolerance:
                bad.append(f'{joint}号读数{row["angle"]}°（观察姿态{observe[joint - 1]}°）')
        return '；'.join(bad) or None

    def api_sort_scan(self, fields):
        """电脑端请求开始本次扫描：核对在观察姿态后启动扫描任务（会话授权的有限转动）。"""
        with self.control.lock:
            pending = (self.session or {}).get('grasp_request') or {}
            s = self._session(fields, SORT_KINDS, allow_used_up=bool(pending.get('retry_of')))
            if self._sort_cfg(s).get('scan_only'):
                raise ValueError('本会话为只扫描模式，扫描由网页“开始分类扫描”直接开始，电脑端不能请求')
            request = self._request(s, fields, ('waiting_pc',), 'sort')
            return self._start_scan(s, request)

    def _start_scan(self, s, request):
        """启动本次扫描任务（调用方已持 control.lock 并核对会话与请求）。"""
        self.control.idle()
        arms = self.control.config()
        plan = self._sort_cfg(s)
        if self.control.real and arms.get('hardware_ready') is not True:
            raise ValueError('实机未就绪，拒绝运动')
        saved = {x['id']: x for x in self.control.states.status()['states']}
        for view in plan['scan']['views']:
            state = saved.get(view['id'])
            if state is None or checked_state(arms, state)['angles'] != view['angles']:
                self._finish_request(s, request['id'], 'rejected', f'本次未扫描：“{view["name"]}”姿态按钮已改变，请重新开启模式')
                raise ValueError(f'“{view["name"]}”姿态按钮已改变，请重新开启模式')
        token = secrets.token_hex(16)
        args = dict(operation='sort_scan', session=s['id'], request=request['id'], steps=plan['scan']['steps'],
                    observe=plan['observe_state']['angles'], moves=len(plan['scan']['steps']))
        audit = self.control.audit(args)
        budget = sum(x['motion_ms'] + x['settle_ms'] for x in plan['scan']['steps']) / 1000 \
            + 4 * sum(1 for x in plan['scan']['steps'] if x.get('capture')) + 30
        request.update(stage='scanning', deadline=time.time() + max(SORT_SCAN_TIMEOUT_S, budget), frames=[], job=token)
        result = self.control._start_direct(token, args, audit)
        if not request.get('retry_of'):
            s['used'] += 1   # 没夹到后的重新扫描（用户12-18）属于同一次点击，不计会话次数
        s['jobs'].append(token)
        s['last_action_at'] = time.time()
        s['message'] = ('重新扫描（没夹到的方块）进行中……' if request.get('retry_of') else f'第{s["used"]}次扫描进行中……')
        return dict(job={k: result['job'].get(k) for k in ('id', 'status', 'total')}, used=s['used'])

    def run_scan(self, controller, p):
        """在 Control 的任务线程里执行（已持硬件锁）：逐个扫描姿态到位（同姿态按钮），只转1号逐个角度冻结一帧，
        最后回到观察姿态。异常即停，不重试、不复位。"""
        args = p['parameters']
        steps = args['steps']
        base_cfg = controller.config
        for step in steps:   # 整套先校验，任何目标非法都不下发第一条
            if len(step['joints']) != 1:
                raise ValueError('扫描每步只下发一个关节')
            (joint, value), = step['joints']
            if step.get('capture') and joint != 1:
                raise ValueError('扫描拍照步骤只允许转动1号关节')
            arm.angle(base_cfg, joint, value)
            arm.timing(dict(base_cfg, motion_ms=step['motion_ms'], settle_ms=step['settle_ms']))
        rows = self.control.read_rows(base_cfg, allow_failed=True)
        # 读数只用于决定姿态按钮步骤是否跳过；下发后按目标更新，不修改任何目标。
        current = {r['id']: r['angle'] for r in rows if r['read_ok']}
        frames, warnings = [], []
        camera = self.demo.camera
        for index, step in enumerate(steps):
            (joint, value), = step['joints']
            if step.get('capture') and index and steps[index - 1].get('skip_close'):
                # 刚到一个扫描姿态：核对确实到位（1～5号不超过3°）再拍。用户12-04实测：1号偶发读取失败一次就停了整次扫描。
                # 读取失败时只读重读（约0.4秒，最多3次）；仍有关节读不到时只核对读成功的关节并记录警告，
                # 随后每帧冻结仍要求六关节完整真实读数。读成功的关节超过3°仍停止。
                target = steps[index - 1]['pose']['angles']
                for attempt in range(SORT_FRAME_ATTEMPTS):
                    if attempt:
                        time.sleep(SORT_FRAME_RETRY_S)
                    rows = self.control.read_rows(base_cfg, allow_failed=True)
                    if all(r['read_ok'] for r in rows[:5]):
                        break
                current = {r['id']: r['angle'] for r in rows if r['read_ok']}
                failed = [r['id'] for r in rows[:5] if not r['read_ok']]
                wrong = [f'{r["id"]}号读数{r["angle"]}°（目标{target[r["id"] - 1]}°）' for r in rows[:5]
                         if r['read_ok'] and abs(r['angle'] - target[r['id'] - 1]) > SORT_OBSERVE_TOLERANCE]
                if wrong:
                    raise ValueError('到扫描姿态后读数不符（' + '；'.join(wrong) + '），停止扫描')
                if failed:
                    warnings.append(f'到{step.get("view_name") or "扫描姿态"}后{"、".join(map(str, failed))}号重读{SORT_FRAME_ATTEMPTS}次仍失败，只核对了其余关节')
                    self.control.record('sort_scan_arrival_partial', dict(id=p['token'], step=index, failed=failed))
            if step.get('skip_close') and joint in current and abs(current[joint] - value) <= 1:
                continue
            with self.control.lock:
                if self.session is None or self.session['id'] != args['session']:
                    return dict(status='stopped', message=f'模式已关闭，停止后续转动（已到第{index}/{len(steps)}步）；未回到观察姿态')
            hashes = self.control.audit(args)['hashes']
            if any(hashes.get(k) != v for k, v in p['audit']['hashes'].items()):
                raise ValueError('执行期间规则、代码或配置变化，停止后续转动')
            controller.config = dict(base_cfg, motion_ms=step['motion_ms'], settle_ms=step['settle_ms'])
            self.control.record('sending', dict(id=p['token'], step=index, joints=step['joints'], operation='sort_scan'))
            self.control.note_motion(step['joints'], step['motion_ms'])
            try:
                controller.write([(joint, value)], retries=arm.MAX_WRITE_RETRIES)
            finally:
                for retry in getattr(controller, 'last_retries', []):
                    self.control.record('write_retry', dict(id=p['token'], step=index, **retry))
            current[joint] = value
            with self.control.lock:
                self.control.commanded[str(joint)] = value
                self.control.rows = []
                self.control.job.update(sent=index + 1, total=len(steps), message=f'{step["label"]}（{index + 1}/{len(steps)}）')
            if not step.get('capture'):
                continue
            # 用户12-03：实测停稳时1号仍会再动1°、偶发单关节读取失败，导致丢帧。冻结失败时（只读、不运动）
            # 等约0.4秒再冻结一次，最多3次；每次仍要求前后两次六关节读数完整且完全一致，失败如实记录。
            meta, errors = None, []
            wanted = None
            for attempt in range(SORT_FRAME_ATTEMPTS):
                if attempt:
                    time.sleep(SORT_FREEZE_RETRY_S)
                # 停稳后等相机出两帧新画面，避免拿到运动中的旧帧。重读时机械臂未再运动，
                # 第一次已等到的停稳后画面序号仍有效，不再重复等待（用户12-18：缩短读取失败时的停顿）。
                with camera.condition:
                    if wanted is None:
                        wanted = camera.sequence + 2
                    deadline = time.monotonic() + 3
                    while camera.sequence < wanted and time.monotonic() < deadline:
                        camera.condition.wait(timeout=.2)
                try:
                    meta, _ = self.manipulation.snapshot(min_sequence=wanted, tolerance=SORT_FREEZE_TOLERANCE)
                    if abs(meta['joints'][0]['angle'] - step['joints'][0][1]) > 3:
                        raise ValueError(f'1号读数{meta["joints"][0]["angle"]}°与目标{step["joints"][0][1]}°相差超过3°')
                    break
                except (ValueError, RuntimeError) as exc:
                    meta = None
                    errors.append(str(exc))
                    self.control.record('sort_scan_frame_retry' if attempt + 1 < SORT_FRAME_ATTEMPTS else 'sort_scan_frame_skipped',
                                        dict(id=p['token'], step=index, attempt=attempt + 1, reason=str(exc)))
            if meta is None:
                # 冻结失败只跳过这一帧（不影响运动），如实记录。
                warnings.append(f'{step.get("view_name") or ""}1号{step["joints"][0][1]}°未拍到画面（{len(errors)}次）：{errors[-1]}')
                continue
            if errors:
                warnings.append(f'1号{step["joints"][0][1]}°第{len(errors) + 1}次才拍到（前几次：{"；".join(errors)}）')
            item = dict(frame_id=meta['id'], joint1=step['joints'][0][1], view=step.get('view', 0),
                        view_name=step.get('view_name'))
            frames.append(item)
            with self.control.lock:
                # 用户12-11：拍一张就让电脑端在后台识别（只读帧，不运动）。
                s = self.session
                request = s and s.get('grasp_request')
                if s and s['id'] == args['session'] and request and request['id'] == args['request']:
                    request.setdefault('frames', []).append(item)
            last_of_view = index + 1 >= len(steps) or not steps[index + 1].get('capture')
            if last_of_view:
                # 一个扫描姿态拍完就在后台识别该姿态各帧的垃圾桶标记（独立进程，纯计算）。
                view_frames = [f['frame_id'] for f in frames if f['view'] == item['view']]
                self._markers_async(args['request'], view_frames)
        with self.control.lock:
            s = self.session
            request = s and s.get('grasp_request')
            if s and s['id'] == args['session'] and request and request['id'] == args['request']:
                if self._sort_cfg(s).get('scan_only'):
                    # 只扫描：保存帧编号（含各帧1号角度与扫描姿态）供离线标定，不识别、不分类，本次结束。
                    self.control.record('sort_scan_only_frames', dict(session=s['id'], request=request['id'],
                                                                      frames=frames, warnings=warnings))
                    self._finish_request(s, request['id'], 'scanned',
                                         f'只扫描完成：已保存{len(frames)}帧（未识别、未分类）'
                                         + (f'；{len(warnings)}条提示' if warnings else ''))
                else:
                    request.update(stage='scanned', frames=frames, scan_warnings=warnings,
                                   deadline=time.time() + GRASP_REQUEST_STAGE_TIMEOUT_S)
                    s['message'] = f'扫描完成（{len(frames)}帧），电脑端正在识别方块……'
        return dict(status='completed', message=f'扫描完成：{len(frames)}/{sum(1 for x in steps if x.get("capture"))}帧'
                    + ('；' + '；'.join(warnings) if warnings else ''))

    def api_sort_frames(self, fields):
        """取本次扫描的全部冻结画面（原图 + 六关节读数），供电脑端识别方块。不运动。"""
        since = fields.get('since', 0)
        if type(since) is not int or since < 0:
            raise ValueError('since 须为非负整数')
        with self.control.lock:
            s = self._session(fields, SORT_KINDS, allow_used_up=True)
            # 用户12-11：扫描进行中也可逐帧取图，电脑端拍一张识别一张。
            request = self._request(s, fields, ('scanning', 'scanned'), 'sort')
            frames = list(request.get('frames', []))[since:]
            done = request['stage'] == 'scanned'
        out = []
        for item in frames:
            meta = self.manipulation.evidence(item['frame_id'])
            jpeg = (self.manipulation.frames / (item['frame_id'] + '.jpg')).read_bytes()
            out.append(dict(frame_id=item['frame_id'], joint1=item['joint1'], view_name=item.get('view_name'), joints=meta['joints'],
                            image_size=meta['image_size'], jpeg_base64=base64.b64encode(jpeg).decode()))
        return dict(frames=out, since=since, done=done, warnings=request.get('scan_warnings', []) if done else [])

    def api_sort_detections(self, fields):
        """电脑端提交每帧的方块检测（像素+颜色）；开发板识别标记、换算桌面坐标并合并。不运动。"""
        with self.control.lock:
            s = self._session(fields, SORT_KINDS, allow_used_up=True)
            request = self._request(s, fields, ('scanned',), 'sort')
            known = {f['frame_id']: f['joint1'] for f in request['frames']}
            submitted = fields.get('frames')
            try:
                if not isinstance(submitted, list) or {f.get('frame_id') for f in submitted if isinstance(f, dict)} != set(known):
                    raise ValueError('须为本次扫描的每一帧各提交一次检测结果')
                for f in submitted:
                    if not isinstance(f.get('detections'), list) or len(f['detections']) > 20:
                        raise ValueError('每帧 detections 须为最多20个的列表')
                    for d in f['detections']:
                        if not isinstance(d, dict) or set(d) - {'corners', 'bbox', 'angle_deg', 'center', 'score', 'label'}:
                            raise ValueError('检测结果含协议外字段，已拒绝')
            except ValueError as exc:
                self._finish_request(s, request['id'], 'rejected', '本次扫描结果未采用：' + str(exc))
                raise
            request['stage'] = 'locating'
            s['message'] = '开发板正在识别垃圾桶标记并换算位置……'
            plan = self._sort_cfg(s)
        try:
            cfg = self.manipulation.load()
            metas = {fid: self.manipulation.evidence(fid) for fid in known}
            markers = self._markers_for(request['id'], list(known))
            frames = [dict(frame_id=fid, joint1=known[fid], meta=metas[fid], markers=found,
                           detections=next(f['detections'] for f in submitted if f['frame_id'] == fid))
                      for fid, found in zip(known, markers)]
            result = sorting.merge(dict(cfg, block_size_id=plan['block_size_id']), frames, plan['min_score'])
            result['warnings'] = request.get('scan_warnings', []) + result['warnings']
        except Exception as exc:
            with self.control.lock:
                if self.session is s:
                    self._finish_request(s, request['id'], 'failed', '本次扫描结果无法换算：' + str(exc))
            raise
        result.update(at=time.time(), scan=s['used'])
        with self.control.lock:
            if self.session is not s:
                raise ValueError('会话已结束，结果未保存')
            s['last_scan'] = {k: v for k, v in result.items()}
            summary = (f'找到垃圾桶 {len(result["bins"])}/4、方块 {len(result["blocks"])}/4'
                       + ('' if result['complete'] else '（缺：' + '、'.join(
                           [f'{i}号桶' for i in result['missing_bins']] + [sorting.COLOR_CN[c] + '色方块' for c in result['missing_blocks']]) + '）'))
            self.control.record('sort_scan_result', dict(session=s['id'], request=request['id'],
                                                         bins=result['bins'], blocks={k: {x: v[x] for x in ('xy_mm', 'score', 'views')} for k, v in result['blocks'].items()},
                                                         warnings=result['warnings']))
            # 用户12-03：扫描到就分类，方块与对应垃圾桶都找到的颜色有几个就执行几个。
            # 用户12-03：近处方块会挡住夹远处方块的路径，按方块离基座由近到远的顺序夹取。
            pairs = sorted((p for p in result['pairs'] if 'missing' not in p), key=lambda p: math.hypot(*p['block_xy_mm']))
            if request.get('only_colors'):
                # 没夹到后的重新扫描只重夹这些颜色（用户12-18）。
                pairs = [p for p in pairs if p['color'] in request['only_colors']]
            if not pairs:
                self._finish_request(s, request['id'], 'scanned', '扫描识别完成：' + summary + '；没有同时找到方块和对应垃圾桶的颜色，未分类')
                s['message'] = '扫描识别完成：' + summary + '；没有可分类的颜色'
                return dict(result=result, sorting=[])
            items = [dict(color=p['color'], name=sorting.COLOR_CN[p['color']], bin_id=p['bin_id'], status='waiting')
                     for p in pairs]
            s['sort_progress'] = dict(request_id=request['id'], items=items, at=time.time())
            request.update(stage='sorting', deadline=time.time() + SORT_PAIR_TIMEOUT_S * len(pairs))
            s['message'] = f'扫描识别完成：{summary}；开始分类{len(pairs)}个'
            threading.Thread(target=self._sort_worker, args=(s, request['id'], result, pairs), daemon=True).start()
        return dict(result=result, sorting=[{k: i[k] for k in ('color', 'bin_id')} for i in items])

    def _sort_return(self, s, request_id, observe_state):
        """夹完一个后回到观察姿态（用户12-03/12-04要求）：与点“观察”姿态按钮相同，按按钮顺序逐关节到按钮的
        整数目标，与目标相差不超过1°的关节跳过，不做碰撞检查。12-04实测：起点5号读成89°（超出90～250）时
        抓放计划按规则不加“返回观察姿态”一步，机械臂停在桶上方，所以回位不再依赖计划的最后一步。"""
        with self.control.lock:
            self.control.idle()
            arms = self.control.config()
            if self.session is not s or (s.get('grasp_request') or {}).get('id') != request_id:
                raise ValueError('会话已结束，未回观察姿态')
            steps = self._pose_steps(arms, observe_state, '夹完回到' + observe_state['name'])
            token = secrets.token_hex(16)
            args = dict(operation='sort_return', session=s['id'], request=request_id, steps=steps, moves=len(steps))
            self.control._start_direct(token, args, self.control.audit(args))
            s['jobs'].append(token)
        job = self._wait_job(token)
        if job.get('status') != 'completed':
            raise ValueError('回观察姿态失败：' + str(job.get('error') or job.get('message')))
        return job.get('moved') or None

    def run_return(self, controller, p):
        """Control 任务线程里执行（已持硬件锁）：按观察姿态按钮逐关节回位（1°内跳过）。异常即停，不重试、不复位。"""
        args = p['parameters']
        base_cfg = controller.config
        for step in args['steps']:   # 整套先校验
            (joint, value), = step['joints']
            arm.angle(base_cfg, joint, value)
            arm.timing(dict(base_cfg, motion_ms=step['motion_ms'], settle_ms=step['settle_ms']))
        rows = self.control.read_rows(base_cfg, allow_failed=True)
        current = {r['id']: r['angle'] for r in rows if r['read_ok']}
        moved = []
        for index, step in enumerate(args['steps']):
            (joint, value), = step['joints']
            if joint in current and abs(current[joint] - value) <= 1:
                continue        # 读数只决定是否跳过，不修改目标
            with self.control.lock:
                if self.session is None or self.session['id'] != args['session']:
                    return dict(status='stopped', message='模式已关闭，停止回观察姿态')
            hashes = self.control.audit(args)['hashes']
            if any(hashes.get(k) != v for k, v in p['audit']['hashes'].items()):
                raise ValueError('执行期间规则、代码或配置变化，停止后续转动')
            controller.config = dict(base_cfg, motion_ms=step['motion_ms'], settle_ms=step['settle_ms'])
            self.control.record('sending', dict(id=p['token'], step=index, joints=step['joints'], operation='sort_return'))
            self.control.note_motion(step['joints'], step['motion_ms'])
            try:
                controller.write([(joint, value)], retries=arm.MAX_WRITE_RETRIES)
            finally:
                for retry in getattr(controller, 'last_retries', []):
                    self.control.record('write_retry', dict(id=p['token'], step=index, **retry))
            current[joint] = value
            moved.append([joint, value])
            with self.control.lock:
                self.control.commanded[str(joint)] = value
                self.control.rows = []
                self.control.job.update(sent=index + 1, total=len(args['steps']), message=step['label'])
        return dict(status='completed', moved=moved,
                    message='已回到观察姿态' + ('（' + '、'.join(f'{j}号→{v}°' for j, v in moved) + '）' if moved else '（已在位）'))

    def _wait_job(self, token):
        while True:
            with self.control.lock:
                job = self.control.job if self.control.job and self.control.job.get('id') == token else self.control.manipulation_jobs.get(token)
                if job and job.get('status') != 'running' and not self.control.busy:
                    return dict(job)
            time.sleep(.1)

    def _sort_target(self, s, result, pair):
        plan = self._sort_cfg(s)
        block = result['blocks'][pair['color']]
        meta = self.manipulation.evidence(block['best_frame_id'])
        target = detection_to_target(block['best_detection'], meta['image_size'], block['best_frame_id'],
                                     'pick_place', None, plan['block_size_id'])
        target['destination'] = dict(kind='table_xy', xy_mm=[float(v) for v in result['bins'][str(pair['bin_id'])]['xy_mm']])
        return target

    def _sort_worker(self, s, request_id, result, pairs):
        """用户12-11：各颜色以观察姿态按钮为共同起点，扫描后立即在电脑端并行规划；再按离基座由近到远
        逐个执行（执行前读数与按钮相差不超过3°）。规划未通过只跳过该颜色；执行失败立即停止并结束会话，
        不重试、不复位、不松爪。"""
        plan = self._sort_cfg(s)
        items = s['sort_progress']['items']
        done = failed = 0
        observe = plan['observe_state']
        start = dict(nominal=True, pose_id=observe['id'], angles=list(observe['angles']), name=observe['name'])
        targets = {}
        missed = []
        for pair in pairs:
            if pair['distance_mm'] >= SORT_ALREADY_SORTED_MM:
                try:
                    targets[pair['color']] = self._sort_target(s, result, pair)
                except Exception:  # noqa: BLE001  逐个处理时会如实报告
                    pass
        from concurrent.futures import ThreadPoolExecutor
        prefetch = ThreadPoolExecutor(max_workers=max(1, min(4, len(targets))))
        for target in targets.values():
            prefetch.submit(self.manipulation.prefetch, dict(target=target), start)
        prefetch.shutdown(wait=False)

        def alive():
            request = s.get('grasp_request')
            return self.session is s and request is not None and request['id'] == request_id

        def finish(status, message):
            with self.control.lock:
                s['sort_progress']['finished_at'] = time.time()
                if self.session is s:
                    self._finish_request(s, request_id, status, message)
                    s['message'] = message
                self.control.record('sort_finished', dict(session=s['id'], request=request_id, status=status,
                                                          items=[{k: i.get(k) for k in ('color', 'status', 'message')} for i in items]))

        for item, pair in zip(items, pairs):
            with self.control.lock:
                if not alive():
                    item.update(status='skipped', message='会话已结束或本次已作废，未执行')
                    continue
                item.update(status='planning', message='规划路径（各颜色已在电脑端并行计算）……')
                s['message'] = f'正在规划{item["name"]}色方块……'
            try:
                if pair['distance_mm'] < SORT_ALREADY_SORTED_MM:
                    item.update(status='skipped', message=f'方块已在{pair["bin_id"]}号桶上（相距{pair["distance_mm"]:.0f}毫米），不需要移动')
                    continue
                target = targets.get(pair['color']) or self._sort_target(s, result, pair)
                preview = self.manipulation.preview(dict(target=target), start=start)
            except Exception as exc:
                failed += 1
                item.update(status='plan_failed', message='未执行：' + str(exc)[:240])
                self.control.record('sort_pair_skipped', dict(session=s['id'], request=request_id, color=pair['color'], reason=str(exc)[:300]))
                if '不在观察姿态' in str(exc):
                    finish('failed', f'分类停止（未运动）：{exc}；已完成{done}个')
                    return
                continue
            with self.control.lock:
                if not alive():
                    self.control.pending = None
                    item.update(status='skipped', message='规划期间会话已结束，未执行')
                    continue
                try:
                    self._session(dict(session_id=s['id']), SORT_KINDS, allow_used_up=True)
                    token = preview['token']
                    self.control.record('mode_execute', dict(session=s['id'], token=token, kind='block_sort',
                                                             color=pair['color'], bin_id=pair['bin_id'], target=target))
                    self.control.execute(dict(token=token, confirmed=True))
                except Exception as exc:
                    self.control.pending = None
                    item.update(status='failed', message='未执行：' + str(exc)[:240])
                    finish('failed', f'分类停止：{exc}；已完成{done}个')
                    return
                s['jobs'].append(token)
                s['last_action_at'] = time.time()
                item.update(status='running', job=token, steps=len(preview['parameters']['plan']['steps']),
                            warnings=preview['parameters']['plan'].get('warnings', [])[:5],
                            message=f'正在把{item["name"]}色方块放到{pair["bin_id"]}号桶')
                s['message'] = item['message'] + '……'
            job = self._wait_job(token)
            if job.get('status') == 'missed':
                # 用户2026-12-18：夹紧后6号读数接近夹紧目标判定没夹到；回退步骤已张开、抬起并回到观察姿态。
                # 本次请求不是重试时，记下该颜色，分类结束后发出一次重新扫描（每块最多重试1次）。
                retry = not (s.get('grasp_request') or {}).get('retry_of')
                missed.append(pair['color']) if retry else None
                item.update(status='missed', message=str(job.get('message'))[:200] + ('；稍后重新扫描再夹一次' if retry else '；已重试过，不再重夹'))
                try:
                    self._sort_return(s, request_id, plan['observe_state'])
                except Exception as exc:
                    finish('failed', f'分类停止：{exc}；已完成{done}个')
                    return
                continue
            if job.get('status') != 'completed':
                item.update(status='failed', message='执行失败：' + str(job.get('error') or job.get('message'))[:240])
                finish('failed', f'{item["name"]}色方块执行失败，分类停止（不重试、不复位、不松爪）；已完成{done}个')
                return
            done += 1
            item.update(status='done', message=f'已放到{pair["bin_id"]}号桶（计划已执行，放置精度未实测）')
            try:
                moved = self._sort_return(s, request_id, plan['observe_state'])
            except Exception as exc:
                finish('failed', f'分类停止：{exc}；已完成{done}个')
                return
            if moved:
                item['message'] += '；已按观察姿态按钮回位'
        skipped = len(items) - done - failed - len([i for i in items if i['status'] == 'missed'])
        summary = (f'分类结束：完成{done}个' + (f'，规划未通过{failed}个' if failed else '')
                   + (f'，没夹到{len([i for i in items if i["status"] == "missed"])}个' if any(i['status'] == 'missed' for i in items) else '')
                   + (f'，跳过{skipped}个' if skipped > 0 else ''))
        with self.control.lock:
            # 用户2026-12-18：没夹到的方块回位后自动重新扫描、识别并只重夹这些颜色（每块最多1次，不计会话次数）。
            # 与结束本次在同一把锁内发出，避免中间被判为次数用完而结束会话。
            finish('sorted', summary)
            if missed and self.session is s and not s.get('grasp_request'):
                now = time.time()
                s['grasp_request'] = dict(id=secrets.token_hex(16), stage='waiting_pc', clicked_at=now,
                                          deadline=now + GRASP_REQUEST_TIMEOUT_S, task='sort',
                                          retry_of=request_id, only_colors=list(missed))
                s['message'] = summary + '；' + '、'.join(sorting.COLOR_CN[c] for c in missed) + '色没夹到，正在重新扫描再夹一次……'
                self.control.record('mode_sort_request', dict(session=s['id'], request=s['grasp_request']['id'],
                                                                  retry_of=request_id, only_colors=list(missed)))

    def _markers_async(self, request_id, frame_ids):
        """后台识别一批扫描帧的垃圾桶标记（纯计算），结果按帧编号缓存；失败留给提交时重算。"""
        jobs = self.__dict__.setdefault('_marker_jobs', {})
        cache = self.__dict__.setdefault('_marker_cache', {})

        def work():
            try:
                jpegs = [(self.manipulation.frames / (fid + '.jpg')).read_bytes() for fid in frame_ids]
                for fid, found in zip(frame_ids, self.detect_markers(jpegs)):
                    cache[fid] = found
            except Exception as exc:  # noqa: BLE001  提交时对缺的帧重新识别
                self.control.record('sort_marker_async_failed', dict(request=request_id, reason=str(exc)[:200]))
        thread = threading.Thread(target=work, daemon=True)
        jobs.setdefault(request_id, []).append(thread)
        for old in [k for k in jobs if k != request_id]:
            jobs.pop(old, None)
        thread.start()

    def _markers_for(self, request_id, frame_ids):
        for thread in self.__dict__.get('_marker_jobs', {}).pop(request_id, []):
            thread.join(90)
        cache = self.__dict__.setdefault('_marker_cache', {})
        missing = [fid for fid in frame_ids if fid not in cache]
        if missing:
            jpegs = [(self.manipulation.frames / (fid + '.jpg')).read_bytes() for fid in missing]
            for fid, found in zip(missing, self.detect_markers(jpegs)):
                cache[fid] = found
        result = [cache[fid] for fid in frame_ids]
        if len(cache) > 200:
            for fid in list(cache)[:-100]:
                cache.pop(fid, None)
        return result

    def detect_markers(self, jpegs):
        """识别每帧里的垃圾桶标记；主环境 OpenCV 不带 aruco 时用核对过的独立进程。"""
        import cv2
        if hasattr(cv2, 'aruco') and hasattr(cv2.aruco, 'ArucoDetector'):
            import numpy as np
            return [sorting.detect_markers(cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)) for j in jpegs]
        return self.manipulation.calibration.isolated('marker_worker.py',
                                                      dict(jpegs=[base64.b64encode(j).decode() for j in jpegs]),
                                                      '垃圾桶标记识别失败', timeout=90)

    def api_gesture(self, fields):
        """提交一次手势/表情触发：执行会话内已确认的一套跳舞动作。"""
        return self._dance(fields, 'gesture_dance', dict(label=fields.get('label'), confidence=fields.get('confidence')))

    def _dance(self, fields, kind, trigger):
        with self.control.lock:
            s = self._session(fields, kind)
            request_id = _hex32(fields.get('request_id'), 'request_id')
            if request_id in self.control.direct_jobs:
                return dict(job=self.control.direct_jobs[request_id], duplicate=True)
            name = fields.get('routine')
            if name not in s['plan']['routines']:
                raise ValueError('本会话未授权该跳舞动作：' + str(name))
            wait = s['plan']['cooldown_s'] - (time.time() - s.get('last_dance_at', 0))
            if wait > 0:
                raise ValueError(f'距上一次跳舞不足{s["plan"]["cooldown_s"]}秒，请{wait:.1f}秒后再试')
            self.control.idle()
            arms = self.control.config()
            state = next((x for x in self.control.states.status()['states'] if x['id'] == s['plan']['base_state']['id']), None)
            if state is None:
                raise ValueError('起始姿态按钮已删除，请重新开启模式')
            routine = build_routine(arms, dict(checked_state(arms, state), id=state['id']), name,
                                    load_routines(self.dances_path)['routines'].get(name))
            if routine != s['plan']['routines'][name]:
                raise ValueError('跳舞动作或起始姿态在会话期间改变，未执行；请重新开启模式')
            args = dict(operation='dance', session=s['id'], routine=name, routine_sha256=routine['sha256'],
                        steps=routine['steps'], moves=len(routine['steps']), trigger=trigger)
            audit = self.control.audit(args)
            if self.control.real and arms.get('hardware_ready') is not True:
                raise ValueError('实机未就绪，拒绝运动')
            result = self.control._start_direct(request_id, args, audit)
            s['used'] += 1
            s['jobs'].append(request_id)
            s['last_action_at'] = s['last_dance_at'] = time.time()
            source = trigger.get('text') if kind == 'voice_control' and trigger.get('kind') == 'voice' else trigger.get('label')
            s['message'] = f'第{s["used"]}次跳舞：{routine["label"]}（{source}）'
            return dict(job={k: result['job'].get(k) for k in ('id', 'status', 'total')}, routine=name,
                        duration_ms=routine['duration_ms'], used=s['used'])

    # ------------------------------------------------------------------ 语音控制（用户11-19）
    @staticmethod
    def _voice_trigger(fields, kinds=('voice',)):
        kind = fields.get('trigger', 'voice')
        if kind not in kinds:
            raise ValueError('trigger 须为 ' + ' / '.join(kinds))
        text = fields.get('text')
        if not isinstance(text, str) or not text.strip() or len(text) > 200:
            raise ValueError('text 须为1～200字的识别文字')
        trigger = dict(kind=kind, text=text.strip())
        if kind != 'voice':
            label, confidence = fields.get('label'), fields.get('confidence')
            if not isinstance(label, str) or not label or len(label) > 40:
                raise ValueError('label 须为非空标签')
            if not arm.number(confidence) or not 0 <= confidence <= 1:
                raise ValueError('confidence 须为0～1')
            trigger.update(label=label, confidence=float(confidence))
        return trigger

    def _voice_start(self, s, request_id, args, label):
        self.control.idle()
        arms = self.control.config()
        if self.control.real and arms.get('hardware_ready') is not True:
            raise ValueError('实机未就绪，拒绝运动')
        audit = self.control.audit(args)
        result = self.control._start_direct(request_id, args, audit)
        s['used'] += 1
        s['jobs'].append(request_id)
        s['last_action_at'] = time.time()
        s['message'] = f'第{s["used"]}次：{label}（语音“{args["trigger"]["text"]}”）'
        return dict(job={k: result['job'].get(k) for k in ('id', 'status', 'total')}, used=s['used'])

    def api_voice_pose(self, fields):
        """语音“回到竖直/观察姿态”：执行会话预览时列出的姿态按钮（逐关节，与首页姿态按钮相同）。"""
        with self.control.lock:
            s = self._session(fields, 'voice_control')
            request_id = _hex32(fields.get('request_id'), 'request_id')
            if request_id in self.control.direct_jobs:
                return dict(job=self.control.direct_jobs[request_id], duplicate=True)
            key = fields.get('pose')
            if key not in VOICE_POSES:
                raise ValueError('pose 须为 ' + ' / '.join(VOICE_POSES))
            trigger = self._voice_trigger(fields)
            planned = s['plan']['poses'][key]
            arms = self.control.config()
            states = self.control.states.status()
            record = self._state(arms, planned['id'], VOICE_POSES[key])
            if record != planned:
                raise ValueError(f'{VOICE_POSES[key]}按钮在会话期间改变，未执行；请重新开启模式')
            _, settle = arm.timing(dict(arms, motion_ms=record['motion_ms']))
            args = dict(operation='state_move', **{k: v for k, v in record.items() if k != 'id'}, state_id=record['id'],
                        state_sha256=states['sha256'], settle_ms=settle, moves=6, session=s['id'], trigger=trigger)
            return self._voice_start(s, request_id, args, f'{VOICE_POSES[key]}“{record["name"]}”')

    def api_voice_servo(self, fields):
        """语音“把N号舵机转到X度”：目标须为整数且在本会话列出的范围内，超出即拒绝（不截断）。"""
        with self.control.lock:
            s = self._session(fields, 'voice_control')
            request_id = _hex32(fields.get('request_id'), 'request_id')
            if request_id in self.control.direct_jobs:
                return dict(job=self.control.direct_jobs[request_id], duplicate=True)
            trigger = self._voice_trigger(fields)
            servo = s['plan']['servo']
            joint = fields.get('joint')
            if type(joint) is not int or str(joint) not in servo['limits']:
                raise ValueError(f'本会话不允许语音转动舵机 {joint!r}')
            arms = self.control.config()
            target = arm.angle(arms, joint, fields.get('angle'))
            low, high = servo['limits'][str(joint)]
            if not low <= target <= high:
                raise ValueError(f'舵机 {joint} 角度 {target} 不在本会话范围 [{low}, {high}] 内')
            duration, settle = arm.timing(dict(arms, motion_ms=servo['motion_ms']))
            if (duration, settle) != (servo['motion_ms'], servo['settle_ms']):
                raise ValueError('舵机用时配置在会话期间改变，未执行；请重新开启模式')
            args = dict(operation='direct_move', joint=joint, angle=target, motion_ms=duration, settle_ms=settle,
                        moves=1, session=s['id'], trigger=trigger)
            return self._voice_start(s, request_id, args, f'{joint}号舵机→{target}°')

    def api_voice_dance(self, fields):
        """语音或语音模式内的表情/手势识别触发一套跳舞。"""
        return self._dance(fields, 'voice_control', self._voice_trigger(fields, ('voice', 'expression', 'gesture')))

    def api_voice_grasp(self, fields):
        """语音“抓方块”：用户11-19选择语音本身作为本次开始（等同点一次“开始识别夹取”）。不运动。"""
        with self.control.lock:
            s = self._session(fields, 'voice_control')
            trigger = self._voice_trigger(fields)
            grasp = self._grasp_plan(s)
            if grasp['task_mode'] == 'pickup' and s.get('grasps', 0) >= 1:
                raise ValueError('只夹取模式每个会话只能抓1次（结束时保持夹持）')
            if s.get('grasp_request'):
                raise ValueError('上一次抓方块或垃圾分拣还没结束，请等它完成')
            if self.control.busy:
                raise ValueError('机械臂正在执行动作，请等它结束')
            now = time.time()
            s['grasp_request'] = dict(id=secrets.token_hex(16), stage='waiting_pc', clicked_at=now,
                                      deadline=now + GRASP_REQUEST_TIMEOUT_S, source='voice', text=trigger['text'],
                                      task='grasp')
            s['message'] = f'语音“{trigger["text"]}”：开始识别夹取，电脑端正在冻结画面并识别……'
            self.control.record('mode_grasp_request', dict(session=s['id'], request=s['grasp_request']['id'],
                                                           trigger=trigger))
            return dict(request_id=s['grasp_request']['id'], session=self._public())

    def api_voice_sort(self, fields):
        """语音“垃圾分拣”（用户2026-12-15）：等同在分类会话里点一次“开始分类扫描”，给出一次性编号。不运动。
        之后电脑端照常 sort_scan → sort_frames → sort_detections，开发板扫描并自动分类。"""
        with self.control.lock:
            s = self._session(fields, 'voice_control')
            trigger = self._voice_trigger(fields)
            self._sort_cfg(s)
            if s.get('grasp_request'):
                raise ValueError('上一次抓方块或垃圾分拣还没结束，请等它完成')
            if self.control.busy:
                raise ValueError('机械臂正在执行动作，请等它结束')
            now = time.time()
            s['grasp_request'] = dict(id=secrets.token_hex(16), stage='waiting_pc', clicked_at=now,
                                      deadline=now + GRASP_REQUEST_TIMEOUT_S, source='voice', text=trigger['text'],
                                      task='sort')
            s['message'] = f'语音“{trigger["text"]}”：开始垃圾分拣，电脑端正在请求扫描……'
            self.control.record('mode_sort_request', dict(session=s['id'], request=s['grasp_request']['id'],
                                                          trigger=trigger, scan_only=False))
            return dict(request_id=s['grasp_request']['id'], session=self._public())

    @staticmethod
    def _sort_cfg(s):
        """分类会话的计划本身；语音会话里是开启时列出的“垃圾分拣”子计划（用户2026-12-15）。"""
        if s['kind'] == 'block_sort':
            return s['plan']
        if (s['plan'].get('sort') or None) is None:
            raise ValueError('本次语音会话没有开启垃圾分拣')
        return s['plan']['sort']

    def _grasp_plan(self, s):
        if s['kind'] == 'block_grasp':
            return s['plan']
        if s['plan'].get('grasp') is None:
            raise ValueError('本次语音会话没有开启抓方块')
        return s['plan']['grasp']

    def session_stopped(self, session_id):
        """语音会话里的姿态/舵机任务每个关节下发前调用：会话已关闭则停止后续关节。"""
        with self.control.lock:
            return self.session is None or self.session['id'] != session_id

    def run_dance(self, controller, p):
        """在 Control 的任务线程里执行（已持硬件锁）。逐步批量写入，异常即停。"""
        args = p['parameters']
        steps = args['steps']
        base_cfg = controller.config
        for step in steps:   # 整套先校验，任何目标非法都不下发第一条
            for joint, value in step['joints']:
                arm.angle(base_cfg, joint, value)
            arm.timing(dict(base_cfg, motion_ms=step['motion_ms'], settle_ms=step['settle_ms']),
                       start_move=step['label'].startswith('到起始姿态'))
        for index, step in enumerate(steps):
            with self.control.lock:
                if args.get('session') is None:
                    if self.web_stop == p['token']:
                        return dict(status='stopped', message=f'已按网页请求停止后续动作（已下发{index}/{len(steps)}步）')
                elif self.session is None or self.session['id'] != args['session']:
                    return dict(status='stopped', message=f'模式已关闭，停止后续动作（已下发{index}/{len(steps)}步）')
            if self.control.audit(args)['hashes'] != p['audit']['hashes']:
                raise ValueError('执行期间规则、代码或配置变化，停止后续动作')
            if step['label'].startswith('到起始姿态'):
                self._move_to_start(controller, p, index, step, base_cfg)
            else:
                controller.config = dict(base_cfg, motion_ms=step['motion_ms'], settle_ms=step['settle_ms'])
                self.control.record('sending', dict(id=p['token'], step=index, joints=step['joints'], operation='dance'))
                self.control.note_motion(step['joints'], step['motion_ms'])
                try:
                    controller.write([tuple(pair) for pair in step['joints']], retries=arm.MAX_WRITE_RETRIES)
                finally:
                    for retry in getattr(controller, 'last_retries', []):
                        self.control.record('write_retry', dict(id=p['token'], step=index, **retry))
            with self.control.lock:
                for joint, value in step['joints']:
                    self.control.commanded[str(joint)] = value
                self.control.rows = []
                self.control.job.update(sent=index + 1, total=len(steps), message=f'{step["label"]}（{index + 1}/{len(steps)}）')
        return dict(status='completed', message='跳舞动作已全部下发；运动中未回读，请看现场')
