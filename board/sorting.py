"""方块分类（垃圾分类）：多角度扫描结果的纯计算部分。不读舵机、不运动、不打开相机。

用户2026-12-03要求：四个“垃圾桶”是打印的 ArUco 标记（DICT_4X4_100，90～93号，黑框60毫米），
随意摆放；四个方块颜色各一。机械臂在观察姿态只转1号关节扫描几个角度，每个角度冻结一帧与
六关节真实读数；开发板识别标记，电脑端识别方块像素位置与颜色，这里把两者换算到桌面坐标并合并。
"""
import math

import numpy as np

import arm

MARKER_DICTIONARY = 'DICT_4X4_100'
MARKER_MM = 60.0
# 用户2026-12-03指定：红→90，黄→91，蓝→92，绿→93。
BINS = {'red': 90, 'yellow': 91, 'blue': 92, 'green': 93}
COLOR_CN = {'red': '红', 'yellow': '黄', 'blue': '蓝', 'green': '绿'}
COLOR_ALIASES = {'red': 'red', '红': 'red', '红色': 'red',
                 'yellow': 'yellow', '黄': 'yellow', '黄色': 'yellow',
                 'blue': 'blue', '蓝': 'blue', '蓝色': 'blue',
                 'green': 'green', '绿': 'green', '绿色': 'green'}
MERGE_TOLERANCE_MM = 30.0       # 不同角度看到的同一目标，换算后相距超过此值视为不一致
MAX_SCAN_ANGLES = 13           # 每个扫描姿态最多13个角度（用户2026-12-15：近距离姿态0～180°每15°一个，共13个）


def normalize_color(label):
    """识别标签 → red/yellow/blue/green；认不出返回 None。"""
    if not isinstance(label, str):
        return None
    text = label.strip().lower()
    if text in COLOR_ALIASES:
        return COLOR_ALIASES[text]
    for key, value in COLOR_ALIASES.items():
        if key in text:
            return value
    return None


def scan_angles(arms, value):
    """校验扫描时1号关节的目标列表：整数、配置范围内、互不重复，按从小到大的顺序扫描。"""
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_SCAN_ANGLES:
        raise ValueError(f'扫描角度须为1～{MAX_SCAN_ANGLES}个整数')
    angles = [arm.angle(arms, 1, a) for a in value]
    if any(type(a) is not int for a in value) or len(set(angles)) != len(angles):
        raise ValueError('扫描角度须为互不重复的整数')
    return sorted(angles)


def scan_steps(observe_angles, angles, motion_ms, settle_ms, view=0, name='观察姿态'):
    """一个扫描姿态下的有限步骤：1号依次转到各角度并各拍一帧。其他关节不动；回位由调用方另列。"""
    return [dict(label=f'{name}扫描第{i}个角度：1号转到{a}°', joints=[[1, a]], motion_ms=motion_ms,
                 settle_ms=settle_ms, capture=True, view=view, view_name=name) for i, a in enumerate(angles, 1)]


def detect_markers(image):
    """在 BGR 图里找 DICT_4X4_100 标记；返回 [(id, 4×2角点)]。需要带 aruco 的 OpenCV。"""
    import cv2
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, MARKER_DICTIONARY))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(gray)
    if ids is None:
        return []
    return [(int(i), np.asarray(c, float).reshape(4, 2).tolist()) for c, i in zip(corners, ids.ravel())]


def locate_bin(cfg, corners, angles):
    """标记四角像素 → 桌面坐标（标记平贴桌面）。按已知60毫米边长自校本帧投影平面，失败则用手眼板面并警告。"""
    from manipulation_geometry import project_to_plane, self_scale_offset
    outline = np.asarray(corners, float)
    z = cfg['table_z_mm']
    offset, fitted = self_scale_offset(cfg, outline, z, angles, MARKER_MM)
    warning = None
    if offset is None:
        warning = '标记边长自校未采用（' + str(fitted) + '），使用手眼板面换算'
        offset, fitted = None, None
    points = np.array([project_to_plane(cfg, p.tolist(), z, angles, offset)[:2] for p in outline])
    edges = [float(np.linalg.norm(points[i] - points[(i + 1) % 4])) for i in range(4)]
    return dict(xy_mm=points.mean(axis=0).tolist(), edges_mm=edges, self_scaled=warning is None, warning=warning)


def locate_block(cfg, detection, meta, block_size_id):
    """电脑端方块检测（像素+颜色）→ 桌面坐标，复用抓放的统一定位（顶面四角自校、工作区检查）。"""
    from manipulation_geometry import locate
    from modes import detection_to_target
    angles = [r['angle'] for r in meta['joints']]
    target = detection_to_target(detection, meta['image_size'], meta['id'], 'pickup', None, block_size_id)
    target['_frame_joint_angles'] = angles[:5]
    target['_start_joint_angles'] = angles
    located = locate(cfg, target)
    return dict(xy_mm=located['xyz_mm'][:2], edge_yaw_deg=located['edge_yaw_deg'],
                self_scaled=located.get('projection_source') == 'block_size_fit', warnings=located['warnings'],
                target=target)


def _cluster(observations, quality):
    """同一目标在不同角度的观测：以质量最高者为准，相距不超过容差的取平均，其余记为不一致。"""
    ordered = sorted(observations, key=quality, reverse=True)
    anchor = np.asarray(ordered[0]['xy_mm'])
    near = [o for o in ordered if np.linalg.norm(np.asarray(o['xy_mm']) - anchor) <= MERGE_TOLERANCE_MM]
    far = [o for o in ordered if o not in near]
    xy = np.mean([o['xy_mm'] for o in near], axis=0)
    spread = max(float(np.linalg.norm(np.asarray(o['xy_mm']) - xy)) for o in near)
    return xy, spread, near, far


def merge(cfg, frames, min_score):
    """frames：[{frame_id, joint1, markers:[(id,角点)], detections:[...], meta}] → 合并后的分类场景。

    只做定位与配对，不规划、不运动。任何一个观测失败只记为警告，不影响其他观测。"""
    warnings, bin_obs, block_obs, per_frame = [], {}, {}, []
    for frame in frames:
        meta = frame['meta']
        angles = [r['angle'] for r in meta['joints']][:5]
        seen_bins, seen_blocks = [], []
        for identifier, corners in frame['markers']:
            if identifier not in BINS.values():
                continue
            try:
                found = locate_bin(cfg, corners, angles)
            except ValueError as exc:
                warnings.append(f'{identifier}号标记（1号{frame["joint1"]}°画面）无法定位：{exc}')
                continue
            if found['warning']:
                warnings.append(f'{identifier}号标记（1号{frame["joint1"]}°画面）：{found["warning"]}')
            bin_obs.setdefault(identifier, []).append(dict(found, frame_id=frame['frame_id'], joint1=frame['joint1'],
                                                            corners_px=corners))
            seen_bins.append(identifier)
        best = {}
        for detection in frame['detections']:
            color = normalize_color(detection.get('label'))
            score = detection.get('score', 0)
            if color is None:
                warnings.append(f'1号{frame["joint1"]}°画面：识别标签“{detection.get("label")}”不是红/黄/蓝/绿，已忽略')
                continue
            if not arm.number(score) or score < min_score:
                continue
            if color in best and best[color]['score'] >= score:
                warnings.append(f'1号{frame["joint1"]}°画面里有多个{COLOR_CN[color]}色方块，只取置信度最高的一个')
                continue
            best[color] = dict(detection, score=float(score))
        for color, detection in best.items():
            try:
                found = locate_block(cfg, detection, meta, cfg['block_size_id'])
            except ValueError as exc:
                warnings.append(f'{COLOR_CN[color]}色方块（1号{frame["joint1"]}°画面）无法定位：{exc}')
                continue
            block_obs.setdefault(color, []).append(dict(found, score=detection['score'], frame_id=frame['frame_id'],
                                                        joint1=frame['joint1'], detection=detection))
            seen_blocks.append(color)
        per_frame.append(dict(frame_id=frame['frame_id'], joint1=frame['joint1'], bins=sorted(seen_bins),
                              blocks=sorted(seen_blocks)))
    bins = {}
    for identifier, observations in sorted(bin_obs.items()):
        xy, spread, near, far = _cluster(observations, lambda o: (o['self_scaled'], -abs(np.mean(o['edges_mm']) - MARKER_MM)))
        if far:
            warnings.append(f'{identifier}号标记在不同角度换算的位置相差超过{MERGE_TOLERANCE_MM:.0f}毫米，已采用较可信的{len(near)}次观测')
        color = next(c for c, i in BINS.items() if i == identifier)
        bins[str(identifier)] = dict(id=identifier, color=color, xy_mm=xy.tolist(), spread_mm=spread,
                                     views=[o['joint1'] for o in near])
    blocks = {}
    for color, observations in sorted(block_obs.items()):
        xy, spread, near, far = _cluster(observations, lambda o: (o['score'], o['self_scaled']))
        if far:
            warnings.append(f'{COLOR_CN[color]}色方块在不同角度换算的位置相差超过{MERGE_TOLERANCE_MM:.0f}毫米，已采用置信度最高的一组')
        lead = near[0]
        blocks[color] = dict(color=color, xy_mm=xy.tolist(), spread_mm=spread, score=lead['score'],
                             edge_yaw_deg=lead['edge_yaw_deg'], views=[o['joint1'] for o in near],
                             best_frame_id=lead['frame_id'], best_detection=lead['detection'])
    pairs = []
    for color, identifier in BINS.items():
        block, target = blocks.get(color), bins.get(str(identifier))
        item = dict(color=color, bin_id=identifier, block_xy_mm=block and block['xy_mm'], bin_xy_mm=target and target['xy_mm'])
        if block and target:
            item['distance_mm'] = float(np.linalg.norm(np.subtract(block['xy_mm'], target['xy_mm'])))
            item['radius_mm'] = [float(math.hypot(*block['xy_mm'])), float(math.hypot(*target['xy_mm']))]
        else:
            item['missing'] = ([] if block else ['方块']) + ([] if target else [f'{identifier}号垃圾桶'])
        pairs.append(item)
    missing_bins = [i for i in BINS.values() if str(i) not in bins]
    missing_blocks = [c for c in BINS if c not in blocks]
    return dict(bins=bins, blocks=blocks, pairs=pairs, frames=per_frame, warnings=warnings,
                missing_bins=missing_bins, missing_blocks=missing_blocks,
                complete=not missing_bins and not missing_blocks)
