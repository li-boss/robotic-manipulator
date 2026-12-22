"""方块分类：扫描识别（电脑端运行，用户2026-12-03要求）。

先在网页 http://192.168.137.100:8080/modes 开启“方块分类（扫描识别）”，再运行：
    python pc/block_vision/run_block_sort.py              # 按 pc/lan/lan_config.json：有 block_detect_url 就用局域网识别服务
    python pc/block_vision/run_block_sort.py --local      # 用本机示例颜色检测器（红黄蓝绿 HSV）
本地无硬件联调：先 python board/simulate.py --sort-scene，再加 --board http://127.0.0.1:8092 --local 。

每当用户在 /modes 点一次“开始分类扫描”：请开发板扫描（机械臂在观察姿态只转1号关节，各角度冻结一帧，
最后回到观察姿态）→ 取回各帧 → 识别每帧里的方块（像素 + 颜色标签）→ 提交开发板。开发板自己识别
90～93号垃圾桶标记、换算桌面坐标并合并，结果显示在网页上。本阶段只扫描识别，不抓取。
识别出错只报告到网页，不自动重试。Ctrl+C 只停止本程序并请求结束会话，不是急停。
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from armlink import BoardClient, BoardError  # noqa: E402
from armlink.frames import load_class  # noqa: E402
from lan.remote_detector import RemoteDetectError, RemoteDetector  # noqa: E402
from lan import lan_config  # noqa: E402

CN = {'red': '红', 'yellow': '黄', 'blue': '蓝', 'green': '绿'}


def run(client, detector, log=print, once=False, poll_s=0.5):
    done = set()
    while True:
        mode = client.wait_for_mode('block_sort', log=log)
        session = mode['session_id']
        log(f"会话 {session}：最多扫描 {mode['max_actions']} 次，扫描角度 观察{mode['scan_angles']} 近距离{mode.get('near_scan_angles') or '不用'}，置信度下限 {mode['min_score']}")
        log('等待在网页 /modes 点击“开始分类扫描”……')
        while True:
            mode = client.mode()
            if not mode['armed'] or mode['session_id'] != session:
                log('会话已结束：' + str(mode.get('message') or '网页已关闭或次数用完'))
                break
            request = mode.get('grasp_request')
            if not request or request in done:
                time.sleep(poll_s)
                continue
            done.add(request)
            log('收到开始分类扫描（' + request[:8] + '）')
            status = attempt_with_retry(client, detector, session, request, log, done)
            if once:
                return status


def attempt_with_retry(client, detector, session, request, log, done=None):
    """一次完整流程；开发板因“没夹到”发出重新扫描请求（retry_of 为本次编号，用户2026-12-18）时接着再做一次。
    开发板在结束本次的同一时刻发出该请求，每块最多1次；这里只照做，不自行重试。"""
    status = attempt(client, detector, session, request, log)
    try:
        mode = client.mode()
    except BoardError:
        return status
    new = mode.get('grasp_request')
    if mode.get('armed') and mode.get('session_id') == session and new and mode.get('retry_of') == request:
        if done is not None:
            done.add(new)
        log('有方块没夹到，已回到观察姿态，重新扫描再夹一次（' + new[:8] + '）')
        return attempt(client, detector, session, new, log)
    return status


def detect(detector, frame):
    if hasattr(detector, 'detect_jpeg'):
        return detector.detect_jpeg(frame.jpeg, frame.frame_id, frame.image_size)
    return detector.detect(frame.image)


def attempt(client, detector, session, request, log, poll_s=0.3):
    """一次扫描 → 识别 → 提交。返回 not_submitted / failed / scanned。"""
    def report(message):
        log('本次未提交：' + message)
        try:
            client.report_block(session, request, message)
        except BoardError as exc:
            log('（告知开发板失败：' + str(exc) + '）')
        return 'not_submitted'

    try:
        started = client.sort_scan(session, request)
    except BoardError as exc:
        log('开发板未开始扫描：' + str(exc))
        return 'not_submitted'
    job_id = started['job']['id']
    log(f"扫描中（{started['job']['total']} 步），拍到一帧就在后台识别……")
    # 用户2026-12-11：拍一张就在后台传给识别服务，扫描结束时识别也基本完成。
    pending, warnings, seen = [], [], 0
    deadline = time.monotonic() + 900
    with ThreadPoolExecutor(max_workers=1) as pool:
        while True:
            try:
                frames, warnings, done = client.sort_frames_since(session, request, seen)
            except BoardError as exc:
                job = (client.job().get('job') or {})
                if job.get('id') == job_id and job.get('status') not in (None, 'running', 'completed'):
                    log(f"扫描结束：{job['status']} {job.get('message') or job.get('error') or ''}")
                    return 'failed'
                log('取扫描画面失败：' + str(exc))
                return 'not_submitted'
            seen += len(frames)
            for joint1, frame in frames:
                pending.append((joint1, frame, pool.submit(detect, detector, frame)))
            if done:
                break
            if time.monotonic() > deadline:
                return report('扫描超时')
            time.sleep(poll_s)
        job = client.wait_job(job_id)
        log(f"扫描结束：{job['status']} {job.get('message') or job.get('error') or ''}")
        if job['status'] != 'completed':
            return 'failed'
        for warning in warnings:
            log('  提示：' + warning)
        per_frame = {}
        for joint1, frame, future in pending:
            try:
                found = future.result()
            except RemoteDetectError as exc:
                return report(f'1号{joint1}°画面识别服务出错：{exc}')
            except Exception as exc:  # noqa: BLE001  本地检测器异常同样只结束本次
                return report(f'1号{joint1}°画面识别出错：{type(exc).__name__}: {exc}')
            per_frame[frame.frame_id] = list(found)[:20]
            log(f"  1号{joint1}°：{len(per_frame[frame.frame_id])} 个方块候选 "
                + ' '.join(f'{d.label}({d.score:.2f})' for d in per_frame[frame.frame_id]))
    try:
        result = client.sort_detections(session, request, per_frame)
    except BoardError as exc:
        log('开发板未采用：' + str(exc))
        return 'not_submitted'
    for pair in result['pairs']:
        name = CN.get(pair['color'], pair['color'])
        if pair.get('missing'):
            log(f"  {name}色 → {pair['bin_id']}号：缺{'、'.join(pair['missing'])}")
        else:
            b, t = pair['block_xy_mm'], pair['bin_xy_mm']
            log(f"  {name}色方块 ({b[0]:.0f}, {b[1]:.0f}) mm → {pair['bin_id']}号桶 ({t[0]:.0f}, {t[1]:.0f}) mm")
    for warning in result['warnings']:
        log('  提示：' + warning)
    if not any('missing' not in p for p in result['pairs']):
        log('没有同时找到方块和对应垃圾桶的颜色，本次不分类')
        return 'scanned'
    return follow_sorting(client, session, request, log)


def follow_sorting(client, session, request, log, poll_s=1.0, limit_s=1200):
    """开发板逐个分类（规划、执行都在开发板上，会话授权）；这里只读状态、打印进度，不提交任何东西。"""
    log('开发板开始逐个分类（方块和对应垃圾桶都找到的颜色）……')
    shown = {}
    deadline = time.monotonic() + limit_s
    while time.monotonic() < deadline:
        mode = client.mode()
        progress = mode.get('sort_progress') if mode.get('session_id') == session else None
        if progress and progress.get('request_id') == request:
            for item in progress['items']:
                key = (item['status'], item.get('message'))
                if shown.get(item['color']) != key:
                    shown[item['color']] = key
                    log(f"  {CN.get(item['color'], item['color'])}色 → {item['bin_id']}号：{item['status']} {item.get('message') or ''}")
            if progress.get('finished_at'):
                done = sum(i['status'] == 'done' for i in progress['items'])
                log(f'分类结束：完成 {done}/{len(progress["items"])} 个')
                return 'sorted'
        if not mode.get('armed') or mode.get('session_id') != session:
            log('会话已结束（次数用完或网页关闭）；最终结果见网页“上一次方块分类”')
            return 'sorted'
        time.sleep(poll_s)
    log('等待分类结果超时（开发板仍可能在执行，请看网页）')
    return 'sorted'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=str(lan_config.PATH), help='局域网地址配置文件（默认 pc/lan/lan_config.json）')
    parser.add_argument('--board', help='开发板地址（默认取配置文件 board）')
    parser.add_argument('--detect-url', metavar='URL', help='局域网方块识别服务地址（默认取配置文件 block_detect_url）')
    parser.add_argument('--local', action='store_true', help='不用局域网识别服务，改用本机 --detector')
    parser.add_argument('--detector', default=None, help='本机检测器类 模块:类名（默认红黄蓝绿颜色检测器）')
    parser.add_argument('--once', action='store_true', help='只处理一次“开始分类扫描”点击就退出')
    args = parser.parse_args()
    config = lan_config.load(args.config)
    board = args.board or config['board']
    detect_url = '' if args.local else (args.detect_url if args.detect_url is not None else config['block_detect_url'])
    client = BoardClient(board)
    log = lambda text: print(time.strftime('%H:%M:%S'), text, flush=True)
    log(f'配置：{args.config}；开发板 {board}；识别 ' + (detect_url or '本机检测器'))
    log('开发板：' + str(client.health()))
    if detect_url:
        detector = RemoteDetector(detect_url, log=log)
        try:
            log('识别服务：' + str(detector.health()))
        except RemoteDetectError as exc:
            log(str(exc) + '（地址不对就改 ' + args.config + ' 的 block_detect_url）')
            return
    elif args.detector:
        detector = load_class(args.detector)
    else:
        from block_vision.color_detector import ColorBlockDetector
        detector = ColorBlockDetector(colors=('red', 'yellow', 'blue', 'green'))
    try:
        run(client, detector, log=log, once=args.once)
    except KeyboardInterrupt:
        log('Ctrl+C：请求结束会话（已下发的动作无法撤回）')
        try:
            client.stop()
        except BoardError as exc:
            log(str(exc))


if __name__ == '__main__':
    main()
