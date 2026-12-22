"""电脑端启动器（Mac 上运行）：让开发板上的应用页面 /app 一键启动/停止电脑端模式程序。

只能启动或停止下面四个固定程序，不接受任何命令行、路径或参数；本身不连接舵机、不发送运动，
也不能开启模式。机械臂只有在用户于网页预览限制、勾选确认并点击“开启模式”后，才会按会话授权动作。

    .venv-mac/bin/python -B pc/app_launcher/launcher.py            # 或双击项目根目录“打开电脑端启动器.command”

只接受来自开发板网页（pc/lan/lan_config.json 的 board 地址）的浏览器请求，默认只监听网线地址 192.168.137.101:8096。
本地模拟联调：先运行 board/simulate.py，再
    .venv-mac/bin/python -B pc/app_launcher/launcher.py --host 127.0.0.1 --board http://127.0.0.1:8092 --runner-board http://127.0.0.1:8092 --local
然后打开 http://127.0.0.1:8092/app?helper=http://127.0.0.1:8096 。
"""
import argparse
import codecs
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

PC = Path(__file__).resolve().parents[1]
ROOT = PC.parent
sys.path.insert(0, str(PC))
from lan import lan_config  # noqa: E402

# 程序名 → 解释器之后的参数。只有这四个，页面不能指定其他内容。
PROGRAMS = {
    'block_grasp': [str(PC / 'block_vision/run_block_grasp.py')],
    'gesture_dance': [str(PC / 'gesture/run_gesture_dance.py')],
    # 2026-12-15 合并 main：语音同学把语音控制入口改为 python -m pc.voice_control.main（原 pc/voice_mode 已删除）。
    'voice_control': ['-m', 'pc.voice_control.main', '--listen'],   # 2026-12-15：语音助手方式（说“你好小智”唤醒）
    'block_sort': [str(PC / 'block_vision/run_block_sort.py')],      # 用户2026-12-03：方块分类（扫描识别）
}
# 语音同学的独立环境（Python 3.11.17）；本机没有时用启动器自身的解释器（.venv-mac，分类模型须在本机重新训练）。
VOICE_PYTHON = ROOT / 'pc/voice_control/.venv/bin/python'


def interpreter(name):
    return str(VOICE_PYTHON) if name == 'voice_control' and VOICE_PYTHON.exists() else sys.executable
NAMES = {'block_grasp': '方块识别抓取', 'gesture_dance': '表情手势跳舞', 'voice_control': '语音控制',
         'block_sort': '方块分类', 'plan_server': '电脑端规划服务'}
# 用户2026-12-03：电脑端规划服务没开时开发板本地计算+ROS2比对太慢导致规划超时。启动器随自身启动它
# （纯计算，不导入舵机库、不连接机械臂），页面不能启动或停止它。
PLAN_SERVER = PC / 'block_vision/plan_server.py'
PLAN_HEALTH = 'http://127.0.0.1:8095/health'
STOP_WAIT_S = 8


class Program:
    """一个电脑端程序进程：收集输出，语音程序可经标准输入“按回车”。"""

    def __init__(self, name, command):
        self.name, self.command = name, command
        self.proc = None
        self.tail = deque(maxlen=200)
        self.partial = ''
        self.exit_code = None
        self.started_at = None
        self.voice_state = None
        self.lock = threading.Lock()

    @property
    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        with self.lock:
            if self.running:
                return False
            self.tail.clear()
            self.partial, self.exit_code, self.voice_state = '', None, None
            self.proc = subprocess.Popen(self.command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED='1'))
            self.started_at = time.time()
            threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()
            print(f'[启动器] 已启动 {NAMES[self.name]}：{" ".join(map(str, self.command))}', flush=True)
            return True

    def _read(self, proc):
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        while True:
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                break
            text = decoder.decode(chunk)
            with self.lock:
                if '录音中' in text:
                    self.voice_state = 'recording'
                elif '按回车开始录音' in text:
                    self.voice_state = 'ready'
                # --listen（语音助手方式）：以最后出现的提示为准
                marks = [(text.rfind(k), v) for k, v in (('等待唤醒', 'sleeping'), ('已唤醒', 'awake'), ('继续听', 'awake'),
                                                         ('收到命令', 'busy'), ('正在识别', 'busy'))]
                position, state = max(marks)
                if position >= 0:
                    self.voice_state = state
                lines = (self.partial + text).split('\n')
                self.partial = lines.pop()
                for line in lines:
                    self.tail.append(line.rstrip('\r'))
                    print(f'[{NAMES[self.name]}] {line}', flush=True)
        code = proc.wait()
        with self.lock:
            if self.partial:
                self.tail.append(self.partial)
                self.partial = ''
            self.exit_code, self.voice_state = code, None
        print(f'[启动器] {NAMES[self.name]} 已退出，退出码 {code}', flush=True)

    def stop(self):
        """相当于在终端按 Ctrl+C：程序会请求结束会话；已下发的动作无法撤回。"""
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return False
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        return True

    def press_enter(self):
        with self.lock:
            if not self.running:
                raise ValueError('语音程序没有运行')
            if self.voice_state == 'recording':
                self.voice_state = 'busy'
            self.proc.stdin.write(b'\n')
            self.proc.stdin.flush()

    def public(self):
        with self.lock:
            tail = list(self.tail) + ([self.partial] if self.partial else [])
            return dict(name=NAMES[self.name], running=self.running, exit_code=self.exit_code,
                        started_at=self.started_at, voice_state=self.voice_state if self.running else None,
                        tail=tail[-40:])


class Helper:
    def __init__(self, extra_args):
        self.programs = {k: Program(k, [interpreter(k), '-u', '-B', *argv, *extra_args])
                         for k, argv in PROGRAMS.items()}
        self.planner = Program('plan_server', [sys.executable, '-u', '-B', str(PLAN_SERVER)])

    def ensure_planner(self):
        """电脑端规划服务已在运行（本启动器或别处启动）就不重复启动。"""
        from urllib.request import urlopen
        try:
            with urlopen(PLAN_HEALTH, timeout=2) as reply:
                if b'jjt_pc_planner' in reply.read():
                    return False
        except OSError:
            pass
        return self.planner.start()

    def status(self):
        return dict(service='jjt-app-launcher/1', programs={k: p.public() for k, p in self.programs.items()},
                    planner_running=self.planner.running)

    def program(self, fields):
        name = fields.get('program')
        if name not in self.programs:
            raise ValueError('未知程序')
        return self.programs[name]

    def start(self, fields):
        target = self.program(fields)
        others = [p for p in self.programs.values() if p is not target and p.running]
        if others:
            raise ValueError('请先停止正在运行的“' + others[0].public()['name'] + '”')
        started = target.start()
        return dict(started=started, message='已启动' if started else '程序已在运行', **self.status())

    def stop(self, fields):
        stopped = self.program(fields).stop()
        return dict(stopped=stopped, message='已停止' if stopped else '程序没有运行', **self.status())

    def press(self, fields):
        self.programs['voice_control'].press_enter()
        return self.status()

    def stop_all(self):
        for p in [*self.programs.values(), self.planner]:
            p.stop()


def handler_for(helper, allowed_origin):
    actions = {'/start': helper.start, '/stop': helper.stop, '/voice/press': helper.press}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _origin_ok(self):
            return self.headers.get('Origin') == allowed_origin

        def _send(self, status, value):
            data = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            if self._origin_ok():
                self.send_header('Access-Control-Allow-Origin', allowed_origin)
                self.send_header('Vary', 'Origin')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            if not self._origin_ok():
                self._send(403, dict(error='只接受开发板网页的请求'))
                return
            self.send_response(204)
            self.send_header('Access-Control-Allow-Origin', allowed_origin)
            self.send_header('Access-Control-Allow-Methods', 'GET, POST')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type')
            self.send_header('Access-Control-Allow-Private-Network', 'true')
            self.send_header('Access-Control-Max-Age', '600')
            self.send_header('Vary', 'Origin')
            self.end_headers()

        def do_GET(self):
            if not self._origin_ok():
                self._send(403, dict(error='只接受开发板网页的请求'))
            elif self.path == '/status':
                self._send(200, helper.status())
            else:
                self._send(404, dict(error='无此接口'))

        def do_POST(self):
            try:
                if not self._origin_ok():
                    self._send(403, dict(error='只接受开发板网页的请求'))
                    return
                if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                    raise ValueError('须使用 application/json')
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 4096:
                    raise ValueError('请求大小不合法')
                fields = json.loads(self.rfile.read(size))
                if not isinstance(fields, dict):
                    raise ValueError('请求必须是 JSON 对象')
                action = actions.get(self.path)
                if action is None:
                    self._send(404, dict(error='无此接口'))
                    return
                self._send(200, action(fields))
            except (ValueError, KeyError) as exc:
                self._send(400, dict(error=str(exc)))
            except Exception as exc:  # 进程启动失败等
                self._send(500, dict(error=str(exc)))
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='192.168.137.101', help='监听地址（默认网线地址 192.168.137.101）')
    parser.add_argument('--port', type=int, default=8096)
    parser.add_argument('--board', help='允许发请求的开发板网页地址（默认取 pc/lan/lan_config.json 的 board）')
    parser.add_argument('--runner-board', help='传给各程序的 --board（本地模拟联调用）')
    parser.add_argument('--local', action='store_true', help='给各程序加 --local（不用局域网识别服务，本地模拟联调用）')
    args = parser.parse_args()
    origin = (args.board or lan_config.load()['board']).rstrip('/')
    extra = (['--board', args.runner_board] if args.runner_board else []) + (['--local'] if args.local else [])
    helper = Helper(extra)
    try:
        server = ThreadingHTTPServer((args.host, args.port), handler_for(helper, origin))
    except OSError as exc:
        raise SystemExit(f'无法监听 {args.host}:{args.port}（{exc}）。请确认网线已连接、本机有线网卡为 192.168.137.101，且启动器没有重复打开。')
    print(f'电脑端启动器已就绪：http://{args.host}:{args.port}，只接受 {origin} 网页的请求。', flush=True)
    if helper.ensure_planner():
        print('[启动器] 已启动电脑端规划服务（纯计算，端口 8095），开发板抓放规划会优先用它。', flush=True)
    else:
        print('[启动器] 电脑端规划服务已在运行，未重复启动。', flush=True)
    print('打开开发板应用页面，在页面上开启模式即可自动启动对应程序。保持本窗口打开；关闭窗口会停止所有电脑端程序。', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print('[启动器] 正在停止电脑端程序……', flush=True)
        helper.stop_all()
        server.server_close()


if __name__ == '__main__':
    main()
