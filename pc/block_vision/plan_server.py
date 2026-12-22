"""电脑端抓放规划服务：替开发板做逆解与路径搜索，只做纯计算。

开发板在每次“生成计划”时把配置、标定、目标和九点参考一起发来；这里用同一份
board/ 规划代码计算（逆解、全路径碰撞扫掠、衔接切角），返回完整计划。按用户
2026-11-27要求开发板不再重放复核碰撞，只核对整数角度、配置范围、起点和版本后直接
使用。本程序不导入舵机库、
不连接机械臂、不发送任何运动，也不保存现场数据。

用法（与开发板网线相连的电脑，有线网卡 192.168.137.101）：
    python pc/block_vision/plan_server.py
关掉本程序，开发板自动回到本地规划（较慢，功能不变）。
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import platform
import socket
import sys
import threading
import time
import types

BOARD = Path(__file__).resolve().parents[2] / 'board'
sys.path.insert(0, str(BOARD))

# 与 board/planning_worker.py 相同：规划进程里禁止创建舵机对象。
_forbidden = types.ModuleType('Arm_Lib')


def _no_hardware(*args, **kwargs):
    raise RuntimeError('电脑端规划服务不得连接机械臂')


_forbidden.Arm_Device = _no_hardware
sys.modules['Arm_Lib'] = _forbidden

import numpy  # noqa: E402

from manipulation_geometry import build_plan  # noqa: E402
from planner_version import code_digest  # noqa: E402

MAX_BODY = 8 << 20
DIGEST = code_digest()
# 用户2026-12-11：多个颜色并行规划。每个计划在独立进程里算（纯计算，进程里同样禁止舵机库）。
WORKERS = 4
SLOTS = threading.BoundedSemaphore(WORKERS)
POOL = None


def _compute(fields):
    """在工作进程里计算一份计划；返回 ('ok', plan, 秒) 或 ('planning', 错误, 秒)。"""
    started = time.monotonic()
    try:
        plan = build_plan(fields['setup'], fields['arms'], fields['target'], fields['require_path'] is True,
                          reference=fields['reference'])
    except ValueError as exc:
        return 'planning', str(exc), round(time.monotonic() - started, 3)
    return 'ok', plan, round(time.monotonic() - started, 3)


def _active():
    return WORKERS - SLOTS._value  # noqa: SLF001  仅用于状态显示


class Handler(BaseHTTPRequestHandler):
    server_version = 'jjt-pc-planner'

    def log_message(self, fmt, *args):
        print(time.strftime('%H:%M:%S'), self.address_string(), fmt % args, flush=True)

    def reply(self, status, value):
        raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path != '/health':
            return self.reply(404, dict(error='未知地址'))
        self.reply(200, dict(service='jjt_pc_planner', hardware=False, code_sha256=DIGEST,
                             host=socket.gethostname(), python=platform.python_version(),
                             numpy=numpy.__version__, busy=_active() >= WORKERS, active=_active(), workers=WORKERS))

    def do_POST(self):
        if self.path != '/plan':
            return self.reply(404, dict(error='未知地址'))
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= MAX_BODY:
                raise ValueError('请求大小无效')
            fields = json.loads(self.rfile.read(length))
            if not isinstance(fields, dict):
                raise ValueError('请求格式无效')
        except ValueError as exc:
            return self.reply(400, dict(error=str(exc), kind='bad_request'))
        if fields.get('code_sha256') != DIGEST:
            return self.reply(409, dict(error='电脑端规划代码与开发板不一致', kind='version', code_sha256=DIGEST))
        if fields.get('reference') is None:
            return self.reply(400, dict(error='电脑端规划只用于九点引导模式', kind='bad_request'))
        if not SLOTS.acquire(blocking=False):
            return self.reply(503, dict(error=f'电脑端{WORKERS}个计算进程都在忙', kind='busy'))
        try:
            inputs = {k: fields[k] for k in ('setup', 'arms', 'target', 'require_path', 'reference')}
            # 直接作为程序运行时用多进程；被测试导入（未运行 main）时在本线程计算。
            kind, value, elapsed = POOL.submit(_compute, inputs).result() if POOL is not None else _compute(inputs)
        except Exception as exc:  # 输入或环境问题：让开发板改用本地规划。
            return self.reply(500, dict(error=type(exc).__name__ + ': ' + str(exc), kind='internal'))
        finally:
            SLOTS.release()
        if kind == 'planning':
            # 同一份代码的确定性判定：开发板本地会得到相同结论。
            return self.reply(200, dict(error=value, kind='planning', elapsed_seconds=elapsed))
        plan = value
        print(f'计划完成：{len(plan["steps"])}步，用时{elapsed}秒', flush=True)
        self.reply(200, dict(plan=plan, elapsed_seconds=elapsed))


def main():
    global POOL, WORKERS, SLOTS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='0.0.0.0', help='监听地址（默认所有网卡）')
    parser.add_argument('--port', type=int, default=8095)
    parser.add_argument('--workers', type=int, default=WORKERS, help='并行计算进程数（默认4）')
    args = parser.parse_args()
    WORKERS = max(1, min(8, args.workers))
    SLOTS = threading.BoundedSemaphore(WORKERS)
    POOL = ProcessPoolExecutor(max_workers=WORKERS)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f'电脑端规划服务：http://{args.host}:{args.port}  代码指纹 {DIGEST[:16]}  numpy {numpy.__version__}', flush=True)
    print('只做纯计算，不连接机械臂。Ctrl+C 退出（退出后开发板自动用本地规划）。', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
