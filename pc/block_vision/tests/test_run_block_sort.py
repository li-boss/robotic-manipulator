"""本地模拟开发板的分类扫描识别链路（HTTP）；舵机为假设备，画面为合成分类场景。"""
from pathlib import Path
import sys
import tempfile
import threading
import unittest

PC = Path(__file__).resolve().parents[2]
BOARD = PC.parent / 'board'
sys.path[:0] = [str(PC), str(BOARD), str(BOARD / 'tests')]

from armlink import BoardClient, BoardError  # noqa: E402
from block_vision.color_detector import ColorBlockDetector  # noqa: E402
from block_vision import run_block_sort  # noqa: E402


class SimulatedSortTests(unittest.TestCase):
    def test_scan_and_locate_against_simulated_board(self):
        import json
        from http.server import ThreadingHTTPServer
        from urllib.request import Request, urlopen
        import numpy as np
        import simulate
        from server import demo_handler
        simulate.SimFake.max_delay_ms = 0
        with tempfile.TemporaryDirectory() as folder:
            demo = simulate.application(Path(folder), sort_scene=True)
            camera = threading.Thread(target=demo.camera.capture, daemon=True)
            camera.start()
            handler = demo_handler(demo);handler.log_message = lambda *a: None
            server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f'http://127.0.0.1:{server.server_port}'
            try:
                client = BoardClient(base)

                def web(path, body):
                    body = dict(body, csrf=demo.control.csrf)
                    request = Request(base + path, data=json.dumps(body).encode(),
                                      headers={'Content-Type': 'application/json', 'Origin': base})
                    return json.load(urlopen(request))
                offer = web('/modes/preview', dict(kind='block_sort', observe_state_id='2' * 32, near_state_id=None,
                                                   scan_angles=[50, 70, 90, 110, 130], max_actions=1))
                session = web('/modes/arm', dict(token=offer['token'], confirmed=True))['session']['id']
                with self.assertRaisesRegex(BoardError, '开始分类扫描|没有待处理'):   # 没点按钮：电脑端不能扫描
                    client.sort_scan(session, 'b' * 32)
                web('/modes/sort/start', dict(session_id=session))
                logs = []
                status = run_block_sort.run(client, ColorBlockDetector(colors=('red', 'yellow', 'blue', 'green')),
                                            log=logs.append, once=True)
                self.assertEqual(status, 'sorted', logs)
                result = json.load(urlopen(base + '/modes/status'))
                self.assertTrue(result['last_sort']['sort_progress']['finished_at'], result['last_sort'])
                self.assertIsNone(result['session'], '唯一一次扫描及分类完成后会话按次数结束')
                self.assertEqual(result['history'][-1]['kind'], 'block_sort')
                self.assertTrue(any('红色方块' in line and '90号桶' in line for line in logs), logs)
                self.assertFalse(any('缺' in line for line in logs), logs)
            finally:
                demo.camera.stop.set()
                server.shutdown();server.server_close()


if __name__ == '__main__':
    unittest.main()
