"""电脑端启动器测试：用假程序代替三个模式程序，不连接开发板或机械臂。"""
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app_launcher import launcher

BOARD = 'http://192.168.137.100:8080'
FAKE = '''
import sys
print("按回车开始录音…", flush=True)
for line in sys.stdin:
    print("录音中；再按回车结束…", flush=True)
'''


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        fake = Path(self.tmp.name) / 'fake.py'
        fake.write_text(FAKE)
        self.helper = launcher.Helper([])
        for p in self.helper.programs.values():
            p.command = [sys.executable, '-u', str(fake)]
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), launcher.handler_for(self.helper, BOARD))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = 'http://127.0.0.1:%d' % self.server.server_port

    def tearDown(self):
        self.helper.stop_all()
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def call(self, path, body=None, origin=BOARD):
        headers = {'Content-Type': 'application/json'}
        if origin:
            headers['Origin'] = origin
        data = json.dumps(body).encode() if body is not None else None
        try:
            with urlopen(Request(self.base + path, data=data, headers=headers), timeout=10) as r:
                return r.status, json.load(r), r.headers
        except HTTPError as e:
            return e.code, json.load(e), e.headers

    def test_rejects_other_origins(self):
        for origin in (None, 'http://evil.example', 'http://192.168.137.100:8081'):
            self.assertEqual(self.call('/status', origin=origin)[0], 403)
            self.assertEqual(self.call('/start', {'program': 'block_grasp'}, origin=origin)[0], 403)
        self.assertFalse(any(p.running for p in self.helper.programs.values()))

    def test_only_fixed_programs(self):
        status, body, _ = self.call('/start', {'program': 'rm -rf /'})
        self.assertEqual(status, 400)
        status, body, _ = self.call('/start', {'program': 'block_grasp', 'args': ['--board', 'x']})
        self.assertEqual(status, 200)
        self.assertEqual(self.helper.programs['block_grasp'].command[-1].endswith('fake.py'), True)

    def test_start_stop_and_single_program(self):
        status, body, headers = self.call('/start', {'program': 'gesture_dance'})
        self.assertEqual((status, body['started']), (200, True))
        self.assertEqual(headers['Access-Control-Allow-Origin'], BOARD)
        self.assertEqual(self.call('/start', {'program': 'gesture_dance'})[1]['started'], False)
        self.assertEqual(self.call('/start', {'program': 'voice_control'})[0], 400)
        status, body, _ = self.call('/stop', {'program': 'gesture_dance'})
        self.assertEqual((status, body['stopped']), (200, True))
        self.assertFalse(body['programs']['gesture_dance']['running'])

    def test_voice_press_toggles_state(self):
        self.call('/start', {'program': 'voice_control'})
        deadline = time.time() + 5
        while self.helper.programs['voice_control'].public()['voice_state'] != 'ready' and time.time() < deadline:
            time.sleep(.05)
        self.assertEqual(self.helper.programs['voice_control'].public()['voice_state'], 'ready')
        self.assertEqual(self.call('/voice/press', {})[0], 200)
        while self.helper.programs['voice_control'].public()['voice_state'] != 'recording' and time.time() < deadline:
            time.sleep(.05)
        self.assertEqual(self.helper.programs['voice_control'].public()['voice_state'], 'recording')

    def test_voice_press_needs_running_program(self):
        self.assertEqual(self.call('/voice/press', {})[0], 400)


if __name__ == '__main__':
    unittest.main()
