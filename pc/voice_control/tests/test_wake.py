"""语音助手式唤醒：唤醒词匹配、按停顿切句与唤醒状态机。不打开麦克风、不连接开发板。"""
import unittest

import numpy as np

from pc.voice_control.wake import Segmenter, WakeLoop, split_wake


class WakeWordTests(unittest.TestCase):
    def test_homophones_and_command_after_wake_word(self):
        self.assertEqual(split_wake('你好小志'), (True, ''))
        self.assertEqual(split_wake('你好小智'), (True, ''))
        self.assertEqual(split_wake('小知小知'), (True, ''))
        self.assertEqual(split_wake('您好晓智啊'), (True, ''))
        self.assertEqual(split_wake('你好小志开始垃圾分拣'), (True, '开始垃圾分拣'))
        self.assertEqual(split_wake('你好小智，三号舵机转到九十度。'), (True, '三号舵机转到九十度'))

    def test_without_wake_word(self):
        self.assertEqual(split_wake('开始垃圾分拣'), (False, '开始垃圾分拣'))
        self.assertEqual(split_wake('你好'), (False, '你好'))
        self.assertEqual(split_wake(''), (False, ''))
        self.assertEqual(split_wake(None), (False, ''))


def tone(seconds, amp, rate=16000):
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def noise(seconds, amp, rate=16000, seed=0):
    return (amp * np.random.default_rng(seed).standard_normal(int(seconds * rate))).astype(np.float32)


class SegmenterTests(unittest.TestCase):
    def feed(self, audio, rate=16000):
        seg, out = Segmenter(rate), []
        for i in range(0, len(audio), 512):
            out += seg.feed(audio[i:i + 512], now=i / rate)
        return out

    def test_two_sentences_separated_by_pause(self):
        audio = np.concatenate([noise(1, .002), tone(1.2, .2), noise(1.2, .002, seed=1), tone(.8, .2), noise(1.2, .002, seed=2)])
        out = self.feed(audio)
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(out[0][0], 1.0, delta=.15)
        self.assertGreater(len(out[0][1]) / 16000, 1.2)          # 含开头预留与结尾停顿
        self.assertLess(len(out[0][1]) / 16000, 2.4)

    def test_quiet_room_and_short_clicks_are_not_sentences(self):
        clicks = np.concatenate([noise(.5, .002), tone(.06, .3), noise(1.5, .002, seed=3)])
        self.assertEqual(self.feed(np.concatenate([noise(3, .003), clicks])), [])

    def test_long_speech_is_cut_at_max_length(self):
        out = self.feed(np.concatenate([noise(.5, .002), tone(23, .2), noise(1, .002)]))
        self.assertGreaterEqual(len(out), 2)
        self.assertTrue(all(len(a) / 16000 <= 10.1 for _, a in out))


class WakeLoopTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.texts, self.handled, self.replies, self.flushes, self.logs = [], [], [], [], []
        self.loop = WakeLoop(lambda _s: self.texts.pop(0), self.handled.append, self.logs.append,
                             reply=self.replies.append, flush=lambda: self.flushes.append(self.now),
                             clock=lambda: self.now)

    def say(self, text, at=None):
        self.texts.append(text)
        self.now = self.now if at is None else at
        return self.loop.step(self.now, None)

    def test_commands_are_ignored_until_woken(self):
        self.assertEqual(self.say('开始垃圾分拣'), 'ignored')
        self.assertEqual(self.handled, [])

    def test_wake_then_continuous_commands_until_ten_quiet_seconds(self):
        self.assertEqual(self.say('你好小志', at=1), 'awake')
        self.assertEqual(self.replies, ['我在'])
        self.assertEqual(self.say('开始垃圾分拣', at=9), 'handled')       # 唤醒后10秒内
        self.now = 60                                                     # 动作执行用了很久，处理完才开始计时
        self.loop.wake_up()
        self.assertEqual(self.say('回到竖直姿态', at=69), 'handled')     # 上一句处理完后10秒内，继续对话
        self.assertEqual(self.handled, ['开始垃圾分拣', '回到竖直姿态'])
        self.assertEqual(self.replies, ['我在'])                         # 对话中不再重复回应
        self.assertGreaterEqual(len(self.flushes), 3)                    # 回应后、每个动作后都丢弃录到的声音

    def test_quiet_for_ten_seconds_ends_the_conversation(self):
        self.say('你好小志', at=1)
        self.loop.step(None, None)                     # 未到10秒：仍在对话
        self.assertIsNotNone(self.loop.awake_until)
        self.now = 11.5
        self.loop.segmenting = lambda: True            # 正在说一句：不算没说话
        self.loop.step(None, None)
        self.assertIsNotNone(self.loop.awake_until)
        self.loop.segmenting = lambda: False
        self.loop.step(None, None)
        self.assertIsNone(self.loop.awake_until)
        self.assertEqual(self.say('开始垃圾分拣', at=12), 'ignored')
        self.assertTrue(any('10秒没有说话' in m for m in self.logs))

    def test_wake_and_command_in_one_breath(self):
        self.assertEqual(self.say('你好小智开始垃圾分拣', at=1), 'handled')
        self.assertEqual(self.handled, ['开始垃圾分拣'])
        self.assertEqual(self.replies, [])
        self.assertEqual(self.say('跳音乐舞蹈', at=5), 'handled')         # 一口气说完后同样继续对话
        self.assertEqual(self.handled, ['开始垃圾分拣', '跳音乐舞蹈'])

    def test_awake_window_expires(self):
        self.say('你好小志', at=1)
        self.assertEqual(self.say('开始垃圾分拣', at=1 + 10.5), 'ignored')
        self.assertEqual(self.handled, [])

    def test_failed_command_still_returns_to_sleep(self):
        def boom(_text):
            raise RuntimeError('开发板拒绝')
        self.loop.handle = boom
        self.say('你好小志', at=1)
        with self.assertRaises(RuntimeError):
            self.say('开始垃圾分拣', at=2)
        self.assertEqual(self.say('开始垃圾分拣', at=3), 'ignored')


if __name__ == '__main__':
    unittest.main()
