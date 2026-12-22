"""语音助手式监听：麦克风常开，按音量自动切句，说“你好小智”唤醒后再处理命令。

- 唤醒词按同音字匹配（WeNet 常把“小智”写成“小志/小知”等）。
- “你好小智，开始垃圾分拣”一口气说完：唤醒词之后的文字直接作为命令。
- 只说“你好小智”：回应“我在”，进入对话状态；之后每句话都作为命令处理（用户2026-12-15要求），
  每说一句（处理完后）重新计时，连续 AWAKE_SECONDS 秒没有开口才回到待唤醒。命令出错时立即回到待唤醒。
- 每句话最多触发一次动作；动作执行期间与回应语音期间录到的声音全部丢弃。
"""
from __future__ import annotations

import collections
import queue
import re
import subprocess
import time

import numpy as np

AWAKE_SECONDS = 10.0
# “智”的常见同音/近音转写；“小”也可能写成“晓/筱”。
ZHI = '智志知芝之支枝至治制只直值质致纸止汁织指旨挚稚滞脂执植职侄趾址'
WAKE = re.compile(r'(?:[你尼妮您][好号豪郝]\s*)?[小晓筱][' + ZHI + r']')
FILLER = re.compile(r'^[\s，。,.!！?？、啊呀哦嗯呃哎诶啦吧]+|[\s，。,.!！?？、]+$')


def split_wake(text):
    """返回 (是否含唤醒词, 唤醒词之后的命令文字)。多次出现时取最后一次之后的文字。"""
    text = text or ''
    matches = list(WAKE.finditer(text))
    if not matches:
        return False, text.strip()
    rest = FILLER.sub('', text[matches[-1].end():])
    rest = FILLER.sub('', rest)
    return True, rest if len(rest) >= 2 else ''


class Segmenter:
    """按短时音量自动切出一句话（无额外依赖）。噪声底随安静时的音量自适应。"""

    def __init__(self, rate, block_s=.03, start_blocks=3, end_s=.75, preroll_s=.3, max_s=10., min_s=.3,
                 floor_ratio=4., min_threshold=.006):
        self.rate = int(rate)
        self.block = max(1, int(round(rate * block_s)))
        self.start_blocks, self.end_blocks = start_blocks, max(1, int(round(end_s / block_s)))
        self.max_blocks, self.min_blocks = int(round(max_s / block_s)), int(round(min_s / block_s))
        self.floor_ratio, self.min_threshold = floor_ratio, min_threshold
        self.idle = collections.deque(maxlen=int(round(3 / block_s)))
        self.preroll = collections.deque(maxlen=max(1, int(round(preroll_s / block_s))))
        self.buffer = np.zeros(0, np.float32)
        self.reset()

    def reset(self):
        self.active, self.blocks, self.loud_run, self.quiet_run, self.voiced, self.started = False, [], 0, 0, 0, None
        self.preroll.clear()
        self.buffer = np.zeros(0, np.float32)

    def threshold(self):
        floor = float(np.median(self.idle)) if self.idle else 0.
        return max(floor * self.floor_ratio, self.min_threshold)

    def feed(self, samples, now=None):
        """送入任意长度的单声道 float32 采样；返回本次切出的句子列表 [(开始时间, 采样)]。"""
        now = time.monotonic() if now is None else now
        self.buffer = np.concatenate([self.buffer, np.asarray(samples, np.float32).reshape(-1)])
        out = []
        while len(self.buffer) >= self.block:
            block, self.buffer = self.buffer[:self.block], self.buffer[self.block:]
            rms = float(np.sqrt(np.mean(block * block)))
            loud = rms > self.threshold()
            if not self.active:
                self.preroll.append(block)
                self.loud_run = self.loud_run + 1 if loud else 0
                if not loud:
                    self.idle.append(rms)
                if self.loud_run >= self.start_blocks:
                    self.active, self.blocks, self.quiet_run = True, list(self.preroll), 0
                    self.voiced, self.started = self.loud_run, now
                    self.preroll.clear()
                continue
            self.blocks.append(block)
            if loud:
                self.voiced += 1
                self.quiet_run = 0
            else:
                self.quiet_run += 1
            if self.quiet_run >= self.end_blocks or len(self.blocks) >= self.max_blocks:
                if self.voiced >= self.min_blocks:
                    out.append((self.started, np.concatenate(self.blocks)))
                self.active, self.blocks, self.loud_run, self.quiet_run, self.voiced = False, [], 0, 0, 0
        return out


class Listener:
    """默认麦克风常开；utterances() 逐句产生 (开始时间, 采样)。flush() 丢弃已录下未处理的声音。"""

    def __init__(self):
        import sounddevice as sd
        device = sd.query_devices(kind='input')
        self.rate = int(round(device['default_samplerate']))
        if self.rate <= 0:
            raise RuntimeError('麦克风未提供有效采样率')
        self.queue = queue.Queue()
        self.errors = []
        self.segmenter = Segmenter(self.rate)
        self.stream = sd.InputStream(samplerate=self.rate, channels=1, dtype='float32', callback=self._callback)
        self.stream.start()

    def _callback(self, indata, _frames, _time, status):
        if status:
            self.errors.append(str(status))
        self.queue.put((time.monotonic(), indata[:, 0].copy()))

    def flush(self):
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        self.segmenter.reset()

    def utterances(self, idle=.5):
        """逐句产生 (开始时间, 采样)；idle 秒没有新声音时产生 (None, None)，便于检查唤醒是否超时。"""
        while True:
            try:
                at, block = self.queue.get(timeout=idle)
            except queue.Empty:
                yield None, None
                continue
            for item in self.segmenter.feed(block, at):
                yield item

    def close(self):
        self.stream.stop()
        self.stream.close()


def speak(text, enabled=True):
    """用 macOS 自带中文语音回应（阻塞到说完）；不可用时只打印。"""
    if not enabled:
        return
    try:
        subprocess.run(['say', '-v', 'Tingting', text], timeout=10, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        pass


class WakeLoop:
    """唤醒状态机。transcribe(采样)->文字；handle(命令文字)->处理一句（最多一次动作）。"""

    def __init__(self, transcribe, handle, log, *, reply=speak, flush=lambda: None, awake_seconds=AWAKE_SECONDS,
                 clock=time.monotonic):
        self.transcribe, self.handle, self.log, self.reply, self.flush = transcribe, handle, log, reply, flush
        self.awake_seconds, self.clock = awake_seconds, clock
        self.awake_until = None

    def sleeping(self):
        self.awake_until = None
        self.log('等待唤醒：说“你好小智”')

    def tick(self, now=None):
        """没有在说话时调用：连续 awake_seconds 秒没开口就回到待唤醒。"""
        now = self.clock() if now is None else now
        if self.awake_until is not None and now > self.awake_until and not self.segmenting():
            self.log(f'{self.awake_seconds:.0f}秒没有说话，结束对话')
            self.sleeping()

    def segmenting(self):
        return False

    def wake_up(self):
        self.awake_until = self.clock() + self.awake_seconds

    def step(self, started, samples):
        """处理一句；返回 'ignored' / 'awake' / 'handled' / 'empty'。"""
        if started is None:
            self.tick()
            return 'idle'
        awake = self.awake_until is not None and started <= self.awake_until
        if self.awake_until is not None and not awake:
            self.log(f'{self.awake_seconds:.0f}秒没有说话，结束对话')
            self.sleeping()
        text = self.transcribe(samples)
        woke, rest = split_wake(text)
        if not text:
            if awake:
                self.wake_up()
            return 'empty'
        if woke and not rest:
            self.log(f'识别文字：{text}；已唤醒，请说命令（{self.awake_seconds:.0f}秒没有说话结束对话）')
            self.reply('我在')
            self.flush()
            self.wake_up()
            return 'awake'
        if not woke and not awake:
            self.log(f'（未唤醒，忽略：{text}）')
            return 'ignored'
        command = rest if woke else text
        self.log('收到命令：' + command)
        try:
            self.handle(command)
        except BaseException:
            self.flush()
            self.sleeping()
            raise
        self.flush()
        self.wake_up()     # 处理完后重新计时，继续对话
        self.log(f'继续听：请说下一个命令（{self.awake_seconds:.0f}秒没有说话结束对话）')
        return 'handled'
