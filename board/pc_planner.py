"""向电脑端规划服务（pc/block_vision/plan_server.py）请求抓放计划；只传计算输入，不传任何硬件接口。

电脑端返回完整计划（同一份代码完成碰撞扫掠）；开发板只做轻量核对（manipulation_task.pc_plan），不再重放复核。
电脑未开、版本不一致或返回格式不对时抛 PlannerUnavailable，调用方改用开发板本地规划；
电脑端按同一份代码判定“规划未通过”时抛 PlanningRejected（与开发板本地结果相同，不再重算）。
"""
import json
import time
import urllib.error
import urllib.request

from planner_version import code_digest

DEFAULT_URL = 'http://192.168.137.101:8095'


class PlannerUnavailable(Exception):
    pass


class PlanningRejected(ValueError):
    pass


class PcPlanner:
    def __init__(self, url=DEFAULT_URL, health_timeout=1.5, plan_timeout=40):
        self.url = url.rstrip('/')
        self.health_timeout, self.plan_timeout = health_timeout, plan_timeout
        self.digest = code_digest()
        self.last = None

    def _call(self, path, body=None, timeout=5):
        data = None if body is None else json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        request = urllib.request.Request(self.url + path, data=data, method='GET' if body is None else 'POST',
                                         headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read(32 << 20)
        except urllib.error.HTTPError as exc:
            raw = exc.read(1 << 20)
        except (OSError, ValueError) as exc:
            raise PlannerUnavailable('电脑端规划服务无法连接：' + str(getattr(exc, 'reason', exc))) from exc
        try:
            value = json.loads(raw)
        except ValueError as exc:
            raise PlannerUnavailable('电脑端规划服务返回格式无效') from exc
        if not isinstance(value, dict):
            raise PlannerUnavailable('电脑端规划服务返回格式无效')
        return value

    def health(self):
        value = self._call('/health', timeout=self.health_timeout)
        if value.get('service') != 'jjt_pc_planner':
            raise PlannerUnavailable('该地址不是电脑端规划服务')
        if value.get('code_sha256') != self.digest:
            raise PlannerUnavailable('电脑端规划代码与开发板不一致（请两边使用同一版本 board/ 代码）')
        return value

    STATUS_CACHE_S = 5

    def status(self):
        """网页指示用：最近一次连通检查（最多每5秒真正探测一次）。只读，不规划。"""
        import threading
        lock = self.__dict__.setdefault('_status_lock', threading.Lock())
        with lock:
            cached = self.__dict__.get('_status')
            if cached and time.monotonic() - cached[0] < self.STATUS_CACHE_S:
                return cached[1]
            try:
                info = self.health()
                value = dict(available=True, host=info.get('host'), busy=bool(info.get('busy')))
            except PlannerUnavailable as exc:
                value = dict(available=False, reason=str(exc))
            value.update(url=self.url, checked_at=time.time())
            self._status = (time.monotonic(), value)
            return value

    CACHE_S = 900

    def plan(self, setup, arms, target, require_path, reference):
        """返回(电脑端完整计划, 信息)。用户12-11：方块分类各颜色并行预取，输入完全相同的请求只算一次
        （进行中的等待同一结果，15分钟内复用；电脑端连不上不缓存）。"""
        import copy
        import hashlib
        import threading
        from concurrent.futures import Future
        key = hashlib.sha256(json.dumps(dict(setup=setup, arms=arms, target=target, require_path=require_path,
                                             reference=reference), sort_keys=True, ensure_ascii=False,
                                        allow_nan=False).encode()).hexdigest()
        lock = self.__dict__.setdefault('_cache_lock', threading.Lock())
        cache = self.__dict__.setdefault('_cache', {})
        with lock:
            now = time.monotonic()
            for k in [k for k, (t, _) in cache.items() if now - t > self.CACHE_S]:
                cache.pop(k, None)
            entry = cache.get(key)
            owner = entry is None
            if owner:
                entry = cache[key] = (now, Future())
        future = entry[1]
        if owner:
            try:
                future.set_result(self._plan(setup, arms, target, require_path, reference))
            except PlanningRejected as exc:
                future.set_exception(exc)
            except BaseException as exc:
                with lock:
                    cache.pop(key, None)
                future.set_exception(exc)
        plan, info = future.result()
        return copy.deepcopy(plan), dict(info, cached=not owner)

    def _plan(self, setup, arms, target, require_path, reference):
        started = time.monotonic()
        info = self.health()
        value = self._call('/plan', dict(code_sha256=self.digest, setup=setup, arms=arms, target=target,
                                         require_path=require_path, reference=reference), timeout=self.plan_timeout)
        elapsed = round(time.monotonic() - started, 2)
        if value.get('kind') == 'planning' and isinstance(value.get('error'), str):
            self.last = dict(status='rejected', elapsed_seconds=elapsed)
            raise PlanningRejected(value['error'])
        if value.get('error'):
            raise PlannerUnavailable('电脑端规划服务：' + str(value['error']))
        plan = value.get('plan')
        if not isinstance(plan, dict) or not isinstance(plan.get('steps'), list):
            raise PlannerUnavailable('电脑端未返回计划步骤')
        self.last = dict(status='ok', elapsed_seconds=elapsed)
        return plan, dict(url=self.url, host=info.get('host'), round_trip_seconds=elapsed,
                                   compute_seconds=value.get('elapsed_seconds'), numpy=info.get('numpy'))
