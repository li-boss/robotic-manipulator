"""独立 ArUco 进程：识别分类用“垃圾桶”标记（sorting.detect_markers）。不打开相机、不导入机械臂控制。

开发板主环境的 OpenCV 不带 aruco，与 charuco_worker.py 一样用 calibration_runtime 里核对过的 OpenCV 运行。
输入 {"jpegs": [base64, ...]}，输出 {"result": [[[id, 角点], ...], ...]}（与输入顺序一一对应）。
"""
import base64
import json
import sys

import cv2
import numpy as np

from sorting import detect_markers


if __name__ == '__main__':
    try:
        raw = sys.stdin.buffer.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError('图像请求过大')
        fields = json.loads(raw)
        result = []
        if len(fields['jpegs']) > 24:
            raise ValueError('一次最多识别24帧')
        for item in fields['jpegs']:
            frame = cv2.imdecode(np.frombuffer(base64.b64decode(item, validate=True), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError('原图解码失败')
            result.append(detect_markers(frame))
        print(json.dumps(dict(result=result), allow_nan=False))
    except Exception as exc:
        print(json.dumps(dict(error=str(exc)), ensure_ascii=False))
        sys.exit(1)
