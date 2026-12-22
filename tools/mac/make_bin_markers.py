"""生成垃圾分类用的“垃圾桶”ArUco 标记打印页（A4，矢量 PDF，按毫米精确尺寸）。

字典与标定板相同（DICT_4X4_100），编号 90～93 与标定板（0～26 号）不重叠。
每个标记黑框外边长 60 毫米，四周留至少 10 毫米白边；只生成文件，不连接机械臂。

用法：.venv-mac/bin/python tools/mac/make_bin_markers.py [输出.pdf]
打印时选择“实际大小 / 100%”，打印后用页底 50 毫米刻度尺核对。
"""
import sys
from pathlib import Path

import cv2

IDS = (90, 91, 92, 93)
DICTIONARY = 'DICT_4X4_100'
MARKER_MM = 60.0
TILE_MM = 95.0
PAGE_MM = (210.0, 297.0)
PT = 72 / 25.4


def marker_cells(identifier):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY))
    image = cv2.aruco.generateImageMarker(dictionary, identifier, 6)   # 4×4 数据 + 1 格黑边 = 6×6
    return [[image[r, c] < 128 for c in range(6)] for r in range(6)]


def page_stream():
    ops = []
    def rect(x, y, w, h):          # 毫米，左下角原点
        ops.append(f'{x*PT:.3f} {y*PT:.3f} {w*PT:.3f} {h*PT:.3f} re')
    def text(x, y, size, value):
        ops.append(f'BT /F1 {size} Tf {x*PT:.3f} {y*PT:.3f} Td ({value}) Tj ET')
    width, height = PAGE_MM
    left = (width - 2 * TILE_MM) / 2
    top = height - 22
    text(left, height - 14, 11, 'Sorting bins - ArUco DICT_4X4_100, IDs 90-93, black square = 60 mm. Print at 100% (actual size).')
    for k, identifier in enumerate(IDS):
        tx = left + (k % 2) * TILE_MM
        ty = top - (k // 2 + 1) * TILE_MM
        # 裁切虚线框（灰色）
        ops.append(f'q 0.6 G 0.4 w [3 3] 0 d {tx*PT:.3f} {ty*PT:.3f} {TILE_MM*PT:.3f} {TILE_MM*PT:.3f} re S Q')
        cell = MARKER_MM / 6
        mx = tx + (TILE_MM - MARKER_MM) / 2
        my = ty + 22
        ops.append('0 g')
        for r, row in enumerate(marker_cells(identifier)):
            for c, black in enumerate(row):
                if black:
                    rect(mx + c * cell, my + (5 - r) * cell, cell, cell)
        ops.append('f')
        text(mx, ty + 13, 12, f'BIN  ID {identifier}')
        text(mx, ty + 6, 10, 'Color: ____________')
    # 50 毫米刻度尺，用于核对打印缩放
    sx, sy = left, top - 2 * TILE_MM - 18
    ops.append(f'0 g {sx*PT:.3f} {sy*PT:.3f} {50*PT:.3f} {0.6*PT:.3f} re f')
    for mm in range(0, 51, 10):
        rect(sx + mm - 0.2, sy, 0.4, 3)
    ops.append('f')
    text(sx + 55, sy, 9, '50 mm scale: measure this bar after printing (should be exactly 50 mm).')
    return '\n'.join(ops).encode('ascii')


def write_pdf(path):
    stream = page_stream()
    w, h = (v * PT for v in PAGE_MM)
    objects = [
        b'<< /Type /Catalog /Pages 2 0 R >>',
        b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
        f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w:.3f} {h:.3f}] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>'.encode(),
        b'<< /Length ' + str(len(stream)).encode() + b' >>\nstream\n' + stream + b'\nendstream',
        b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
    ]
    out = bytearray(b'%PDF-1.4\n')
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f'{i} 0 obj\n'.encode() + body + b'\nendobj\n'
    xref = len(out)
    out += f'xref\n0 {len(objects)+1}\n0000000000 65535 f \n'.encode()
    for o in offsets:
        out += f'{o:010d} 00000 n \n'.encode()
    out += f'trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode()
    Path(path).write_bytes(bytes(out))


if __name__ == '__main__':
    target = Path(sys.argv[1] if len(sys.argv) > 1 else 'docs/垃圾桶标记/垃圾桶标记_ArUco90-93_A4_60mm.pdf')
    target.parent.mkdir(parents=True, exist_ok=True)
    write_pdf(target)
    print(target)
