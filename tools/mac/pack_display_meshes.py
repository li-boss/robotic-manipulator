"""把 CAD 显示外形（board/models/manipulation/meshes/*.STL，约 60 MB）打包成网页 3D 显示用的紧凑文件。

保留全部三角形（不简化：简化会破坏 CAD 外形），只做顶点合并、16 位量化坐标与 gzip 压缩。
输出只用于应用页面的 3D 显示，不参与碰撞检查、逆解或任何运动计算（那些仍用原始模型与包络盒）。
需要 numpy（任意临时环境即可，不装进开发板）：
    python tools/mac/pack_display_meshes.py              # 输出到 board/models/display/

文件格式（小端）：b'JJTM' | uint32 顶点数 | uint32 三角形数 | float32×3 最小坐标 | float32×3 量化步长
               | uint16×3×顶点数 | uint32×3×三角形数，整体 gzip 压缩。
"""
import gzip
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'board/models/manipulation/meshes'
OUT = ROOT / 'board/models/display'


def read_stl(path):
    data = path.read_bytes()
    count = struct.unpack_from('<I', data, 80)[0]
    if len(data) != 84 + count * 50:
        raise SystemExit(f'不是二进制 STL：{path}')
    rec = np.frombuffer(data, dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), count=count, offset=84)
    tri = rec['v'].reshape(-1, 3).astype(np.float64)
    points, inverse = np.unique(np.round(tri, 7), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return points, faces[keep]


def pack(points, faces):
    low = points.min(axis=0)
    step = np.maximum(points.max(axis=0) - low, 1e-9) / 65535
    q = np.round((points - low) / step).astype('<u2')
    head = b'JJTM' + struct.pack('<II', len(points), len(faces)) + low.astype('<f4').tobytes() + step.astype('<f4').tobytes()
    return gzip.compress(head + q.tobytes() + faces.astype('<u4').tobytes(), compresslevel=9, mtime=0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in list(OUT.glob('*.STL')) + list(OUT.glob('*.mesh.gz')):
        old.unlink()
    manifest = []
    for src in sorted(SOURCE.glob('*.STL')):
        points, faces = read_stl(src)
        blob = pack(points, faces)
        dst = OUT / (src.stem + '.mesh.gz')
        dst.write_bytes(blob)
        step = (points.max(axis=0) - points.min(axis=0)).max() / 65535 * 1000
        manifest.append(dict(file=dst.name, link=src.stem, triangles=int(len(faces)), vertices=int(len(points)),
                             quantization_mm=round(float(step), 4),
                             source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                             sha256=hashlib.sha256(blob).hexdigest()))
        print(f'{src.name}: {len(faces)} 个三角形（全部保留），{len(blob) // 1024} KB，坐标精度约 {step:.4f} mm')
    (OUT / 'manifest.json').write_text(json.dumps(dict(
        format='JJTM gzip（见 tools/mac/pack_display_meshes.py）',
        note='全分辨率 CAD 外形的紧凑打包，仅用于网页 3D 显示；碰撞、逆解与运动检查不使用这些文件。', meshes=manifest),
        ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
