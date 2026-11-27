"""把 CAD 显示外形（board/models/manipulation/meshes/*.STL，约 60 MB）简化成网页 3D 显示用的小文件。

只用于应用页面的 3D 显示，不参与碰撞检查、逆解或任何运动计算（那些仍用原始模型与包络盒）。
需要 numpy<2 与 fast-simplification==0.1.7（任意临时环境即可，不装进开发板）：
    python tools/mac/decimate_meshes.py              # 输出到 board/models/display/
    python tools/mac/decimate_meshes.py --faces 6000
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import fast_simplification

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
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    return points, faces


def write_stl(path, points, faces):
    tri = points[faces].astype(np.float32)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > 0)
    rec = np.zeros(len(faces), dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    rec['n'], rec['v'] = normals, tri
    path.write_bytes(b'display mesh (simplified, not for collision)'.ljust(80, b' ')
                     + struct.pack('<I', len(faces)) + rec.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--faces', type=int, default=6000, help='每个零件的目标三角形数')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for src in sorted(SOURCE.glob('*.STL')):
        points, faces = read_stl(src)
        reduction = max(0.0, 1 - args.faces / len(faces))
        small_points, small_faces = fast_simplification.simplify(points, faces, target_reduction=reduction)
        dst = OUT / src.name
        write_stl(dst, small_points, small_faces)
        manifest.append(dict(file=src.name, triangles=int(len(small_faces)), source_triangles=int(len(faces)),
                             source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                             sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
        print(f'{src.name}: {len(faces)} → {len(small_faces)} 个三角形，{dst.stat().st_size // 1024} KB')
    (OUT / 'manifest.json').write_text(json.dumps(dict(
        note='仅用于网页 3D 显示的简化外形；碰撞、逆解与运动检查不使用这些文件。', meshes=manifest),
        ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
