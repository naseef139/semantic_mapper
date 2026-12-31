#!/usr/bin/env python3
"""light_urdf.py IN.urdf OUT_DIR -> OUT_DIR/robot.urdf for display: simplified copies of the STL files, no collision shapes,
and no gimbal (its position is not in the recordings, RViz would show an error)."""
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
from ament_index_python.packages import get_package_share_directory

DROP = ('gimbal',)
STL = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])


def simplify(src, dst, cells=90):
    raw = open(src, 'rb').read()
    n = int.from_bytes(raw[80:84], 'little')
    if len(raw) != 84 + 50 * n:                              # text STL: leave as it is
        return src
    v = np.frombuffer(raw[84:], STL)['v'].reshape(-1, 3).astype(float)
    lo, step = v.min(0), max(np.ptp(v, axis=0).max() / cells, 1e-9)
    key = np.floor((v - lo) / step).astype(np.int64)
    _, inv = np.unique(key @ np.array([1, 10**4, 10**8]), return_inverse=True)
    inv = inv.reshape(-1)
    mean = np.stack([np.bincount(inv, v[:, i]) for i in range(3)], 1) / np.bincount(inv)[:, None]
    f = inv.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, i = np.unique(np.sort(f, 1), axis=0, return_index=True)
    f = f[i]
    out = np.zeros(len(f), STL)
    out['v'] = mean[f]
    c = np.cross(out['v'][:, 1] - out['v'][:, 0], out['v'][:, 2] - out['v'][:, 0])
    out['n'] = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
    with open(dst, 'wb') as h:
        h.write(b'\0' * 80 + len(f).to_bytes(4, 'little') + out.tobytes())
    print(f'{os.path.basename(src)}: {n} -> {len(f)} triangles')
    return dst


tree, out = ET.parse(sys.argv[1]), os.path.abspath(sys.argv[2])
root = tree.getroot()
gone = {x.get('name') for x in root.findall('link') if x.get('name').startswith(DROP)}
for x in list(root):
    if (x.tag == 'link' and x.get('name') in gone) or (x.tag == 'joint' and x.find('child').get('link') in gone):
        root.remove(x)
    elif x.tag in ('ros2_control', 'gazebo', 'transmission'):
        root.remove(x)
for k, link in enumerate(root.findall('link')):
    for c in link.findall('collision'):
        link.remove(c)
    for vis in link.findall('visual'):
        mesh = vis.find('geometry/mesh')
        if mesh is None:
            continue
        name = mesh.get('filename')
        path = name.replace('file://', '')
        if name.startswith('package://'):
            pkg, rest = name[10:].split('/', 1)
            path = os.path.join(get_package_share_directory(pkg), rest)
        if not os.path.exists(path):
            print('no file, part not shown:', os.path.basename(path))
            link.remove(vis)
        elif path.lower().endswith('.stl'):
            mesh.set('filename', 'file://' + simplify(path, f'{out}/part{k}.stl'))
tree.write(f'{out}/robot.urdf')
