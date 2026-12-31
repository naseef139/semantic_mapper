#!/usr/bin/env python3
"""Semantic mapping from a recorded drive. Reads the bag file directly; sends nothing to the robot.

  tools/run.sh check RUN_DIR      rates, gaps, TF, SLAM health, depth-on-colour overlays
  tools/run.sh map   RUN_DIR [--words a,b] [--max-range 5] [--truth truth.csv] [--no-ocr] [--no-video]

truth.csv columns: name,label,forward,left   (metres from the robot's start mark)
Output: RUN_DIR/check or RUN_DIR/out
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import rclpy
import rosbag2_py
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from rosidl_runtime_py.utilities import get_message
from tf2_ros import Buffer

RGB, DEPTH = '/oak/rgb/image_raw', '/oak/stereo/image_raw'
RGBI, DEPTHI = '/oak/rgb/camera_info', '/oak/stereo/camera_info'
BASE = 'base_footprint'
FLOOR = 0.10                 # m above the floor: anything lower is not part of an object
# m: a plant is lower than PLANT_TOP, stands on the floor or a desk (its lower edge is below PLANT_BOTTOM) and is not a thin strip
PLANT_TOP, PLANT_BOTTOM, PLANT_WIDTH = 2.2, 0.9, 0.15
WORDS = 'bench,garbage bin,desk,potted tree,signboard,person,chair,stool,computer monitor,door,cabinet'
bridge = CvBridge()


def ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def read(bag, topics):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='sqlite3'), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    present = [t for t in topics if t in types]
    if not present:                          # an empty filter would return every topic
        return
    r.set_filter(rosbag2_py.StorageFilter(topics=present))
    while r.has_next():
        name, data, t = r.read_next()
        yield name, deserialize_message(data, get_message(types[name])), t


OAK_MOUNT = None             # (pitch rad, z m): replaces base_link -> oak pitch/height, for recordings made with a wrong URDF


def load_tf(bag):
    buf = Buffer(cache_time=Duration(seconds=36000))
    for name, msg, _ in read(bag, ['/tf', '/tf_static']):
        for tr in msg.transforms:
            if OAK_MOUNT and tr.child_frame_id == 'oak':
                q = tr.transform.rotation
                q.x, q.y, q.z, q.w = 0.0, math.sin(OAK_MOUNT[0] / 2), 0.0, math.cos(OAK_MOUNT[0] / 2)
                tr.transform.translation.z = OAK_MOUNT[1]
            (buf.set_transform_static if name == '/tf_static' else buf.set_transform)(tr, 'bag')
    return buf


def lookup(buf, target, source, stamp):
    """4x4 transform at exactly this stamp (interpolated), or None. Never falls back to the newest one."""
    try:
        tr = buf.lookup_transform_core(target, source, Time.from_msg(stamp) if stamp else Time()).transform
    except Exception:
        return None
    x, y, z, w = tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                 [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                 [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]]
    T[:3, 3] = [tr.translation.x, tr.translation.y, tr.translation.z]
    return T


def yaw_of(T):
    return math.atan2(T[1, 0], T[0, 0])


class Geometry:
    """Undistorts colour into the depth camera model and puts both on the colour pixel grid."""

    def __init__(self, ci, di):
        sx, sy = ci.width / di.width, ci.height / di.height
        self.size = (ci.width, ci.height)
        self.K = np.array(di.k, float).reshape(3, 3)
        self.K[0] *= sx
        self.K[1] *= sy
        self.K[0, 2] += (sx - 1) / 2         # pixel centres
        self.K[1, 2] += (sy - 1) / 2
        self.maps = cv2.initUndistortRectifyMap(np.array(ci.k, float).reshape(3, 3), np.array(ci.d, float), None,
                                                self.K, self.size, cv2.CV_16SC2)
        v, u = np.mgrid[0:ci.height, 0:ci.width].astype(np.float32)
        self.rx = (u - self.K[0, 2]) / self.K[0, 0]
        self.ry = (v - self.K[1, 2]) / self.K[1, 1]

    def rgb(self, msg):
        return cv2.remap(bridge.imgmsg_to_cv2(msg, 'rgb8'), *self.maps, cv2.INTER_LINEAR)

    def depth(self, msg):
        d = bridge.imgmsg_to_cv2(msg, 'passthrough')
        d = d.astype(np.float32) * (0.001 if msg.encoding in ('16UC1', 'mono16') else 1.0)
        d[~np.isfinite(d) | (d <= 0)] = np.nan              # 0 = no measurement, not an object at 0 m
        return cv2.resize(d, self.size, interpolation=cv2.INTER_NEAREST)


def pairs(bag, step):
    """(colour, depth) with stamps within 50 ms, at most one pair per `step` seconds."""
    last, rgbs, deps = -1e18, [], []
    for name, msg, _ in read(bag, [RGB, DEPTH]):
        (rgbs if name == RGB else deps).append(msg)
        best = min(((abs(ns(a.header.stamp) - ns(b.header.stamp)), i, j)
                    for i, a in enumerate(rgbs) for j, b in enumerate(deps)), default=None)
        if best and best[0] <= 50e6:
            a, b = rgbs[best[1]], deps[best[2]]
            rgbs, deps = rgbs[best[1] + 1:], deps[best[2] + 1:]
            if ns(a.header.stamp) - last >= step * 1e9 - 20e6:
                last = ns(a.header.stamp)
                yield a, b
        rgbs, deps = rgbs[-10:], deps[-10:]


def infos(bag):
    out = {}
    for name, msg, _ in read(bag, [RGBI, DEPTHI]):
        out[name] = msg
        if len(out) == 2:
            return out[RGBI], out[DEPTHI]
    sys.exit(f'camera_info missing, found only {list(out)}')


def check(run):
    bag, out = os.path.join(run, 'bag'), os.path.join(run, 'check')
    os.makedirs(out, exist_ok=True)
    watch = [RGB, DEPTH, '/unilidar/cloud', '/aft_mapped_to_init', '/odometry/filtered',
             '/wheel_odom', '/lidar_slam/ok', '/map', '/cmd_vel_teleop']
    stamps, lag, ok, odom, enc = {}, {}, [], {}, {}
    for name, msg, t in read(bag, watch):
        stamps.setdefault(name, []).append(t)
        if hasattr(msg, 'header'):
            lag.setdefault(name, []).append((t - ns(msg.header.stamp)) / 1e9)
        if name in (RGB, DEPTH):
            enc[name] = (f'{msg.width}x{msg.height} {msg.encoding}', msg.header.frame_id)
        if name == '/lidar_slam/ok':
            ok.append(msg.data)
        if name in ('/odometry/filtered', '/wheel_odom'):
            p = msg.pose.pose.position
            odom.setdefault(name, []).append((p.x, p.y))
    for n in watch:
        s = stamps.get(n, [])
        if len(s) < 2:
            print(f'{n:32s} {len(s)} messages')
            continue
        g = np.diff(s) / 1e9
        delay = f'  delay median {np.median(lag[n]):.3f} s, last {lag[n][-1]:.3f} s' if n in lag else ''
        print(f'{n:32s} {len(s):6d} msgs {len(g) / max(sum(g), 1e-9):7.2f} Hz  largest gap {max(g):.2f} s{delay}')
    for k, v in enc.items():
        print(k, *v)
    print(f'SLAM ok: {sum(ok)} of {len(ok)}')
    for k, v in odom.items():
        print(f'{k}: start {v[0][0]:+.2f} {v[0][1]:+.2f}  end {v[-1][0]:+.2f} {v[-1][1]:+.2f}  straight-line {math.dist(v[0], v[-1]):.2f} m')
    ci, di = infos(bag)
    for n, i in (('colour', ci), ('depth', di)):
        print(f'{n} K', [round(v, 1) for v in (i.k[0], i.k[4], i.k[2], i.k[5])], i.distortion_model, [round(v, 3) for v in i.d])
    buf, geo = load_tf(bag), Geometry(ci, di)
    n = good = k = 0
    valid, first, last, dmed = [], None, None, []      # dmed: a few depth images from the start of the run
    for a, b in pairs(bag, 0.5):
        n += 1
        if lookup(buf, 'map', a.header.frame_id, a.header.stamp) is not None:
            good += 1
            last = lookup(buf, 'map', BASE, a.header.stamp)
            first = last if first is None else first
        d = geo.depth(b)
        valid.append(np.isfinite(d).mean())
        if len(dmed) < 20 and n % 3 == 1:
            dmed.append(d[::4, ::4])
        if n % 20 == 1 and k < 6:                           # depth edges on colour: judge the alignment at the borders
            im = geo.rgb(a)[:, :, ::-1].copy()
            f = (np.nan_to_num(np.clip(d, 0, 6), nan=0) * 42).astype(np.uint8)
            edge = cv2.dilate(cv2.Canny(f, 30, 90), np.ones((2, 2), np.uint8))
            im[edge > 0] = (0, 0, 255)
            cv2.imwrite(f'{out}/overlay_{k}.jpg', np.hstack([im, cv2.applyColorMap(f, cv2.COLORMAP_JET)]))
            k += 1
    print(f'colour+depth pairs {n}, with a map position {good}; depth valid on {100 * np.mean(valid) if valid else 0:.0f} % of pixels')
    if first is not None:
        for w, T in (('start', first), ('end', last)):
            print(f'{w} pose in map: x {T[0, 3]:+.3f}  y {T[1, 3]:+.3f}  yaw {math.degrees(yaw_of(T)):+.1f} deg')
        Tc = lookup(buf, BASE, enc[RGB][1], None)
        print(f'camera {Tc[2, 3]:.2f} m above the floor, tilted up {math.degrees(math.asin(Tc[2, 2])):+.1f} deg')
        if dmed:
            d = np.nanmedian(np.array(dmed), 0)
            P = np.stack([geo.rx[::4, ::4] * d, geo.ry[::4, ::4] * d, d], -1).reshape(-1, 3) @ Tc[:3, :3].T + Tc[:3, 3]
            row = []
            for x in (1.75, 2.5, 3.25):
                k = (abs(P[:, 0] - x) < 0.12) & (abs(P[:, 1]) < 0.5) & (P[:, 2] < 0.35)
                if k.sum() > 30:
                    row.append((x, float(np.median(P[k, 2]))))
            print('floor height seen by the camera: ' + ', '.join(f'{100 * z:+.1f} cm at {x} m' for x, z in row))
            if any(abs(z) > 0.04 for _, z in row):
                print('WARNING: the floor should be 0 (+-4 cm): camera tilt/height in the URDF is wrong, or something stands there')
    print('overlays in', out)


def not_a_plant(name, x1, y1, x2, y2, z, T, K):
    """True for a 'potted plant' that cannot be one: garland or tinsel on pillars, walls and ceilings (T: camera -> map)."""
    if name != 'potted plant':
        return False
    def height(v):                                          # m above the floor, box centre column
        return (T @ np.array([((x1 + x2) / 2 - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, 1.0]))[2]
    return (y1 <= 2                                         # cut off at the top of the picture: its height is unknown
            or height(y1) > PLANT_TOP or height(y2) > PLANT_BOTTOM or (x2 - x1) * z / K[0, 0] < PLANT_WIDTH)


def load_detector(words, ocr):
    from ultralytics import YOLOWorld
    here = os.path.expanduser('~/semantic_ws/models')
    os.chdir(here)
    model = YOLOWorld(os.path.join(here, 'yolov8l-worldv2.pt'))
    model.set_classes(words)
    reader = None
    if ocr:
        import easyocr
        reader = easyocr.Reader(['en'], verbose=False)

    def detect(bgr, conf):
        r = model.predict(bgr, conf=conf, agnostic_nms=True, verbose=False)[0]      # one label per box
        return [(words[int(b.cls[0])], float(b.conf[0]), [int(v) for v in b.xyxy[0]]) for b in r.boxes], r.plot()
    return detect, reader


def build(run, words, max_range=5.0, conf=0.20, ocr=True, truth=None, detector=None, rate=1.0, video=True, cross=0.4,
          person_radius=0.0):
    from geometry_msgs.msg import PointStamped
    from semantic_mapper.detection_node import EXTENT, LABEL, LONG, DetectionNode, box_depth
    from semantic_mapper.object_map_node import ObjectMapNode
    from std_msgs.msg import Header
    from vision_msgs.msg import Detection3DArray
    run = os.path.abspath(run)
    bag, out = os.path.join(run, 'bag'), os.path.join(run, 'out')
    os.makedirs(out, exist_ok=True)
    detect, reader = detector or load_detector(words, ocr)
    buf, geo = load_tf(bag), Geometry(*infos(bag))
    # person_radius 0: keep furniture next to people (someone sitting on a chair must not delete the chair).
    # A person's own box given a second label is already removed by the one-label-per-box rule in the detector.
    rclpy.init(args=['--ros-args', '-p', f'cross_label_dist:={float(cross)}', '-p', f'person_radius:={float(person_radius)}'])
    maps = {m: ObjectMapNode() for m in ('box', 'centroid')}
    for m, node in maps.items():
        node.save_path = f'{out}/map_{m}.json'
    history = []                                            # object map after every image, for the combined video
    path, vid, start, n, skipped, t0 = [], None, None, 0, 0, time.time()
    log = open(f'{out}/detections.csv', 'w')
    log.write('t,label,conf,range,box_x,box_y,box_z,cen_x,cen_y,cen_z,text\n')
    for a, b in pairs(bag, 1.0 / rate):
        stamp, cam = a.header.stamp, a.header.frame_id
        T, Tb, Tc = lookup(buf, 'map', cam, stamp), lookup(buf, 'map', BASE, stamp), lookup(buf, BASE, cam, stamp)
        if T is None or Tb is None or Tc is None:
            skipped += 1
            continue
        start = Tb if start is None else start
        path.append((Tb[0, 3], Tb[1, 3]))
        n += 1
        rgb, depth = geo.rgb(a), geo.depth(b)
        height = (Tc[2, 0] * geo.rx + Tc[2, 1] * geo.ry + Tc[2, 2]) * depth + Tc[2, 3]
        depth[~(height > FLOOR)] = np.nan                   # floor removed by real height, for any camera height or tilt
        found, plot = detect(np.ascontiguousarray(rgb[:, :, ::-1]), conf)
        head = Header(frame_id='map', stamp=stamp)
        arr = {m: Detection3DArray(header=head) for m in maps}
        for word, c, (x1, y1, x2, y2) in found:
            name = LABEL.get(word, word)
            z = box_depth(depth, x1, y1, x2, y2)
            if z is None or not_a_plant(name, x1, y1, x2, y2, z, T, geo.K):
                continue
            K = geo.K
            pb = np.array([((x1 + x2) / 2 - K[0, 2]) * z / K[0, 0], ((y1 + y2) / 2 - K[1, 2]) * z / K[1, 1], z, 1.0])
            rng = float(np.linalg.norm(pb[:3]))
            if rng > max_range:
                continue
            dx, dy = int((x2 - x1) * .1), int((y2 - y1) * .1)
            win = (slice(y1 + dy, y2 - dy), slice(x1 + dx, x2 - dx))
            keep = (depth[win] >= z - 0.1) & (depth[win] <= z + EXTENT.get(name, 0.6))
            pc = None
            if keep.sum() >= 10 and not (name in LONG and (x1 <= 2 or x2 >= geo.size[0] - 3)):
                zz = depth[win][keep]
                pc = np.array([np.median(geo.rx[win][keep] * zz), np.median(geo.ry[win][keep] * zz), np.median(zz), 1.0])
            text = DetectionNode.read_sign(SimpleNamespace(ocr=reader), rgb, x1, y1, x2, y2) if name == 'sign' and reader else ''
            row = []
            for m, p in (('box', pb), ('centroid', pc)):
                if p is None:
                    row += ['', '', '']
                    continue
                q = T @ p
                row += [f'{v:.3f}' for v in q[:3]]
                pt = PointStamped()
                pt.point.x, pt.point.y, pt.point.z = (float(v) for v in q[:3])
                arr[m].detections.append(DetectionNode.make_det(
                    head, name, c, text, pt, float((x2 - x1) * z / K[0, 0]), float((y2 - y1) * z / K[1, 1])))
            log.write(f'{ns(stamp) / 1e9:.3f},{name},{c:.2f},{rng:.2f},{",".join(row)},{text}\n')
        for m, node in maps.items():
            node.det_cb(arr[m])
        cen = maps['centroid']
        history.append((ns(stamp), [(float(o['pos'][0]), float(o['pos'][1]), cen.text_of(o) or cen.label_of(o),
                                     cen.is_confirmed(o), o['n']) for o in cen.objects]))
        if vid is None:
            vid = cv2.VideoWriter(f'{out}/annotated.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 4.0, (plot.shape[1], plot.shape[0]))
        vid.write(plot)
    log.close()
    if vid is not None:
        vid.release()
    for node in maps.values():
        node.save_map()
        node.destroy_node()
    rclpy.shutdown()
    print(f'{n} images used, {skipped} skipped (no position at that time), {time.time() - t0:.0f} s')
    if start is None:
        sys.exit('no image had a map position')
    with open(f'{out}/map_centroid.json') as f:
        objs = json.load(f)['objects']
    c, s = math.cos(yaw_of(start)), math.sin(yaw_of(start))
    for o in objs:                                          # map frame -> metres forward/left of the start mark
        dx, dy = o['x'] - start[0, 3], o['y'] - start[1, 3]
        o['forward'], o['left'] = c * dx + s * dy, -s * dx + c * dy
    good = [o for o in objs if o['confirmed']]
    print(f'{len(good)} confirmed objects, {len(objs) - len(good)} candidates')
    for o in good:
        print(f'  {o["label"]:13s} forward {o["forward"]:+6.2f}  left {o["left"]:+6.2f}  seen {o["sightings"]}x  {o["text"]}')
    tr = []
    if truth:
        with open(truth) as f:
            tr = [dict(r, forward=float(r['forward']), left=float(r['left'])) for r in csv.DictReader(f)]
        score(good, tr)
    draw(bag, out, path, good, start, tr)
    if video:
        from combined_video import render
        render(bag, out, geo, buf, detect, conf, history, start, max_range)
    print('results in', out)
    return good


def score(objs, tr, limit=1.5):
    used, hit = set(), {}
    for d, i, j in sorted((math.hypot(o['forward'] - t['forward'], o['left'] - t['left']), i, j)
                          for i, o in enumerate(objs) for j, t in enumerate(tr) if o['label'] == t['label']):
        if d <= limit and i not in used and j not in hit:
            used.add(i)
            hit[j] = d
    for j, t in enumerate(tr):
        print(f'  {t["name"]:18s} {t["label"]:13s} ' + (f'found, {hit[j]:.2f} m off' if j in hit else 'MISSED'))
    print(f'recall {len(hit)}/{len(tr)}, precision {len(used)}/{len(objs)}'
          + (f', mean error {np.mean(list(hit.values())):.2f} m' if hit else ''))


def draw(bag, out, path, objs, start, tr):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    grid = None
    for _, msg, _ in read(bag, ['/map']):
        grid = msg
    fig, ax = plt.subplots(figsize=(10, 10))
    if grid:
        i, o = grid.info, grid.info.origin.position
        g = np.array(grid.data, np.int16).reshape(i.height, i.width)
        ax.imshow(np.where(g < 0, 200, 255 - g * 2.5), cmap='gray', vmin=0, vmax=255, origin='lower',
                  extent=[o.x, o.x + i.width * i.resolution, o.y, o.y + i.height * i.resolution])
    ax.plot(*zip(*path), color='tab:orange', lw=1.5, label='robot path')
    c, s = math.cos(yaw_of(start)), math.sin(yaw_of(start))
    for k, t in enumerate(tr):
        x = start[0, 3] + c * t['forward'] - s * t['left']
        y = start[1, 3] + s * t['forward'] + c * t['left']
        ax.plot(x, y, 'o', mfc='none', mec='tab:blue', ms=14, label='measured' if k == 0 else None)
    for k, o in enumerate(objs):
        ax.plot(o['x'], o['y'], 'x', color='tab:green', ms=9, mew=2, label='mapped object' if k == 0 else None)
        ax.annotate(o['text'] or o['label'], (o['x'], o['y']), xytext=(6, 6), textcoords='offset points', fontsize=9)
    ax.set_aspect('equal')
    ax.legend()
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    fig.savefig(f'{out}/object_map.png', dpi=130, bbox_inches='tight')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['check', 'map'])
    p.add_argument('run')
    p.add_argument('--words', default=WORDS)
    p.add_argument('--max-range', type=float, default=5.0)
    p.add_argument('--conf', type=float, default=0.20)
    p.add_argument('--truth')
    p.add_argument('--no-ocr', action='store_true')
    p.add_argument('--cross-dist', type=float, default=0.4, help='two different labels closer than this (m) are one object')
    p.add_argument('--oak-mount', help='PITCH_RAD,Z_M of the camera on base_link; only for recordings made before 2026-12-31 11:15: -0.008,0.018')
    p.add_argument('--person-radius', type=float, default=0.0, help='remove objects this close (m) to a place where people were seen; 0 = keep them')
    p.add_argument('--no-video', action='store_true', help='skip combined.mp4')
    a = p.parse_args()
    if a.oak_mount:
        OAK_MOUNT = tuple(float(v) for v in a.oak_mount.split(','))
    if a.cmd == 'check':
        check(os.path.abspath(a.run))
    else:
        build(a.run, a.words.split(','), a.max_range, a.conf, not a.no_ocr, os.path.abspath(a.truth) if a.truth else None,
              video=not a.no_video, cross=a.cross_dist, person_radius=a.person_radius)
