#!/usr/bin/env python3
"""Shows a recorded drive in RViz2. Publishes ONLY display data (map, lidar, TF, robot model, camera pictures without people,
object map, path): no drive command is read from the recording. Use through rviz_video.sh, which isolates it from the robot.

  rviz_play.py RUN_DIR MASKED_DIR URDF_FILE [speed=1.0] [start s] [length s]
"""
import csv
import glob
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Path
from rclpy.qos import DurabilityPolicy, QoSProfile
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import Header, String
from tf2_msgs.msg import TFMessage
from nav_msgs.msg import OccupancyGrid
from vision_msgs.msg import Detection3DArray

import bag_semantic as B
from semantic_mapper.detection_node import DetectionNode
from semantic_mapper.object_map_node import ObjectMapNode

if os.environ.get('ROS_LOCALHOST_ONLY') != '1' or os.environ.get('ROS_DOMAIN_ID') in (None, '', '0', '42'):
    sys.exit('refusing to run: not isolated from the robot network')
run, masked, urdf = sys.argv[1:4]
speed, first, length = (float(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((4, 1.0), (5, 0.0), (6, 1e9)))
bag = os.path.join(run, 'bag')
rclpy.init(args=['--ros-args', '-p', 'cross_label_dist:=0.1', '-p', 'person_radius:=0.0', '-p', 'use_sim_time:=true'])
node = ObjectMapNode()
node.save_path = '/dev/null'
latch = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
pub = {'clock': node.create_publisher(Clock, '/clock', 10), 'tf': node.create_publisher(TFMessage, '/tf', 100),
       'tf_static': node.create_publisher(TFMessage, '/tf_static', latch), 'map': node.create_publisher(OccupancyGrid, '/map', latch),
       'cloud': node.create_publisher(PointCloud2, '/unilidar/cloud', 10), 'image': node.create_publisher(Image, '/oak/rgb/people_masked', 10),
       'path': node.create_publisher(Path, '/robot_path', latch), 'urdf': node.create_publisher(String, '/robot_description', latch)}
pub['urdf'].publish(String(data=open(urdf).read()))
buf = B.load_tf(bag)

ev = []                                                     # (stamp ns, kind, data)
for name, msg, t in B.read(bag, ['/tf', '/tf_static', '/map', '/unilidar/cloud']):
    ev.append((0 if name == '/tf_static' else t, {'/tf': 'tf', '/tf_static': 'tf_static', '/map': 'map', '/unilidar/cloud': 'cloud'}[name], msg))
pics = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(f'{masked}/*.jpg'))
ev += [(t, 'image', t) for t in pics]
rows = {}
for r in csv.DictReader(open(f'{run}/out/detections.csv')):
    if r['cen_x']:
        near = min(pics, key=lambda p: abs(p - float(r['t']) * 1e9))    # exact picture time: the file has milliseconds only,
        rows.setdefault(near, []).append(r)                             # and rounding changes which sightings are counted
ev += [(t, 'det', v) for t, v in rows.items()]
ev.sort(key=lambda e: e[0])
begin = pics[0] + int(first * 1e9)
end = min(pics[-1], begin + int(length * 1e9)) if length < 1e8 else pics[-1]


def stamp(t):
    return TimeMsg(sec=t // 10**9, nanosec=t % 10**9)


def below_ceiling(msg, top=2.2):
    """Lidar points higher than `top` m are left out: ceiling points would hide the robot when seen from above."""
    T = B.lookup(buf, 'map', msg.header.frame_id, msg.header.stamp)
    if T is None:
        return msg
    d = np.frombuffer(bytes(msg.data), np.uint8).reshape(-1, msg.point_step)
    o = [next(f.offset for f in msg.fields if f.name == c) for c in 'xyz']
    p = np.stack([d[:, i:i + 4].copy().view('<f4')[:, 0] for i in o], 1)
    d = d[p @ T[2, :3] + T[2, 3] < top]
    return PointCloud2(header=msg.header, height=1, width=len(d), fields=msg.fields, is_bigendian=msg.is_bigendian,
                       point_step=msg.point_step, row_step=msg.point_step * len(d), data=d.tobytes(), is_dense=msg.is_dense)


path = Path(header=Header(frame_id='map'))
print('ready', len(ev), 'messages', flush=True)
time.sleep(float(os.environ.get('WAIT', '6')))              # RViz finds the topics and loads the robot model
wall, last_clock = None, 0
for t, kind, data in ev:
    if t > end:
        break
    if t >= begin:
        wall = time.time() if wall is None else wall
        while True:
            now = begin + int((time.time() - wall) * speed * 1e9)
            if now - last_clock > 10**7:
                pub['clock'].publish(Clock(clock=stamp(min(now, t))))
                last_clock = now
            if now >= t:
                break
            rclpy.spin_once(node, timeout_sec=0.002)
    elif kind in ('cloud', 'image'):
        continue
    if kind == 'image':
        im = cv2.imread(f'{masked}/{data}.jpg')
        im = cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA)
        pub['image'].publish(Image(header=Header(stamp=stamp(t), frame_id='oak_rgb_camera_optical_frame'), height=540, width=960,
                                   encoding='bgr8', step=2880, data=im.tobytes()))
        T = B.lookup(buf, 'map', B.BASE, stamp(t))
        if T is not None:
            p = PoseStamped(header=path.header)
            p.pose.position.x, p.pose.position.y, p.pose.position.z = float(T[0, 3]), float(T[1, 3]), 0.05
            path.poses.append(p)
            pub['path'].publish(path)
    elif kind == 'det':
        head = Header(frame_id='map', stamp=stamp(t))
        arr = Detection3DArray(header=head)
        for r in data:
            pt = PointStamped()
            pt.point.x, pt.point.y, pt.point.z = float(r['cen_x']), float(r['cen_y']), float(r['cen_z'])
            arr.detections.append(DetectionNode.make_det(head, r['label'], float(r['conf']), r['text'], pt, 0.3, 0.3))
        node.det_cb(arr)
        node.publish_markers()
    else:
        pub[kind].publish(below_ceiling(data) if kind == 'cloud' else data)
print('finished; confirmed objects', sum(node.is_confirmed(o) for o in node.objects), 'late by %.1f s' % (time.time() - wall - (end - begin) / 1e9 / speed), flush=True)
