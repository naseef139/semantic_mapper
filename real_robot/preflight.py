#!/usr/bin/env python3
"""Checks camera, lidar and SLAM before a recording (robot standing still). Only listens. Exit code 1 = do not record."""
import math
import sys
import time

import rclpy
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, PointCloud2
from std_msgs.msg import Bool

SECONDS = 5.0
rclpy.init()
node = rclpy.create_node('semantic_preflight')
got = {}


def sub(kind, topic, qos=qos_profile_sensor_data):
    node.create_subscription(kind, topic, lambda m: got.setdefault(topic, []).append(m), qos)


for topic in ('/oak/rgb/camera_info', '/oak/stereo/camera_info'):
    sub(CameraInfo, topic)
sub(PointCloud2, '/unilidar/cloud')
sub(Bool, '/lidar_slam/ok')
sub(Odometry, '/lidar_odom/pose')
sub(Odometry, '/wheel_odom')
sub(OccupancyGrid, '/map', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
end = time.time() + 8                                        # discovery
while time.time() < end and not all(t in got for t in ('/oak/stereo/camera_info', '/unilidar/cloud', '/lidar_slam/ok', '/map')):
    rclpy.spin_once(node, timeout_sec=0.1)
grid = got.get('/map')
got.clear()
start = time.time()
while time.time() - start < SECONDS:
    rclpy.spin_once(node, timeout_sec=0.05)

bad = []
for topic, least in (('/oak/rgb/camera_info', 8), ('/oak/stereo/camera_info', 8), ('/unilidar/cloud', 8), ('/lidar_odom/pose', 8)):
    rate = len(got.get(topic, [])) / SECONDS
    print(f'  {topic:28s} {rate:5.1f} Hz')
    if rate < least:
        bad.append(f'{topic} too slow or missing')
if not (grid or got.get('/map')):
    bad.append('no /map yet (use_mapping:=True?)')
ok = got.get('/lidar_slam/ok')
if not ok or not all(m.data for m in ok):
    bad.append('SLAM health is not OK: restart the SLAM launch')


def spread(topic):
    p = [m.pose.pose.position for m in got.get(topic, [])]
    return max((math.dist((p[0].x, p[0].y), (q.x, q.y)) for q in p), default=0.0) if p else 0.0


slam, wheel = spread('/lidar_odom/pose'), spread('/wheel_odom')
print(f'  moved in {SECONDS:.0f} s: SLAM {100 * slam:.1f} cm, wheels {100 * wheel:.1f} cm')
if wheel > 0.03:
    bad.append('the robot is moving: start the recording while standing still')
elif slam > 0.15:
    bad.append('SLAM drifts while the wheels stand still: restart the SLAM launch')
if bad:
    print('NOT READY:\n  - ' + '\n  - '.join(bad))
    sys.exit(1)
print('READY')
