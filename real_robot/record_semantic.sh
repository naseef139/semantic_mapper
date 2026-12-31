#!/bin/bash
# record_semantic.sh [name]: robot motion + SLAM + OAK colour/depth.
# Checks sensors and SLAM first (tools/preflight.py) and refuses to record if something is wrong; SKIP_CHECK=1 skips that.
# Start it after the SLAM launch and the camera; Ctrl+C this FIRST and wait for it to exit.
# NEVER 'ros2 bag play' this bag on the robot: it contains drive commands. tools/bag_semantic.py reads the file directly.
# ROBOT_WS: the robot's ROS workspace; WHEEL_ODOM: its wheel odometry topic.
ROBOT_WS="${ROBOT_WS:-$HOME/robot_ws}"; WHEEL_ODOM="${WHEEL_ODOM:-/wheel_odom}"
source /opt/ros/humble/setup.bash
source "$ROBOT_WS/install/setup.bash"
source "$HOME/point_lio_ws/install/setup.bash"
if [ -z "$SKIP_CHECK" ] && ! python3 "$(dirname "$(readlink -f "$0")")/preflight.py"; then
  echo "[record_semantic] not recording."
  exit 1
fi
out="$HOME/semantic_ws/runs/${1:-run}_$(date +%m%d_%H%M%S)"
mkdir -p "$out"
echo "[record_semantic] recording to $out/bag  (Ctrl+C to stop)"
exec ros2 bag record -s sqlite3 --max-cache-size 500000000 -o "$out/bag" \
  /oak/rgb/image_raw /oak/rgb/camera_info /oak/stereo/image_raw /oak/stereo/camera_info \
  /tf /tf_static /joint_states /cmd_vel /cmd_vel_teleop /e_stop \
  "$WHEEL_ODOM" /lidar_odom/pose /lidar_odom/ok /lidar_odom/path \
  /lidar_slam/ok /lidar_slam/status /lidar_slam/stop_lock \
  /odometry/filtered /aft_mapped_to_init /unilidar/imu /unilidar/cloud /map /lidar_map/path /rosout
