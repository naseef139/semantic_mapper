#!/bin/bash
# Runs ON THE CAMERA COMPUTER: OAK camera only (RGB + aligned depth). Ctrl+C to stop.
# CAMERA_SERVICE: the robot's own camera service; ROBOT_WS: its ROS workspace; OAK_PKG: the package with oak_camera.launch.py.
CAMERA_SERVICE="${CAMERA_SERVICE:-robot-oak.service}"; ROBOT_WS="${ROBOT_WS:-$HOME/robot_ws}"; OAK_PKG="${OAK_PKG:-robot_oak}"
if systemctl is-active --quiet "$CAMERA_SERVICE"; then
  echo "$CAMERA_SERVICE is running and owns the camera; stop it first."
  exit 1
fi
source /opt/ros/humble/setup.bash
source "$ROBOT_WS/install/setup.bash"
export ROS_DOMAIN_ID=42
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$HOME/cyclonedds_robot.xml
exec ros2 launch "$OAK_PKG" oak_camera.launch.py params_file:=$HOME/semantic_test/oak_rgbd.yaml
