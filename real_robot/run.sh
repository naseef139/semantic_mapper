#!/bin/bash
# Offline tool wrapper: isolated Python, own ROS domain on localhost, so nothing here can reach the robot.
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=99 ROS_LOCALHOST_ONLY=1
unset CYCLONEDDS_URI
here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
export PYTHONPATH="$(dirname "$here"):$PYTHONPATH"
exec "$HOME/semantic_ws/venv/bin/python" "$here/bag_semantic.py" "$@"
