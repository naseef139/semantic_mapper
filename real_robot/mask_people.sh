#!/bin/bash
# mask_people.sh RUN_DIR OUT_DIR [pictures per second]: cover people with solid red. Works from files only, separate from the robot.
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=99 ROS_LOCALHOST_ONLY=1
unset CYCLONEDDS_URI
here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
export PYTHONPATH="$HOME/semantic_ws/src/semantic_mapper:$here:$PYTHONPATH"
exec "$HOME/semantic_ws/venv/bin/python" "$here/mask_people.py" "$@"
