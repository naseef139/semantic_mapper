#!/bin/bash
# rviz_video.sh RUN_DIR MASKED_DIR OUT.mp4 [speed] [start s] [length s]
# Records RViz2 while a finished recording is shown. Own virtual screen, own ROS domain, this computer only: nothing reaches the robot.
set -e
run=$(realpath "$1"); masked=$(realpath "$2"); out=$(realpath -m "$3"); speed=${4:-1.0}
here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"; ws="$HOME/semantic_ws"
source /opt/ros/humble/setup.bash; source "${ROBOT_WS:-$HOME/robot_ws}/install/setup.bash"
export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1 DISPLAY=:77 LIBGL_ALWAYS_SOFTWARE=1 QT_X11_NO_MITSHM=1
unset CYCLONEDDS_URI WAYLAND_DISPLAY
export PYTHONPATH="$ws/src/semantic_mapper:$here:$PYTHONPATH"
[ -e /tmp/.X11-unix/X77 ] && { echo 'screen :77 is in use: another recording is running'; exit 1; }
tmp=$(mktemp -d); xacro "${ROBOT_XACRO:-$HOME/robot_ws/src/robot_description/urdf/robot.urdf.xacro}" > "$tmp/full.urdf"
python3 "$here/light_urdf.py" "$tmp/full.urdf" "$tmp"
pids=(); trap 'kill "${pids[@]}" 2>/dev/null; wait 2>/dev/null; rm -rf "$tmp"' EXIT
Xvnc :77 -geometry 1920x1080 -depth 24 -rfbunixpath "$tmp/vnc" -rfbport -1 -SecurityTypes VncAuth > "$tmp/x.log" 2>&1 & pids+=($!)
sleep 2
rviz2 -d "${RVIZ:-$here/semantic.rviz}" --ros-args -p use_sim_time:=true > /tmp/rviz_video.log 2>&1 & pids+=($!)
sleep 6
drag() { xdotool mousemove "$1" "$2" mousedown 1 mousemove "$3" "$4" sleep 0.3 mousemove "$3" "$4" mouseup 1; }
drag 346 540 800 540; sleep 1; drag 400 430 400 560; xdotool mousemove 1900 1075
WAIT=8 "$ws/venv/bin/python" "$here/rviz_play.py" "$run" "$masked" "$tmp/robot.urdf" "$speed" "${5:-0}" "${6:-1e9}" > "$tmp/play.log" 2>&1 & play=$!; pids+=($play)
until grep -q '^ready' "$tmp/play.log" || ! kill -0 $play 2>/dev/null; do sleep 0.5; done
sleep 7
ffmpeg -v error -y -f x11grab -framerate "${GRAB:-15}" -video_size 1920x1080 -draw_mouse 0 -i :77 -vf "setpts=PTS*$speed" -r 15 \
  -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p -movflags +faststart "$out" & rec=$!; pids+=($rec)
wait $play || true
sleep 1; kill -INT $rec; wait $rec || true
grep -v rosbag2 "$tmp/play.log" | tail -5
