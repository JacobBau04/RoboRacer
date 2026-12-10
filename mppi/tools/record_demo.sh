#!/bin/bash
# Record a real-car mppi_node_demo run to ~/ros2_bags/mppi_demo_<date-time>[_note]/ (kept, mcap).
# Start it in its own terminal after bringup + particle filter, before the demo launch; Ctrl+C to stop.
#   ~/project_ws/src/RoboRacer_project/mppi/tools/record_demo.sh box_bottom_straight
# Also saves copies of the demo node, launch file and raceline that ran, for later analysis.
source /opt/ros/jazzy/setup.bash
[ -f ~/f1tenth_ws/install/setup.bash ] && source ~/f1tenth_ws/install/setup.bash
P=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)          # src/RoboRacer_project
NAME=mppi_demo_$(date +%Y-%m-%d_%H-%M-%S)${1:+_$1}
OUT=~/ros2_bags/$NAME
mkdir -p ~/ros2_bags "$OUT.files"
cp "$P/mppi/scripts/mppi_node_demo.py" "$P/mppi/launch/real_levine_demo_launch.py" \
   "$P/mppi_bringup/waypoints/levine_2nd_real.csv" "$OUT.files/"
TOPICS=(
  /pf/pose/odom /drive /ackermann_cmd /odom /sensors/core /sensors/imu/raw /joy
  /scan /tf /tf_static /map
  /opponent/detection_odom /opponent/detection_debug /opponent/detection_markers
  /opponent/odom /opponent/predicted_path /opponent/debug
  /mppi/selected_path /mppi/wall_distances
  /rosout
)
echo "[record_demo] recording to $OUT (Ctrl+C to stop)"
exec ros2 bag record -s mcap -o "$OUT" "${TOPICS[@]}"
