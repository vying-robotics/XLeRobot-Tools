#!/bin/bash
# Map a recorded run with one Cartographer configuration, in an isolated ROS domain, and save map
#   BAG=~/bags/run1 ./run_carto.sh c1      # uses $WORK/c1.lua (start from cartographer_2d.lua) -> $WORK/c1.pgm/.yaml
#
# Settings:
#   - BAG (required)
#   - WORK (default ~/slam_tuning)
#   - SCAN (default /scan_filtered)
#   - ODOM (default /odometry/filtered)
#   - IMU (default /imu/data)
#   - RATE (bag speed, default 1.5)
#
# The bag needs those topics, /tf and /tf_static, its map -> odom is dropped (tf_relay.py) so Cartographer provides it
set -u
NAME=${1:?usage: run_carto.sh NAME}
BAG=${BAG:?set BAG=<ros2 bag folder>}
WORK=${WORK:-~/slam_tuning}
SCAN=${SCAN:-/scan_filtered}
ODOM=${ODOM:-/odometry/filtered}
IMU=${IMU:-/imu/data}
HERE=$(cd "$(dirname "$0")" && pwd)
BG="python3 $HERE/../nav/bg_launch.py"   # background processes that still stop on SIGINT

export ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST   # keep away from live robot
source /opt/ros/jazzy/setup.bash

(setsid nohup $BG python3 "$HERE/tf_relay.py" > "$WORK/$NAME.relay.log" 2>&1 &)
(setsid nohup $BG ros2 run cartographer_ros cartographer_node \
    -configuration_directory "$WORK" -configuration_basename "$NAME.lua" \
    --ros-args -p use_sim_time:=true -r scan:="$SCAN" -r odom:="$ODOM" -r imu:="$IMU" > "$WORK/$NAME.carto.log" 2>&1 &)
(setsid nohup $BG ros2 run cartographer_ros cartographer_occupancy_grid_node -resolution 0.05 -publish_period_sec 1.0 \
    --ros-args -p use_sim_time:=true > "$WORK/$NAME.grid.log" 2>&1 &)
sleep 8

ros2 bag play "$BAG" --clock --rate "${RATE:-1.5}" --topics "$SCAN" /tf /tf_static "$ODOM" "$IMU" \
    --remap /tf:=/tf_bag /tf_static:=/tf_static_bag > "$WORK/$NAME.play.log" 2>&1
sleep 8
ros2 run nav2_map_server map_saver_cli -f "$WORK/$NAME" \
    --ros-args -p save_map_timeout:=20.0 -p use_sim_time:=true > "$WORK/$NAME.save.log" 2>&1

for pattern in "cartographer_node" "cartographer_occupancy_grid_node" "tf_relay.py"; do
    PIDS=$(pgrep -f "$pattern" | grep -v "^$$\$")
    [ -n "$PIDS" ] && kill -INT $PIDS
done
sleep 5
echo "$NAME: $(grep -c "Map saved" "$WORK/$NAME.save.log") map(s) saved; carto warnings/errors: $(grep -ciE "error|warn" "$WORK/$NAME.carto.log")"
