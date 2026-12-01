#!/bin/bash
# Map a recorded run with one slam_toolbox parameter variant, in an isolated ROS domain, and save map
#   BAG=~/bags/run1 ./run_variant.sh fast_loop      # uses $WORK/fast_loop.params.yaml -> $WORK/fast_loop_map.pgm/.yaml
#
# Settings:
#   - BAG (required)
#   - WORK (default ~/slam_tuning)
#   - SCAN (default /scan_filtered)
#   - RATE (bag speed, default 1.5)
#
# Bag needs the scan, /tf and /tf_static, its map -> odom is dropped (tf_relay.py) so SLAM provides it
set -u
NAME=${1:?usage: run_variant.sh NAME}
BAG=${BAG:?set BAG=<ros2 bag folder>}
WORK=${WORK:-~/slam_tuning}
SCAN=${SCAN:-/scan_filtered}
HERE=$(cd "$(dirname "$0")" && pwd)
BG="python3 $HERE/../nav/bg_launch.py"   # background processes that still stop on SIGINT

export ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST   # keep away from live robot
source /opt/ros/jazzy/setup.bash

(setsid nohup $BG python3 "$HERE/tf_relay.py" > "$WORK/$NAME.relay.log" 2>&1 &)
(setsid nohup $BG ros2 launch slam_toolbox online_async_launch.py \
    slam_params_file:="$WORK/$NAME.params.yaml" use_sim_time:=true > "$WORK/$NAME.slam.log" 2>&1 &)
sleep 8

ros2 bag play "$BAG" --clock --rate "${RATE:-1.5}" --topics "$SCAN" /tf /tf_static \
    --remap /tf:=/tf_bag /tf_static:=/tf_static_bag > "$WORK/$NAME.play.log" 2>&1
sleep 5
ros2 run nav2_map_server map_saver_cli -f "$WORK/${NAME}_map" \
    --ros-args -p save_map_timeout:=20.0 -p use_sim_time:=true > "$WORK/$NAME.save.log" 2>&1

for pattern in "online_async_launch" "tf_relay.py"; do
    PIDS=$(pgrep -f "$pattern" | grep -v "^$$\$")
    [ -n "$PIDS" ] && kill -INT $PIDS
done
sleep 5
echo "$NAME: $(grep -c "Map saved" "$WORK/$NAME.save.log") map(s) saved; slam errors: $(grep -ciE "error|dropping" "$WORK/$NAME.slam.log")"
