#!/usr/bin/env bash
# Foxglove bridge serving only the skill runner's cameras (compressed JPEG, ~5 Hz each),
#   its status and the voice agent's text topics (agent/state, heard, reply, step):
#       light enough to screen-share during arm skills without nav stack UI
#
#   ./cam_bridge.sh                 port 8765 (nav stack down)
#   PORT=8766 ./cam_bridge.sh       next to the nav stack's bridge on 8765
#   TOPICS="['/cams/head/image/compressed']" ./cam_bridge.sh   other topics (regex list)
#
# Then Foxglove: ws://<jetson>:<port>, 
#   trials layout (three cameras: xlerobot-ros2/xlerobot_ui/config/),
#   or butler's demo layout (cameras + conversation: xlerobot-butler/butler_bringup/config/foxglove_demo_layout.json)
# ROS sourced first.
ros2 launch foxglove_bridge foxglove_bridge_launch.xml port:="${PORT:-8765}" \
    topic_whitelist:="${TOPICS:-['/cams/.*/image/compressed', '/skills/.*status', '/agent/.*']}"
