"""Serial ports of XLeRobot buses, shared by the servo scripts

Set them once in environment (same names `lerobot-record` wrappers commonly use), e.g. with udev names:
    export ROBOT_PORT1=/dev/xlerobot_left ROBOT_PORT2=/dev/xlerobot_right
    export LEADER_LEFT=/dev/leader_left LEADER_RIGHT=/dev/leader_right
"""

import os

ROBOT_PORT1 = os.environ.get("ROBOT_PORT1", "/dev/ttyACM0")  # bus 1: left arm (+ head)
ROBOT_PORT2 = os.environ.get("ROBOT_PORT2", "/dev/ttyACM1")  # bus 2: right arm + wheels
LEADER_LEFT = os.environ.get("LEADER_LEFT", "/dev/ttyACM2")
LEADER_RIGHT = os.environ.get("LEADER_RIGHT", "/dev/ttyACM3")

FOLLOWER_PORTS = {"left": ROBOT_PORT1, "right": ROBOT_PORT2}
LEADER_PORTS = {"left": LEADER_LEFT, "right": LEADER_RIGHT}

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
