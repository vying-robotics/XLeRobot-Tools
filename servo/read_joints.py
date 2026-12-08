#!/usr/bin/env python3
"""Show XLeRobot's arm joint angles live, with torque off, and capture the twin offsets

Connects to robot with LeRobot (xlerobot_2wheels, no head, degrees, udev port names),
    turns arm and wheel torque off so arms can be moved by hand,
    and prints the 12 arm joints (degrees; grippers 0-100)

Hold both arms straight forward (MuJoCo twin's zero pose) and press Enter:
    it prints the `offsets:` line for src/xlerobot_hardware/config/twin_bridge.yaml,
    assuming each joint's sign is +1 (check the directions in the twin)

    source ~/anaconda3/etc/profile.d/conda.sh && conda activate lerobot
    python tools/read_joints.py
    ROBOT_PORT1=/dev/ttyACM0 ROBOT_PORT2=/dev/ttyACM1 python tools/read_joints.py
"""

import math
import os
import select
import sys

from lerobot.robots import make_robot_from_config
from lerobot.robots.config import RobotConfig
from lerobot.utils.import_utils import register_third_party_plugins

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
KEYS = [f"{side}_arm_{m}.pos" for side in ("left", "right") for m in MOTORS]


def main() -> None:
    register_third_party_plugins()
    config = RobotConfig.get_choice_class("xlerobot_2wheels")(
        id="xlerobot",
        port1=os.environ.get("ROBOT_PORT1", "/dev/xlerobot_left"),
        port2=os.environ.get("ROBOT_PORT2", "/dev/xlerobot_right"),
        use_head=False,
        use_degrees=True,
        wheel_radius=0.062,
        wheelbase=0.518,
    )
    
    robot = make_robot_from_config(config)
    robot.connect(calibrate=False)
    robot.bus1.disable_torque()
    robot.bus2.disable_torque()
    
    print("Torque off: move arms by hand. Press Enter with both arms straight forward to capture offsets; "
          "Ctrl+C to quit.\n")
    print("        " + " ".join(f"{m[:11]:>11s}" for m in MOTORS))

    try:
        while True:
            obs = robot.get_observation()
            values = [float(obs[k]) for k in KEYS]
            
            left = " ".join(f"{v:11.1f}" for v in values[:6])
            right = " ".join(f"{v:11.1f}" for v in values[6:])

            sys.stdout.write(f"\rleft  {left}  |  right {right}   ")
            sys.stdout.flush()

            if select.select([sys.stdin], [], [], 0.1)[0]:
                sys.stdin.readline()

                # twin angle = sign * LeRobot angle (rad) + offset; at twin's zero pose with sign +1:
                # offset = -LeRobot angle. Gripper entries are ignored by bridge (uses gripper_closed/open)
                offsets = [0.0 if k.endswith("gripper.pos") else -math.radians(v) for k, v in zip(KEYS, values)]
                
                print("\n\nCaptured. For src/xlerobot_hardware/config/twin_bridge.yaml:")
                print("    offsets: [" + ", ".join(f"{o:.3f}" for o in offsets) + "]")
                print(f"    (grippers now read {values[5]:.0f} / {values[11]:.0f}: close both fully and capture again "
                      "to check that closed reads about 0)\n")
    except KeyboardInterrupt:
        print()
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
