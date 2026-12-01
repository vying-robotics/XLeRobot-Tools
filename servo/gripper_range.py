"""Measure both follower grippers' closed and open readings (0-100) by hand, with torque off

Squeeze both grippers closed for a few seconds, then open them fully.
Script logs positions and the running min/max.
    python3 gripper_range.py                # 60 s, calibration id xlerobot
    python3 gripper_range.py --seconds 30 --id my_robot
"""

import argparse
import time

from _ports import ROBOT_PORT1, ROBOT_PORT2
from lerobot.robots import make_robot_from_config
from lerobot.robots.config import RobotConfig
from lerobot.utils.import_utils import register_third_party_plugins


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--id", default="xlerobot", help="robot calibration id")
    args = parser.parse_args()

    register_third_party_plugins()
    config_class = RobotConfig.get_choice_class("xlerobot_2wheels")
    robot = make_robot_from_config(
        config_class(id=args.id, port1=ROBOT_PORT1, port2=ROBOT_PORT2, use_head=False, use_degrees=True)
    )
    robot.connect(calibrate=False)
    robot.bus1.disable_torque()
    robot.bus2.disable_torque()
    grippers = {"left_arm_gripper": robot.bus1, "right_arm_gripper": robot.bus2}
    low = {name: float("inf") for name in grippers}
    high = {name: float("-inf") for name in grippers}

    print("READY: torque off. Squeeze both grippers closed ~5 s, then open fully ~5 s", flush=True)
    start = time.time()
    try:
        while time.time() - start < args.seconds:
            values = {name: bus.read("Present_Position", name) for name, bus in grippers.items()}
            for name, value in values.items():
                low[name] = min(low[name], value)
                high[name] = max(high[name], value)
            left, right = values["left_arm_gripper"], values["right_arm_gripper"]
            print(f"t {time.time() - start:4.1f}s  left {left:5.1f}  right {right:5.1f}", flush=True)
            time.sleep(0.5)
    finally:
        for name in grippers:
            print(f"RESULT {name}: closed (min) {low[name]:.1f}  open (max) {high[name]:.1f}", flush=True)
        robot.disconnect()


if __name__ == "__main__":
    main()
