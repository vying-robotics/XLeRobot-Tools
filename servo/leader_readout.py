"""Read one SO-101 leader arm the way teleop does (degrees, gripper 0-100) and report each joint's range

Move every joint through its full range while it runs, useful after calibration or to spot a joint that clips
    python3 leader_readout.py left               # 30 s, calibration id xlerobot_leader_left
    python3 leader_readout.py right --seconds 60 --id my_leader_right
"""

import argparse
import time

import lerobot.teleoperators.so_leader  # noqa: F401  (registers so101_leader)
from _ports import ARM_JOINTS, LEADER_PORTS
from lerobot.teleoperators import make_teleoperator_from_config
from lerobot.teleoperators.config import TeleoperatorConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("side", choices=["left", "right"])
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--id", default=None, help="calibration id (default xlerobot_leader_<side>)")
    args = parser.parse_args()

    config_class = TeleoperatorConfig.get_choice_class("so101_leader")
    config = config_class(port=LEADER_PORTS[args.side], id=args.id or f"xlerobot_leader_{args.side}", use_degrees=True)
    leader = make_teleoperator_from_config(config)
    leader.connect(calibrate=False)

    low = {joint: float("inf") for joint in ARM_JOINTS}
    high = {joint: float("-inf") for joint in ARM_JOINTS}
    print("READY: move every joint through its range", flush=True)
    start = time.time()
    step = 0
    try:
        while time.time() - start < args.seconds:
            action = leader.get_action()
            values = {joint: float(action[f"{joint}.pos"]) for joint in ARM_JOINTS}
            for joint, value in values.items():
                low[joint] = min(low[joint], value)
                high[joint] = max(high[joint], value)
            if step % 3 == 0:
                row = "  ".join(f"{joint[:8]} {value:6.1f}" for joint, value in values.items())
                print(f"t {time.time() - start:4.1f}  {row}", flush=True)
            step += 1
            time.sleep(0.1)
    finally:
        for joint in ARM_JOINTS:
            print(f"RANGE {joint:13s} {low[joint]:7.1f} .. {high[joint]:7.1f}", flush=True)
        leader.disconnect()


if __name__ == "__main__":
    main()
