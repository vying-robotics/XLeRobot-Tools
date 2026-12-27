"""Torque off one follower arm's 6 servos, nothing else written (no configure, wheels and other arm untouched)

For an arm left holding in the air after a crash: hold arm, run this, lower it to rest by hand.
    Starting driver or a LeRobot robot instead would run configure(),
    which turns torque off on every servo of both buses at once (arm drops where it is).
Port: follower's udev name (/dev/xlerobot_<arm>) when it exists, else _ports.py's FOLLOWER_PORTS
    (ROBOT_PORT1/2; their ttyACM defaults can be the leaders when those are plugged in).
Prints arm's torque state and raw positions before, then the torque state after.

python3 arm_torque_off.py right            (3 s countdown first: hold arm)
python3 arm_torque_off.py right --now
"""

import argparse
import os
import time

from _ports import ARM_JOINTS, FOLLOWER_PORTS
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus


def follower_port(arm: str) -> str:
    udev = f"/dev/xlerobot_{arm}"
    return udev if os.path.exists(udev) else FOLLOWER_PORTS[arm]


def main():
    parser = argparse.ArgumentParser(description="Torque off one follower arm (hold it first).")
    parser.add_argument("arm", choices=("left", "right"))
    parser.add_argument("--now", action="store_true", help="skip the 3 s countdown")
    args = parser.parse_args()
    port = follower_port(args.arm)
    motors = {joint: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100) for i, joint in enumerate(ARM_JOINTS)}
    bus = FeetechMotorsBus(port=port, motors=motors)
    bus.connect(handshake=False)
    try:
        before = bus.sync_read("Torque_Enable", normalize=False)
        pos = bus.sync_read("Present_Position", normalize=False)
        print(f"{args.arm} arm on {port}: torque {({j: int(v) for j, v in before.items()})}")
        print(f"   raw positions {({j: int(v) for j, v in pos.items()})}")
        if not args.now:
            for k in (3, 2, 1):
                print(f"   torque off in {k} s: hold the arm", flush=True)
                time.sleep(1.0)
        bus.disable_torque(list(ARM_JOINTS))
        after = bus.sync_read("Torque_Enable", normalize=False)
        print(f"{args.arm} arm torque now {({j: int(v) for j, v in after.items()})}: lower it to rest by hand")
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
