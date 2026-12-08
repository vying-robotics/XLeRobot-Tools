#!/usr/bin/env python3
"""Point XLeRobot's head (pan / tilt servos, IDs 7 and 8 on bus 1) and leave it holding there

For a fixed head camera while head is disabled in LeRobot (`use_head=false`): LeRobot then never touches these
servos, so they keep holding until the power is cut. Angles are in degrees from the pose the head was calibrated at
(`calibrate_head.py`: facing forward, camera level), which calibration put at raw position 2047. Not LeRobot's degrees,
whose 0 is the middle of each joint's recorded range

Direction of positive tilt depends on how the servo is mounted: try a small angle first (e.g. --tilt 10) and check
the camera turns down; if it turns up, use negative angles

    source ~/anaconda3/etc/profile.d/conda.sh && conda activate lerobot
    python tools/set_head.py --tilt 10     # check direction
    python tools/set_head.py --tilt 55     # (or -55): camera 55 degrees down, facing forward
"""

import argparse
import os
import time

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

HEAD = {
    "head_motor_1": Motor(7, "sts3215", MotorNormMode.DEGREES),  # pan
    "head_motor_2": Motor(8, "sts3215", MotorNormMode.DEGREES),  # tilt
}
LEVEL = 2047                   # raw position of calibration pose (half-turn homing)
STEPS_PER_DEGREE = 4095 / 360


def main() -> None:
    parser = argparse.ArgumentParser(description="Point the head and leave it holding.")
    parser.add_argument("--tilt", type=float, required=True, help="degrees from level (sign: see the docstring)")
    parser.add_argument("--pan", type=float, default=0.0, help="degrees from facing forward")
    args = parser.parse_args()

    bus = SerialMotorsBus(port=os.environ.get("ROBOT_PORT1", "/dev/xlerobot_left"), motors=HEAD)
    bus.connect()
    start = bus.sync_read("Present_Position", list(HEAD), normalize=False)
    goal = {"head_motor_1": LEVEL + args.pan * STEPS_PER_DEGREE, "head_motor_2": LEVEL + args.tilt * STEPS_PER_DEGREE}
    bus.enable_torque()
    for k in range(1, 31):  # ~1.5 s ramp, gentle without a speed setting
        a = k / 30
        bus.sync_write("Goal_Position", {n: int(start[n] + a * (goal[n] - start[n])) for n in HEAD}, normalize=False)
        time.sleep(0.05)
    time.sleep(0.5)
    now = bus.sync_read("Present_Position", list(HEAD), normalize=False)
    print(f"pan {(now['head_motor_1'] - LEVEL) / STEPS_PER_DEGREE:+.1f} deg, "
          f"tilt {(now['head_motor_2'] - LEVEL) / STEPS_PER_DEGREE:+.1f} deg from the calibration pose (holding)")
    bus.disconnect(disable_torque=False)  # keep holding after script exits


if __name__ == "__main__":
    main()
