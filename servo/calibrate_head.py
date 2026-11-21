#!/usr/bin/env python3
"""Calibrate only the XLeRobot's head (pan / tilt servos, IDs 7 and 8 on bus 1), keeping the arms' calibration

`lerobot-calibrate` for xlerobot_2wheels always redoes both arms. This connects to bus 1 with just the two head servos,
records their middle (homing) and range like LeRobot's calibration, writes that to the servos, and adds
`head_motor_1` / `head_motor_2` to the robot's existing calibration file. Then run with `use_head=true`

Middle pose = 0 degrees: head facing straight forward (the wheel side), camera level

    source ~/anaconda3/etc/profile.d/conda.sh && conda activate lerobot
    python training/calibrate_head.py
    ROBOT_PORT1=/dev/ttyACM0 python training/calibrate_head.py
"""

import json
import os

from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus
from lerobot.motors.feetech import OperatingMode
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

CALIBRATION_FILE = HF_LEROBOT_CALIBRATION / "robots" / "xlerobot_2wheels" / "xlerobot.json"
# Names, IDs and units as in XLeRobot's xlerobot_2wheels class (use_degrees=true)
HEAD = {
    "head_motor_1": Motor(7, "sts3215", MotorNormMode.DEGREES),  # pan
    "head_motor_2": Motor(8, "sts3215", MotorNormMode.DEGREES),  # tilt
}


def main() -> None:
    if not CALIBRATION_FILE.exists():
        raise SystemExit(f"{CALIBRATION_FILE} not found: calibrate the robot first (lerobot-calibrate)")

    bus = SerialMotorsBus(port=os.environ.get("ROBOT_PORT1", "/dev/xlerobot_left"), motors=HEAD)
    bus.connect()
    try:
        bus.disable_torque()
        for name in HEAD:
            bus.write("Operating_Mode", name, OperatingMode.POSITION.value)

        input("Turn the head to face straight forward (wheel side) with the camera level, then press ENTER...")
        homing_offsets = bus.set_half_turn_homings(list(HEAD))
        print("Move pan and tilt through their full ranges. Recording positions; press ENTER to stop...")
        range_mins, range_maxes = bus.record_ranges_of_motion(list(HEAD))

        calibration = {
            name: MotorCalibration(id=motor.id, drive_mode=0, homing_offset=homing_offsets[name],
                                   range_min=range_mins[name], range_max=range_maxes[name])
            for name, motor in HEAD.items()
        }
        bus.write_calibration(calibration)

        data = json.loads(CALIBRATION_FILE.read_text())
        for name, cal in calibration.items():
            data[name] = {"id": cal.id, "drive_mode": cal.drive_mode, "homing_offset": cal.homing_offset,
                          "range_min": cal.range_min, "range_max": cal.range_max}
        CALIBRATION_FILE.write_text(json.dumps(data, indent=4) + "\n")
        print(f"\nAdded head_motor_1 / head_motor_2 to {CALIBRATION_FILE} ({len(data)} entries)")

        positions = bus.sync_read("Present_Position", list(HEAD))
        print("Head now (degrees): " + ", ".join(f"{n} {v:.1f}" for n, v in positions.items()))
    finally:
        bus.disconnect()


if __name__ == "__main__":
    main()
