#!/usr/bin/env python3
"""Measures XLeRobot's servo current draw and bus voltage per servo board, live, with arms holding their pose

Each STS3215 reports its own current (register Present_Current, 6.5 mA per count) 
    and supply voltage (Present_Voltage, 0.1 V per count); 
    a board's draw is the sum over its servos.
Use it to check a power source's limit, e.g. a USB-C PD port at 12 V is usually capped at 3 A per board.

Torque is on (arms hold where they are, like during teleop) 
    Keys, then Enter:
    l  arms limp (reposition them by hand)      h  hold the current pose again
    g  close both grippers for 4 s (put an object in the jaws: holding the box stalls them), then reopen to before
    w  spin the wheels forward for 3 s (lift the wheels first!)
    q  quit (torque off)

A CSV log is written to power_log_<time>.csv (time, per-board current, min voltage)

    source ~/anaconda3/etc/profile.d/conda.sh && conda activate lerobot
    python tools/power_check.py
"""

import csv
import os
import select
import sys
import time

from lerobot.robots import make_robot_from_config
from lerobot.robots.config import RobotConfig
from lerobot.utils.import_utils import register_third_party_plugins

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ARM_KEYS = [f"{side}_arm_{m}.pos" for side in ("left", "right") for m in MOTORS]
CURRENT_A = 0.0065   # A per Present_Current count (Feetech STS series)
VOLTAGE_V = 0.1      # V per Present_Voltage count
GRIP_S, WHEEL_S, WHEEL_SPEED = 4.0, 3.0, 0.15  # s, s, m/s


def board_power(bus) -> tuple[float, float, dict[str, float]]:
    """(total A, lowest V, per-servo A) for one servo board."""
    cur = bus.sync_read("Present_Current")
    volt = bus.sync_read("Present_Voltage")
    per = {m: (int(c) & 0x7FFF) * CURRENT_A for m, c in cur.items()}  # bit 15 is a direction flag on some firmware
    return sum(per.values()), min(volt.values()) * VOLTAGE_V, per


def main() -> None:
    register_third_party_plugins()
    config = RobotConfig.get_choice_class("xlerobot_2wheels")(
        id="xlerobot",
        port1=os.environ.get("ROBOT_PORT1", "/dev/xlerobot_left"),
        port2=os.environ.get("ROBOT_PORT2", "/dev/xlerobot_right"),
        use_head=False,
        use_degrees=True,
        wheel_radius=0.062,
        wheelbase=0.505,
    )
    robot = make_robot_from_config(config)
    robot.connect(calibrate=False)
    buses = {"left board (bus 1)": robot.bus1, "right board (bus 2)": robot.bus2}

    def hold() -> dict:
        """Goal = present pose for every arm joint (no jump), torque on; wheels stopped."""
        obs = robot.get_observation()
        pose = {k: float(obs[k]) for k in ARM_KEYS}
        robot.send_action(pose | {"x.vel": 0.0, "theta.vel": 0.0})
        robot.bus1.enable_torque(robot.left_arm_motors)
        robot.bus2.enable_torque(robot.right_arm_motors + robot.base_motors)
        return pose

    pose = hold()
    peak = {name: 0.0 for name in buses}
    vmin = {name: 99.0 for name in buses}
    mode, until = "hold", 0.0
    log_path = f"power_log_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    print("Holding pose. Keys + Enter: l limp, h hold, g grip 4 s, w wheels 3 s, q quit.")
    print(f"Logging to {log_path}\n")
    with open(log_path, "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["t_s", "mode", "left_A", "left_min_V", "right_A", "right_min_V"])
        t0 = time.time()
        try:
            while True:
                now = time.time()
                if mode in ("grip", "wheels") and now > until:  # timed actions end by themselves
                    robot.send_action(pose | {"x.vel": 0.0, "theta.vel": 0.0})
                    mode = "hold"
                row, parts = [round(now - t0, 2), mode], []
                for name, bus in buses.items():
                    amps, volts, per = board_power(bus)
                    peak[name], vmin[name] = max(peak[name], amps), min(vmin[name], volts)
                    top = max(per, key=per.get)
                    parts.append(f"{name.split()[0]} {amps:4.2f} A (peak {peak[name]:4.2f}) {volts:4.1f} V "
                                 f"(min {vmin[name]:4.1f}) top: {top.replace('_arm_', ' ')} {per[top]:.2f} A")
                    row += [round(amps, 3), round(volts, 1)]
                log.writerow(row)
                sys.stdout.write(f"\r[{mode:6s}] " + " | ".join(parts) + "   ")
                sys.stdout.flush()

                if select.select([sys.stdin], [], [], 0.1)[0]:
                    key = sys.stdin.readline().strip().lower()[:1]
                    if key == "q":
                        break
                    if key == "l":
                        robot.bus1.disable_torque(robot.left_arm_motors)
                        robot.bus2.disable_torque(robot.right_arm_motors)
                        mode = "limp"
                    elif key == "h":
                        pose, mode = hold(), "hold"
                    elif key == "g" and mode != "limp":
                        robot.send_action(pose | {"left_arm_gripper.pos": 0.0, "right_arm_gripper.pos": 0.0,
                                                  "x.vel": 0.0, "theta.vel": 0.0})
                        mode, until = "grip", time.time() + GRIP_S
                    elif key == "w" and mode != "limp":
                        robot.send_action(pose | {"x.vel": WHEEL_SPEED, "theta.vel": 0.0})
                        mode, until = "wheels", time.time() + WHEEL_S
                    print()
        except KeyboardInterrupt:
            pass
        finally:
            print("\n\nPeaks: " + ", ".join(f"{n}: {peak[n]:.2f} A, lowest {vmin[n]:.1f} V" for n in buses))
            robot.disconnect()


if __name__ == "__main__":
    main()
