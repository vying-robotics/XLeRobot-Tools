#!/usr/bin/env python3
"""Check servo supply voltage on the follower and leader boards before teleop / recording

Reads each arm servo's Present_Voltage (no torque, nothing moves) and exits 1 if:
  - a follower board is below FOLLOWER_MIN_V
  - a leader board is outside LEADER_MIN_V..LEADER_MAX_V (7.4 V servos, run at 5-6 V; 12 V would damage them),
  - a servo doesn't answer (no servo power on that board)

Run by xlerobot-butler's training scripts (teleop_leader.sh, record_real.sh, rollout_real.sh, dagger_real.sh);
    ports from the same environment variables.

    python3 servo/check_voltage.py              # followers and leaders
    python3 servo/check_voltage.py --no-leaders # followers only
"""

import argparse
import os
import statistics
import sys

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

FOLLOWER_MIN_V = 11.0
LEADER_MIN_V, LEADER_MAX_V = 4.5, 8.0
ARM_IDS = range(1, 7)
SAMPLES = 3  # per servo: single readings are noisy, so boards are judged on the median


def board_voltages(port: str) -> tuple[list[float], list[int]]:
    """Voltage readings (V) of the arm servos that answer, SAMPLES each, and the IDs that don't."""
    bus = SerialMotorsBus(port=port, motors={f"id{i}": Motor(i, "sts3215", MotorNormMode.DEGREES) for i in ARM_IDS})
    bus.connect(handshake=False)
    volts, missing = [], []
    try:
        for i in ARM_IDS:
            try:
                volts += [bus.read("Present_Voltage", f"id{i}", normalize=False) / 10 for _ in range(SAMPLES)]
            except Exception:
                missing.append(i)
    finally:
        bus.disconnect(disable_torque=False)
    return volts, missing


def main() -> int:
    parser = argparse.ArgumentParser(description="Check servo supply voltages before teleop / recording.")
    parser.add_argument("--no-leaders", action="store_true", help="check the follower boards only")
    args = parser.parse_args()
    boards = [("left follower", os.environ.get("ROBOT_PORT1", "/dev/xlerobot_left"), FOLLOWER_MIN_V, None),
              ("right follower", os.environ.get("ROBOT_PORT2", "/dev/xlerobot_right"), FOLLOWER_MIN_V, None)]
    if not args.no_leaders:
        boards += [("left leader", os.environ.get("LEADER_LEFT", "/dev/leader_left"), LEADER_MIN_V, LEADER_MAX_V),
                   ("right leader", os.environ.get("LEADER_RIGHT", "/dev/leader_right"), LEADER_MIN_V, LEADER_MAX_V)]
    problems = []
    for name, port, lo, hi in boards:
        try:
            volts, missing = board_voltages(port)
        except Exception as e:
            problems.append(f"{name} ({port}): can't open the port ({e.__class__.__name__}): USB cable / udev name?")
            continue
        if not volts:
            problems.append(f"{name} ({port}): no servo answers: no servo power (check its supply cable)")
            continue
        v = statistics.median(volts)
        status = "ok"
        if missing:
            status = f"servo IDs {missing} not answering"
            problems.append(f"{name}: servo IDs {missing} don't answer (cable between servos, or power)")
        if v < lo:
            status = "LOW"
            hint = ("power bank port stuck at 5 V? power-cycle the bank (off, all unplugged, ~30 s), then replug"
                    if hi is None else "check its adapter (5-6 V)")
            problems.append(f"{name}: {v:.1f} V, below {lo} V: {hint}")
        if hi is not None and v > hi:
            status = "TOO HIGH"
            problems.append(f"{name}: {v:.1f} V, above {hi} V: 7.4 V servos! unplug it, set its adapter to 5 V")
        print(f"{name:15s} {v:5.1f} V  {status}")
    if problems:
        print("\nNot starting:\n  " + "\n  ".join(problems) + "\n(SKIP_VOLTAGE_CHECK=1 to bypass)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
