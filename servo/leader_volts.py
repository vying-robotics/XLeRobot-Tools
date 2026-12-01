"""Supply voltage seen by each servo of the two leader arms. Read-only.

python3 leader_volts.py
"""

from _ports import LEADER_PORTS
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus


def main():
    for side, port in LEADER_PORTS.items():
        motors = {f"id{i}": Motor(i, "sts3215", MotorNormMode.DEGREES) for i in range(1, 7)}
        bus = FeetechMotorsBus(port=port, motors=motors)
        bus.connect(handshake=False)
        volts = [bus.read("Present_Voltage", name, normalize=False) / 10 for name in motors]
        bus.disconnect(disable_torque=False)
        print(f"{side} leader ({port}): {volts} V")


if __name__ == "__main__":
    main()
