"""Torque_Enable of 12 follower arm servos (1 = holding, 0 = limp)
    Read-only: nothing is written

python3 torque_state.py
"""

from _ports import ARM_JOINTS, FOLLOWER_PORTS
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus


def main():
    for side, port in FOLLOWER_PORTS.items():
        motors = {joint: Motor(i + 1, "sts3215", MotorNormMode.RANGE_M100_100) for i, joint in enumerate(ARM_JOINTS)}
        bus = FeetechMotorsBus(port=port, motors=motors)
        bus.connect(handshake=False)
        state = bus.sync_read("Torque_Enable", normalize=False)
        bus.disconnect(disable_torque=False)
        print(f"{side} arm: { ({joint: int(value) for joint, value in state.items()}) }")


if __name__ == "__main__":
    main()
