"""Convert a measured tag -> docked-robot rotation into opennav_docking's external_detection_rotation_* parameters

SimpleNonChargingDock builds rotation with tf2's setEuler(pitch, roll, yaw),
    which is NOT the usual roll-about-X, pitch-about-Y, yaw-about-Z.
    Putting a measured roll/pitch/yaw straight into config rotates the dock pose wrongly

Give rotation as standard RPY (radians) and paste the printed values instead
    python3 docking_rotation.py -3.1322 1.5603 1.5838
"""

import argparse
import math

import numpy as np
from _dock import server_rotation, set_euler
from scipy.spatial.transform import Rotation


def self_test():
    """setEuler(y, p, r) must equal intrinsic Y-X-Z rotation (y about Y, then p about X, then r about Z)"""
    rng = np.random.default_rng(0)
    for _ in range(5):
        a = rng.uniform(-3, 3, 3)
        difference = Rotation.from_quat(set_euler(*a)) * Rotation.from_euler("YXZ", a).inv()
        assert np.isclose(abs(difference.as_quat()[3]), 1, atol=1e-9), "setEuler convention check failed"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roll", type=float, help="rotation about X (rad)")
    parser.add_argument("pitch", type=float, help="rotation about Y (rad)")
    parser.add_argument("yaw", type=float, help="rotation about Z (rad)")
    args = parser.parse_args()
    self_test()

    wanted = Rotation.from_euler("xyz", [args.roll, args.pitch, args.yaw])
    # server rotation = Ry(pitch_param) * Rx(roll_param) * Rz(yaw_param)
    pitch_param, roll_param, yaw_param = wanted.as_euler("YXZ")
    error = (server_rotation(roll_param, pitch_param, yaw_param) * wanted.inv()).magnitude()
    naive = (server_rotation(args.roll, args.pitch, args.yaw) * wanted.inv()).magnitude()

    print("docking_server parameters for this rotation:")
    print(f"  external_detection_rotation_roll: {roll_param:.4f}")
    print(f"  external_detection_rotation_pitch: {pitch_param:.4f}")
    print(f"  external_detection_rotation_yaw: {yaw_param:.4f}")
    print(
        f"(reproduces rotation to {math.degrees(error):.1e} deg, "
        f"measured values used directly would be off by {math.degrees(naive):.1f} deg)"
    )


if __name__ == "__main__":
    main()
