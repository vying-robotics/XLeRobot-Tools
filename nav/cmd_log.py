"""Log velocity commands, one line each time direction of any component changes (forward/back, left/right, turn)

Handy to see who is driving base and when (teleop, Nav2, a mux output)
    python3 cmd_log.py                    # cmd_vel, 90 s
    python3 cmd_log.py cmd_vel_nav --seconds 300
"""

import argparse
import time

import rclpy
from geometry_msgs.msg import Twist

DEADBAND = 0.03  # m/s or rad/s treated as zero


def direction(value: float) -> int:
    return (value > DEADBAND) - (value < -DEADBAND)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("topic", nargs="?", default="cmd_vel")
    parser.add_argument("--seconds", type=float, default=90.0)
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node("cmd_log")
    start = time.time()
    previous = {"directions": None}

    def on_cmd(msg: Twist):
        values = (msg.linear.x, msg.linear.y, msg.angular.z)
        directions = tuple(direction(v) for v in values)
        if directions != previous["directions"]:
            previous["directions"] = directions
            print(
                f"[{time.time() - start:5.1f}] {args.topic} x {values[0]:+.2f} y {values[1]:+.2f} wz {values[2]:+.2f}",
                flush=True,
            )

    node.create_subscription(Twist, args.topic, on_cmd, 50)
    while time.time() - start < args.seconds:
        rclpy.spin_once(node, timeout_sec=0.1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
