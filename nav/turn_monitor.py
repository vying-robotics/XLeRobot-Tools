"""Total turn measured by wheel odometry, EKF and gyro alone, while you turn the robot
    (e.g. exactly 360 deg against a floor mark)

    Shows which source drifts or under-counts. Stop with Ctrl+C or --seconds

    python3 turn_monitor.py --imu /zed_front/zed_node/imu/data
    python3 turn_monitor.py --imu /imu/data --seconds 60
"""

import argparse
import math
import signal
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


def quaternion_yaw(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class UnwrappedYaw:
    """Accumulates yaw changes across the +-180 deg wrap."""

    def __init__(self):
        self.last = None
        self.total = 0.0

    def add(self, angle: float):
        if self.last is not None:
            self.total += math.atan2(math.sin(angle - self.last), math.cos(angle - self.last))
        self.last = angle


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--odom", default="odom", help="wheel odometry topic")
    parser.add_argument("--ekf", default="odometry/filtered", help="EKF output topic")
    parser.add_argument("--imu", default="imu/data", help="sensor_msgs/Imu topic (gyro z)")
    parser.add_argument("--seconds", type=float, default=None, help="stop after this long (default: Ctrl+C)")
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node("turn_monitor")
    wheels, ekf = UnwrappedYaw(), UnwrappedYaw()
    gyro = {"total": 0.0, "last_t": None}

    def on_imu(msg: Imu):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if gyro["last_t"] is not None and 0 < t - gyro["last_t"] < 0.1:
            gyro["total"] += msg.angular_velocity.z * (t - gyro["last_t"])
        gyro["last_t"] = t

    node.create_subscription(Odometry, args.odom, lambda m: wheels.add(quaternion_yaw(m.pose.pose.orientation)), 10)
    node.create_subscription(Odometry, args.ekf, lambda m: ekf.add(quaternion_yaw(m.pose.pose.orientation)), 10)
    node.create_subscription(Imu, args.imu, on_imu, qos_profile_sensor_data)

    stop = {"now": False}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.__setitem__("now", True))
    end = time.time() + (args.seconds or float("inf"))
    print("turn_monitor: recording", flush=True)

    while not stop["now"] and time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    print(
        f"TOTAL TURN  wheels {math.degrees(wheels.total):8.1f} deg | EKF {math.degrees(ekf.total):8.1f} deg | "
        f"gyro only {math.degrees(gyro['total']):8.1f} deg",
        flush=True,
    )

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
