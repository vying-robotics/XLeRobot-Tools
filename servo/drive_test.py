"""Timed drive test for measuring wheel radius and wheelbase against a tape measure

Sends cmd_vel at 30 Hz for a fixed time to a running ROS 2 base driver, then stops, and
    integrates driver's measured velocity (wheel encoders, geometry_msgs/TwistStamped) over the run.
Compare both with distance / turn you measure.

    python3 drive_test.py straight      # 0.10 m/s for 10 s = 1.00 m
    python3 drive_test.py turn 2        # 30 deg/s for 12 s x 2 = 720 deg, counterclockwise seen from above
    python3 drive_test.py straight --velocity-topic odom_velocity

Starts 10 s after the driver is found: stand clear
"""

import argparse
import math
import sys
import time

import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from rclpy.qos import qos_profile_sensor_data

RATE_HZ = 30


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["straight", "turn"])
    parser.add_argument("turns", nargs="?", type=int, default=1, help="full turns (turn mode)")
    parser.add_argument("--velocity-topic", default="base_velocity", help="driver's measured TwistStamped topic")
    args = parser.parse_args()
    if args.mode == "straight":
        linear, angular, duration = 0.10, 0.0, 10.0
    else:
        linear, angular, duration = 0.0, math.radians(30), 12.0 * args.turns

    rclpy.init()
    node = rclpy.create_node("drive_test")
    cmd_pub = node.create_publisher(Twist, "cmd_vel", 10)
    odom = {"x": 0.0, "theta": 0.0, "last_t": None, "count": 0}

    def on_velocity(msg: TwistStamped):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if odom["last_t"] is not None and 0 < t - odom["last_t"] < 0.5:
            dt = t - odom["last_t"]
            odom["x"] += msg.twist.linear.x * dt
            odom["theta"] += msg.twist.angular.z * dt
        odom["last_t"] = t
        odom["count"] += 1

    node.create_subscription(TwistStamped, args.velocity_topic, on_velocity, qos_profile_sensor_data)

    def spin_for(seconds: float, publish: Twist | None = None):
        end = time.time() + seconds
        while time.time() < end:
            if publish is not None:
                cmd_pub.publish(publish)
            rclpy.spin_once(node, timeout_sec=1 / RATE_HZ)

    wait_until = time.time() + 30
    while odom["count"] < 5 and time.time() < wait_until:
        rclpy.spin_once(node, timeout_sec=0.1)
    if odom["count"] < 5:
        sys.exit(f"driver not publishing {args.velocity_topic}")
    print("driver up; starting in 10 s ...", flush=True)
    spin_for(10.0)

    odom["x"] = odom["theta"] = 0.0
    command = Twist()
    command.linear.x, command.angular.z = linear, angular
    print(f"GO: {args.mode}", flush=True)
    spin_for(duration, publish=command)
    spin_for(2.5, publish=Twist())  # stop, and let last measured velocities arrive

    print(
        f"commanded: {linear * duration:.3f} m, {math.degrees(angular * duration):.1f} deg | "
        f"measured (wheel encoders): {odom['x']:.3f} m, {math.degrees(odom['theta']):.1f} deg",
        flush=True,
    )
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
