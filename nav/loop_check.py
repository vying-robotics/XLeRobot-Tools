"""Drift over a closed loop: start vs end pose of wheel odometry and EKF,
    from a bag recorded while robot drove away and came back to its exact start pose.
    Smaller is better, compares odometry sources.

    python3 loop_check.py ~/bags/loop_run
    python3 loop_check.py ~/bags/loop_run --topics /odom /odometry/filtered
"""

import argparse
import math

import numpy as np
from _bag import read_bag, yaw


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bag")
    parser.add_argument("--topics", nargs="+", default=["/odom", "/odometry/filtered"], help="nav_msgs/Odometry topics")
    args = parser.parse_args()

    samples = {topic: [] for topic in args.topics}  # x, y, yaw, linear velocity, angular velocity
    for topic, msg in read_bag(args.bag, args.topics):
        pose, twist = msg.pose.pose, msg.twist.twist
        samples[topic].append(
            (pose.position.x, pose.position.y, yaw(pose.orientation), twist.linear.x, twist.angular.z)
        )

    for topic, rows in samples.items():
        a = np.array(rows)
        moving = np.where((np.abs(a[:, 3]) > 0.02) | (np.abs(a[:, 4]) > 0.05))[0]
        if len(moving) == 0:
            print(f"{topic}: the robot never moved")
            continue

        first, last = max(0, moving[0] - 1), min(len(a) - 1, moving[-1] + 1)
        start, end = a[first], a[last]
        dx, dy = end[0] - start[0], end[1] - start[1]
        dyaw = math.atan2(math.sin(end[2] - start[2]), math.cos(end[2] - start[2]))

        path = np.sum(np.hypot(np.diff(a[first : last + 1, 0]), np.diff(a[first : last + 1, 1])))
        turning = np.sum(np.abs(np.diff(np.unwrap(a[first : last + 1, 2]))))
        print(
            f"{topic:20s} start->end: dx {dx:+.3f} m, dy {dy:+.3f} m (|{math.hypot(dx, dy):.3f}| m), "
            f"dyaw {math.degrees(dyaw):+.1f} deg | path {path:.1f} m, total turning {math.degrees(turning):.0f} deg"
        )


if __name__ == "__main__":
    main()
