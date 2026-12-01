"""Timing of one TF transform for 15 s: publish rate, gaps between stamps, and how late each message arrives

Large gaps or arrival lag explain "extrapolation into the future/past" errors and late odometry in Nav2.
    python3 tf_gaps.py                       # odom -> base_footprint
    python3 tf_gaps.py map odom --seconds 30
"""

import argparse
import time

import numpy as np
import rclpy
from tf2_msgs.msg import TFMessage


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parent", nargs="?", default="odom")
    parser.add_argument("child", nargs="?", default="base_footprint")
    parser.add_argument("--seconds", type=float, default=15.0)
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node("tf_gaps")
    arrivals = []  # (wall time received, header stamp)

    def on_tf(msg: TFMessage):
        for t in msg.transforms:
            if t.header.frame_id == args.parent and t.child_frame_id == args.child:
                arrivals.append((time.time(), t.header.stamp.sec + t.header.stamp.nanosec * 1e-9))

    node.create_subscription(TFMessage, "/tf", on_tf, 200)
    end = time.time() + args.seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.02)

    node.destroy_node()
    rclpy.shutdown()
    if len(arrivals) < 2:
        raise SystemExit(f"no {args.parent} -> {args.child} on /tf")

    a = np.array(arrivals)
    gaps = np.diff(a[:, 1]) * 1000
    lag = (a[:, 0] - a[:, 1]) * 1000

    print(f"{args.parent} -> {args.child}: {len(a)} msgs in {args.seconds:.0f} s ({len(a) / args.seconds:.1f} Hz)")
    print(f"  stamp gaps: median {np.median(gaps):.0f} ms, max {gaps.max():.0f} ms, {(gaps > 200).sum()} gaps > 200 ms")
    print(
        f"  arrival lag: median {np.median(lag):.0f} ms, max {lag.max():.0f} ms "
        "(needs synchronized clocks across machines)"
    )


if __name__ == "__main__":
    main()
