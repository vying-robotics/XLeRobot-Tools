"""What robot-body mask removes: compare raw and filtered scans and
    list each removed return in base_footprint coordinates (lidar mount from TF),
    so you can check it's the robot and not the room

    python3 mask_check.py
    python3 mask_check.py --raw scan --filtered scan_filtered --base base_footprint
"""

import argparse
import math
import time

import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default="scan")
    parser.add_argument("--filtered", default="scan_filtered")
    parser.add_argument("--base", default="base_footprint", help="robot frame for the removed points")
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node("mask_check")
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)
    latest = {}
    for topic in (args.raw, args.filtered):
        node.create_subscription(LaserScan, topic, lambda m, t=topic: latest.__setitem__(t, m), qos_profile_sensor_data)
    give_up = time.time() + 10

    while len(latest) < 2 and time.time() < give_up:  # wait for both topics
        rclpy.spin_once(node, timeout_sec=0.2)
    settle = time.time() + 2

    while time.time() < settle:  # then a couple of seconds more, so both are recent and TF is filled
        rclpy.spin_once(node, timeout_sec=0.2)
    if len(latest) < 2:
        raise SystemExit(f"missing: {set((args.raw, args.filtered)) - set(latest)}")

    raw = latest[args.raw]
    mount = tf_buffer.lookup_transform(args.base, raw.header.frame_id, rclpy.time.Time())
    node.destroy_node()
    rclpy.shutdown()

    a = np.array(raw.ranges, float)
    b = np.array(latest[args.filtered].ranges, float)

    valid_raw = np.isfinite(a) & (a > 0)
    valid_filtered = np.isfinite(b) & (b > 0)
    removed = valid_raw & ~valid_filtered
    angles = raw.angle_min + np.arange(len(a)) * raw.angle_increment

    q = mount.transform.rotation
    mount_yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    mount_x, mount_y = mount.transform.translation.x, mount.transform.translation.y

    print(
        f"valid: {args.raw} {valid_raw.sum()}, {args.filtered} {valid_filtered.sum()}, removed {removed.sum()}; "
        f"lidar mount in {args.base}: x {mount_x:+.3f} y {mount_y:+.3f} yaw {math.degrees(mount_yaw):+.1f} deg"
    )
    for i in np.where(removed)[0]:
        theta = angles[i] + mount_yaw
        x, y = mount_x + a[i] * math.cos(theta), mount_y + a[i] * math.sin(theta)
        print(
            f"  removed: lidar {math.degrees(angles[i]):6.1f} deg r {a[i]:.2f} m -> {args.base} x {x:+.2f} y {y:+.2f}"
        )


if __name__ == "__main__":
    main()
