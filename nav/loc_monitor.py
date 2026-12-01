"""Localization quality while driving: once a second, the share of scan points
    (placed with TF map -> lidar) that land within 10 cm of an occupied map cell,
    plus AMCL pose and its standard deviation

High and steady (80-95 %) = locked on; falling = slipping or lost. Stop with Ctrl+C
    python3 loc_monitor.py
    python3 loc_monitor.py --scan scan --max-range 6
"""

import argparse
import math
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


def quaternion_yaw(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scan", default="/scan_filtered")
    parser.add_argument("--max-range", type=float, default=8.0, help="ignore returns beyond this (m)")
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node("loc_monitor")
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)
    state = {"near_wall": None, "info": None, "scan": None, "pose": None}

    def on_map(msg: OccupancyGrid):
        grid = np.array(msg.data, np.int16).reshape(msg.info.height, msg.info.width)
        occupied = (grid > 50).astype(np.uint8)
        state["near_wall"] = cv2.dilate(occupied, np.ones((5, 5), np.uint8))  # within 2 cells (10 cm at 5 cm/cell)
        state["info"] = msg.info

    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(OccupancyGrid, "/map", on_map, latched)
    node.create_subscription(LaserScan, args.scan, lambda m: state.__setitem__("scan", m), qos_profile_sensor_data)
    node.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", lambda m: state.__setitem__("pose", m), 10)

    last_report = 0.0
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.time() - last_report < 1.0 or state["near_wall"] is None or state["scan"] is None:
            continue
        last_report = time.time()
        scan, info = state["scan"], state["info"]

        try:
            lidar = tf_buffer.lookup_transform("map", scan.header.frame_id, rclpy.time.Time())
        except Exception as e:
            print("tf:", str(e)[:60], flush=True)
            continue

        lidar_yaw = quaternion_yaw(lidar.transform.rotation)
        ranges = np.array(scan.ranges)
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
        ok = np.isfinite(ranges) & (ranges > 0.3) & (ranges < args.max_range)

        x = lidar.transform.translation.x + ranges[ok] * np.cos(angles[ok] + lidar_yaw)
        y = lidar.transform.translation.y + ranges[ok] * np.sin(angles[ok] + lidar_yaw)
        col = ((x - info.origin.position.x) / info.resolution).astype(int)
        row = ((y - info.origin.position.y) / info.resolution).astype(int)

        inside = (col >= 0) & (row >= 0) & (col < info.width) & (row < info.height)
        on_walls = state["near_wall"][row[inside], col[inside]].mean() if inside.any() else 0.0

        pose_text = ""
        if state["pose"]:
            pose = state["pose"].pose.pose
            cov = state["pose"].pose.covariance
            pose_text = (
                f" | amcl x {pose.position.x:+.2f} y {pose.position.y:+.2f} "
                f"yaw {math.degrees(quaternion_yaw(pose.orientation)):+6.1f}  "
                f"std {math.sqrt(max(cov[0], 0)):.2f}/{math.sqrt(max(cov[7], 0)):.2f} m"
            )
        print(f"{time.strftime('%H:%M:%S')}  scan on walls {100 * on_walls:5.1f} %{pose_text}", flush=True)


if __name__ == "__main__":
    main()
