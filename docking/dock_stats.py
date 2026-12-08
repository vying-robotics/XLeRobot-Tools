"""Dock detection noise with robot standing still:
    each detected_dock_pose is turned into a dock pose like the server does,
    in dock's frame (usually map), and compared with the configured dock pose

Large yaw spread = the approach will weave,
    a constant offset = wrong external_detection_* offsets or dock pose

    python3 dock_stats.py --config docking.yaml                 # first dock in `docks`, 15 s
    python3 dock_stats.py --config docking.yaml --dock workbench --seconds 30
"""

import argparse
import math
import time

import numpy as np
import rclpy
import tf2_geometry_msgs  # noqa: F401  (registers PoseStamped transforms)
from _dock import DockConfig
from geometry_msgs.msg import PoseStamped
from tf2_ros import Buffer, TransformListener


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, nargs="+",
                        help="docking_server parameter YAML(s), merged in order: platform, then profile")
    parser.add_argument("--plugin", default=None, help="dock plugin name (default: the first in dock_plugins)")
    parser.add_argument("--dock", default=None, help="dock id from `docks` (default: the first)")
    parser.add_argument("--seconds", type=float, default=15.0)
    args = parser.parse_args()

    config = DockConfig(args.config, args.plugin)
    dock_id = args.dock or next(iter(config.docks))
    dock = config.docks[dock_id]
    dock_x, dock_y, dock_yaw = dock["pose"]

    rclpy.init()
    node = rclpy.create_node("dock_stats")
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)
    detections = []
    node.create_subscription(PoseStamped, "detected_dock_pose", detections.append, 50)
    warm_up = time.time() + 1.5  # fill the TF buffer first
    while time.time() < warm_up:
        rclpy.spin_once(node, timeout_sec=0.05)

    detections.clear()
    end = time.time() + args.seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)

    poses, failed = [], 0
    for msg in detections:
        try:  # the tag pose at its own stamp, in the dock's frame
            p = tf_buffer.transform(msg, dock["frame"], timeout=rclpy.duration.Duration(seconds=0.0))
        except Exception:
            failed += 1
            continue

        position = (p.pose.position.x, p.pose.position.y, p.pose.position.z)
        q = p.pose.orientation
        poses.append(config.dock_pose(position, (q.x, q.y, q.z, q.w)))
    node.destroy_node()
    rclpy.shutdown()

    print(
        f"{len(detections)} detections in {args.seconds:.0f} s = {len(detections) / args.seconds:.1f} Hz; "
        f"{failed} could not be transformed to {dock['frame']}"
    )
    if not poses:
        return

    d = np.array(poses)
    yaw_deg = np.degrees(np.unwrap(d[:, 2]))
    deviation = yaw_deg - np.median(yaw_deg)

    print(
        f"dock yaw: median {np.median(yaw_deg):+.1f} deg (configured {math.degrees(dock_yaw):+.1f}), "
        f"5-95 % {np.percentile(deviation, 5):+.1f}..{np.percentile(deviation, 95):+.1f}, "
        f"max |dev| {np.abs(deviation).max():.1f} deg, {np.mean(np.abs(deviation) > 3) * 100:.0f} % beyond 3 deg"
    )
    print(
        f"dock xy: median ({np.median(d[:, 0]):+.3f}, {np.median(d[:, 1]):+.3f}) "
        f"vs configured ({dock_x:+.3f}, {dock_y:+.3f}); "
        f"sd {np.std(d[:, 0]) * 100:.1f} / {np.std(d[:, 1]) * 100:.1f} cm"
    )


if __name__ == "__main__":
    main()
