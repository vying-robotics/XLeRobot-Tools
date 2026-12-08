"""Docking accuracy: where robot ended up vs dock pose the server computes from the live tag,
    in the dock's frame (along = past the dock, across = to the left), median over a few seconds.
    Run it right after a dock.

    python3 dock_err.py --config docking.yaml --tag-frame workbench_tag
"""

import argparse
import math
import time

import numpy as np
import rclpy
from _dock import DockConfig, transform_parts
from tf2_ros import Buffer, TransformListener


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, nargs="+",
                        help="docking_server parameter YAML(s), merged in order: platform, then profile")
    parser.add_argument("--plugin", default=None, help="dock plugin name (default: first in dock_plugins)")
    parser.add_argument("--tag-frame", required=True, help="TF frame of detected tag")
    parser.add_argument("--seconds", type=float, default=4.0)
    args = parser.parse_args()
    config = DockConfig(args.config, args.plugin)

    rclpy.init()
    node = rclpy.create_node("dock_err")
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)
    samples = []

    end = time.time() + args.seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
        try:
            tag = tf_buffer.lookup_transform(config.fixed_frame, args.tag_frame, rclpy.time.Time())
            base = tf_buffer.lookup_transform(config.fixed_frame, config.base_frame, rclpy.time.Time())
        except Exception:
            continue

        dock_x, dock_y, dock_yaw = config.dock_pose(*transform_parts(tag))
        q = base.transform.rotation
        base_yaw = 2 * math.atan2(q.z, q.w)
        ex, ey = base.transform.translation.x - dock_x, base.transform.translation.y - dock_y

        along = math.cos(dock_yaw) * ex + math.sin(dock_yaw) * ey
        across = -math.sin(dock_yaw) * ex + math.cos(dock_yaw) * ey
        heading = math.degrees((base_yaw - dock_yaw + math.pi) % (2 * math.pi) - math.pi)
        samples.append((along, across, heading))
    node.destroy_node()
    rclpy.shutdown()
    if not samples:
        raise SystemExit(f"no TF for {args.tag_frame} / {config.base_frame} in {config.fixed_frame}")

    along, across, heading = np.median(np.array(samples), axis=0)
    print(
        f"docking error vs tag-derived dock: along {along * 100:+.1f} cm (+ = past the dock), "
        f"across {across * 100:+.1f} cm (+ = left), heading {heading:+.1f} deg; "
        f"distance {math.hypot(along, across) * 100:.1f} cm  [{len(samples)} samples]"
    )


if __name__ == "__main__":
    main()
