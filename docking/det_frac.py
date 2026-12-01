"""AprilTag detection rate: how many apriltag_ros detection messages arrive,
    how many contain the dock tag,
    its decision margin (higher = cleaner detection, low values with backlight or glare),
    and how many detected_dock_pose messages reach docking server.

    python3 det_frac.py
    python3 det_frac.py --tag-id 3 --seconds 20
"""

import argparse
import time

import numpy as np
import rclpy
from apriltag_msgs.msg import AprilTagDetectionArray
from geometry_msgs.msg import PoseStamped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag-id", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--detections", default="detections", help="apriltag_ros output topic")
    parser.add_argument("--dock-pose", default="detected_dock_pose", help="docking server input topic")
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node("det_frac")
    counts = {"messages": 0, "with_tag": 0, "dock_poses": 0}
    margins, image_stamps = [], set()

    def on_detections(msg: AprilTagDetectionArray):
        counts["messages"] += 1
        image_stamps.add((msg.header.stamp.sec, msg.header.stamp.nanosec))
        for d in msg.detections:
            if d.id == args.tag_id:
                counts["with_tag"] += 1
                margins.append(d.decision_margin)
                break

    node.create_subscription(AprilTagDetectionArray, args.detections, on_detections, 50)
    node.create_subscription(
        PoseStamped, args.dock_pose, lambda m: counts.__setitem__("dock_poses", counts["dock_poses"] + 1), 50
    )

    end = time.time() + args.seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    node.destroy_node()
    rclpy.shutdown()

    n, s = counts["messages"], args.seconds
    margin = f"{np.median(margins):.0f}" if margins else "n/a"

    print(
        f"{args.detections}: {n} msgs ({n / s:.1f} Hz), {len(image_stamps)} distinct image stamps, "
        f"tag {args.tag_id} in {counts['with_tag']} ({counts['with_tag'] / max(n, 1) * 100:.0f} %), "
        f"decision margin median {margin}"
    )
    print(f"{args.dock_pose}: {counts['dock_poses']} msgs ({counts['dock_poses'] / s:.1f} Hz)")


if __name__ == "__main__":
    main()
