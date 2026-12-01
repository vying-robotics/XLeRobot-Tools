"""Where tag is relative to a camera (camera_link convention: x forward, y left, z up),
    median over a few seconds: distance, offsets and the angle the tag faces.
    For placing and re-checking a docking tag.

    python3 tag_rel.py --camera-frame zed_front_camera_link --tag-frame workbench_tag
"""

import argparse
import math
import time

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation
from tf2_ros import Buffer, TransformListener


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera-frame", required=True, help="camera body frame (x forward, y left)")
    parser.add_argument("--tag-frame", required=True)
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node("tag_rel")
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)
    samples = []
    end = time.time() + args.seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
        try:
            t = tf_buffer.lookup_transform(args.camera_frame, args.tag_frame, rclpy.time.Time())
        except Exception:
            continue

        p, q = t.transform.translation, t.transform.rotation
        normal = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply([0, 0, 1])  # out of tag's face
        facing = math.degrees(math.atan2(normal[1], -normal[0]))  # 0 = facing camera squarely
        samples.append((math.dist((0, 0, 0), (p.x, p.y, p.z)), p.x, p.y, p.z, facing))

    node.destroy_node()
    rclpy.shutdown()
    if not samples:
        raise SystemExit(f"no TF {args.camera_frame} -> {args.tag_frame}")

    distance, forward, left, up, facing = np.median(np.array(samples), axis=0)
    print(
        f"tag from {args.camera_frame}: {distance:.4f} m (forward {forward:.4f}, left {left * 100:+.1f} cm, "
        f"up {up * 100:+.1f} cm), facing angle {facing:+.1f} deg  [{len(samples)} samples]"
    )


if __name__ == "__main__":
    main()
