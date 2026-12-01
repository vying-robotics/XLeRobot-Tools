"""Replay helper for run_variant.sh / run_carto.sh:
    relays bag's TF so a SLAM node can rebuild the map

/tf_bag -> /tf without recorded map -> odom (the SLAM node publishes its own),
/tf_static_bag -> /tf_static (latched).

Set LIDAR_YAW_DEG to override lidar mount yaw in the recorded static TF,
    to re-map a run with a corrected mount (frame name in LIDAR_FRAME, default lidar_link)
"""

import math
import os

import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from tf2_msgs.msg import TFMessage

LIDAR_YAW_DEG = os.environ.get("LIDAR_YAW_DEG")
LIDAR_FRAME = os.environ.get("LIDAR_FRAME", "lidar_link")


def main():
    rclpy.init()
    node = rclpy.create_node("tf_relay", parameter_overrides=[Parameter("use_sim_time", value=True)])
    latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    tf_pub = node.create_publisher(TFMessage, "/tf", QoSProfile(depth=100))
    static_pub = node.create_publisher(TFMessage, "/tf_static", latched)
    static = {}  # child frame -> latest static transform; republished whole, as /tf_static subscribers expect

    def on_tf(msg: TFMessage):
        keep = [t for t in msg.transforms if not (t.header.frame_id == "map" and t.child_frame_id == "odom")]
        if keep:
            tf_pub.publish(TFMessage(transforms=keep))

    def on_static(msg: TFMessage):
        for t in msg.transforms:
            if LIDAR_YAW_DEG is not None and t.child_frame_id == LIDAR_FRAME:
                half = math.radians(float(LIDAR_YAW_DEG)) / 2
                r = t.transform.rotation
                r.x, r.y, r.z, r.w = 0.0, 0.0, math.sin(half), math.cos(half)
            static[t.child_frame_id] = t
        static_pub.publish(TFMessage(transforms=list(static.values())))

    node.create_subscription(TFMessage, "/tf_bag", on_tf, QoSProfile(depth=100))
    node.create_subscription(TFMessage, "/tf_static_bag", on_static, latched)
    rclpy.spin(node)


if __name__ == "__main__":
    main()
