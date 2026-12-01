"""Helpers shared by bag-analysis scripts: read selected topics from a ROS 2 bag, stamps and yaw"""

import math
from collections.abc import Iterator

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def read_bag(path: str, topics: list[str]) -> Iterator[tuple[str, object]]:
    """Yield (topic, message) for given topics, in recorded order"""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=""), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    missing = [t for t in topics if t not in types]

    if missing:
        raise SystemExit(f"{path}: topics not in the bag: {missing} (bag has {sorted(types)})")
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    while reader.has_next():
        topic, data, _ = reader.read_next()
        yield topic, deserialize_message(data, get_message(types[topic]))


def stamp(header) -> float:
    """Header stamp in seconds."""
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def yaw(q) -> float:
    """Yaw (rad) of a geometry_msgs Quaternion."""
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
