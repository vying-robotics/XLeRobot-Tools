"""Lidar health check: scan rate, beams per scan, valid points, blank sectors, and closest returns per 30 deg sector
    (returns closer than --near are usually robot itself and should be masked)

    python3 scan_check.py
    python3 scan_check.py --topic scan_filtered --near 0.4

Saves last scan's (angle deg, range m) to scan_check.npy
"""

import argparse
import time

import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


def blank_sectors(angles: np.ndarray, valid: np.ndarray, min_width: float = 5.0) -> list[tuple[float, float]]:
    """Angle ranges (deg) of at least min_width with no valid return."""
    sectors, start = [], None
    for angle, ok in zip(np.append(angles, 360.0), np.append(valid, True)):
        if not ok and start is None:
            start = angle
        if ok and start is not None:
            if angle - start >= min_width:
                sectors.append((start, angle))
            start = None
    return sectors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topic", default="scan")
    parser.add_argument("--seconds", type=float, default=10.0, help="how long to listen")
    parser.add_argument("--near", type=float, default=0.35, help="count returns closer than this (m)")
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node("scan_check")
    received = []
    node.create_subscription(
        LaserScan, args.topic, lambda m: received.append((time.time(), m)), qos_profile_sensor_data
    )

    end = time.time() + args.seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    if len(received) < 2:
        raise SystemExit(f"no scans on {args.topic}")

    beams = [len(m.ranges) for _, m in received]
    rate = (len(received) - 1) / (received[-1][0] - received[0][0])
    scan = received[-1][1]
    ranges = np.array(scan.ranges)
    angles = np.degrees(scan.angle_min + np.arange(len(ranges)) * scan.angle_increment) % 360
    valid = np.isfinite(ranges) & (ranges > scan.range_min) & (ranges < scan.range_max)
    print(
        f"{len(received)} scans at {rate:.1f} Hz, frame {scan.header.frame_id}; "
        f"beams per scan {min(beams)}-{max(beams)}, "
        f"valid {valid.sum()} ({100 * valid.mean():.0f} %); range limits {scan.range_min:.2f}-{scan.range_max:.1f} m"
    )

    order = np.argsort(angles)
    angles, ranges, valid = angles[order], ranges[order], valid[order]
    sectors = blank_sectors(angles, valid)
    print("blank sectors >= 5 deg:", ", ".join(f"{a:.0f}-{b:.0f}" for a, b in sectors) or "none")

    for low in range(0, 360, 30):
        sel = valid & (angles >= low) & (angles < low + 30)
        if sel.any():
            print(
                f"{low:3d}-{low + 30:3d} deg: {sel.sum():4d} pts, min {ranges[sel].min():.2f} m, "
                f"median {np.median(ranges[sel]):.2f} m, < {args.near} m: {(ranges[sel] < args.near).sum()}"
            )
        else:
            print(f"{low:3d}-{low + 30:3d} deg: none")
    np.save("scan_check.npy", np.stack([angles, np.where(valid, ranges, np.nan)]))


if __name__ == "__main__":
    main()
