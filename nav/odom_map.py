"""Dead-reckoning map: place every scan in a bag by odometry alone (no scan matching) and save it as a PNG

Sharp walls = odometry and lidar mount are right, smeared or doubled walls = wheel slip,
    wrong wheel geometry, or a wrong lidar mount (see yaw_sweep.py)

Lidar mount: x offset forward from base_footprint (m) and yaw (deg)

    python3 odom_map.py ~/bags/map_run --lidar-yaw 179 --lidar-x -0.018
    python3 odom_map.py ~/bags/map_run --odom /odometry/filtered --out ekf_map.png
"""

import argparse
import math

import cv2
import numpy as np
from _bag import read_bag, stamp, yaw

RESOLUTION = 0.05  # m per pixel


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bag")
    parser.add_argument("--odom", default="/odom", help="nav_msgs/Odometry topic")
    parser.add_argument("--scan", default="/scan_filtered", help="sensor_msgs/LaserScan topic")
    parser.add_argument("--lidar-yaw", type=float, required=True, help="lidar mount yaw (deg)")
    parser.add_argument("--lidar-x", type=float, default=0.0, help="lidar mount x offset (m)")
    parser.add_argument("--out", default=None, help="output PNG (default odom_map_<topic>.png)")
    args = parser.parse_args()

    odom, scans = [], []
    for topic, msg in read_bag(args.bag, [args.scan, args.odom]):
        if topic == args.odom:
            p = msg.pose.pose
            odom.append((stamp(msg.header), p.position.x, p.position.y, yaw(p.orientation)))
        else:
            scans.append((stamp(msg.header), np.array(msg.ranges, np.float32), msg.angle_min, msg.angle_increment))
    odom = np.array(odom)
    odom_yaw = np.unwrap(odom[:, 3])
    mount_yaw = math.radians(args.lidar_yaw)

    points = []
    for t, ranges, angle_min, increment in scans[::2]:
        x = np.interp(t, odom[:, 0], odom[:, 1])
        y = np.interp(t, odom[:, 0], odom[:, 2])
        theta = np.interp(t, odom[:, 0], odom_yaw)
        angles = angle_min + np.arange(len(ranges)) * increment
        ok = np.isfinite(ranges) & (ranges > 0.3) & (ranges < 8.0)

        # scan point in the robot frame, then in the odometry frame
        bx = args.lidar_x + ranges[ok] * np.cos(angles[ok] + mount_yaw)
        by = ranges[ok] * np.sin(angles[ok] + mount_yaw)
        wx = x + bx * math.cos(theta) - by * math.sin(theta)
        wy = y + bx * math.sin(theta) + by * math.cos(theta)
        points.append(np.stack([wx, wy], axis=1))
    points = np.concatenate(points)

    low = points.min(axis=0) - 0.5
    high = points.max(axis=0) + 0.5
    width, height = int((high[0] - low[0]) / RESOLUTION), int((high[1] - low[1]) / RESOLUTION)
    hits = np.zeros((height, width), np.int32)
    col = ((points[:, 0] - low[0]) / RESOLUTION).astype(int)
    row = ((points[:, 1] - low[1]) / RESOLUTION).astype(int)

    np.add.at(hits, (height - 1 - row, col), 1)
    image = np.full((height, width), 255, np.uint8)
    image[hits >= 3] = 0

    out = args.out or "odom_map_" + args.odom.strip("/").replace("/", "_") + ".png"
    cv2.imwrite(out, image)
    print(f"{out}: {len(scans)} scans, {len(points)} points, {width * RESOLUTION:.1f} x {height * RESOLUTION:.1f} m")


if __name__ == "__main__":
    main()
