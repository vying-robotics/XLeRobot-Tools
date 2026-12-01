"""Find lidar mounting yaw from a bag: yaw that makes the odometry-only map sharpest (fewest occupied cells)

A wrong mount yaw smears walls as robot turns, right one stacks them.
Coarse sweep in 15 deg steps, then 1 deg.

Saves the best map and the map at --current for comparison.
    python3 yaw_sweep.py ~/bags/map_run --current 93 --lidar-x -0.018
"""

import argparse
import math

import cv2
import numpy as np
from _bag import read_bag, stamp, yaw

CELL = 0.05  # m


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bag")
    parser.add_argument("--odom", default="/odom")
    parser.add_argument("--scan", default="/scan_filtered")
    parser.add_argument(
        "--current", type=float, default=0.0, help="currently configured mount yaw (deg), for comparison"
    )
    parser.add_argument("--lidar-x", type=float, default=0.0, help="lidar mount x offset (m)")
    args = parser.parse_args()

    odom, scans = [], []
    for topic, msg in read_bag(args.bag, [args.scan, args.odom]):
        if topic == args.odom:
            p = msg.pose.pose
            odom.append((stamp(msg.header), p.position.x, p.position.y, yaw(p.orientation)))
        else:  # every third beam is plenty for this
            scans.append(
                (stamp(msg.header), np.array(msg.ranges, np.float32)[::3], msg.angle_min, msg.angle_increment * 3)
            )
    odom = np.array(odom)
    odom_yaw = np.unwrap(odom[:, 3])

    poses, rays = [], []
    for t, ranges, angle_min, increment in scans[::4]:
        angles = angle_min + np.arange(len(ranges)) * increment
        ok = np.isfinite(ranges) & (ranges > 0.3) & (ranges < 8.0)
        poses.append(
            (
                np.interp(t, odom[:, 0], odom[:, 1]),
                np.interp(t, odom[:, 0], odom[:, 2]),
                np.interp(t, odom[:, 0], odom_yaw),
            )
        )
        rays.append((ranges[ok], angles[ok]))

    def project(mount_yaw_deg: float) -> np.ndarray:
        mount_yaw = math.radians(mount_yaw_deg)
        points = []
        for (x, y, theta), (ranges, angles) in zip(poses, rays):
            bx = args.lidar_x + ranges * np.cos(angles + mount_yaw)
            by = ranges * np.sin(angles + mount_yaw)
            points.append(
                np.stack(
                    [x + bx * math.cos(theta) - by * math.sin(theta), y + bx * math.sin(theta) + by * math.cos(theta)],
                    1,
                )
            )
        return np.concatenate(points)

    def occupied_cells(mount_yaw_deg: float) -> int:
        return len(np.unique(np.floor(project(mount_yaw_deg) / CELL).astype(np.int64), axis=0))

    def save_map(mount_yaw_deg: float, path: str):
        points = project(mount_yaw_deg)
        low = points.min(axis=0) - 0.3
        width = int((points[:, 0].max() - low[0]) / CELL) + 8
        height = int((points[:, 1].max() - low[1]) / CELL) + 8
        hits = np.zeros((height, width), np.int32)
        col = ((points[:, 0] - low[0]) / CELL).astype(int)
        row = ((points[:, 1] - low[1]) / CELL).astype(int)

        np.add.at(hits, (height - 1 - row, col), 1)
        image = np.full((height, width), 255, np.uint8)
        image[hits >= 2] = 0
        cv2.imwrite(path, image)

    coarse = {deg: occupied_cells(deg) for deg in range(0, 360, 15)}
    print("coarse (deg: occupied cells):", " ".join(f"{deg}:{cells}" for deg, cells in sorted(coarse.items())))

    best_coarse = min(coarse, key=coarse.get)
    fine = {deg: occupied_cells(deg) for deg in np.arange(best_coarse - 12, best_coarse + 12.1, 1.0)}
    best = min(fine, key=fine.get)
    current = occupied_cells(args.current)
    print(f"best lidar yaw: {best:.0f} deg ({fine[best]} cells); configured {args.current:.0f} deg: {current} cells")

    save_map(best, "yaw_sweep_best.png")
    save_map(args.current, "yaw_sweep_current.png")
    print("saved yaw_sweep_best.png and yaw_sweep_current.png")


if __name__ == "__main__":
    main()
