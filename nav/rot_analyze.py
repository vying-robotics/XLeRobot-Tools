"""Lidar vs odometry during in-place turns, from a bag: is scan mirrored, is it time-shifted, and
    which returns turn with robot (robot parts the scan mask misses)

Record a bag while turning on the spot both ways (a few turns, with a pause between),
    with scan, odometry and optionally an IMU:  ros2 bag record /scan /odom /imu/data -o rot_bag

    python3 rot_analyze.py rot_bag --lidar-yaw 179 --lidar-x -0.018
    python3 rot_analyze.py rot_bag --imu /zed_front/zed_node/imu/data --footprint -0.28 0.07 0.28

1. Handedness: scan pattern shift between scans vs odometry yaw change; +1 = correct, -1 = mirrored
2. Timing: the scan time offset that best matches odometry (and the IMU): non-zero = stamping delay
3. Returns fixed to robot while it turns, in the robot frame, flagged when inside footprint box
"""

import argparse
import math
import warnings

import numpy as np
from _bag import read_bag, stamp, yaw


def usable(ranges: np.ndarray) -> np.ndarray:
    """Ranges with near / far / invalid returns blanked (NaN)"""
    return np.where(np.isfinite(ranges) & (ranges > 0.5) & (ranges < 6.0), ranges, np.nan)


def best_shift(earlier: np.ndarray, later: np.ndarray, max_shift: int) -> tuple[int, float]:
    """Beam shift s minimizing the median |later[i] - earlier[i + s]|, and that median (match quality, m)"""
    best_cost, best_s = 1e9, 0
    for s in range(-max_shift, max_shift + 1):
        diff = np.abs(later - np.roll(earlier, -s))
        diff = diff[np.isfinite(diff)]
        if len(diff) > 200 and np.median(diff) < best_cost:
            best_cost, best_s = float(np.median(diff)), s
    return best_s, best_cost


def handedness(scans, times, increment, odom, odom_yaw) -> float:
    """Scan pattern rotation / odometry yaw change over pairs of scans two apart while turning"""
    rows = []
    for k in range(len(scans) - 2):
        t0, t1 = times[k], times[k + 2]
        turn_rate = np.interp(0.5 * (t0 + t1), odom[:, 0], odom[:, 2])
        if abs(turn_rate) < 0.15:
            continue
        shift, _ = best_shift(usable(scans[k][1]), usable(scans[k + 2][1]), 60)
        odom_change = np.interp(t1, odom[:, 0], odom_yaw) - np.interp(t0, odom[:, 0], odom_yaw)
        rows.append((shift * increment, odom_change, turn_rate))

    rows = np.array(rows)
    ratio = rows[:, 0] / rows[:, 1]
    print(
        f"rotating scan pairs: {len(rows)}; scan shift / odom yaw change: median {np.median(ratio):+.3f} "
        "(+1 = correct handedness, -1 = mirrored)"
    )

    for sign, name in ((1, "left "), (-1, "right")):
        sel = np.sign(rows[:, 2]) == sign
        if sel.any():
            print(
                f"  turning {name}: n={sel.sum():3d}  median ratio {np.median(ratio[sel]):+.3f}  "
                f"median step: scan {math.degrees(np.median(np.abs(rows[sel, 0]))):.2f} deg, "
                f"odom {math.degrees(np.median(np.abs(rows[sel, 1]))):.2f} deg"
            )
    return float(np.sign(np.median(ratio)))


def timing(scans, times, increment, odom, odom_yaw, imu, sign):
    """Time offset of scan stamps vs odometry (accumulated rotation) and vs odometry / IMU turn rate"""
    total, scan_rotation, rates = 0.0, [0.0], []
    for k in range(1, len(scans)):
        shift, quality = best_shift(usable(scans[k - 1][1]), usable(scans[k][1]), 40)
        total += shift * increment
        scan_rotation.append(total)
        dt = times[k] - times[k - 1]
        if 0.05 < dt < 0.2 and quality < 0.05:
            rates.append((0.5 * (times[k] + times[k - 1]), shift * increment / dt))
    scan_rotation = np.array(scan_rotation)

    best = None
    for tau in np.arange(-0.4, 0.401, 0.01):
        error = sign * scan_rotation - np.interp(times + tau, odom[:, 0], odom_yaw)
        error -= np.median(error)
        rms = math.degrees(np.sqrt(np.mean(error**2)))
        if best is None or rms < best[1]:
            best = (tau, rms)
    print(
        f"accumulated rotation: scan stamped t matches odom at t {best[0]:+.2f} s (rms {best[1]:.2f} deg); "
        f"total scan rotation {math.degrees(scan_rotation[-1]):+.1f} deg "
        f"vs odom {math.degrees(odom_yaw[-1] - odom_yaw[0]):+.1f} deg"
    )

    rates = np.array(rates)
    grid = np.arange(rates[0, 0] + 1, rates[-1, 0] - 1, 0.01)
    scan_rate = np.interp(grid, rates[:, 0], sign * rates[:, 1])
    sources = [("odom", odom[:, [0, 2]])] + ([("imu", imu)] if len(imu) else [])
    for name, source in sources:
        best = None
        for tau in np.arange(-0.4, 0.401, 0.005):
            rms = np.sqrt(np.mean((scan_rate - np.interp(grid + tau, source[:, 0], source[:, 1])) ** 2))
            if best is None or rms < best[1]:
                best = (tau, rms)
        print(f"turn rate: scan stamped t matches {name} at t {best[0]:+.3f} s (rms {best[1]:.3f} rad/s)")


def fixed_returns(scans, odom, lidar_x, lidar_yaw, footprint):
    """Beams whose range stays constant while robot turns: something attached to robot"""
    turning = [s for s in scans if abs(np.interp(s[0], odom[:, 0], odom[:, 2])) > 0.2]
    ranges = np.array([s[1] for s in turning])
    ranges[~np.isfinite(ranges) | (ranges <= 0)] = np.nan
    valid = np.isfinite(ranges).mean(axis=0)
    with warnings.catch_warnings():  # beams that are never valid give all-NaN columns
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(ranges, axis=0)
        spread = np.nanstd(ranges, axis=0)

    fixed = (valid > 0.7) & (spread < 0.03)
    angles = np.degrees(scans[0][2] + np.arange(ranges.shape[1]) * scans[0][3])
    x_min, x_max, half_width = footprint

    groups = []  # runs of neighbouring fixed beams
    for i in np.where(fixed)[0]:
        theta = math.radians(angles[i]) + lidar_yaw
        x, y = lidar_x + median[i] * math.cos(theta), median[i] * math.sin(theta)
        point = (x, y, median[i], x_min <= x <= x_max and abs(y) <= half_width)
        if groups and i - groups[-1]["last"] <= 3:
            groups[-1]["last"] = i
            groups[-1]["points"].append(point)
        else:
            groups.append({"first": i, "last": i, "points": [point]})
    print(f"turning scans {len(turning)}; beams fixed to the robot: {int(fixed.sum())} of {ranges.shape[1]}")

    for g in groups:
        p = np.array([q[:3] for q in g["points"]])
        inside = sum(q[3] for q in g["points"])
        print(
            f"  lidar {angles[g['first']]:7.1f}..{angles[g['last']]:7.1f} deg ({len(p):3d} beams): "
            f"robot x {p[:, 0].min():+.2f}..{p[:, 0].max():+.2f}, y {p[:, 1].min():+.2f}..{p[:, 1].max():+.2f}, "
            f"range {p[:, 2].min():.2f}-{p[:, 2].max():.2f} m, inside footprint {inside}/{len(p)}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bag")
    parser.add_argument("--scan", default="/scan")
    parser.add_argument("--odom", default="/odom")
    parser.add_argument("--imu", default=None, help="sensor_msgs/Imu topic (optional)")
    parser.add_argument("--lidar-yaw", type=float, default=0.0, help="lidar mount yaw (deg)")
    parser.add_argument("--lidar-x", type=float, default=0.0, help="lidar mount x offset (m)")
    parser.add_argument(
        "--footprint",
        type=float,
        nargs=3,
        default=[-0.28, 0.07, 0.28],
        metavar=("X_MIN", "X_MAX", "HALF_WIDTH"),
        help="robot footprint box in base_footprint (m)",
    )
    args = parser.parse_args()

    topics = [args.scan, args.odom] + ([args.imu] if args.imu else [])
    scans, odom, imu = [], [], []
    for topic, msg in read_bag(args.bag, topics):
        if topic == args.scan:
            scans.append((stamp(msg.header), np.array(msg.ranges, np.float32), msg.angle_min, msg.angle_increment))
        elif topic == args.odom:
            odom.append((stamp(msg.header), yaw(msg.pose.pose.orientation), msg.twist.twist.angular.z))
        else:
            imu.append((stamp(msg.header), msg.angular_velocity.z))
    odom, imu = np.array(odom), np.array(imu)
    odom_yaw = np.unwrap(odom[:, 1])
    times = np.array([s[0] for s in scans])
    increment = scans[0][3]
    print(
        f"scans {len(scans)}, odom {len(odom)}, imu {len(imu)}; beams {len(scans[0][1])}, "
        f"angle increment {math.degrees(increment):.3f} deg; "
        f"odom turned {math.degrees(odom_yaw[-1] - odom_yaw[0]):.1f} deg"
    )

    print("\n== 1. handedness")
    sign = handedness(scans, times, increment, odom, odom_yaw)
    print("\n== 2. timing")
    timing(scans, times, increment, odom, odom_yaw, imu, sign)
    print("\n== 3. returns fixed to the robot while turning")
    fixed_returns(scans, odom, args.lidar_x, math.radians(args.lidar_yaw), args.footprint)


if __name__ == "__main__":
    main()
