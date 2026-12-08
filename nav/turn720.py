"""720 deg on-the-spot turn calibration: wheel odometry vs lidar.
    python3 turn720.py [--backup 0.7] [--speed 0.3]      # moves the base
    python3 turn720.py --dry                              # no motion: two captures, should match at 0.0 deg
Backs straight out (odometry-closed), turns +20 deg (stop: lidar self-check of sign and scale), continues to +720 deg
on odometry, then turns -720 deg. At each stop the masked scan (median of 15) is matched against the previous stop's
by rotation; actual angle = whole turns + lidar residual.
Effective separation = current (0.51 x 1.016) x odometry / actual.
Needs robot.launch.py (/odom, twist_mux on cmd_vel_ui) and lidar.launch.py filter:=true (/scan_filtered).
"""
import argparse
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

SEPARATION, MULTIPLIER = 0.51, 1.016


class Turn:
    def __init__(self, node):
        self.node, self.turned, self.last, self.xy = node, 0.0, None, None
        self.scans, self.collect, self.inc, self.n = [], False, None, None
        node.create_subscription(Odometry, "/odom", self.on_odom, 20)
        node.create_subscription(LaserScan, "/scan_filtered", self.on_scan, qos_profile_sensor_data)
        self.pub = node.create_publisher(Twist, "/cmd_vel_ui", 10)

    def on_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if self.last is not None:
            self.turned += math.atan2(math.sin(yaw - self.last), math.cos(yaw - self.last))
        self.last, self.xy = yaw, (m.pose.pose.position.x, m.pose.pose.position.y)

    def on_scan(self, m):
        if self.inc is None:
            self.inc, self.n = m.angle_increment, int(round(2 * math.pi / m.angle_increment))
        if not self.collect:
            return
        r = np.asarray(m.ranges, dtype=float)
        a = m.angle_min + m.angle_increment * np.arange(len(r))
        ok = np.isfinite(r) & (r > 0.5) & (r < 12.0)
        grid = np.full(self.n, np.nan)
        grid[np.round((a[ok] + math.pi) / self.inc).astype(int) % self.n] = r[ok]
        self.scans.append(grid)

    def spin(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)

    def send(self, v, w):
        m = Twist()
        m.linear.x, m.angular.z = v, w
        self.pub.publish(m)

    def stop(self, seconds=2.5):
        end = time.time() + seconds
        while time.time() < end:
            self.send(0.0, 0.0)
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def capture(self, k=15):
        self.scans, self.collect = [], True
        end = time.time() + 6
        while len(self.scans) < k and time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        self.collect = False
        return np.nanmedian(np.stack(self.scans), axis=0)

    def backup(self, dist):
        x0, y0 = self.xy
        end = time.time() + dist / 0.1 + 4
        while math.hypot(self.xy[0] - x0, self.xy[1] - y0) < dist and time.time() < end:
            self.send(-0.1, 0.0)
            rclpy.spin_once(self.node, timeout_sec=0.02)
        self.stop()
        return math.hypot(self.xy[0] - x0, self.xy[1] - y0)

    def turn_to(self, target, speed):
        sign = 1.0 if target > self.turned else -1.0
        end = time.time() + abs(target - self.turned) / (0.9 * speed) + 10
        while (target - self.turned) * sign > 0 and time.time() < end:
            self.send(0.0, sign * speed)
            rclpy.spin_once(self.node, timeout_sec=0.02)
        self.stop()

    def match(self, ref, now, window_deg):
        """Robot rotation (deg, CCW + if scan angles grow CCW) taking ref's view to now's, within +-window."""
        w = int(round(math.radians(window_deg) / self.inc))
        shifts = np.arange(-w, w + 1)
        cost = np.full(len(shifts), np.inf)
        for i, s in enumerate(shifts):
            moved = np.roll(now, s)            # moved[b] = now[b - s]; a CCW turn d puts ref[b] at now[b - d / inc]
            v = np.isfinite(ref) & np.isfinite(moved)
            if v.sum() > 200:
                cost[i] = np.mean(np.minimum(np.abs(ref[v] - moved[v]), 0.3))
        k = int(np.argmin(cost))
        frac = 0.0
        if 0 < k < len(cost) - 1 and np.all(np.isfinite(cost[k - 1:k + 2])):
            den = cost[k - 1] - 2 * cost[k] + cost[k + 1]
            frac = 0.5 * (cost[k - 1] - cost[k + 1]) / den if den > 0 else 0.0
        return math.degrees((shifts[k] + frac) * self.inc), cost[k], float(np.median(cost[np.isfinite(cost)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup", type=float, default=0.7)
    ap.add_argument("--speed", type=float, default=0.3)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    rclpy.init()
    t = Turn(rclpy.create_node("turn720"))
    end = time.time() + 8
    while (t.xy is None or t.inc is None) and time.time() < end:
        rclpy.spin_once(t.node, timeout_sec=0.1)
    if a.dry:
        r1 = t.capture()
        t.spin(1.0)
        r2 = t.capture()
        d, c, med = t.match(r1, r2, 25)
        print(f"dry: two captures differ by {d:+.2f} deg (match cost {c:.3f} m vs median {med:.3f} m)")
        return
    print(f"backed out {t.backup(a.backup):.3f} m (odometry)")
    ref = t.capture()
    t.turned = 0.0
    t.turn_to(math.radians(20), a.speed)
    o20 = math.degrees(t.turned)
    l20, c, med = t.match(ref, t.capture(), 40)
    flip = 1.0 if l20 > 0 else -1.0
    print(f"self-check +20: odometry {o20:.2f} deg, lidar {l20:+.2f} deg (cost {c:.3f} vs {med:.3f})"
          f"{'' if flip > 0 else '  -> lidar angles run clockwise, sign flipped'}")
    t.turn_to(math.radians(720), a.speed)
    o_left = math.degrees(t.turned)
    after_left = t.capture()
    res, c, med = t.match(ref, after_left, 25)
    actual_left = 720.0 + flip * res
    print(f"left:  odometry {o_left:.2f} deg, lidar residual {flip * res:+.2f} deg -> actual {actual_left:.2f} deg"
          f" (cost {c:.3f} vs {med:.3f})")
    start = t.turned
    t.turn_to(start - math.radians(720), a.speed)
    o_right = math.degrees(start - t.turned)
    res, c, med = t.match(after_left, t.capture(), 25)
    actual_right = 720.0 - flip * res
    print(f"right: odometry {o_right:.2f} deg, lidar residual {flip * res:+.2f} deg -> actual {actual_right:.2f} deg"
          f" (cost {c:.3f} vs {med:.3f})")
    for name, o, act in (("left", o_left, actual_left), ("right", o_right, actual_right)):
        eff = SEPARATION * MULTIPLIER * o / act
        print(f"  {name}: odometry/actual {o / act:.4f} -> effective separation {eff:.4f} m,"
              f" multiplier {eff / SEPARATION:.4f}")
    t.stop(0.5)


if __name__ == "__main__":
    main()
