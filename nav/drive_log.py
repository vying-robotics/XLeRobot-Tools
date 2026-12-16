#!/usr/bin/env python3
"""Log a drive at 10 Hz: map pose, commanded speed at each stage, measured speed, collision monitor action.

Shows where a robot loses speed and why: controller (/cmd_vel_nav) -> twist_mux (/cmd_vel_mux) -> collision monitor
    (/cmd_vel), against odometry, with the monitor's action and zone.
CSV columns: t, x, y, yaw_deg, nav_vx, mux_vx, out_vx, odom_vx, cm_action, cm_zone.
Ctrl-C (or SIGTERM) writes file and prints where the robot was slowed.

    python3 drive_log.py ~/skill_runner_logs/doorway/bedroom_1.csv
"""
import csv
import math
import signal
import sys
import time
from collections import Counter
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from nav2_msgs.msg import CollisionMonitorState
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

ACTIONS = {0: "", 1: "stop", 2: "slowdown", 3: "approach", 4: "limit"}


class DriveLog(Node):
    def __init__(self, path: Path):
        super().__init__("drive_log")
        self.path, self.rows, self.t0 = path, [], time.monotonic()
        self.v = {"nav": 0.0, "mux": 0.0, "out": 0.0, "odom": 0.0}
        self.cm = ("", "")
        self.buf = Buffer()
        self.tf = TransformListener(self.buf, self)
        for key, topic in (("nav", "cmd_vel_nav"), ("mux", "cmd_vel_mux"), ("out", "cmd_vel")):
            self.create_subscription(Twist, topic, lambda m, k=key: self.v.__setitem__(k, m.linear.x), 10)
        self.create_subscription(Odometry, "odometry/filtered",
                                 lambda m: self.v.__setitem__("odom", m.twist.twist.linear.x), 10)
        self.create_subscription(CollisionMonitorState, "collision_monitor_state", self.on_cm, 10)
        self.create_timer(0.1, self.sample)

    def on_cm(self, msg: CollisionMonitorState) -> None:
        self.cm = (ACTIONS.get(msg.action_type, str(msg.action_type)), msg.polygon_name)

    def sample(self) -> None:
        try:
            t = self.buf.lookup_transform("map", "base_footprint", Time()).transform
        except Exception:  # noqa: BLE001 - no localization yet
            return
        q = t.rotation
        yaw = math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        self.rows.append([f"{time.monotonic() - self.t0:.1f}", f"{t.translation.x:.3f}", f"{t.translation.y:.3f}",
                          f"{yaw:.1f}", *(f"{self.v[k]:.3f}" for k in ("nav", "mux", "out", "odom")), *self.cm])

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "x", "y", "yaw_deg", "nav_vx", "mux_vx", "out_vx", "odom_vx", "cm_action", "cm_zone"])
            w.writerows(self.rows)
        moving = [r for r in self.rows if abs(float(r[4])) > 0.01]
        slowed = [r for r in moving if r[8] in ("slowdown", "stop")]
        print(f"{self.path}: {len(self.rows)} samples, {len(moving) / 10:.1f} s commanded to move, "
              f"{len(slowed) / 10:.1f} s slowed or stopped by the collision monitor")
        start = None
        for i, r in enumerate(slowed):   # one line per slowed stretch (gap > 0.5 s starts a new one)
            if start is None:
                start = r
            if i + 1 == len(slowed) or float(slowed[i + 1][0]) - float(r[0]) > 0.5:
                stretch = [x for x in slowed if float(start[0]) <= float(x[0]) <= float(r[0])]
                kinds = Counter(f"{x[8]} ({x[9]})" for x in stretch).most_common()   # every action, most samples first
                print(f"  {start[0]}-{r[0]} s  {', '.join(f'{k} {n / 10:.1f} s' for k, n in kinds)}  from ({start[1]}, "
                      f"{start[2]}) to ({r[1]}, {r[2]}), controller {start[4]} m/s -> out {start[6]} m/s")
                start = None


def main() -> None:
    rclpy.init()
    node = DriveLog(Path(sys.argv[1]).expanduser())
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):   # Ctrl-C: rclpy's own handler shuts the context down
        pass
    node.save()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
