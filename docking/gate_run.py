"""One docking-gate run through xlerobot_navigation's skills: [undock] -> go_to <place> -> dock -> dock_err.py

    Stops at the first refused, aborted, or timed-out skill.
    Needs localization, pathplanner, docking and ui (nav_skills) running.
    python3 gate_run.py <run label> <place> [--undock]       e.g. python3 gate_run.py 1 room_center --undock
"""
import os
import subprocess
import sys
import time

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger

RESULTS = ("succeeded", "aborted", "canceled", "rejected")


def main():
    run, place, undock = sys.argv[1], sys.argv[2], "--undock" in sys.argv
    rclpy.init()
    node = rclpy.create_node("gate_run")
    msgs = []
    node.create_subscription(String, "/skills/status", lambda m: msgs.append((time.time(), m.data)),
                             QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    end = time.time() + 1.0
    while time.time() < end:   # the latched last status arrives first: it's history, not this run's result
        rclpy.spin_once(node, timeout_sec=0.1)

    def skill(service, timeout, label):
        """Call a Trigger skill and wait for its own result line on /skills/status."""
        client = node.create_client(Trigger, service)
        client.wait_for_service(timeout_sec=10)
        t0 = time.time()
        future = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=10)
        reply = future.result()
        if reply is None or not reply.success:
            print(f"  {service}: refused ({reply.message if reply else 'no reply'})")
            return False
        while time.time() - t0 < timeout:
            rclpy.spin_once(node, timeout_sec=0.2)
            done = [d for t, d in msgs if t > t0 and d.startswith(label) and any(w in d for w in RESULTS)]
            if done:
                print(f"  {service}: {done[-1]}  ({time.time() - t0:.0f} s)")
                return "succeeded" in done[-1]
        print(f"  {service}: no result within {timeout} s")
        return False

    print(f"run {run}: {'undock, ' if undock else ''}go to {place}, dock")
    ok = ((not undock or skill("/skills/undock", 60, "undock:"))
          and skill(f"/skills/go_to_{place}", 150, f"go_to {place}:")
          and skill("/skills/dock", 150, "dock at"))
    if ok:
        time.sleep(3.0)   # let tag detections settle
        configs = []   # docking.launch.py's parameter files: the platform's, then the robot profile's (if installed)
        for pkg, rel in (("xlerobot_navigation", "config/docking.yaml"), ("butler_bringup", "config/docking.yaml")):
            prefix = subprocess.run(["ros2", "pkg", "prefix", pkg], capture_output=True, text=True).stdout.strip()
            if prefix:
                configs.append(os.path.join(prefix, "share", pkg, rel))
        here = os.path.dirname(os.path.abspath(__file__))
        out = subprocess.run(["python3", os.path.join(here, "dock_err.py"),
                              "--config", *configs,
                              "--tag-frame", "workbench_tag", "--seconds", "6"], capture_output=True, text=True)
        print("  dock_err:", out.stdout.strip() or out.stderr.strip()[-300:])
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
