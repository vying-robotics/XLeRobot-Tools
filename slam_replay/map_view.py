"""Live map in a browser while SLAM runs:
    renders /map with robot's pose and trail (TF map -> base_footprint),
    refreshed every second.
    Lighter than RViz over a network.

    python3 map_view.py                              # http://<robot>:8091
    ROS_DOMAIN_ID=77 python3 map_view.py 8091 sim    # alongside run_variant.sh / run_carto.sh (bag time)
"""

import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from tf2_ros import Buffer, TransformListener

PAGE = b"""<html><head><title>live map</title></head>
<body style='margin:0;background:#222;color:#ddd;font-family:sans-serif'>
<img id=m src='/map.png' style='max-width:100%;max-height:96vh'>
<script>setInterval(() => { document.getElementById('m').src = '/map.png?' + Date.now() }, 1000)</script>
</body></html>"""
ROBOT, TRAIL, TEXT = (0, 0, 255), (255, 160, 0), (0, 0, 200)


def render(msg: OccupancyGrid, pose, trail: list) -> tuple[np.ndarray, str]:
    """Map image (free white, unknown grey, occupied black) scaled to ~800 px, with the trail and robot drawn on it."""
    w, h, res = msg.info.width, msg.info.height, msg.info.resolution
    ox, oy = msg.info.origin.position.x, msg.info.origin.position.y
    grid = np.array(msg.data, np.int16).reshape(h, w)
    image = np.full((h, w), 205, np.uint8)
    image[grid == 0] = 255
    image[grid > 50] = 0
    image = cv2.cvtColor(np.flipud(image), cv2.COLOR_GRAY2BGR)
    scale = max(1, int(800 / max(w, h)))
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    def pixel(x: float, y: float) -> tuple[int, int]:
        return int((x - ox) / res * scale), int((h - (y - oy) / res) * scale)

    if pose is not None:
        x, y, yaw = pose
        for a, b in zip(trail[:-1], trail[1:]):
            cv2.line(image, pixel(*a), pixel(*b), TRAIL, 1)
        p = pixel(x, y)
        cv2.circle(image, p, 6, ROBOT, -1)
        cv2.line(image, p, (int(p[0] + 18 * np.cos(yaw)), int(p[1] - 18 * np.sin(yaw))), ROBOT, 2)
    info = f"{w * res:.1f} x {h * res:.1f} m  ({time.strftime('%H:%M:%S')})"
    cv2.putText(image, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT, 2)
    return image, info


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8091
    use_sim_time = len(sys.argv) > 2 and sys.argv[2] == "sim"
    rclpy.init()
    node = rclpy.create_node("map_view", parameter_overrides=[Parameter("use_sim_time", value=use_sim_time)])
    tf_buffer = Buffer()
    TransformListener(tf_buffer, node)
    state, lock = {"png": None, "trail": []}, threading.Lock()

    def robot_pose():
        try:
            t = tf_buffer.lookup_transform("map", "base_footprint", rclpy.time.Time())
        except Exception:
            return None
        q = t.transform.rotation
        yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return t.transform.translation.x, t.transform.translation.y, yaw

    def on_map(msg: OccupancyGrid):
        pose = robot_pose()
        if pose is not None:
            state["trail"].append(pose[:2])
        image, _ = render(msg, pose, state["trail"])
        ok, png = cv2.imencode(".png", image)
        with lock:
            state["png"] = png.tobytes()

    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(OccupancyGrid, "/map", on_map, latched)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if not self.path.startswith("/map.png"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(PAGE)
                return
            with lock:
                png = state["png"]
            if not png:
                self.send_response(503)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(png)

    threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever, daemon=True).start()
    print(f"live map on port {port}", flush=True)
    rclpy.spin(node)


if __name__ == "__main__":
    main()
