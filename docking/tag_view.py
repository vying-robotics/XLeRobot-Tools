"""Live camera view in a browser with AprilTag (tag36h11) detection and pose,
    for placing a docking tag

Shows each tag's distance, sideways / vertical offset, how far it is turned and tilted, plus a center cross.
Pose is in the camera's optical frame (x right, y down, z forward).
Uses image's camera_info for the lens.

    python3 tag_view.py --camera /zed_front/zed_node/rgb/color/rect   # then open http://<robot>:8092
    python3 tag_view.py --camera /camera/color --tag-size 0.10 --port 8093

The camera prefix must have `<prefix>/image` and `<prefix>/camera_info`
"""

import argparse
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

CHANNELS = {"bgra8": 4, "bgr8": 3, "rgba8": 4, "rgb8": 3}
YELLOW, GREEN, ORANGE = (0, 255, 255), (0, 255, 0), (0, 200, 255)


def to_bgr(msg: Image) -> np.ndarray:
    channels = CHANNELS.get(msg.encoding, 4)
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    image = rows[:, : msg.width * channels].reshape(msg.height, msg.width, channels)
    if msg.encoding.startswith("rgb"):
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR if channels == 4 else cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR) if channels == 4 else image.copy()


class TagAnnotator:
    def __init__(self, tag_size: float):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        self.detector = cv2.aruco.ArucoDetector(dictionary)
        self.tag_size = tag_size
        half = tag_size / 2
        self.corners_3d = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], np.float32)

    def annotate(self, image: np.ndarray, camera_matrix: np.ndarray | None) -> list[str]:
        """Draw detections, axes and a centre cross on the image; return one text line per tag."""
        h, w = image.shape[:2]
        cv2.line(image, (w // 2, 0), (w // 2, h), ORANGE, 1)
        cv2.line(image, (0, h // 2), (w, h // 2), ORANGE, 1)

        if camera_matrix is None:
            return ["waiting for camera_info"]
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        if ids is None:
            return ["no tag detected"]

        lines = []
        for tag_corners, tag_id in zip(corners, ids.ravel()):
            cv2.polylines(image, [tag_corners.astype(int)], True, GREEN, 3)
            ok, rvec, tvec = cv2.solvePnP(
                self.corners_3d, tag_corners.reshape(4, 2), camera_matrix, None, flags=cv2.SOLVEPNP_IPPE_SQUARE
            )
            if not ok:
                continue
            cv2.drawFrameAxes(image, camera_matrix, None, rvec, tvec, self.tag_size / 2)
            rotation, _ = cv2.Rodrigues(rvec)
            right, down, distance = tvec.ravel()

            turned = math.degrees(math.atan2(rotation[0, 2], rotation[2, 2]))  # left / right
            tilt = math.degrees(math.atan2(-rotation[1, 2], rotation[2, 2]))  # leaning toward / away
            lines.append(
                f"id {tag_id}: dist {distance:.3f} m  right {right:+.3f} m  down {down:+.3f} m  "
                f"turned {turned:+.1f} deg  tilt {tilt:+.1f} deg"
            )
        return lines or ["no pose"]


def draw_text(image: np.ndarray, lines: list[str]):
    w = image.shape[1]
    for k, text in enumerate(lines):
        cv2.rectangle(image, (0, 8 + 34 * k), (w, 40 + 34 * k), (0, 0, 0), -1)
        cv2.putText(image, text, (10, 32 + 34 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, YELLOW, 2)


def serve(port: int, latest: dict, lock: threading.Lock):
    """MJPEG stream at /stream, detection text at /text, a page showing the stream at /."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, content_type: str, body: bytes = b""):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/stream"):
                self.reply("multipart/x-mixed-replace; boundary=frame")
                try:
                    while True:
                        with lock:
                            jpeg = latest.get("jpeg")
                        if jpeg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError):
                    return
            elif self.path.startswith("/text"):
                with lock:
                    self.reply("text/plain", "\n".join(latest.get("text", [])).encode())
            else:
                self.reply(
                    "text/html",
                    b"<html><body style='margin:0;background:#111'>"
                    b"<img src='/stream' style='width:100%;max-width:1200px'></body></html>",
                )

    threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever, daemon=True).start()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", required=True, help="topic prefix with /image and /camera_info")
    parser.add_argument("--tag-size", type=float, default=0.150, help="black square edge length (m)")
    parser.add_argument("--port", type=int, default=8092)
    args = parser.parse_args()

    annotator = TagAnnotator(args.tag_size)
    latest, lock = {"camera_matrix": None}, threading.Lock()

    def on_image(msg: Image):
        image = to_bgr(msg)
        lines = annotator.annotate(image, latest["camera_matrix"])
        draw_text(image, lines)
        h, w = image.shape[:2]
        ok, jpeg = cv2.imencode(".jpg", cv2.resize(image, (960, int(960 * h / w))), [cv2.IMWRITE_JPEG_QUALITY, 75])
        with lock:
            latest["jpeg"], latest["text"] = jpeg.tobytes(), lines

    rclpy.init()
    node = rclpy.create_node("tag_view")
    node.create_subscription(
        CameraInfo,
        f"{args.camera}/camera_info",
        lambda m: latest.__setitem__("camera_matrix", np.array(m.k).reshape(3, 3)),
        10,
    )
    node.create_subscription(Image, f"{args.camera}/image", on_image, qos_profile_sensor_data)
    serve(args.port, latest, lock)
    print(f"tag view on http://0.0.0.0:{args.port}", flush=True)
    rclpy.spin(node)


if __name__ == "__main__":
    main()
