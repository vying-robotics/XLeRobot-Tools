#!/usr/bin/env python3
"""Lens calibration (intrinsics + distortion) of the robot's USB cameras with the printed ChArUco board.

Hold the board (calibration/charuco_8x6_30mm_letter.pdf: 8 x 6 squares of 30 mm, 22 mm DICT_5X5_100 markers, glued
flat) in front of the camera and move it slowly: a view is captured automatically each time the board is held still
in a new place, size or tilt. The terminal shows the corners found, which parts of the image are covered, and how many
views are saved. Cover the whole image, corners included, at a mix of distances and with tilts of up to ~45 deg. When
enough views are in (default 30, all 9 image regions, some tilted), it calibrates and writes a ROS camera_info YAML to
<camera>.yaml in current folder; copy it into xlerobot-sim's xlerobot_sim/config/cameras/ (the twin's cameras).
Same resolution as recording: 640x480 MJPG.

Live view: open http://<jetson>:8090 in a browser (e.g. http://192.168.88.42:8090 on ethernet) to see the camera with
the detected corners (green), the image regions still to cover (red), and a hint for the next view.
--port 0 turns it off.

    python3 camera/calibrate_camera.py head                    # head, left_wrist, right_wrist, or a /dev/video* path
    python3 camera/calibrate_camera.py left_wrist --square-mm 29.6   # if printed squares measure differently
    python3 camera/calibrate_camera.py head --from-dir ~/calib_captures/head   # recalibrate from saved views

Ctrl+C stops capturing and calibrates with the views saved so far (needs at least 12).
"""

import argparse
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np


def board_and_detector(square_mm: float, marker_mm: float):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard((8, 6), square_mm / 1000.0, marker_mm / 1000.0, dictionary)
    charuco = cv2.aruco.CharucoParameters()
    charuco.tryRefineMarkers = True   # recover small / soft markers from the board layout
    charuco.minMarkers = 1            # a corner next to a single detected marker still counts
    markers = cv2.aruco.DetectorParameters()
    markers.minMarkerPerimeterRate = 0.01  # allow small markers (board far away or at the image edge)
    markers.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return board, cv2.aruco.CharucoDetector(board, charuco, markers)


def detect(detector, board, gray):
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) < 6:
        return None, None
    obj, img = board.matchImagePoints(corners, ids)
    return obj.reshape(-1, 3).astype(np.float32), img.reshape(-1, 2).astype(np.float32)


def view_features(img_pts, obj_pts, w, h):
    """Where the board is (centre), how big it looks, and how tilted (from the board-to-image homography)."""
    c = img_pts.mean(axis=0)
    hull = cv2.convexHull(img_pts)
    size = math.sqrt(cv2.contourArea(hull) / (w * h))
    H, _ = cv2.findHomography(obj_pts[:, :2], img_pts)
    tilt = np.hypot(H[2, 0], H[2, 1]) * 100.0 if H is not None else 0.0  # perspective terms: 0 for a frontal board
    return np.array([c[0] / w, c[1] / h, size, tilt])


def coverage(views, w, h):
    grid = np.zeros((3, 3), bool)
    for _, img in views:
        for x, y in img:
            grid[min(2, int(3 * y / h)), min(2, int(3 * x / w))] = True
    return grid


class Preview:
    """Serves the latest annotated frame as an MJPEG stream (browser: http://<host>:<port>)."""

    def __init__(self, port):
        self.jpeg, self.lock = None, threading.Lock()
        preview = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path != "/stream":
                    page = (b"<html><body style='margin:0;background:#111'>"
                            b"<img src='/stream' style='width:100%;max-width:960px'></body></html>")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(page)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with preview.lock:
                            data = preview.jpeg
                        if data:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
                        time.sleep(0.07)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def show(self, frame):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.lock:
                self.jpeg = buf.tobytes()


REGION_NAMES = [["top-left", "top", "top-right"], ["left", "centre", "right"],
                ["bottom-left", "bottom", "bottom-right"]]


def hint(grid, tilted, need_tilted, n_views, need_views):
    for r in range(3):
        for c in range(3):
            if not grid[r, c]:
                return f"next: move the board to the {REGION_NAMES[r][c]} (red)"
    if tilted < need_tilted:
        return "next: tilt the board ~30-45 deg (top away, then left/right/bottom away)"
    if n_views < need_views:
        return "next: new spots: nearer, farther, rotated, tilted"
    return "done"


def annotate(frame, img_pts, grid, n_views, need_views, tilted, status, tip):
    out = frame.copy()
    h, w = out.shape[:2]
    for r in range(3):
        for c in range(3):
            if not grid[r, c]:
                x0, y0 = c * w // 3, r * h // 3
                cv2.rectangle(out, (x0 + 3, y0 + 3), (x0 + w // 3 - 3, y0 + h // 3 - 3), (0, 0, 255), 2)
    if img_pts is not None:
        for x, y in img_pts:
            cv2.circle(out, (int(x), int(y)), 3, (0, 255, 0), -1)
    cv2.rectangle(out, (0, 0), (w, 50), (0, 0, 0), -1)
    cv2.putText(out, f"views {n_views}/{need_views}  tilted {tilted}  {status}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1)
    cv2.putText(out, tip, (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    return out


def calibrate(views, w, h):
    obj = [o for o, _ in views]
    img = [i.reshape(-1, 1, 2) for _, i in views]
    flags = 0
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, (w, h), None, None, flags=flags)
    errs = []
    for o, i, r, t in zip(obj, img, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        errs.append(float(np.sqrt(np.mean(np.sum((proj - i) ** 2, axis=2)))))
    return rms, K, dist.ravel(), np.array(errs)


def write_yaml(path, name, w, h, K, dist, rms, n_views, square_mm):
    P = np.hstack([K, np.zeros((3, 1))])

    def row(a):
        return "[" + ", ".join(f"{v:.6f}" for v in a) + "]"

    hfov = math.degrees(2 * math.atan(w / (2 * K[0, 0])))
    vfov = math.degrees(2 * math.atan(h / (2 * K[1, 1])))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"# {name}: calibrated {time.strftime('%Y-%m-%d')} with xlerobot-tools camera/calibrate_camera.py, "
        f"ChArUco 8x6, {square_mm} mm squares,\n"
        f"# {n_views} views, RMS reprojection error {rms:.3f} px; HFOV {hfov:.1f} deg, VFOV {vfov:.1f} deg at {w}x{h}\n"
        f"image_width: {w}\nimage_height: {h}\ncamera_name: {name}\n"
        f"camera_matrix:\n  rows: 3\n  cols: 3\n  data: {row(K.ravel())}\n"
        f"distortion_model: plumb_bob\ndistortion_coefficients:\n  rows: 1\n  cols: 5\n  data: {row(dist[:5])}\n"
        f"rectification_matrix:\n  rows: 3\n  cols: 3\n  data: {row(np.eye(3).ravel())}\n"
        f"projection_matrix:\n  rows: 3\n  cols: 4\n  data: {row(P.ravel())}\n")
    return hfov, vfov


def finish(views, w, h, name, out, square_mm):
    if len(views) < 12:
        sys.exit(f"only {len(views)} views: need at least 12")
    rms, K, dist, errs = calibrate(views, w, h)
    keep = errs <= max(1.0, 3 * np.median(errs))  # drop views that disagree badly (blurred, mis-detected)
    if not keep.all():
        print(f"dropping {int((~keep).sum())} outlier view(s) (errors {np.round(errs[~keep], 2).tolist()} px)")
        views = [v for v, k in zip(views, keep) if k]
        rms, K, dist, errs = calibrate(views, w, h)
    hfov, vfov = write_yaml(out, name, w, h, K, dist, rms, len(views), square_mm)
    print(f"\nRMS reprojection error {rms:.3f} px over {len(views)} views (good: < 0.5 px; usable: < 1 px)")
    print(f"fx {K[0,0]:.1f}  fy {K[1,1]:.1f}  cx {K[0,2]:.1f}  cy {K[1,2]:.1f}   "
          f"HFOV {hfov:.1f} deg  VFOV {vfov:.1f} deg")
    print("distortion k1 k2 p1 p2 k3:", np.round(dist[:5], 4).tolist())
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description="ChArUco lens calibration for the robot's USB cameras")
    ap.add_argument("camera", help="head, left_wrist, right_wrist, or a /dev/video* path")
    ap.add_argument("--square-mm", type=float, default=30.0, help="measured printed square size")
    ap.add_argument("--marker-mm", type=float, default=22.0)
    ap.add_argument("--views", type=int, default=30)
    ap.add_argument("--min-corners", type=int, default=8,
                    help="corners needed for a view (partial views at image edge count)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--from-dir", type=Path, help="calibrate from saved views instead of the camera")
    ap.add_argument("--save-dir", type=Path, help="where captured views go (default ~/calib_captures/<camera>)")
    ap.add_argument("--out", type=Path, help="output YAML (default ./<camera>.yaml)")
    ap.add_argument("--port", type=int, default=8090, help="browser live view port (0 = off)")
    a = ap.parse_args()
    name = Path(a.camera).name if a.camera.startswith("/dev/") else a.camera
    out = a.out or Path(f"{name}.yaml")
    board, detector = board_and_detector(a.square_mm, a.marker_mm)

    if a.from_dir:
        views, w, h = [], a.width, a.height
        for f in sorted(a.from_dir.glob("*.png")):
            gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            h, w = gray.shape
            o, i = detect(detector, board, gray)
            if o is not None and len(o) >= a.min_corners:
                views.append((o, i))
        print(f"{len(views)} usable views in {a.from_dir}")
        finish(views, w, h, name, out, a.square_mm)
        return

    device = a.camera if a.camera.startswith("/dev/") else f"/dev/cam_{a.camera}"
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        sys.exit(f"cannot open {device}")
    save_dir = a.save_dir or Path.home() / "calib_captures" / name
    save_dir.mkdir(parents=True, exist_ok=True)
    for f in save_dir.glob("*.png"):  # fresh session
        f.unlink()
    views, feats, prev, still_since, last_print = [], [], None, None, 0.0
    w = h = None
    preview = Preview(a.port) if a.port else None
    if preview:
        print(f"live view: http://<this machine>:{a.port}")
    print(f"{device}: move the ChArUco board slowly; hold still ~0.5 s in each new spot. Ctrl+C to finish early.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            o, i = detect(detector, board, gray)
            n = 0 if o is None else len(o)
            status = "no board"
            if n >= a.min_corners:
                same = prev is not None and prev[0].shape == o.shape and np.array_equal(prev[0], o)
                moved = np.abs(prev[1] - i).max() if same else 99.0
                prev = (o, i)
                if moved < 1.5:
                    still_since = still_since or time.time()
                else:
                    still_since = None
                f = view_features(i, o, w, h)
                new = all(np.abs(f[:2] - g[:2]).max() > 0.12 or abs(f[2] - g[2]) > 0.08 or abs(f[3] - g[3]) > 0.04
                          for g in feats)
                status = "moving" if still_since is None else ("hold..." if new else "already have this view")
                if new and still_since and time.time() - still_since > 0.4:
                    views.append((o, i))
                    feats.append(f)
                    still_since = None
                    cv2.imwrite(str(save_dir / f"view_{len(views):02d}.png"), gray)
                    status = f"CAPTURED view {len(views)}"
            else:
                prev, still_since = None, None
                if n:
                    status = f"only {n} corners"
            grid = coverage(views, w, h)
            tilted = sum(1 for g in feats if g[3] > 0.05)
            if preview:
                tip = hint(grid, tilted, a.views // 4, len(views), a.views)
                pts = i if n >= a.min_corners else None
                preview.show(annotate(frame, pts, grid, len(views), a.views, tilted, status, tip))
            if time.time() - last_print > 0.5 or status.startswith("CAPTURED"):
                cells = "".join("#" if c else "." for c in grid.ravel())
                print(f"\r views {len(views):2d}/{a.views}  corners {n:2d}  "
                      f"covered [{cells[0:3]}|{cells[3:6]}|{cells[6:9]}] tilted {tilted:2d}  {status:24s}",
                      end="", flush=True)
                last_print = time.time()
            if len(views) >= a.views and grid.all() and tilted >= a.views // 4:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
    print()
    finish(views, w, h, name, out, a.square_mm)


if __name__ == "__main__":
    main()
