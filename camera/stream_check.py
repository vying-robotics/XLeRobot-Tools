#!/usr/bin/env python3
"""Stream several USB cameras together and report dropped frames and USB disconnects.

    python3 stream_check.py ~/cams/head ~/cams/left_wrist ~/cams/right_wrist            # 120 s, all at once
    python3 stream_check.py ~/cams/head ~/cams/left_wrist --seconds 30 --stagger 2      # start 2 s apart

Per camera: frames read, frame rate, read failures, longest gap between frames (after first frame).
Kernel USB events (disconnects, ports that can't be enabled) during the run from journalctl, if readable.
"""
import argparse
import os
import subprocess
import threading
import time

import cv2


def stream(path, seconds, delay, width, height, fps, out):
    time.sleep(delay)
    cap = cv2.VideoCapture(os.path.expanduser(path), cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    frames = failures = 0
    worst = 0.0
    start = last = time.time()
    while time.time() - start < seconds:
        ok, _ = cap.read()
        now = time.time()
        if ok:
            frames += 1
            worst = max(worst, now - last) if frames > 1 else 0.0
            last = now
        else:
            failures += 1
            time.sleep(0.05)
    cap.release()
    out[path] = (frames, failures, frames / seconds, worst)


def usb_events(since):
    try:
        log = subprocess.run(["journalctl", "-k", "--since", since, "--no-pager"], capture_output=True, text=True,
                             timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    keys = ("USB disconnect", "Cannot enable", "unable to enumerate", "over-current")
    return [line for line in log.splitlines() if any(k in line for k in keys)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cameras", nargs="+", help="device paths (/dev/videoN, by-path links, ~/cams/<name>)")
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--stagger", type=float, default=0.0, help="s between camera starts")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    since = time.strftime("%Y-%m-%d %H:%M:%S")
    out = {}
    threads = [threading.Thread(target=stream, args=(c, args.seconds, i * args.stagger, args.width, args.height,
                                                     args.fps, out)) for i, c in enumerate(args.cameras)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for c in args.cameras:
        frames, failures, rate, worst = out[c]
        print(f"{c:40s} {frames:6d} frames  {rate:5.1f} fps  {failures} read failures  longest gap {worst * 1000:.0f} ms")
    events = usb_events(since)
    if events is None:
        print("kernel USB events: journalctl not readable")
    else:
        print(f"kernel USB events during the run: {len(events)}")
        for line in events[:10]:
            print("  " + line[:140])


if __name__ == "__main__":
    main()
