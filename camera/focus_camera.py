#!/usr/bin/env python3
"""Live focus helper for the robot's cameras (screw-in lenses, focused by turning the lens)

Shows the camera image with a sharpness score for the boxed center region (variance of the Laplacian): turn the lens
slowly through focus and stop where the score peaks. Hold something with fine detail (printed text) in the box at the
working distance: about 15 cm for the wrist cameras, the table about 0.7 m away for the head camera. More light gives
a steadier score. Then lock the lens thread (a dab of glue or nail polish) so the focus can't drift

    source ~/anaconda3/etc/profile.d/conda.sh && conda activate lerobot
    python camera/focus_camera.py left_wrist      # head, left_wrist, right_wrist (udev names), or a /dev/video* path

Keys: r = reset the best score, q / Esc = quit
"""

import argparse
import tkinter as tk

import cv2
from PIL import Image, ImageTk


def main() -> None:
    parser = argparse.ArgumentParser(description="Live camera focus helper.")
    parser.add_argument("camera", help="head, left_wrist, right_wrist, or a device path")
    args = parser.parse_args()
    device = args.camera if args.camera.startswith("/dev/") else f"/dev/cam_{args.camera}"

    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {device}")

    root = tk.Tk()
    root.title(f"focus: {device}")
    view = tk.Label(root)
    view.pack()
    state = {"score": 0.0, "best": 0.0}

    def reset(_event=None):
        state["best"] = 0.0

    def quit_(_event=None):
        cap.release()
        root.destroy()

    root.bind("r", reset)
    root.bind("q", quit_)
    root.bind("<Escape>", quit_)
    root.protocol("WM_DELETE_WINDOW", quit_)

    def update():
        ok, frame = cap.read()
        if ok:
            h, w = frame.shape[:2]
            x0, y0, x1, y1 = int(w * 0.3), int(h * 0.3), int(w * 0.7), int(h * 0.7)
            gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            score = cv2.Laplacian(gray, cv2.CV_64F).var()
            state["score"] = 0.7 * state["score"] + 0.3 * score  # smoothed for a steadier readout
            state["best"] = max(state["best"], state["score"])
            near_best = state["score"] >= 0.95 * state["best"]
            color = (0, 220, 0) if near_best else (0, 200, 255)  # green near the best, orange otherwise
            cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
            cv2.putText(frame, f"sharpness {state['score']:7.1f}   best {state['best']:7.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            bar = int((w - 20) * min(state["score"] / max(state["best"], 1e-6), 1.0))
            cv2.rectangle(frame, (10, h - 25), (10 + bar, h - 10), color, -1)
            cv2.putText(frame, "r = reset best, q = quit", (10, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1)
            image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            view.configure(image=image)
            view.image = image  # keep a reference so Tk doesn't drop it
        root.after(15, update)

    update()
    root.mainloop()


if __name__ == "__main__":
    main()
