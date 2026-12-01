"""Can this machine record the robot's cameras?
    Records one 5 s episode from cameras into a throwaway LeRobot dataset,
    then reports achieved frame rate, per-frame time, save time, and mid-episode brightness per camera

    python3 camrec_test.py head=/dev/video0 left_wrist=/dev/video2 right_wrist=/dev/video4
    python3 camrec_test.py head=/dev/cam_head --fps 30 --width 640 --height 480
"""

import argparse
import shutil
import time

import numpy as np
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import HF_LEROBOT_HOME

try:  # helpers moved between LeRobot 0.7.0 and 0.7.1
    from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features
except ImportError:
    from lerobot.datasets.feature_utils import build_dataset_frame, hw_to_dataset_features

SECONDS = 5
REPO = "local/camrec_test"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cameras", nargs="+", help="name=device pairs")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    devices = dict(pair.split("=", 1) for pair in args.cameras)

    cameras = {
        name: OpenCVCamera(
            OpenCVCameraConfig(index_or_path=device, width=args.width, height=args.height, fps=args.fps, fourcc="MJPG")
        )
        for name, device in devices.items()
    }
    for camera in cameras.values():
        camera.connect()
    # one dummy state/action value: datasets need both
    features = hw_to_dataset_features(
        {name: (args.height, args.width, 3) for name in cameras} | {"x": float}, "observation", True
    )
    features |= hw_to_dataset_features({"x": float}, "action", True)
    root = HF_LEROBOT_HOME / REPO
    shutil.rmtree(root, ignore_errors=True)
    dataset = LeRobotDataset.create(
        REPO, fps=args.fps, features=features, root=root, use_videos=True, image_writer_threads=4
    )

    frame_ms = []
    start = time.perf_counter()
    for _ in range(SECONDS * args.fps):
        t = time.perf_counter()
        observation = {name: camera.async_read(timeout_ms=200) for name, camera in cameras.items()} | {"x": 0.0}
        dataset.add_frame(
            {
                **build_dataset_frame(dataset.features, observation, prefix="observation"),
                **build_dataset_frame(dataset.features, {"x": 0.0}, prefix="action"),
                "task": "camera test",
            }
        )

        elapsed = time.perf_counter() - t
        frame_ms.append(elapsed * 1000)
        time.sleep(max(0.0, 1 / args.fps - elapsed))

    rate = SECONDS * args.fps / (time.perf_counter() - start)
    t = time.perf_counter()
    dataset.save_episode()
    dataset.finalize()
    save_s = time.perf_counter() - t
    for camera in cameras.values():
        camera.disconnect()

    readback = LeRobotDataset(REPO, root=root)
    frame = readback[len(readback) // 2]
    brightness = {name: round(float(frame[f"observation.images.{name}"].mean()), 3) for name in cameras}

    print(
        f"recorded {len(readback)} frames at {rate:.1f} fps; read + add per frame median {np.median(frame_ms):.1f} ms "
        f"(max {max(frame_ms):.0f}); save {save_s:.1f} s"
    )
    print("mid-episode brightness (0-1) per camera:", brightness)
    shutil.rmtree(root)
    print("test dataset removed")


if __name__ == "__main__":
    main()
