"""Can this machine write LeRobot datasets fast enough to record?
    Writes two 3 s episodes with XLeRobot's features
    (12 arm joints + 2 base velocities, three 640x480 cameras, synthetic data: no hardware),
    encodes the videos,
    reads them back,
    and reports add_frame time (must stay well under one frame, 33 ms at 30 fps)
    and save time per episode.

    python3 dataset_test.py
"""

import shutil
import time
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import HF_LEROBOT_HOME

try:  # helpers moved between LeRobot 0.7.0 and 0.7.1
    from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features
except ImportError:
    from lerobot.datasets.feature_utils import build_dataset_frame, hw_to_dataset_features

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
STATE_KEYS = [f"{side}_arm_{joint}.pos" for side in ("left", "right") for joint in JOINTS] + ["x.vel", "theta.vel"]
CAMERAS, HEIGHT, WIDTH, FPS = ("head", "left_wrist", "right_wrist"), 480, 640, 30
EPISODES, SECONDS = 2, 3
REPO = "local/dataset_write_test"


def synthetic_frame(i: int, episode: int, grid) -> dict:
    """Smoothly changing joints and moving colour gradients, so video encoder has realistic work"""
    yy, xx = grid
    frame = {key: float(np.sin(i / 10 + j)) * 30 for j, key in enumerate(STATE_KEYS)}
    for c, camera in enumerate(CAMERAS):
        frame[camera] = np.stack(
            [(xx + 4 * i + 50 * c) % 256, (yy + 2 * i) % 256, np.full((HEIGHT, WIDTH), 40 * episode + 60)], axis=-1
        ).astype(np.uint8)
    return frame


def main():
    state = {key: float for key in STATE_KEYS}
    features = {
        **hw_to_dataset_features(state, "action", True),
        **hw_to_dataset_features(state | {c: (HEIGHT, WIDTH, 3) for c in CAMERAS}, "observation", True),
    }
    root = HF_LEROBOT_HOME / REPO
    shutil.rmtree(root, ignore_errors=True)
    dataset = LeRobotDataset.create(
        REPO,
        fps=FPS,
        features=features,
        root=root,
        robot_type="xlerobot_2wheels",
        use_videos=True,
        image_writer_threads=4,
    )

    grid = np.mgrid[0:HEIGHT, 0:WIDTH]
    add_ms, save_s = [], []
    for episode in range(EPISODES):
        for i in range(SECONDS * FPS):
            observation = synthetic_frame(i, episode, grid)
            action = {key: observation[key] for key in STATE_KEYS}
            t = time.perf_counter()
            dataset.add_frame(
                {
                    **build_dataset_frame(dataset.features, observation, prefix="observation"),
                    **build_dataset_frame(dataset.features, action, prefix="action"),
                    "task": "test",
                }
            )
            add_ms.append((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        dataset.save_episode()
        save_s.append(time.perf_counter() - t)
    dataset.finalize()

    videos = sorted(Path(root).rglob("*.mp4"))
    print(
        f"wrote {EPISODES} episodes x {SECONDS * FPS} frames: add_frame median {np.median(add_ms):.1f} ms "
        f"(max {max(add_ms):.0f}; budget {1000 / FPS:.0f} ms), save_episode {', '.join(f'{s:.1f}' for s in save_s)} s"
    )
    print(f"{len(videos)} video files, {sum(v.stat().st_size for v in videos) / 1e6:.1f} MB")

    readback = LeRobotDataset(REPO, root=root)
    first, last = readback[0], readback[len(readback) - 1]
    image = first["observation.images.head"]
    print(
        f"read back {len(readback)} frames, {readback.num_episodes} episodes; "
        f"head image {tuple(image.shape)} {image.dtype}, "
        f"state {tuple(first['observation.state'].shape)}; last frame from episode {int(last['episode_index'])}"
    )
    shutil.rmtree(root)
    print("test dataset removed")


if __name__ == "__main__":
    main()
