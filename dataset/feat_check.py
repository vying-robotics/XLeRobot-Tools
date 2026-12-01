"""Will a real-robot recording merge with an existing dataset (e.g. simulated demos)?
    Builds features lerobot-record would write for XLeRobot (configuration only: no port or camera is opened)
    and compares them with a dataset's meta/info.json,
    same checks LeRobot's merge does: keys, dtypes, shapes, names, robot type, and fps

    python3 feat_check.py ~/.cache/huggingface/lerobot/local/my_sim_dataset
    python3 feat_check.py <dataset> --cameras head left_wrist right_wrist --width 640 --height 480 --fps 30
"""

import argparse
import inspect
import json
from pathlib import Path

import lerobot_robot_xlerobot_2wheels as plugin
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

try:  # helper moved between LeRobot 0.7.0 and 0.7.1
    from lerobot.utils.feature_utils import hw_to_dataset_features
except ImportError:
    from lerobot.datasets.feature_utils import hw_to_dataset_features

BOOKKEEPING = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def robot_features(cameras: list[str], width: int, height: int, fps: int) -> tuple[str, dict]:
    """(robot type, dataset features) of plugin's robot class, built without connecting"""
    classes = {name: obj for name, obj in vars(plugin).items() if inspect.isclass(obj)}
    config_class = next(c for n, c in classes.items() if n.lower().endswith("config"))
    robot_class = next(
        c for n, c in classes.items() if hasattr(c, "observation_features") and "Config" not in n and "Client" not in n
    )
    camera_configs = {
        name: OpenCVCameraConfig(index_or_path=f"/dev/cam_{name}", width=width, height=height, fps=fps)
        for name in cameras
    }
    robot = robot_class(config_class(id="feat_check", use_head=False, use_degrees=True, cameras=camera_configs))
    features = {
        **hw_to_dataset_features(robot.action_features, "action", True),
        **hw_to_dataset_features(robot.observation_features, "observation", True),
    }
    return robot.name, features


def summary(feature: dict) -> tuple:
    """The parts of a feature that must match for a merge (video encoding details may differ)"""
    return feature.get("dtype"), list(feature.get("shape") or []), feature.get("names")


def compatible(a: dict, b: dict) -> bool:
    return summary(a) == summary(b)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="dataset folder (containing meta/info.json)")
    parser.add_argument("--cameras", nargs="+", default=["head", "left_wrist", "right_wrist"])
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    info = json.loads((Path(args.dataset).expanduser() / "meta" / "info.json").read_text())
    dataset_features = {k: v for k, v in info["features"].items() if k not in BOOKKEEPING}
    robot_type, features = robot_features(args.cameras, args.width, args.height, args.fps)

    print(
        f"robot type: {robot_type} vs dataset {info['robot_type']}: "
        f"{'OK' if robot_type == info['robot_type'] else 'DIFF'}"
    )
    print(f"fps: {args.fps} vs dataset {info['fps']}: {'OK' if args.fps == info['fps'] else 'DIFF'}")
    for key in sorted(set(features) | set(dataset_features)):
        mine, theirs = features.get(key, {}), dataset_features.get(key, {})
        same = compatible(mine, theirs)
        print(f"  {key}: {'OK' if same else 'DIFF'}")
        if not same:
            print(f"    robot:   {summary(mine)}\n    dataset: {summary(theirs)}")


if __name__ == "__main__":
    main()
