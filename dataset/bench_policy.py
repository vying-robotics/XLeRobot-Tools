#!/usr/bin/env python3
"""How fast does a trained LeRobot policy run on this machine?
    Times inference with realistic inputs (no robot, no simulator):
        12 arm joints + 2 base velocities and three 480x640 RGB cameras, random values

Uses same path as a rollout:
    build_inference_frame -> preprocessor -> select_action -> postprocessor.
Steps that compute a new action chunk are reported separately from steps served from chunk queue

    python3 bench_policy.py runs/act_run/checkpoints/last/pretrained_model
    python3 bench_policy.py <smolvla checkpoint> --task "Pick up the cup" \\
        --rename-map '{"observation.images.head": "observation.images.camera1", ...}'
"""

import argparse
import json
import time

import numpy as np
import torch

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ARM_KEYS = [f"{side}_arm_{joint}.pos" for side in ("left", "right") for joint in JOINTS]
BASE_KEYS = ["x.vel", "theta.vel"]
CAMERAS, HEIGHT, WIDTH = ("head", "left_wrist", "right_wrist"), 480, 640
CONTROL_HZ = 30


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", help="checkpoint's pretrained_model folder")
    parser.add_argument(
        "--task", default="Pick up the object and place it on the pad", help="language instruction (VLAs)"
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--rename-map", type=json.loads, default=None, help="observation renaming used in training")
    parser.add_argument("--n-action-steps", type=int, default=None, help="override the checkpoint's")
    parser.add_argument("--temporal-ensemble", type=float, default=None, help="ACT temporal ensembling coefficient")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.policies.utils import build_inference_frame, make_robot_action

    try:  # helper moved between LeRobot 0.7.0 and 0.7.1
        from lerobot.utils.feature_utils import hw_to_dataset_features
    except ImportError:
        from lerobot.datasets.feature_utils import hw_to_dataset_features

    config = PreTrainedConfig.from_pretrained(args.policy)
    if args.temporal_ensemble is not None:
        config.temporal_ensemble_coeff, config.n_action_steps = args.temporal_ensemble, 1
    if args.n_action_steps is not None:
        config.n_action_steps = args.n_action_steps

    t = time.time()
    policy = get_policy_class(config.type).from_pretrained(args.policy, config=config).to(args.device).eval()
    overrides = {"device_processor": {"device": args.device}}
    if args.rename_map:
        overrides["rename_observations_processor"] = {"rename_map": args.rename_map}
    preprocess, postprocess = make_pre_post_processors(
        policy.config, pretrained_path=args.policy, preprocessor_overrides=overrides
    )

    parameters = sum(p.numel() for p in policy.parameters()) / 1e6
    print(
        f"{config.type}: loaded in {time.time() - t:.1f} s, {parameters:.0f} M params, "
        f"chunk {getattr(config, 'chunk_size', '?')}, n_action_steps {config.n_action_steps}"
    )

    state = {key: float for key in ARM_KEYS + BASE_KEYS}
    features = {
        **hw_to_dataset_features(state, "action", True),
        **hw_to_dataset_features(state | {c: (HEIGHT, WIDTH, 3) for c in CAMERAS}, "observation", True),
    }
    rng = np.random.default_rng(0)

    def random_observation() -> dict:
        observation = {key: float(rng.uniform(-30, 30)) for key in ARM_KEYS} | {key: 0.0 for key in BASE_KEYS}
        return observation | {c: rng.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8) for c in CAMERAS}

    def synchronize():
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()

    policy.reset()
    step_ms = []
    for _ in range(args.steps):
        observation = random_observation()
        synchronize()
        t = time.perf_counter()
        batch = build_inference_frame(observation, args.device, features, task=args.task, robot_type="xlerobot_2wheels")

        with torch.inference_mode():
            action = postprocess(policy.select_action(preprocess(batch)))
        make_robot_action(action, features)
        synchronize()
        step_ms.append((time.perf_counter() - t) * 1000)

    times = np.array(step_ms[5:])  # skip warm-up
    if config.n_action_steps > 1:  # chunk steps are the slow outliers
        median = np.median(times)
        chunk_steps, queue_steps = times[times > 3 * median], times[times <= 3 * median]
    else:
        chunk_steps = queue_steps = times

    print(
        f"per step (queue): median {np.median(queue_steps):.1f} ms | chunk steps: {len(chunk_steps)} x median "
        f"{np.median(chunk_steps):.0f} ms, max {chunk_steps.max():.0f} ms"
    )
    print(
        f"average over {len(times)} steps: {times.mean():.1f} ms/step -> {1000 / times.mean():.0f} Hz possible "
        f"(control at {CONTROL_HZ} Hz = {1000 / CONTROL_HZ:.0f} ms)"
    )

    if args.device.startswith("cuda"):
        print(f"GPU memory peak: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
