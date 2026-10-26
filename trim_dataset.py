"""Trim the idle start of each episode of a LeRobot dataset (and optionally drop episodes).

An episode starts at the first frame where the action moves more than THRESH
(degrees) away from its first value, minus MARGIN frames.
With --end-margin, it ends END_MARGIN frames after the last frame where the action
is more than THRESH away from its last value.

Usage (conda env `lerobot`):
    python trim_dataset.py SRC_REPO DST_REPO [--drop 0 8 14] [--thresh 2] [--margin 10] [--end-margin 19] [--dry-run]
"""

import argparse

import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset

DEFAULT_KEYS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def trim_start(actions: np.ndarray, thresh: float, margin: int) -> int:
    dev = np.abs(actions - actions[0]).max(axis=1)
    moving = np.nonzero(dev > thresh)[0]
    if len(moving) == 0:
        return 0
    return max(0, int(moving[0]) - margin)


def trim_end(actions: np.ndarray, thresh: float, margin: int) -> int:
    """Exclusive end index."""
    dev = np.abs(actions - actions[-1]).max(axis=1)
    moving = np.nonzero(dev > thresh)[0]
    if len(moving) == 0:
        return len(actions)
    return min(len(actions), int(moving[-1]) + 1 + margin)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--drop", type=int, nargs="*", default=[])
    p.add_argument("--thresh", type=float, default=2.0)
    p.add_argument("--margin", type=int, default=10)
    p.add_argument("--end-margin", type=int, default=None, help="also trim the idle end")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    src = LeRobotDataset(args.src)
    hf = src.hf_dataset.with_format(None)
    ep_col = np.array(hf["episode_index"])
    actions = np.stack(hf["action"])

    plan = []
    for ep in range(src.meta.total_episodes):
        if ep in args.drop:
            print(f"ep {ep:3d}: DROPPED")
            continue
        idx = np.nonzero(ep_col == ep)[0]
        start = trim_start(actions[idx], args.thresh, args.margin)
        end = len(idx)
        if args.end_margin is not None:
            end = start + trim_end(actions[idx[start:]], args.thresh, args.end_margin)
        plan.append((ep, idx[start:end]))
        print(f"ep {ep:3d}: {len(idx)} -> {end - start} frames (cut start {start}, end {len(idx) - end})")

    if args.dry_run:
        return

    dst = LeRobotDataset.create(
        repo_id=args.dst,
        fps=src.fps,
        features=src.meta.features,
        robot_type=src.meta.robot_type,
        use_videos=len(src.meta.video_keys) > 0,
        image_writer_threads=8,
    )
    cam_keys = set(src.meta.camera_keys)
    for ep, rows in plan:
        for i in rows:
            item = src[int(i)]
            frame = {"task": item["task"]}
            for k in src.meta.features:
                if k in DEFAULT_KEYS:
                    continue
                v = item[k]
                if k in cam_keys:  # CHW float [0,1] -> HWC uint8
                    v = (v.permute(1, 2, 0) * 255).round().clamp(0, 255).to(torch.uint8).numpy()
                elif isinstance(v, torch.Tensor):
                    v = v.numpy()
                frame[k] = v
            dst.add_frame(frame)
        dst.save_episode()
        print(f"saved source ep {ep} as new ep {dst.meta.total_episodes - 1}")
    dst.finalize()
    print(f"done: {args.dst}, {dst.meta.total_episodes} episodes, {dst.meta.total_frames} frames")


if __name__ == "__main__":
    main()
