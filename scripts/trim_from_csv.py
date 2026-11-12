"""Cut the end of each episode of a LeRobot dataset at frames listed in a CSV.

The CSV needs `episode_index` and `garder_jusqua_frame` columns. Frames
0 .. garder_jusqua_frame-1 are kept; episodes missing from the CSV are kept whole.

Usage (conda env `lerobot`):
    python scripts/trim_from_csv.py SRC_REPO DST_REPO coupes_apres_lacher.csv [--dry-run]
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trim_dataset import DEFAULT_KEYS  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("cuts_csv")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    with open(args.cuts_csv) as f:
        cuts = {int(r["episode_index"]): int(r["garder_jusqua_frame"]) for r in csv.DictReader(f)}

    src = LeRobotDataset(args.src)
    ep_col = np.array(src.hf_dataset.with_format(None)["episode_index"])

    plan = []
    for ep in range(src.meta.total_episodes):
        idx = np.nonzero(ep_col == ep)[0]
        end = min(cuts.get(ep, len(idx)), len(idx))
        plan.append((ep, idx[:end]))
        print(f"ep {ep:3d}: {len(idx)} -> {end} frames")
    print(f"total: {len(ep_col)} -> {sum(len(r) for _, r in plan)} frames")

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
        print(f"saved source ep {ep} as new ep {dst.meta.total_episodes - 1}", flush=True)
    dst.finalize()
    print(f"done: {args.dst}, {dst.meta.total_episodes} episodes, {dst.meta.total_frames} frames")


if __name__ == "__main__":
    main()
