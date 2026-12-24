"""Score saved evaluation videos with a reward config, without the generator: does the reward agree with your eyes?

    python -m h3miles.tools.score_videos --rows /abs/data/h3/eval_8.jsonl \
        --videos /abs/runs/look_00/videos/eval_0 /abs/runs/look_40/videos/eval_0

Each folder is what ``--save-eval-media-dir`` wrote for the same evaluation rows (``..._<row>.mp4``). It prints the mean
scores of each folder, and how often the first folder beats each of the others. Watch the videos, decide which folder is
better, put it first: a reward that disagrees would train the model toward the worse one.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from .. import typed_yaml
from ..data.media import read_video
from ..rewards.config import load_rewards_config
from .check_rewards import DEFAULT_CONFIG, win

PARTS = ("total", "geometry", "appearance", "leakage")


def by_row(folder: Path) -> dict[int, Path]:
    found = {int(m.group(1)): p for p in folder.glob("*.mp4") if (m := re.search(r"_(\d+)$", p.stem))}
    if not found:
        raise SystemExit(f"no ..._<row>.mp4 in {folder}")
    return found


def main(argv: list[str] | None = None) -> int:
    from ..rewards.miles_rm import TaskRewardActor

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", required=True, help="the evaluation rows the videos were made from (eval_<n>.jsonl)")
    p.add_argument("--videos", required=True, nargs="+", help="folders of evaluation videos, the best one first")
    p.add_argument("--rewards", default=str(DEFAULT_CONFIG))
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    metas = [json.loads(x)["metadata"]["h3miles"] for x in Path(a.rows).read_text().splitlines() if x.strip()]
    folders = [Path(v) for v in a.videos]
    files = [by_row(f) for f in folders]
    rows = sorted(set.intersection(*(set(f) for f in files)) & set(range(len(metas))))
    if not rows:
        raise SystemExit("the folders have no row in common")
    cfg = typed_yaml.to_dict(load_rewards_config(a.rewards))
    use_gpu = a.device == "cuda" or (a.device == "auto" and torch.cuda.is_available())
    cfg["pool"]["gpus_per_worker"] = 1.0 if use_gpu else 0.0
    actor = TaskRewardActor(config=cfg)
    actor.reward.load()
    scores: list[list[dict]] = [[] for _ in folders]
    for row in rows:
        for out, videos in zip(scores, files, strict=True):
            frames = torch.from_numpy(np.ascontiguousarray(read_video(videos[row])[0])).permute(3, 0, 1, 2)
            out.append(actor.score_one(frames, {"meta": metas[row]}))
        print(f"row {row}: " + "  ".join(f"{out[-1]['total']:.3f}" for out in scores), flush=True)

    keys = [k for k in scores[0][0] if not k.startswith("time") and k != "failed"]
    keys = [*PARTS, *sorted(k for k in keys if "/" in k and any(s[k] for out in scores for s in out))]
    print(f"\nmean of {len(rows)} clips\n{'':28}" + "".join(f"{f'folder {i + 1}':>10}" for i in range(len(folders))))
    for k in keys:
        print(f"{k:28}" + "".join(f"{np.nanmean([s.get(k, float('nan')) for s in out]):>10.3f}" for out in scores))
    for i, f in enumerate(folders):
        print(f"folder {i + 1}: {f}")
    agrees = True
    for i, out in enumerate(scores[1:], 2):
        rate = float(np.mean([win(x["total"], y["total"]) for x, y in zip(scores[0], out, strict=True)]))
        agrees &= rate > 0.5
        print(f"folder 1 beats folder {i} on {100 * rate:.0f}% of the clips")
    if len(folders) > 1:
        print("REWARD AGREES" if agrees else "REWARD DISAGREES: it prefers a folder you did not put first")
    return 0 if agrees else 1


if __name__ == "__main__":
    raise SystemExit(main())
