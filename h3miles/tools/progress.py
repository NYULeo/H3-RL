"""How a GRPO run is doing, from the ``metrics.jsonl`` its recipe writes. Reads files only; safe during the run.

    python -m h3miles.tools.progress /abs/runs/grpo/my_run            # one table
    python -m h3miles.tools.progress /abs/runs/grpo/my_run --follow   # again every minute

The evaluation rows are the ones to judge the run by: the same held-out clips and seeds every time, step 0 being the
model before training. The training reward moves with whichever prompts a step draws.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

PARTS = ("geometry", "appearance", "leakage")


def read(path: Path) -> dict[str, dict[int, dict[str, float]]]:
    """``{"rollout" | "eval" | "perf": {step: metrics}, "train": {update: metrics}}``."""
    out: dict = {k: defaultdict(dict) for k in ("rollout", "eval", "train")}
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:  # the line being written right now
            continue
        kind = str(row.get("step_key", "")).split("/")[0]
        step = row.get(f"{kind}/step")
        if kind in out and step is not None:
            out[kind][int(step)].update(row)
    return out


def eval_scores(row: dict) -> dict[str, float]:
    """``eval/<dataset>/<name>`` without the dataset (the recipe has one)."""
    return {k.split("/")[2]: v for k, v in row.items() if k.startswith("eval/") and k.count("/") == 2}


def _cells(values, width: int = 11) -> str:
    return "".join(f"{'-':>{width}}" if v is None else f"{v:>{width}.4g}" for v in values)


def warnings(data: dict) -> list[str]:
    out = []
    steps = sorted(data["rollout"])
    if steps:
        last = data["rollout"][steps[-1]]
        if last.get("rollout/reward/failed_mean"):
            out.append(
                "some videos of the last step could not be scored (look for 'task reward failed for' in the log)"
            )
        if last.get("rollout/reward/group_std_avg", 1.0) < 1e-3:
            out.append("the 8 videos of a prompt score almost the same: little signal to learn from")
    recent = [data["train"][s] for s in sorted(data["train"])[-6:]]
    clip = [r["train/clipfrac"] for r in recent if "train/clipfrac" in r]
    if clip and sum(clip) / len(clip) > 0.8:
        out.append("most samples are being clipped: the learning rate is probably too high")
    evals = [eval_scores(data["eval"][s]) for s in sorted(data["eval"])]
    if len(evals) > 1:
        for part in PARTS:
            if part in evals[0] and evals[-1].get(part, 1.0) < evals[0][part] - 0.05:
                out.append(f"{part} is falling on the held-out clips: another reward may be winning at its expense")
    return out


def render(data: dict, total: int | None = None, last: int = 12) -> str:
    lines = []
    if data["eval"]:
        lines += [
            "held-out clips (same clips and seeds each time)",
            f"  {'step':>5}{'total':>11}" + "".join(f"{p:>11}" for p in PARTS),
        ]
        for step in sorted(data["eval"]):
            e = eval_scores(data["eval"][step])
            lines.append(f"  {step:>5}" + _cells([e.get("total"), *(e.get(p) for p in PARTS)]))
        lines.append("")
    steps = sorted(data["rollout"])
    heads = ("reward", *PARTS, "group std", "min/step")
    lines += ["training steps", f"  {'step':>5}" + "".join(f"{h:>11}" for h in heads)]
    for step in steps[-last:]:
        r = data["rollout"][step]
        seconds = r.get("perf/step_time")
        lines.append(
            f"  {step:>5}"
            + _cells(
                [
                    r.get("rollout/reward/raw_mean"),
                    *(r.get(f"rollout/reward/{p}_mean") for p in PARTS),
                    r.get("rollout/reward/group_std_avg"),
                    None if seconds is None else seconds / 60,
                ]
            )
        )
    if data["train"]:
        lines += ["", "updates", f"  {'':>5}{'loss':>11}{'grad norm':>11}{'|dlogp|':>11}{'clipped':>11}"]
        for step in sorted(data["train"])[-last // 2 :]:
            r = data["train"][step]
            keys = ("loss", "grad_norm", "log_prob_mean_abs_diff", "clipfrac")
            lines.append(f"  {step:>5}" + _cells([r.get(f"train/{k}") for k in keys]))
    times = [data["rollout"][s]["perf/step_time"] for s in steps if "perf/step_time" in data["rollout"][s]][-5:]
    if times and total and steps:
        hours = max(0, total - steps[-1] - 1) * sum(times) / len(times) / 3600
        lines += [
            "",
            f"step {steps[-1] + 1} of {total}; about {hours:.1f} h left (without evaluations)",
        ]
    lines += [f"WARNING: {w}" for w in warnings(data)]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="the run folder (or its metrics.jsonl)")
    p.add_argument("--total", type=int, default=80, help="the run's --num-rollout, for the time left")
    p.add_argument("--last", type=int, default=12)
    p.add_argument("--follow", action="store_true")
    a = p.parse_args(argv)
    path = Path(a.run)
    path = path / "metrics.jsonl" if path.is_dir() else path
    while True:
        print(render(read(path), a.total, a.last) if path.exists() else f"{path} not there yet", flush=True)
        if not a.follow:
            return 0
        time.sleep(60)
        print("\n" + time.strftime("--- %H:%M:%S"))


if __name__ == "__main__":
    raise SystemExit(main())
