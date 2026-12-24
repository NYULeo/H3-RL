"""Does the reward rank right from wrong on your data? Run it before a long GRPO run.

    python -m h3miles.tools.check_rewards --data-dir /abs/data/h3 --num 8

For a few clips it scores the real target video and five fakes, one per failure mode the reward is meant to catch:

* ``leak``       the white-model render itself (gray, untextured)             -> leakage should be lower
* ``copy_paste`` one scene reference held still for the whole clip            -> geometry should be lower
* ``slideshow``  the first scene reference held still, then a cut to the last   -> geometry should be lower
* ``grain``      the target blurred, then covered with film grain              -> leakage should be lower
* ``crosstalk``  the target with scene texture pasted onto the object region  -> appearance should be lower

GRPO only learns from the *order* of the scores, so the check is a win rate: how often the target beats the fake, on the
total and on the component meant for that failure. It exits with 1 when one of them is below ``--min-win``. It also
prints which optional inputs (masks, depth, poses, panorama) the rows carry, since the reward is weaker without them.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .. import typed_yaml
from ..data.media import read_video
from ..rewards.config import load_rewards_config

FAKES = {
    "leak": "leakage",
    "copy_paste": "geometry",
    "slideshow": "geometry",
    "grain": "leakage",
    "crosstalk": "appearance",
}
OPTIONAL = ("object_mask", "hand_mask", "white_model_depth", "camera_c2w", "panorama", "target_video")
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "rewards.yaml"


def load_rows(data_dir: Path, num: int) -> tuple[list[dict], dict[str, float]]:
    """``num`` rows spread over ``grpo.jsonl``, and the share of all rows that carry each optional input."""
    lines = [x for x in (data_dir / "grpo.jsonl").read_text().splitlines() if x.strip()]
    if not lines:
        raise SystemExit(f"{data_dir}/grpo.jsonl is empty")
    metas = [json.loads(x)["metadata"]["h3miles"] for x in lines]
    coverage = {k: sum(bool(m.get(k)) for m in metas) / len(metas) for k in OPTIONAL}
    coverage["clips"] = len({m["sample_id"] for m in metas})
    picks = np.unique(np.linspace(0, len(metas) - 1, min(num, len(metas))).round().astype(int))
    return [metas[i] for i in picks], coverage


def _still(path: str, hw: tuple[int, int], frames: int) -> torch.Tensor:
    """An image scaled to cover ``hw``, center-cropped and repeated: ``(3, T, H, W)`` uint8."""
    from PIL import Image

    x = torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1)[None].float()
    scale = max(hw[0] / x.shape[-2], hw[1] / x.shape[-1])
    size = (math.ceil(x.shape[-2] * scale), math.ceil(x.shape[-1] * scale))
    x = F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)
    top, left = (size[0] - hw[0]) // 2, (size[1] - hw[1]) // 2
    x = x[..., top : top + hw[0], left : left + hw[1]].round().clamp(0, 255).to(torch.uint8)
    return x[0, :, None].expand(3, frames, *hw)


def _grain(video: torch.Tensor, sigma: float = 12.0) -> torch.Tensor:
    """Real detail blurred away and replaced by noise that is new in every frame: ``(3, T, H, W)`` uint8."""
    x = video.permute(1, 0, 2, 3).float()
    ramp = torch.exp(-(torch.arange(-3, 4).float() ** 2) / (2 * 1.1**2))
    ramp = (ramp / ramp.sum()).expand(3, 1, 7)
    x = F.conv2d(F.pad(x, (3, 3, 0, 0), mode="replicate"), ramp[:, :, None], groups=3)
    x = F.conv2d(F.pad(x, (0, 0, 3, 3), mode="replicate"), ramp[..., None], groups=3)
    noise = sigma * torch.randn(x.shape[0], 1, *x.shape[-2:], generator=torch.Generator().manual_seed(0))
    return (x + noise).round().clamp(0, 255).to(torch.uint8).permute(1, 0, 2, 3)


def make_variants(meta: dict) -> dict[str, torch.Tensor]:
    """``{name: (3, T, H, W) uint8}``; a fake whose inputs the row lacks is left out."""

    def video(path: str) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(read_video(path)[0])).permute(3, 0, 1, 2)

    white = video(meta["white_model_video"])
    out = {"leak": white}
    frames, hw = white.shape[1], tuple(white.shape[-2:])
    still = _still(meta["scene_refs"][0], hw, frames) if meta.get("scene_refs") else None
    if still is not None:
        out["copy_paste"] = still
    if len(meta.get("scene_refs") or []) > 1:
        last = _still(meta["scene_refs"][-1], hw, frames)
        out["slideshow"] = torch.cat([still[:, : frames // 2], last[:, frames // 2 :]], dim=1)
    if meta.get("target_video"):
        target = video(meta["target_video"])
        out["target"] = target
        out["grain"] = _grain(target)
        if still is not None and meta.get("object_mask"):
            mask = torch.from_numpy(np.load(meta["object_mask"])["masks"].astype(bool))
            t = min(target.shape[1], mask.shape[0], frames)
            if tuple(mask.shape[-2:]) == hw and mask[:t].any():
                out["crosstalk"] = torch.where(mask[None, :t], still[:, :t], target[:, :t])
    return out


def win(a: float, b: float) -> float:
    return 0.5 if a == b or math.isnan(a) or math.isnan(b) else float(a > b)


def summarize(scores: list[dict[str, dict[str, float]]], min_win: float) -> dict:
    """Mean scores per variant, and the target's win rates over each fake."""
    names = ["target", *FAKES]
    parts = ("total", "geometry", "appearance", "leakage")
    report: dict = {"means": {}, "wins": {}, "ok": True}
    for name in names:
        rows = [s[name] for s in scores if name in s]
        if rows:
            report["means"][name] = {p: float(np.nanmean([r.get(p, float("nan")) for r in rows])) for p in parts}
    for fake, part in FAKES.items():
        pairs = [(s["target"], s[fake]) for s in scores if "target" in s and fake in s]
        if not pairs:
            continue
        nan = float("nan")
        total = float(np.mean([win(t["total"], f["total"]) for t, f in pairs]))
        own = float(np.mean([win(t.get(part, nan), f.get(part, nan)) for t, f in pairs]))
        ok = total >= min_win and own >= min_win
        report["wins"][fake] = {"component": part, "total": total, "own": own, "pairs": len(pairs), "ok": ok}
        report["ok"] &= ok
    report["ok"] = bool(report["ok"] and report["wins"])
    return report


def render(report: dict, coverage: dict, seconds: float, backends: str, device: str) -> str:
    lines = [f"clips in grpo.jsonl: {coverage['clips']}"]
    lines += [f"  {k:<18} {100 * coverage[k]:5.0f}% of rows" for k in OPTIONAL]
    lines += [f"\nreward models: {backends} on {device}, {seconds:.1f} s per video", "\nmean scores"]
    lines.append(f"  {'':<12}{'total':>10}{'geometry':>12}{'appearance':>12}{'leakage':>12}")
    for name, m in report["means"].items():
        cells = f"{m['total']:>10.3f}{m['geometry']:>12.3f}{m['appearance']:>12.3f}{m['leakage']:>12.3f}"
        lines.append(f"  {name:<12}{cells}")
    if not report["wins"]:
        lines.append("\nNo target videos in these rows, so the reward cannot be checked against the truth here.")
        return "\n".join(lines)
    lines.append("\nhow often the real target beats the fake")
    for fake, w in report["wins"].items():
        verdict = "ok" if w["ok"] else "TOO LOW"
        own = f"{w['component']} {100 * w['own']:.0f}%"
        lines.append(f"  {fake:<12} total {100 * w['total']:3.0f}%   {own:<18} {w['pairs']} clips   {verdict}")
    lines.append("\nPASS" if report["ok"] else "\nFAIL: fix the reward weights or the data before a long run")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from ..rewards.miles_rm import TaskRewardActor

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="output folder of h3miles.data.convert")
    p.add_argument("--rewards", default=str(DEFAULT_CONFIG))
    p.add_argument("--num", type=int, default=8, help="clips to check")
    p.add_argument("--min-win", type=float, default=0.75)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--out", default="", help="also write the report as JSON")
    a = p.parse_args(argv)
    cfg = typed_yaml.to_dict(load_rewards_config(a.rewards))
    use_gpu = a.device == "cuda" or (a.device == "auto" and torch.cuda.is_available())
    cfg["pool"]["gpus_per_worker"] = 1.0 if use_gpu else 0.0  # the actor picks its device from this
    actor = TaskRewardActor(config=cfg)
    actor.reward.load()
    metas, coverage = load_rows(Path(a.data_dir), a.num)
    scores, spent = [], []
    for i, meta in enumerate(metas):
        row = {}
        for name, visual in make_variants(meta).items():
            t0 = time.perf_counter()
            row[name] = actor.score_one(visual, {"meta": meta})
            spent.append(time.perf_counter() - t0)
        scores.append(row)
        print(f"[{i + 1}/{len(metas)}] {meta['sample_id']}", flush=True)
    report = summarize(scores, a.min_win)
    print("\n" + render(report, coverage, float(np.median(spent)), cfg["backends"], "GPU" if use_gpu else "CPU"))
    if a.out:
        Path(a.out).write_text(json.dumps({**report, "coverage": coverage, "scores": scores}, indent=2) + "\n")
    return 0 if report["ok"] or not report["wins"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
