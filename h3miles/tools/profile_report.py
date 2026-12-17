"""Summarize a profiled trial (``recipes/grpo_trial.py``): where a Flow-GRPO step's time goes.

    python -m h3miles.tools.profile_report --profile-dir /abs/runs/trial/<run>/profile

Reads what the trial writes into its profile directory:

* ``dashboard/run_*/phases``: miles Timer spans (rollout manager and train ranks), e.g. ``rollout``,
  ``train_wait``, ``train`` > ``actor_train``, ``update_weights``, ``sleep`` / ``wake_up``;
* ``dashboard/run_*/trajectories``: each sample's ``generate`` / ``deserialize`` / ``reward`` span;
* ``dashboard/run_*/gpu_util``: NVML samples of the first node's GPUs;
* ``metrics.jsonl``: every metric miles logged (``perf/*``, ``rollout/reward/*`` incl. the reward's ``time_*``);
* ``trial.json``: the trial's shapes.

Steps are delimited by the ends of rank 0's ``train`` spans; the first ``warmup_steps`` are left out. Writes
``report.md``, ``report.json`` and, with miles installed, miles' own interactive ``timeline.html``.
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TRAIN_SPAN = "train"
ROLLOUT_SPAN = "rollout"


def read_jsonl(paths) -> list[dict]:
    rows = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def run_dir(dashboard: Path) -> Path:
    runs = sorted(p for p in dashboard.glob("run_*") if p.is_dir())
    return runs[-1] if runs else dashboard


def stats(values) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "p50": float(np.percentile(v, 50)),
        "p90": float(np.percentile(v, 90)),
        "max": float(v.max()),
    }


def fold_trajectories(events: list[dict]) -> list[dict]:
    """``*_start`` / ``*_end`` events -> ``{stage, t0, t1, rollout_id, sample_index}`` spans."""
    open_t0, spans = {}, []
    for e in sorted(events, key=lambda e: e.get("ts", 0)):
        kind = str(e.get("kind", ""))
        if "_" not in kind:
            continue
        stage, edge = kind.rsplit("_", 1)
        key = (e.get("rollout_id", 0), e.get("sample_index", 0), stage)
        if edge == "start":
            open_t0[key] = e["ts"]
        elif edge == "end" and key in open_t0:
            spans.append(
                {"stage": stage, "t0": open_t0.pop(key), "t1": e["ts"], "rollout_id": key[0], "sample_index": key[1]}
            )
    return spans


def lead_rank(phase: dict) -> bool:
    """Rank 0 of the train group, or a process outside torch.distributed (the rollout manager)."""
    return phase.get("rank", -1) in (0, -1)


def step_bounds(phases: list[dict]) -> list[float]:
    ends = sorted(p["t1"] for p in phases if p.get("name") == TRAIN_SPAN and p.get("rank") == 0)
    if not ends:  # older or partial runs: fall back to any train span
        ends = sorted(p["t1"] for p in phases if p.get("name") == TRAIN_SPAN)
    return ends


def phase_breakdown(phases: list[dict], start: float, end: float, steps: int) -> dict:
    per = defaultdict(float)
    for p in phases:
        if not lead_rank(p):
            continue
        mid = 0.5 * (p["t0"] + p["t1"])
        if start < mid <= end:
            per[(p.get("role", "?"), p.get("name", "?"))] += p["t1"] - p["t0"]
    return {f"{role}/{name}": total / steps for (role, name), total in sorted(per.items())}


def intervals(phases: list[dict], name: str, start: float, end: float) -> list[tuple[float, float]]:
    return [
        (p["t0"], p["t1"])
        for p in phases
        if p.get("name") == name and lead_rank(p) and start < p["t1"] and p["t0"] <= end
    ]


def gpu_summary(gpu: list[dict], phases: list[dict], start: float, end: float) -> dict:
    rows = [g for g in gpu if start < g.get("ts", 0) <= end]
    if not rows:
        return {}
    out = {"samples": len(rows), "util_mean": float(np.mean([g["util"] for g in rows]))}
    for label, name in (
        ("during_rollout", ROLLOUT_SPAN),
        ("during_actor_train", "actor_train"),
        ("during_update_weights", "update_weights"),
    ):
        spans = intervals(phases, name, start, end)
        inside = [g["util"] for g in rows if any(a <= g["ts"] <= b for a, b in spans)]
        if inside:
            out[f"util_{label}"] = float(np.mean(inside))
    per_gpu = defaultdict(list)
    for g in rows:
        per_gpu[f"{g.get('host', '?')}:{g.get('gpu', 0)}"].append(g)
    out["per_gpu"] = {
        k: {
            "util_mean": float(np.mean([g["util"] for g in v])),
            "mem_peak_gb": max(g["mem_mb"] for g in v) / 1024,
            "power_mean_w": float(np.mean([g.get("power_w", 0) for g in v])),
        }
        for k, v in sorted(per_gpu.items())
    }
    out["mem_peak_gb"] = max(v["mem_peak_gb"] for v in out["per_gpu"].values())
    return out


def trajectory_summary(spans: list[dict], warmup: int, slots: int | None) -> dict:
    spans = [s for s in spans if s["rollout_id"] >= warmup]
    out = {}
    for stage in sorted({s["stage"] for s in spans}):
        out[f"{stage}_seconds"] = stats([s["t1"] - s["t0"] for s in spans if s["stage"] == stage])
    gens = defaultdict(list)
    for s in spans:
        if s["stage"] == "gen":
            gens[s["rollout_id"]].append(s)
    makespans, busy = [], []
    for group in gens.values():
        makespan = max(s["t1"] for s in group) - min(s["t0"] for s in group)
        makespans.append(makespan)
        busy.append(sum(s["t1"] - s["t0"] for s in group) / makespan if makespan > 0 else np.nan)
    if makespans:
        out["generate_makespan_seconds"] = stats(makespans)
        out["requests_in_flight_mean"] = float(np.nanmean(busy))
        if slots:
            out["engine_slot_occupancy"] = float(np.nanmean(busy) / slots)
    return out


def metric_steps(rows: list[dict], warmup: int) -> tuple[list[float], dict[float, dict]]:
    by_step: dict[float, dict] = defaultdict(dict)
    for row in rows:
        if "rollout/step" in row:
            by_step[row["rollout/step"]].update(row)
    steps = sorted(by_step)
    return steps[warmup:], by_step


def metric_means(by_step: dict, steps: list[float], prefix: str) -> dict:
    keys = sorted({k for s in steps for k in by_step[s] if k.startswith(prefix)})
    out = {}
    for k in keys:
        vals = [by_step[s][k] for s in steps if isinstance(by_step[s].get(k), (int, float))]
        if vals:
            out[k] = float(np.mean(vals))
    return out


def build_report(profile: Path, project_steps: int = 80) -> dict:
    trial = json.loads((profile / "trial.json").read_text()) if (profile / "trial.json").exists() else {}
    warmup = int(trial.get("warmup_steps", 1))
    dash = run_dir(profile / "dashboard")
    phases = read_jsonl(sorted(glob.glob(str(dash / "phases" / "*.jsonl"))))
    gpu = read_jsonl(sorted(glob.glob(str(dash / "gpu_util" / "*.jsonl"))))
    spans = fold_trajectories(read_jsonl(sorted(glob.glob(str(dash / "trajectories" / "*.jsonl")))))
    metrics = read_jsonl([profile / "metrics.jsonl"]) if (profile / "metrics.jsonl").exists() else []

    report: dict = {"run": trial.get("run_name"), "dashboard": str(dash), "warmup_steps": warmup}
    ends = step_bounds(phases)
    report["steps_completed"] = len(ends)
    if len(ends) > warmup:
        start, end = ends[warmup - 1] if warmup > 0 else min(p["t0"] for p in phases), ends[-1]
        walls = np.diff(ends)[warmup - 1 :] if warmup > 0 else np.diff([start, *ends])
        measured = len(walls)
        report["measured_steps"] = measured
        report["step_seconds"] = stats(walls)
        report["phase_seconds_per_step"] = phase_breakdown(phases, start, end, measured)
        report["gpu"] = gpu_summary(gpu, phases, start, end)
        vps = trial.get("videos_per_step")
        mean_wall = float(np.mean(walls))
        if vps:
            report["throughput"] = {
                "videos_per_step": vps,
                "videos_per_hour": vps * 3600.0 / mean_wall,
                "gpu_seconds_per_video": trial.get("num_gpus", 0) * mean_wall / vps,
                f"hours_for_{project_steps}_steps": project_steps * mean_wall / 3600.0,
            }
    slots = (trial.get("engines") or 0) * (trial.get("engine_concurrency") or 0) or None
    report["samples"] = trajectory_summary(spans, warmup, slots)
    steps, by_step = metric_steps(metrics, warmup)
    report["perf_metrics"] = metric_means(by_step, steps, "perf/")
    reward = metric_means(by_step, steps, "rollout/reward/")
    report["reward_seconds_per_sample"] = {
        k.split("/")[-1].removeprefix("time_").removesuffix("_mean"): v for k, v in reward.items() if "/time_" in k
    }
    report["reward_scores"] = {k.split("/")[-1]: v for k, v in reward.items() if "/time_" not in k}
    return report


def _fmt(x) -> str:
    return f"{x:.2f}" if isinstance(x, float) else str(x)


def to_markdown(r: dict) -> str:
    lines = [f"# Flow-GRPO trial profile: {r.get('run') or ''}", ""]
    lines.append(
        f"Steps completed: {r['steps_completed']}, warm-up excluded: {r['warmup_steps']}, "
        f"measured: {r.get('measured_steps', 0)}."
    )
    if "step_seconds" not in r:
        lines += ["", "Not enough completed steps to measure (need more than the warm-up)."]
    else:
        s = r["step_seconds"]
        lines += ["", f"**Step wall time**: mean {s['mean']:.1f} s, p50 {s['p50']:.1f} s, max {s['max']:.1f} s.", ""]
        if "throughput" in r:
            t = r["throughput"]
            lines += [
                "| videos / step | videos / hour | GPU-seconds / video | "
                + " | ".join(k.replace("_", " ") for k in t if k.startswith("hours"))
                + " |",
                "|---|---|---|---|",
                f"| {t['videos_per_step']} | {t['videos_per_hour']:.0f} | {t['gpu_seconds_per_video']:.1f} | "
                + " | ".join(f"{v:.1f}" for k, v in t.items() if k.startswith("hours"))
                + " |",
                "",
            ]
        lines += [
            "## Phases (seconds per step, rank 0 and the rollout manager; nested spans overlap)",
            "",
            "| phase | s / step | share of step |",
            "|---|---|---|",
        ]
        for k, v in sorted(r["phase_seconds_per_step"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| {k} | {v:.1f} | {100 * v / s['mean']:.0f}% |")
        g = r.get("gpu") or {}
        if g:
            lines += ["", "## GPUs (first node, NVML)", ""]
            lines.append("| " + " | ".join(k.replace("_", " ") for k in g if k not in ("per_gpu", "samples")) + " |")
            lines.append("|" + "---|" * len([k for k in g if k not in ("per_gpu", "samples")]))
            lines.append("| " + " | ".join(_fmt(v) for k, v in g.items() if k not in ("per_gpu", "samples")) + " |")
    if r.get("samples"):
        lines += [
            "",
            "## Per sample (seconds)",
            "",
            "| span | n | mean | p50 | p90 | max |",
            "|---|---|---|---|---|---|",
        ]
        for k, v in r["samples"].items():
            if isinstance(v, dict) and v.get("n"):
                lines.append(f"| {k} | {v['n']} | {v['mean']:.1f} | {v['p50']:.1f} | {v['p90']:.1f} | {v['max']:.1f} |")
        for k in ("requests_in_flight_mean", "engine_slot_occupancy"):
            if k in r["samples"]:
                lines.append(f"\n{k.replace('_', ' ')}: {r['samples'][k]:.2f}")
    if r.get("reward_seconds_per_sample"):
        lines += ["", "## Reward cost per sample (seconds, inside the reward actor)", "", "| part | s |", "|---|---|"]
        lines += [f"| {k} | {v:.2f} |" for k, v in r["reward_seconds_per_sample"].items()]
    if r.get("perf_metrics"):
        lines += ["", "## miles perf/* metrics (mean over measured steps)", "", "| metric | value |", "|---|---|"]
        lines += [f"| {k} | {v:.2f} |" for k, v in r["perf_metrics"].items()]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile-dir", required=True)
    p.add_argument("--project-steps", type=int, default=80, help="project the wall time of a run this long")
    a = p.parse_args(argv)
    profile = Path(a.profile_dir)
    report = build_report(profile, a.project_steps)
    (profile / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    md = to_markdown(report)
    (profile / "report.md").write_text(md)
    print(md)
    if (profile / "dashboard").exists():
        cmd = [
            sys.executable,
            "-m",
            "miles.dashboard.viewer",
            "--workspace",
            str(profile / "dashboard"),
            "--out",
            str(profile / "timeline.html"),
            "--title",
            f"h3miles trial {report.get('run') or ''}",
        ]
        if subprocess.run(cmd, check=False, capture_output=True).returncode == 0:
            print(f"timeline: {profile / 'timeline.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
