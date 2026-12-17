"""The trial profile report on a hand-made profile directory with miles' dashboard / metrics layouts."""

from __future__ import annotations

import json

import pytest
from conftest import HAS_MILES

from h3miles.tools import profile_report


def write_profile(root, steps=4, wall=100.0):
    run = root / "dashboard" / "run_20261217_000000"
    for sub in ("phases", "trajectories", "gpu_util"):
        (run / sub).mkdir(parents=True)
    phases, traj, gpu, metrics = [], [], [], []
    t = 1000.0
    for step in range(steps):
        # colocated step: weight sync, rollout (60 s), train (35 s) on rank 0, rank 1 duplicates are ignored
        phases.append({"name": "update_weights", "t0": t, "t1": t + 5, "role": "actor", "rank": 0})
        phases.append({"name": "rollout", "t0": t + 5, "t1": t + 65, "role": "rollout", "rank": -1})
        phases.append({"name": "train_wait", "t0": t, "t1": t + 65, "role": "actor", "rank": 0})
        for rank in (0, 1):
            phases.append({"name": "train", "t0": t + 65, "t1": t + wall, "role": "actor", "rank": rank})
            phases.append({"name": "actor_train", "t0": t + 66, "t1": t + wall - 1, "role": "actor", "rank": rank})
        for i in range(4):
            g0 = t + 5 + 10 * i
            traj += [
                {"ts": g0, "kind": "gen_start", "sample_index": i, "rollout_id": step},
                {"ts": g0 + 30, "kind": "gen_end", "sample_index": i, "rollout_id": step},
                {"ts": g0 + 30, "kind": "reward_start", "sample_index": i, "rollout_id": step},
                {"ts": g0 + 32, "kind": "reward_end", "sample_index": i, "rollout_id": step},
            ]
        for k in range(0, int(wall), 5):
            util = 90 if k < 65 else 60
            gpu.append({"ts": t + k + 0.5, "host": "n0", "gpu": 0, "util": util, "mem_mb": 40000 + k, "power_w": 500})
        metrics.append(
            {
                "rollout/step": step,
                "perf/rollout_time": 60.0,
                "rollout/reward/time_geometry_mean": 1.5,
                "rollout/reward/geometry_mean": 0.4 + step / 10,
            }
        )
        metrics.append({"rollout/step": step, "perf/train_time": 35.0, "perf/step_time": wall})
        t += wall
    for name, rows in (("phases", phases), ("trajectories", traj), ("gpu_util", gpu)):
        (run / name / "20261217_00.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "metrics.jsonl").write_text("".join(json.dumps({"step_key": "rollout/step", **m}) + "\n" for m in metrics))
    (root / "trial.json").write_text(
        json.dumps(
            {
                "run_name": "t",
                "warmup_steps": 1,
                "videos_per_step": 256,
                "num_gpus": 8,
                "engines": 4,
                "engine_concurrency": 2,
            }
        )
    )


def test_report(tmp_path):
    write_profile(tmp_path)
    r = profile_report.build_report(tmp_path, project_steps=80)
    assert r["steps_completed"] == 4 and r["measured_steps"] == 3
    assert r["step_seconds"]["mean"] == pytest.approx(100.0)
    ph = r["phase_seconds_per_step"]
    assert ph["rollout/rollout"] == pytest.approx(60.0) and ph["actor/train"] == pytest.approx(35.0)
    assert ph["actor/update_weights"] == pytest.approx(5.0)
    assert r["throughput"]["videos_per_hour"] == pytest.approx(256 * 36)
    assert r["throughput"]["hours_for_80_steps"] == pytest.approx(80 * 100 / 3600)
    assert r["gpu"]["util_during_rollout"] == pytest.approx(90) and r["gpu"]["util_during_actor_train"] == 60
    assert r["samples"]["gen_seconds"]["p50"] == pytest.approx(30.0) and r["samples"]["gen_seconds"]["n"] == 12
    assert r["samples"]["reward_seconds"]["mean"] == pytest.approx(2.0)
    # 4 x 30 s of generation over a 60 s makespan: 2 requests in flight of 8 slots
    assert r["samples"]["requests_in_flight_mean"] == pytest.approx(2.0)
    assert r["samples"]["engine_slot_occupancy"] == pytest.approx(0.25)
    assert r["reward_seconds_per_sample"] == {"geometry": 1.5}
    assert r["reward_scores"]["geometry_mean"] == pytest.approx(0.6)  # mean over measured steps 1..3
    md = profile_report.to_markdown(r)
    assert "| rollout/rollout | 60.0 | 60% |" in md and "Step wall time" in md


def test_report_without_enough_steps(tmp_path):
    write_profile(tmp_path, steps=1)
    r = profile_report.build_report(tmp_path)
    assert r["steps_completed"] == 1 and "step_seconds" not in r
    assert "Not enough completed steps" in profile_report.to_markdown(r)
    assert profile_report.main(["--profile-dir", str(tmp_path)]) == 0 and (tmp_path / "report.md").exists()


def test_report_writes_miles_timeline(tmp_path):
    write_profile(tmp_path)
    assert profile_report.main(["--profile-dir", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "report.json").read_text())["measured_steps"] == 3
    if HAS_MILES:
        html = (tmp_path / "timeline.html").read_text()
        assert "actor_train" in html and len(html) > 1000
