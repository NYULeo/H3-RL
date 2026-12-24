"""The tools around a real run: the reward check before it and the progress table during it."""

from __future__ import annotations

import json
import shutil

import pytest
import yaml

from h3miles.tools import check_rewards, plot, progress, score_videos


def test_check_rewards_on_converted_rows(converted, tmp_path, capsys):
    cfg = tmp_path / "rewards.yaml"
    cfg.write_text(yaml.safe_dump({"backends": "stub", "pool": {"cpu_threads_per_worker": 1}}))
    out = tmp_path / "report.json"
    argv = ["--data-dir", str(converted), "--rewards", str(cfg), "--num", "2", "--device", "cpu", "--out", str(out)]
    code = check_rewards.main(argv)
    report = json.loads(out.read_text())
    assert set(report["means"]) == {"target", "leak", "copy_paste", "slideshow", "grain", "crosstalk"}
    assert report["wins"]["leak"]["own"] == 1.0 and code == (0 if report["ok"] else 1)
    text = capsys.readouterr().out
    assert "object_mask" in text and ("PASS" in text or "FAIL" in text)


def test_check_rewards_verdict():
    def row(total, geometry, appearance, leakage):
        return {"total": total, "geometry": geometry, "appearance": appearance, "leakage": leakage}

    target = row(0.9, 0.9, 0.9, 0.9)
    fakes = {
        "leak": row(0.6, 0.9, 0.8, 0.1),
        "copy_paste": row(0.7, 0.3, 0.9, 0.9),
        "crosstalk": row(0.7, 0.9, 0.2, 0.9),
    }
    assert check_rewards.summarize([{"target": target, **fakes}], 0.75)["ok"]
    blind = {**fakes, "copy_paste": row(0.7, 0.95, 0.4, 0.9)}  # caught by the wrong component
    report = check_rewards.summarize([{"target": target, **blind}], 0.75)
    assert not report["ok"] and not report["wins"]["copy_paste"]["ok"] and report["wins"]["leak"]["ok"]
    assert not check_rewards.summarize([{"leak": fakes["leak"]}], 0.75)["ok"]  # no target videos: nothing shown


def test_progress(tmp_path, capsys):
    rows = []
    for s in range(3):
        rows.append(
            {
                "step_key": "rollout/step",
                "rollout/step": s,
                "rollout/reward/raw_mean": 0.5 + 0.1 * s,
                "rollout/reward/geometry_mean": 0.4,
                "rollout/reward/group_std_avg": 0.02,
            }
        )
        rows.append({"step_key": "rollout/step", "rollout/step": s, "perf/step_time": 1200.0})
        rows.append(
            {"step_key": "train/step", "train/step": s, "rollout/step": s, "train/loss": 0.1, "train/clipfrac": 0.9}
        )
    for s, leak in ((0, 0.8), (2, 0.6)):
        rows.append(
            {
                "step_key": "eval/step",
                "eval/step": s,
                "eval/h3miles_eval": 0.5,
                "eval/h3miles_eval/total": 0.5,
                "eval/h3miles_eval/leakage": leak,
            }
        )
    path = tmp_path / "metrics.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"step_key": "rollout/st')  # a line mid-write
    assert progress.main([str(tmp_path), "--total", "80"]) == 0
    text = capsys.readouterr().out
    assert "step 3 of 80; about 25.7 h left" in text
    assert "leakage is falling" in text and "being clipped" in text and "almost the same" not in text


def test_plot(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    rows = [{"step_key": "eval/step", "eval/step": 0, "eval/d": 0.5, "eval/d/total": 0.5, "eval/d/geometry": 0.4}]
    for s in range(10):
        rows.append({"step_key": "rollout/step", "rollout/step": s, "rollout/reward/raw_mean": 0.5 + 0.01 * s})
        rows.append({"step_key": "train/step", "train/step": s, "train/log_prob_mean_abs_diff": 1e-6 * s})
    rows.append({"step_key": "eval/step", "eval/step": 9, "eval/d/total": 0.52, "eval/d/geometry": 0.45})
    path = tmp_path / "metrics.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    steps, scores = plot.evaluations(progress.read(path))
    assert steps == [0, 10] and [e["total"] for e in scores] == [0.5, 0.52]  # after step 9, ten are finished
    assert plot.moving_average([1.0, 3.0, 5.0], 2) == [1.0, 2.0, 4.0]
    assert plot.main([str(tmp_path)]) == 0
    assert (tmp_path / "curves.png").stat().st_size > 20_000 and "curves.png" in capsys.readouterr().out
    path.write_text("")  # a run that has only just started
    assert plot.main([str(path), "--out", str(tmp_path / "empty.png")]) == 0


def test_score_videos(converted, tmp_path, capsys):
    """The real clips in one folder, the untextured renders in the other: the reward should prefer the first."""
    cfg = tmp_path / "rewards.yaml"
    cfg.write_text(yaml.safe_dump({"backends": "stub", "pool": {"cpu_threads_per_worker": 1}}))
    metas = [json.loads(x)["metadata"]["h3miles"] for x in (converted / "grpo.jsonl").read_text().splitlines()[:2]]
    for name, key in (("real", "target_video"), ("render", "white_model_video")):
        (tmp_path / name).mkdir()
        for i, meta in enumerate(metas):
            shutil.copy(meta[key], tmp_path / name / f"eval_media_x_{i}.mp4")
    common = ["--rows", str(converted / "grpo.jsonl"), "--rewards", str(cfg), "--device", "cpu", "--videos"]
    assert score_videos.main([*common, str(tmp_path / "real"), str(tmp_path / "render")]) == 0
    assert "REWARD AGREES" in capsys.readouterr().out
    assert score_videos.main([*common, str(tmp_path / "render"), str(tmp_path / "real")]) == 1
