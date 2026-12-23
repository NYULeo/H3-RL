"""The tools around a real run: the reward check before it and the progress table during it."""

from __future__ import annotations

import json

import yaml

from h3miles.tools import check_rewards, progress


def test_check_rewards_on_converted_rows(converted, tmp_path, capsys):
    cfg = tmp_path / "rewards.yaml"
    cfg.write_text(yaml.safe_dump({"backends": "stub", "pool": {"cpu_threads_per_worker": 1}}))
    out = tmp_path / "report.json"
    argv = ["--data-dir", str(converted), "--rewards", str(cfg), "--num", "2", "--device", "cpu", "--out", str(out)]
    code = check_rewards.main(argv)
    report = json.loads(out.read_text())
    assert set(report["means"]) == {"target", "leak", "copy_paste", "crosstalk"}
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
