"""The DPO loser requests: each perturbation changes exactly the references it names, and the prompt follows."""

from __future__ import annotations

from conftest import read_rows

from h3miles.dpo.losers import clean_rows, pair_row, perturbed_request, pick_donor, split_conditions


def test_perturbations(converted):
    rows = clean_rows(read_rows(converted / "sft.jsonl"))
    assert len(rows) == 2
    me, other = rows
    mine, theirs = split_conditions(me), split_conditions(other)

    prompt, conds = perturbed_request(me, "wrong_object", other)
    got = [c["uri"] for c in conds]
    assert got == [c["uri"] for c in mine["scene"] + theirs["object"] + mine["panorama"] + mine["white_model"]]
    assert "<Picture 4> and <Picture 5> show the manipulated object" in prompt

    prompt, conds = perturbed_request(me, "wrong_scene", other)
    assert [c["uri"] for c in conds] == [
        c["uri"] for c in theirs["scene"] + mine["object"] + theirs["panorama"] + mine["white_model"]
    ]

    prompt, conds = perturbed_request(me, "drop_refs", None)
    assert [c["type"] for c in conds] == ["video"] and prompt.startswith("<Video 1> is an untextured render")
    assert prompt.endswith(me["metadata"]["h3miles"]["caption"])

    assert pick_donor(rows, 0, "wrong_object", seed=0) is other
    row = pair_row(me, converted / "x.mp4", "drop_refs")
    assert row["metadata"]["h3miles_dpo"]["kind"] == "drop_refs" and "h3miles_dpo" not in me["metadata"]
    assert row["prompt"] == me["prompt"] and row["conditions"] == me["conditions"]  # the pair keeps the right request


def test_build_and_merge_with_a_stand_in_renderer(converted, tmp_path, monkeypatch):
    """The build loop end to end (shards, resume, copy_paste ranking, merge) with the renderer replaced by one that
    returns the row's untextured render - the diffusers pipeline itself needs the H3 weights."""
    import json

    import numpy as np

    from h3miles.data.media import read_video
    from h3miles.dpo import losers
    from h3miles.tools import render

    calls = []

    class StandIn:
        def __init__(self, *a, **k):
            pass

        def __call__(self, prompt, conditions, num_frames, seed):
            calls.append((len(conditions), seed))
            frames, _ = read_video(conditions[-1]["uri"])
            return np.ascontiguousarray(frames[:num_frames])

    monkeypatch.setattr(render, "Renderer", StandIn)
    from test_miles_plugins import stub_rewards_yaml

    out_dir = tmp_path / "dpo"
    argv = [
        "build",
        "--rows",
        str(converted / "sft.jsonl"),
        "--lora",
        "unused.safetensors",
        "--rewards",
        stub_rewards_yaml(tmp_path),
        "--height",
        "288",
        "--width",
        "512",
        "--num-frames",
        "107",
        "--copy-paste-candidates",
        "2",
        "--out-dir",
        str(out_dir),
    ]
    assert losers.main(argv) == 0
    assert len(calls) == 2 * (3 + 2)  # 2 samples x (3 perturbations + 2 copy-paste candidates)
    assert losers.main(argv) == 0 and len(calls) == 10  # resumed: nothing rendered twice
    assert losers.main(["merge", "--rows", str(converted / "sft.jsonl"), "--out-dir", str(out_dir)]) == 0
    pairs = [json.loads(x) for x in (out_dir / "dpo_pairs.jsonl").read_text().splitlines()]
    assert sorted(p["metadata"]["h3miles_dpo"]["kind"] for p in pairs) == sorted(list(losers.KINDS) * 2)
    for p in pairs:
        frames, _ = read_video(p["metadata"]["h3miles_dpo"]["loser"])
        assert frames.shape == (107, 288, 512, 3)
    assert all(
        "geometry" in p["metadata"]["h3miles_dpo"]
        for p in pairs
        if p["metadata"]["h3miles_dpo"]["kind"] == "copy_paste"
    )
