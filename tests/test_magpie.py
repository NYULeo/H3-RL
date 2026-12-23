"""The public grey-box dataset -> our manifest, on small tars with the dataset's own layout."""

import io
import json
import tarfile

import numpy as np
import pytest

from h3miles.data import magpie
from h3miles.data.convert import convert
from h3miles.data.media import read_video, write_video

PROMPT = """subject_definitions: <Video 1> is the scene grey box. <Video 2> is the first frame of [Shot 1], held still.

summary: [keyframe completion + reference generation] A hooded figure climbs a crate. The shot opens on <Video 2>. \
The camera circles.

retention_analysis: <Video 1>: attribute_transfer.

detailed_description: The target is a 3D render. [Shot 1] A figure walks.

overall_soundscape: rain.

non_diegetic_music: N/A"""


def make_video(tmp_path, seed, frames, moving, size=(96, 168)):
    rng = np.random.default_rng(seed)
    world = np.repeat(np.repeat(rng.integers(0, 255, (6, 40, 3), np.uint8), 16, 0), 16, 1)
    video = np.stack([world[:, (3 * i if moving else 0) : (3 * i if moving else 0) + size[1]] for i in range(frames)])
    box = np.repeat(video.mean(-1, keepdims=True).astype(np.uint8) // 2 + 60, 3, -1)
    out = []
    for name, x in (("render", video), ("condition", box)):
        out.append(write_video(x, tmp_path / f"{seed}_{name}.mp4").read_bytes())
    return out


def add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def make_tar(tmp_path, path, clips, frames=158):
    with tarfile.open(path, "w") as tar:
        for seed, (key, moving) in enumerate(clips):
            render, box = make_video(tmp_path, seed, frames, moving)
            add(tar, f"{key}.render.mp4", render)
            add(tar, f"{key}.condition.mp4", box)
            add(tar, f"{key}.first_frame.png", b"png")
            add(tar, f"{key}.json", json.dumps({"clip_id": f"magpie/{key}", "prompt": PROMPT}).encode())


def test_caption_keeps_plain_sentences_only():
    assert magpie.caption_of(PROMPT) == "A hooded figure climbs a crate. The camera circles."
    only_labels = PROMPT.replace("A hooded figure climbs a crate. ", "").replace("The camera circles.", "")
    assert magpie.caption_of(only_labels) == "The target is a 3D render. A figure walks."
    assert magpie.caption_of("A plain prompt.") == "A plain prompt."
    assert magpie.caption_of("") == ""


def test_evaluation_scenes_stay_out_of_training():
    clips = [magpie.Clip("t", f"scene{s:02d}_player1_{i:06d}", f"scene{s:02d}") for s in range(8) for i in range(20)]
    train, held = magpie.split_order(clips, 8, 0)
    assert not {c.scene for c in train} & {c.scene for c in held}
    assert len({c.scene for c in held}) == len({c.scene for c in held[:2]}) == 2
    assert len(train) + len(held) == len(clips)
    assert len({c.scene for c in train[:6]}) == 6  # scenes in turn
    assert magpie.split_order(clips, 8, 0) == (train, held)
    one, spare = magpie.split_order(clips[:20], 2, 0)
    assert spare and not set(one) & set(spare)


def test_tars_to_training_rows(tmp_path, capsys):
    tars, out = tmp_path / "tars", tmp_path / "clips"
    tars.mkdir()
    keys = [(f"scene{s:02d}_player{p}_{100 * p:06d}", True) for s in (1, 2, 3, 4) for p in (1, 2)]
    make_tar(tmp_path, tars / "magpie-00000.tar", [*keys, ("scene01_player9_000900", False)])
    with tarfile.open(tars / "magpie-00000.tar", "a") as tar:
        add(tar, "scene09_player1_000000.render.mp4", b"no grey box: ignored")
    argv = ["--tars", str(tars), "--out", str(out), "--num", "7", "--eval-size", "2", "--workers", "2"]
    assert magpie.main([*argv, "--min-change", "0.02"]) == 0
    text = capsys.readouterr().out
    assert "scene09" not in text and "also in training" not in text

    rows = [json.loads(x) for x in (out / "manifest.jsonl").read_text().splitlines()]
    assert len({r["id"] for r in rows}) == len(rows) == 7
    assert all("player9" not in r["id"] for r in rows)  # its view never changes
    assert not {r["scene"] for r in rows[:-2]} & {r["scene"] for r in rows[-2:]}

    index = convert(
        str(out / "manifest.jsonl"), str(tmp_path / "h3"), 384, 672, 124, variants=1, eval_size=2, workers=2
    )
    assert index["counts"] == {"sft": len(rows) - 2, "grpo": len(rows) - 2, "eval": 2}
    row = json.loads((tmp_path / "h3" / "grpo.jsonl").read_text().splitlines()[0])
    assert [c["type"] for c in row["conditions"]] == ["image", "image", "video"]
    assert "<Picture 1> and <Picture 2> show the scene" in row["prompt"] and "<Video 2>" not in row["prompt"]


def test_references_come_from_outside_the_window(tmp_path):
    make_tar(tmp_path, tmp_path / "a.tar", [("scene01_player1_000000", True)])
    (clip,) = magpie.scan(tmp_path / "a.tar")
    row = magpie.prepare(clip, str(tmp_path / "out"), 124, 0.02)
    whole = make_video(tmp_path, 0, 158, True)[0]
    (tmp_path / "whole.mp4").write_bytes(whole)
    source, _ = read_video(tmp_path / "whole.mp4")
    target, _ = read_video(tmp_path / "out" / row["target_video"])
    white, _ = read_video(tmp_path / "out" / row["white_model_video"])
    assert target.shape == white.shape and len(target) == 124
    assert np.abs(target[0].astype(int) - source[17]).mean() < 6 < np.abs(target[0].astype(int) - source[0]).mean()


def test_bad_clips_are_skipped_with_a_reason(tmp_path):
    make_tar(tmp_path, tmp_path / "short.tar", [("scene01_player1_000000", True)], frames=120)
    (clip,) = magpie.scan(tmp_path / "short.tar")
    assert magpie.prepare(clip, str(tmp_path), 124, 0.02) == {"skip": "too short"}
    (tmp_path / "cut").mkdir()
    (tmp_path / "cut" / "magpie-00000.tar").write_bytes(b"x" * 2000)
    with pytest.raises(SystemExit, match="download it again"):
        magpie.main(["--tars", str(tmp_path / "cut"), "--out", str(tmp_path / "o")])
