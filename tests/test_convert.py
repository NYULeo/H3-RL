"""The converter writes rows miles' SFT encoder and SGLang's H3 request validator accept as they are."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from conftest import GRID, needs_miles, read_rows

from h3miles.data.convert import check_grid
from h3miles.data.media import Crop, is_valid_num_frames, read_video
from h3miles.data.prompt import build_prompt


def test_rows_and_media(converted):
    index = json.loads((converted / "index.json").read_text())
    assert index["counts"] == {"sft": 6, "grpo": 2, "eval": 0}
    sft = read_rows(converted / "sft.jsonl")
    grpo = read_rows(converted / "grpo.jsonl")
    clean = [r for r in sft if r["metadata"]["h3miles"]["variant"] == 0]
    assert len(clean) == 2 and all("target" not in r for r in grpo)

    row = clean[0]
    meta = row["metadata"]["h3miles"]
    assert meta["condition_roles"] == ["scene"] * 3 + ["object"] * 2 + ["panorama", "white_model"]
    assert [c["type"] for c in row["conditions"]] == ["image"] * 6 + ["video"]
    assert all(Path(c["uri"]).is_absolute() and Path(c["uri"]).exists() for c in row["conditions"])
    assert row["prompt"].startswith("<Picture 1>, <Picture 2> and <Picture 3> show the scene")
    assert "<Picture 4> and <Picture 5> show the manipulated object" in row["prompt"]
    assert "<Picture 6> is a 360-degree panorama" in row["prompt"]
    assert "<Video 1> is an untextured render" in row["prompt"]

    for key in ("target_video", "white_model_video"):
        frames, fps = read_video(meta[key])
        assert frames.shape == (GRID["num_frames"], GRID["height"], GRID["width"], 3) and fps == 24
    with np.load(meta["object_mask"]) as m:
        assert m["masks"].shape == (GRID["num_frames"], GRID["height"], GRID["width"])
    with np.load(meta["white_model_depth"]) as d:
        assert d["depth"].shape == (GRID["num_frames"], GRID["height"], GRID["width"])
    assert np.load(meta["camera_c2w"]).shape == (GRID["num_frames"], 4, 4)
    # 300x150 -> centre crop 267x150 at x=16 -> 512x288: the principal point moves with the crop
    fx, fy, cx, cy = meta["camera_intrinsics"]
    assert fx == pytest.approx(300 * 512 / 267, rel=1e-3) and cy == pytest.approx(75 * 288 / 150, rel=1e-3)
    assert cx == pytest.approx((150 - 16) * 512 / 267, rel=1e-3)


def test_augmented_variants_keep_one_reference_per_role(converted):
    for row in read_rows(converted / "sft.jsonl"):
        roles = row["metadata"]["h3miles"]["condition_roles"]
        assert roles.count("scene") >= 1 and roles.count("object") >= 1 and roles[-1] == "white_model"
        assert len(roles) == len(row["conditions"])


def test_grid_rules():
    check_grid(384, 672, 124)
    for bad in ((384, 672, 120), (380, 672, 124), (384, 384 * 3, 124), (384, 672, 22), (384, 640, 124)):
        with pytest.raises(ValueError):
            check_grid(*bad)
    assert is_valid_num_frames(107) and not is_valid_num_frames(120)
    crop = Crop.for_canvas(720, 1280, 384, 672)
    assert (crop.crop_h, crop.crop_w) == (720, 1260)


def test_prompt_labels_follow_condition_order():
    prompt = build_prompt(["scene", "object", "white_model"], ["image", "image", "video"], "Caption.")
    assert prompt == (
        "<Picture 1> shows the scene from different viewpoints. <Picture 2> shows the manipulated object from "
        "different viewpoints. <Video 1> is an untextured render that fixes the geometry, the object pose and the "
        "camera of every frame: follow it exactly, but render the real materials, textures and lighting shown in "
        "the pictures, never the gray untextured surfaces. Caption."
    )


def _first_row_and_clip(converted):
    from miles.rollout.sft_rollout import read_media_clip
    from miles.utils.diffusion_data import Dataset

    sample = Dataset(str(converted / "sft.jsonl"), prompt_key="prompt").origin_samples[0]
    clip = read_media_clip(
        sample.target["visual"],
        height=GRID["height"],
        width=GRID["width"],
        num_frames=GRID["num_frames"],
        frame_stride=1,
    )
    return sample, clip


@needs_miles
def test_miles_and_sglang_accept_the_rows(converted, monkeypatch):
    """The same calls miles' SFT encode makes before it touches a model, on every row: miles' dataset loader, its
    media check, then SGLang's H3 request validation and queue planning, which probes every condition file."""
    from miles.rollout.encoder_hub.h3 import ref2va
    from miles.rollout.sft_rollout import read_media_clip
    from miles.utils.diffusion_data import Dataset

    from h3miles.compat import patch_reference_request

    ref2va.validate_args(
        Namespace(
            diffusion_height=GRID["height"],
            diffusion_width=GRID["width"],
            diffusion_output_num_frames=GRID["num_frames"],
            sft_frame_stride=1,
        )
    )
    monkeypatch.setattr(ref2va, "_reference_request", ref2va._reference_request)  # restored after the test
    patch_reference_request()
    samples = Dataset(str(converted / "sft.jsonl"), prompt_key="prompt").origin_samples
    assert len(samples) == 6
    for sample in samples:
        clip = read_media_clip(
            sample.target["visual"],
            height=GRID["height"],
            width=GRID["width"],
            num_frames=GRID["num_frames"],
            frame_stride=1,
        )
        _, plan = ref2va._reference_request(sample, clip, seed=7)
        assert (int(plan.shape["frame_count"]), int(plan.shape["height"]), int(plan.shape["width"])) == (
            GRID["num_frames"],
            GRID["height"],
            GRID["width"],
        )


@needs_miles
def test_the_compat_wrapper_only_steps_in_on_the_known_mismatch(converted, monkeypatch):
    """Unwrapped, this miles + sglang-miles pair fails on image references; the wrapper recovers exactly that."""
    from miles.rollout.encoder_hub.h3 import ref2va

    from h3miles import compat

    sample, clip = _first_row_and_clip(converted)
    monkeypatch.setattr(ref2va, "_reference_request", ref2va._reference_request)  # restored after the test
    original = ref2va._reference_request
    assert not getattr(original, "_h3miles_wrapped", False)
    try:
        original(sample, clip, 7)
        mismatch = False
    except AttributeError as error:
        assert "sampling_params" in str(error)
        mismatch = True
    compat.patch_reference_request()
    _, plan = ref2va._reference_request(sample, clip, 7)
    assert int(plan.shape["frame_count"]) == GRID["num_frames"]
    print("miles/sglang reference-request mismatch present:", mismatch)

    def other_error(*a):
        raise AttributeError("something else")

    monkeypatch.setattr(ref2va, "_reference_request", other_error)
    compat.patch_reference_request()
    with pytest.raises(AttributeError, match="something else"):
        ref2va._reference_request(sample, clip, 7)


def test_synthetic_manifest_converts(tmp_path):
    from h3miles.data.convert import convert
    from h3miles.tools import synthetic

    assert (
        synthetic.main(
            [
                "--out",
                str(tmp_path / "raw"),
                "--num",
                "2",
                "--height",
                "288",
                "--width",
                "512",
                "--num-frames",
                "107",
                "--ref-short-edge",
                "256",
            ]
        )
        == 0
    )
    index = convert(str(tmp_path / "raw" / "manifest.jsonl"), str(tmp_path / "h3"), 288, 512, 107, variants=1)
    assert index["counts"] == {"sft": 2, "grpo": 2, "eval": 0}
    row = read_rows(tmp_path / "h3" / "grpo.jsonl")[0]
    assert row["metadata"]["h3miles"]["condition_roles"].count("object") == 3
