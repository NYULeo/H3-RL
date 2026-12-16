"""Shared fixtures: a tiny synthetic manifest (two samples) on disk, and whether miles is importable here."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

HAS_MILES = importlib.util.find_spec("miles") is not None and importlib.util.find_spec("sglang") is not None
needs_miles = pytest.mark.skipif(not HAS_MILES, reason="miles_diffusion / sglang-miles not installed")

# source clips are 2:1 so the converter has to crop to 16:9; 107 frames = 17*6 + 5
SRC_H, SRC_W, SRC_T = 150, 300, 110
GRID = {"height": 288, "width": 512, "num_frames": 107}


def _write_mp4(path: Path, frames: np.ndarray, fps: int = 24) -> None:
    from h3miles.data.media import write_video

    write_video(frames, path, fps=fps, crf=20)


def _clip(rng: np.random.Generator, gray: bool) -> np.ndarray:
    t = np.arange(SRC_T)[:, None, None]
    x = np.arange(SRC_W)[None, None, :]
    y = np.arange(SRC_H)[None, :, None]
    base = ((x + 3 * t) % 64 < 32).astype(np.float32) * 0.5 + (y / SRC_H) * 0.5
    if gray:
        rgb = np.repeat(base[..., None], 3, axis=-1)
    else:
        rgb = np.stack([base, np.roll(base, 7, axis=2), 1.0 - base], axis=-1)
    rgb = rgb + rng.normal(0, 0.02, rgb.shape)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


@pytest.fixture(scope="session")
def manifest(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(0)
    rows = []
    for k in range(2):
        d = root / f"s{k}"
        d.mkdir()
        _write_mp4(d / "target.mp4", _clip(rng, gray=False))
        _write_mp4(d / "white.mp4", _clip(rng, gray=True))
        masks = np.zeros((SRC_T, SRC_H, SRC_W), dtype=bool)
        masks[:, 40:110, 100 + 10 * k : 200 + 10 * k] = True
        np.savez_compressed(d / "object_mask.npz", masks=masks)
        hand = np.zeros_like(masks)
        hand[:, 60:90, 60:100] = True
        np.savez_compressed(d / "hand_mask.npz", masks=hand)
        depth = np.tile(np.linspace(1.0, 3.0, SRC_W, dtype=np.float32)[None, None], (SRC_T, SRC_H, 1))
        np.savez_compressed(d / "depth.npz", depth=depth)
        scene, obj = [], []
        for i in range(3):
            p = d / f"scene_{i}.png"
            Image.fromarray((rng.random((96, 160, 3)) * 255).astype(np.uint8)).save(p)
            scene.append(str(p))
        for i in range(2):
            p = d / f"object_{i}.png"
            Image.fromarray(np.full((80, 80, 3), (200, 40 + 60 * k, 30 + 40 * i), dtype=np.uint8)).save(p)
            obj.append(str(p))
        pano = d / "pano.png"
        Image.fromarray((rng.random((64, 128, 3)) * 255).astype(np.uint8)).save(pano)
        poses = np.tile(np.eye(4), (SRC_T, 1, 1))
        poses[:, 0, 3] = np.linspace(0, 1, SRC_T)
        np.save(d / "c2w.npy", poses)
        rows.append(
            {
                "id": f"s{k}",
                "caption": f"A hand picks up the red mug number {k} from the table.",
                "white_model_video": str(d / "white.mp4"),
                "target_video": str(d / "target.mp4"),
                "scene_refs": scene,
                "object_refs": obj,
                "panorama": str(pano),
                "object_mask": str(d / "object_mask.npz"),
                "hand_mask": str(d / "hand_mask.npz"),
                "white_model_depth": str(d / "depth.npz"),
                "camera_c2w": str(d / "c2w.npy"),
                "camera_intrinsics": [300.0, 300.0, 150.0, 75.0],
                "fps": 24,
            }
        )
    path = root / "manifest.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


@pytest.fixture(scope="session")
def converted(manifest, tmp_path_factory) -> Path:
    from h3miles.data.convert import convert

    out = tmp_path_factory.mktemp("h3")
    convert(str(manifest), str(out), GRID["height"], GRID["width"], GRID["num_frames"], variants=3, eval_size=0)
    return out


def read_rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
