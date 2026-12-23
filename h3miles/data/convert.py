"""Convert the h3-rl style manifest into miles Ref2VA rows.

    python -m h3miles.data.convert --manifest data/manifest.jsonl --out data/h3 \
        --height 384 --width 672 --num-frames 124 --variants 4 --eval-size 16

Writes, under ``--out``:

* ``media/<id>/``: the target and the white-model render on the serving grid (24 fps, exactly ``--num-frames``
  frames, exactly ``--height x --width``), the render-pipeline masks / depth / poses on the same grid, and the
  augmented reference images of variants 1..N;
* ``sft.jsonl``: ``variants`` rows per training sample (variant 0 clean), with ``target``;
* ``grpo.jsonl``: one clean row per training sample, no target;
* ``eval.jsonl``: clean rows of the ``--eval-size`` held-out samples;
* ``index.json``: the grid, so the recipes can check their flags against it.

Every row carries ``metadata["h3miles"]``, the absolute paths the rewards and the DPO loser builder need.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import fields
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image

from .augment import AugmentConfig, augment_image, drop_references
from .manifest import SampleSpec, read_manifest
from .media import (
    FPS,
    Crop,
    fit_length,
    is_valid_num_frames,
    load_depth,
    load_masks,
    load_poses,
    read_video,
    resample_to_fps,
    write_video,
)
from .prompt import build_prompt

log = logging.getLogger("h3miles.convert")

# H3's own preset canvases (aspect ratios it was trained on), as (width, height) ratios.
PRESET_ASPECTS = {(21, 9), (16, 9), (4, 3), (1, 1), (3, 4), (9, 16)}
MAX_IMAGES = 9
MAX_VIDEOS = 3


def _seed(sample_id: str, variant: int, base: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{base}:{sample_id}:{variant}".encode()).digest()[:8], "little")


def check_grid(height: int, width: int, num_frames: int) -> None:
    if height % 32 or width % 32:
        raise ValueError(f"canvas {width}x{height} must be multiples of 32")
    # H3 snaps presets to its 32-pixel grid (16:9 at short edge 768 is 1344x768), hence the loose tolerance here;
    # with miles installed, its own Ref2VA canvas check decides.
    if not any(abs(width / height - a / b) < 0.04 for a, b in PRESET_ASPECTS):
        raise ValueError(f"canvas {width}x{height} is not one of H3's preset aspect ratios {sorted(PRESET_ASPECTS)}")
    try:
        from miles.rollout.encoder_hub.h3.ref2va import _target_canvas_spec

        _target_canvas_spec(height, width)  # imports SGLang's H3 presets on call
    except ImportError:
        pass
    if not is_valid_num_frames(num_frames):
        raise ValueError(f"--num-frames {num_frames} must be 17n+5 (e.g. 107, 124, 141, ...)")
    if not 4.0 <= num_frames / FPS <= 15.5:
        raise ValueError(f"{num_frames} frames at 24 fps is outside H3's 4-15 s")


def normalize_sample(spec: SampleSpec, out: Path, height: int, width: int, num_frames: int) -> dict:
    """Write the sample's grid-aligned media; return its ``metadata["h3miles"]`` block (absolute paths)."""
    media = out / "media" / spec.id
    media.mkdir(parents=True, exist_ok=True)
    white, white_fps = read_video(spec.white_model_video)
    white = fit_length(resample_to_fps(white, spec.fps or white_fps), num_frames, f"{spec.id} white_model_video")
    crop = Crop.for_canvas(white.shape[1], white.shape[2], height, width)
    meta: dict = {
        "sample_id": spec.id,
        "caption": spec.caption,
        "height": height,
        "width": width,
        "num_frames": num_frames,
        "hard": bool(spec.hard),
    }
    meta["white_model_video"] = str(write_video(crop.rgb(white), media / "white.mp4").resolve())
    if spec.target_video:
        target, target_fps = read_video(spec.target_video)
        target = fit_length(resample_to_fps(target, spec.fps or target_fps), num_frames, f"{spec.id} target_video")
        if target.shape[1:3] != white.shape[1:3]:
            raise ValueError(f"{spec.id}: target {target.shape[1:3]} and render {white.shape[1:3]} sizes differ")
        meta["target_video"] = str(write_video(crop.rgb(target), media / "target.mp4").resolve())
    for name in ("object_mask", "hand_mask"):
        path = getattr(spec, name)
        if path:
            masks = fit_length(load_masks(path, spec.fps), num_frames, f"{spec.id} {name}")
            np.savez_compressed(media / f"{name}.npz", masks=crop.masks(masks))
            meta[name] = str((media / f"{name}.npz").resolve())
    if spec.white_model_depth:
        depth = fit_length(load_depth(spec.white_model_depth, spec.fps), num_frames, f"{spec.id} depth")
        np.savez_compressed(media / "depth.npz", depth=crop.depth(depth))
        meta["white_model_depth"] = str((media / "depth.npz").resolve())
    if spec.camera_c2w:
        np.save(media / "camera_c2w.npy", fit_length(load_poses(spec.camera_c2w, spec.fps), num_frames, "poses"))
        meta["camera_c2w"] = str((media / "camera_c2w.npy").resolve())
    if spec.camera_intrinsics:
        meta["camera_intrinsics"] = crop.intrinsics(spec.camera_intrinsics)
    if "object_pose" in spec.extra:
        np.save(
            media / "object_pose.npy",
            fit_length(load_poses(spec.extra["object_pose"], spec.fps), num_frames, "object pose"),
        )
        meta["object_pose"] = str((media / "object_pose.npy").resolve())
    meta["scene_refs"] = [str(Path(p).resolve()) for p in spec.scene_refs]
    meta["object_refs"] = [str(Path(p).resolve()) for p in spec.object_refs]
    meta["object_ref_masks"] = [str(Path(p).resolve()) for p in (spec.object_ref_masks or [])]
    meta["panorama"] = str(Path(spec.panorama).resolve()) if spec.panorama else None
    for name in ("scene_ref_c2w", "object_ref_c2w"):
        value = getattr(spec, name)
        if value is not None:
            meta[name] = str(Path(value).resolve()) if isinstance(value, str) else value
    return meta


def build_row(meta: dict, images: list[tuple[str, str]], caption: str, with_target: bool, variant: int) -> dict:
    """``images``: ``(role, absolute path)`` in order. The white-model render is always the last condition."""
    if len(images) > MAX_IMAGES:
        raise ValueError(f"{meta['sample_id']}: {len(images)} image references exceed H3's {MAX_IMAGES}")
    # Absolute paths: miles passes local URIs through unchanged, and its encoders and SGLang workers do not run
    # in the data directory. Keep the data on a filesystem every node mounts at the same path.
    conditions = [{"type": "image", "uri": str(Path(path).resolve()), "role": "reference"} for _, path in images]
    conditions.append({"type": "video", "uri": meta["white_model_video"], "role": "reference"})
    roles = [role for role, _ in images] + ["white_model"]
    kinds = ["image"] * len(images) + ["video"]
    row = {
        "prompt": build_prompt(roles, kinds, caption),
        "conditions": conditions,
        "metadata": {"h3miles": {**meta, "condition_roles": roles, "variant": variant}},
    }
    if with_target:
        row["target"] = {"visual": meta["target_video"]}
    return row


def clean_images(meta: dict) -> list[tuple[str, str]]:
    images = [("scene", p) for p in meta["scene_refs"]] + [("object", p) for p in meta["object_refs"]]
    if meta.get("panorama"):
        images.append(("panorama", meta["panorama"]))
    return images


def augmented_images(meta: dict, cfg: AugmentConfig, rng: np.random.Generator, out_dir: Path) -> list[tuple[str, str]]:
    scene = drop_references(list(meta["scene_refs"]), rng, cfg.ref_drop_prob, cfg.min_scene_refs)
    obj = drop_references(list(meta["object_refs"]), rng, cfg.ref_drop_prob, cfg.min_object_refs)
    if cfg.shuffle_within_role:
        scene = [scene[i] for i in rng.permutation(len(scene))]
        obj = [obj[i] for i in rng.permutation(len(obj))]
    out_dir.mkdir(parents=True, exist_ok=True)
    images = []
    for role, paths in (("scene", scene), ("object", obj)):
        for i, path in enumerate(paths):
            dst = out_dir / f"{role}_{i}.png"
            augment_image(Image.open(path).convert("RGB"), cfg, rng).save(dst)
            images.append((role, str(dst.resolve())))
    if meta.get("panorama") and rng.random() >= cfg.panorama_drop_prob:
        images.append(("panorama", meta["panorama"]))  # never geometrically augmented: it is equirectangular
    return images


def convert(
    manifest: str,
    out: str,
    height: int,
    width: int,
    num_frames: int,
    variants: int = 4,
    eval_size: int = 0,
    seed: int = 0,
    augment: AugmentConfig | None = None,
    workers: int = 1,
) -> dict:
    check_grid(height, width, num_frames)
    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=True)
    augment = augment or AugmentConfig()
    specs = read_manifest(manifest)
    eval_ids = {s.id for s in specs[len(specs) - eval_size :]} if eval_size else set()
    sft_rows, grpo_rows, eval_rows = [], [], []
    # decoding, resizing and encoding the media is nearly all of the time, and clips do not depend on each other
    normalize = partial(normalize_sample, out=out_path, height=height, width=width, num_frames=num_frames)
    # spawn: check_grid may have imported miles, whose threads do not survive a fork
    spawn = get_context("spawn")
    with ProcessPoolExecutor(workers, spawn) if workers > 1 else nullcontext() as pool:
        metas = list(pool.map(normalize, specs)) if pool else [normalize(s) for s in specs]
    for spec, meta in zip(specs, metas, strict=True):
        has_target = "target_video" in meta
        clean = build_row(meta, clean_images(meta), spec.caption, has_target, 0)
        if spec.id in eval_ids:
            eval_rows.append(clean)
            continue
        grpo_rows.append({k: v for k, v in clean.items() if k != "target"})
        if not has_target:
            continue
        sft_rows.append(clean)
        for v in range(1, variants):
            rng = np.random.default_rng(_seed(spec.id, v, seed))
            images = augmented_images(meta, augment, rng, out_path / "media" / spec.id / f"aug{v}")
            sft_rows.append(build_row(meta, images, spec.caption, True, v))
        log.info("converted %s", spec.id)
    for name, rows in (("sft", sft_rows), ("grpo", grpo_rows), ("eval", eval_rows)):
        (out_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    index = {
        "height": height,
        "width": width,
        "num_frames": num_frames,
        "fps": FPS,
        "counts": {"sft": len(sft_rows), "grpo": len(grpo_rows), "eval": len(eval_rows)},
    }
    (out_path / "index.json").write_text(json.dumps(index, indent=2))
    return index


def _parse_bool(text: str) -> bool:
    if text.lower() in ("1", "true", "yes", "on"):
        return True
    if text.lower() in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {text!r}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=672)
    p.add_argument("--num-frames", type=int, default=124)
    p.add_argument("--variants", type=int, default=4, help="SFT rows per sample: 1 clean + (N-1) augmented")
    p.add_argument("--eval-size", type=int, default=0, help="hold out the last K samples as eval.jsonl")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1, help="clips to process at the same time")
    for f in fields(AugmentConfig):
        kind = _parse_bool if isinstance(f.default, bool) else type(f.default)
        p.add_argument(f"--aug-{f.name.replace('_', '-')}", type=kind, default=f.default)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    aug = AugmentConfig(**{f.name: getattr(a, f"aug_{f.name}") for f in fields(AugmentConfig)})
    index = convert(a.manifest, a.out, a.height, a.width, a.num_frames, a.variants, a.eval_size, a.seed, aug, a.workers)
    print(json.dumps(index, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
