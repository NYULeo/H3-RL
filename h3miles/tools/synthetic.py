"""A synthetic manifest with the production shapes, for trials before the real data is ready.

    python -m h3miles.tools.synthetic --out /abs/data/synthetic --num 64 --height 384 --width 672 --num-frames 124
    python -m h3miles.data.convert --manifest /abs/data/synthetic/manifest.jsonl --out /abs/data/h3_synthetic \
        --height 384 --width 672 --num-frames 124 --variants 1 --eval-size 0

Each clip is a textured object sliding over a textured background under a panning camera: the untextured render is
the same geometry, gray and shaded; with object and gripper masks, depth, camera poses, scene / object views and a
panorama. The pictures mean nothing, but the request shapes (canvas, frames, number and size of references) - which
is what decides rollout, encode and training cost - and the inputs the rewards read are those of real rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..data.media import write_video


def _texture(rng: np.random.Generator, h: int, w: int, cells: int) -> np.ndarray:
    coarse = rng.random((cells, max(1, cells * w // h), 3))
    img = Image.fromarray((coarse * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC)
    noise = rng.normal(0, 12, (h, w, 3))
    return np.clip(np.asarray(img, dtype=np.float32) + noise, 0, 255)


def make_clip(rng: np.random.Generator, h: int, w: int, t: int) -> dict:
    pano_w = 2 * w
    world = _texture(rng, h, pano_w, 6)
    obj_h, obj_w = h // 3, w // 5
    obj_tex = np.clip(_texture(rng, obj_h, obj_w, 3) * np.array([1.2, 0.7, 0.6]), 0, 255)
    pan = np.linspace(0, pano_w - w, t).astype(int)
    oy = (h // 2 + (h // 6) * np.sin(np.linspace(0, np.pi, t))).astype(int) - obj_h // 2
    ox = np.linspace(w // 5, 3 * w // 5, t).astype(int)
    shade_world = 0.55 + 0.25 * np.linspace(0, 1, pano_w)[None, :, None]
    target = np.empty((t, h, w, 3), np.uint8)
    white = np.empty_like(target)
    obj_mask = np.zeros((t, h, w), bool)
    hand_mask = np.zeros_like(obj_mask)
    depth = np.full((t, h, w), 3.0, np.float32)
    for i in range(t):
        frame = world[:, pan[i] : pan[i] + w].copy()
        gray = np.broadcast_to(180 * shade_world[:, pan[i] : pan[i] + w], (h, w, 3)).copy()
        y0, x0 = oy[i], ox[i]
        frame[y0 : y0 + obj_h, x0 : x0 + obj_w] = obj_tex
        gray[y0 : y0 + obj_h, x0 : x0 + obj_w] = 210 * (0.7 + 0.3 * np.linspace(0, 1, obj_w))[None, :, None]
        obj_mask[i, y0 : y0 + obj_h, x0 : x0 + obj_w] = True
        depth[i, y0 : y0 + obj_h, x0 : x0 + obj_w] = 1.5
        hy, hx = max(0, y0 - h // 10), x0 + obj_w // 3
        hand_mask[i, hy:y0, hx : hx + obj_w // 3] = True
        frame[hy:y0, hx : hx + obj_w // 3] = (90, 90, 95)
        gray[hy:y0, hx : hx + obj_w // 3] = 150
        target[i], white[i] = frame.astype(np.uint8), np.clip(gray, 0, 255).astype(np.uint8)
    poses = np.tile(np.eye(4), (t, 1, 1))
    poses[:, 0, 3] = pan / w
    return {
        "target": target,
        "white": white,
        "object_mask": obj_mask,
        "hand_mask": hand_mask,
        "depth": depth,
        "c2w": poses,
        "world": world.astype(np.uint8),
        "object": obj_tex.astype(np.uint8),
    }


def write_sample(
    out: Path, sid: str, clip: dict, rng: np.random.Generator, scene_refs: int, object_refs: int, ref_short_edge: int
) -> dict:
    d = out / sid
    d.mkdir(parents=True, exist_ok=True)
    write_video(clip["target"], d / "target.mp4")
    write_video(clip["white"], d / "white.mp4")
    np.savez_compressed(d / "object_mask.npz", masks=clip["object_mask"])
    np.savez_compressed(d / "hand_mask.npz", masks=clip["hand_mask"])
    np.savez_compressed(d / "depth.npz", depth=clip["depth"])
    np.save(d / "c2w.npy", clip["c2w"])
    world, obj = clip["world"], clip["object"]
    h, w = clip["target"].shape[1:3]

    def save(img: np.ndarray, name: str) -> str:
        im = Image.fromarray(img)
        scale = ref_short_edge / min(im.size)
        im = im.resize((round(im.size[0] * scale), round(im.size[1] * scale)), Image.Resampling.BICUBIC)
        im.save(d / name, quality=92)
        return str((d / name).resolve())

    scenes = [
        save(world[:, x : x + w], f"scene_{i}.jpg")
        for i, x in enumerate(np.linspace(0, world.shape[1] - w, scene_refs).astype(int))
    ]
    objects = []
    for i in range(object_refs):
        view = np.rot90(obj, k=i % 4) if i else obj
        objects.append(save(np.ascontiguousarray(view), f"object_{i}.jpg"))
    return {
        "id": sid,
        "caption": "A gripper slides a textured box across the table while the camera pans to the right.",
        "white_model_video": str((d / "white.mp4").resolve()),
        "target_video": str((d / "target.mp4").resolve()),
        "scene_refs": scenes,
        "object_refs": objects,
        "panorama": save(world, "panorama.jpg"),
        "object_mask": str((d / "object_mask.npz").resolve()),
        "hand_mask": str((d / "hand_mask.npz").resolve()),
        "white_model_depth": str((d / "depth.npz").resolve()),
        "camera_c2w": str((d / "c2w.npy").resolve()),
        "camera_intrinsics": [0.8 * w, 0.8 * w, w / 2, h / 2],
        "fps": 24,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--num", type=int, default=64)
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=672)
    p.add_argument("--num-frames", type=int, default=124, help="clip length; the converter trims to its grid")
    p.add_argument("--scene-refs", type=int, default=3)
    p.add_argument("--object-refs", type=int, default=3)
    p.add_argument("--ref-short-edge", type=int, default=720, help="reference images' short edge, as captured")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if a.scene_refs + a.object_refs + 1 > 9:
        raise SystemExit("scene + object references + panorama must be at most 9 images (H3's limit)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(a.num):
        rng = np.random.default_rng([a.seed, k])
        clip = make_clip(rng, a.height, a.width, a.num_frames)
        rows.append(write_sample(out, f"syn{k:04d}", clip, rng, a.scene_refs, a.object_refs, a.ref_short_edge))
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps({"samples": a.num, "manifest": str((out / "manifest.jsonl").resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
