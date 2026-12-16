"""Anti-white-model-leakage and realism rewards.

``LeakageReward`` is cheap and verifiable. Leaked regions keep the render's gray, untextured, diffusely lit look,
so per region (object / scene) it scores, each in ``[0, 1]``:

* saturation: generated saturation relative to the matching references (gray -> 0);
* texture:    high-frequency (Laplacian) energy relative to the references (smooth clay -> 0);
* shading:    ``sqrt(1 - corr^2)`` of generated vs render luminance (an affine copy of the render's shading -> 0).

``QualityReward`` wraps any general video preference model (e.g. VideoAlign/VideoReward) given as an import path, and
``VLMJudge`` asks an OpenAI-compatible vision-language model the fine-grained questions the heuristics cannot answer
(gray material left on surfaces, wrong textures or interpenetration where the hand/gripper touches the object).
"""

from __future__ import annotations

import base64
import importlib
import io
import json
import logging
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import LeakageRewardConfig, QualityRewardConfig, VLMRewardConfig
from .context import RewardContext
from .geometry import grayscale, pearson

log = logging.getLogger(__name__)


def saturation(x: torch.Tensor) -> torch.Tensor:
    """HSV saturation of ``(N, 3, H, W)`` RGB in [0, 1] -> ``(N, H, W)``."""
    mx, mn = x.max(1).values, x.min(1).values
    return (mx - mn) / mx.clamp_min(1e-4)


def laplacian_energy(gray: torch.Tensor) -> torch.Tensor:
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
    return F.conv2d(F.pad(gray[:, None], (1, 1, 1, 1), mode="replicate"), k)[:, 0].abs()


def _region_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return values.flatten(1).mean(1)
    m = mask.float().flatten(1)
    return (values.flatten(1) * m).sum(1) / m.sum(1).clamp_min(1)


def _reference_stats(refs) -> tuple[float, float] | None:
    if not refs:
        return None
    sats, texs = [], []
    for ref in refs:
        img = ref.image[None]
        mask = None if ref.mask is None else ref.mask[None]
        sats.append(float(_region_mean(saturation(img), mask)))
        texs.append(float(_region_mean(laplacian_energy(grayscale(img)), mask)))
    return float(np.mean(sats)), float(np.mean(texs))


class LeakageReward:
    def __init__(self, cfg: LeakageRewardConfig):
        self.cfg = cfg
        self._ref_stats: dict[str, tuple] = {}

    def __call__(self, ctx: RewardContext) -> dict[str, float]:
        aux, idx, cfg = ctx.aux, ctx.frame_indices, self.cfg
        if aux.sample_id not in self._ref_stats:
            self._ref_stats[aux.sample_id] = (
                _reference_stats(aux.object_refs),
                _reference_stats(aux.scene_refs),
            )
        obj_stats, scene_stats = self._ref_stats[aux.sample_id]
        gen, render = ctx.frames[idx], aux.white_frames[idx]
        obj_mask = None if aux.object_mask is None else aux.object_mask[idx]
        regions = []
        if obj_mask is not None:
            regions.append(("object", obj_mask, obj_stats or scene_stats))
            regions.append(("scene", ~obj_mask, scene_stats or obj_stats))
        else:
            both = [s for s in (obj_stats, scene_stats) if s is not None]
            regions.append(("frame", None, tuple(np.mean(both, axis=0)) if both else None))

        gen_sat, gen_tex = saturation(gen), laplacian_energy(grayscale(gen))
        out, totals = {}, []
        weights = (cfg.saturation_weight, cfg.texture_weight, cfg.shading_weight)
        for name, mask, stats in regions:
            if stats is None:
                continue
            ref_sat, ref_tex = stats
            s_sat = (_region_mean(gen_sat, mask) / max(ref_sat, 1e-3)).clamp(0, 1).mean().item()
            s_tex = (_region_mean(gen_tex, mask) / max(ref_tex, 1e-4)).clamp(0, 1).mean().item()
            corr = pearson(grayscale(gen), grayscale(render), mask).clamp(-1, 1)
            s_shade = torch.sqrt(1 - corr**2).mean().item()
            score = sum(w * s for w, s in zip(weights, (s_sat, s_tex, s_shade), strict=True)) / max(sum(weights), 1e-8)
            out.update(
                {
                    f"leakage/{name}_saturation": s_sat,
                    f"leakage/{name}_texture": s_tex,
                    f"leakage/{name}_shading": s_shade,
                }
            )
            totals.append(score)
        out["leakage"] = float(np.mean(totals)) if totals else 0.0
        return out


class QualityReward:
    """Calls ``module:function(frames (T, 3, H, W) in [0, 1], caption) -> float`` (bring your own model)."""

    def __init__(self, cfg: QualityRewardConfig):
        if not cfg.callable or ":" not in cfg.callable:
            raise ValueError("rewards.quality.callable must look like 'package.module:function'")
        module, name = cfg.callable.split(":", 1)
        self.fn = getattr(importlib.import_module(module), name)

    def __call__(self, ctx: RewardContext) -> dict[str, float]:
        return {"quality": float(self.fn(ctx.frames, ctx.aux.caption))}


VLM_PROMPT = """You are grading a generated video of a hand or robot gripper manipulating an object.
The first images are frames of the generated video, in order. The last image is a frame of the untextured gray
render that defined its geometry, and before it come reference photos of the real object.

Score each criterion from 0 (very bad) to 10 (perfect):
- material: real materials and textures everywhere; 0 if gray, untextured, clay-like surfaces from the render remain.
- interaction: the hand/gripper and the object have correct, distinct textures where they touch, with no texture
  swapped between them and no interpenetration.
- realism: overall photorealism and temporal consistency.

Answer with JSON only: {"material": <int>, "interaction": <int>, "realism": <int>}"""


def _jpeg_b64(image: torch.Tensor, max_side: int = 512) -> str:
    arr = (image.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    pil = Image.fromarray(arr)
    pil.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


class VLMJudge:
    def __init__(self, cfg: VLMRewardConfig):
        if not cfg.endpoint:
            raise ValueError("rewards.vlm.endpoint is not set")
        self.cfg = cfg

    def _request(self, images: list[torch.Tensor]) -> dict:
        import requests

        content = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_jpeg_b64(i)}"}} for i in images
        ]
        content.append({"type": "text", "text": VLM_PROMPT})
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.cfg.api_key_env)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        body = {
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
        }
        response = requests.post(self.cfg.endpoint, headers=headers, json=body, timeout=self.cfg.timeout_s)
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"]
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError(f"VLM answer has no JSON: {text[:200]!r}")
        return json.loads(match.group(0))

    def __call__(self, ctx: RewardContext) -> dict[str, float]:
        picks = np.linspace(0, ctx.frames.shape[0] - 1, self.cfg.num_frames).round().astype(int)
        images = [ctx.frames[i] for i in picks]
        images += [r.image for r in ctx.aux.object_refs[:2]]
        images.append(ctx.aux.white_frames[int(picks[len(picks) // 2])])
        for attempt in range(self.cfg.max_retries + 1):
            try:
                scores = self._request(images)
                parts = {k: float(scores[k]) / 10.0 for k in ("material", "interaction", "realism")}
                return {
                    "vlm": float(np.mean(list(parts.values()))),
                    **{f"vlm/{k}": v for k, v in parts.items()},
                }
            except Exception as error:  # noqa: BLE001 - a judge failure must not kill training
                log.warning("VLM judge failed (attempt %d): %s", attempt + 1, error)
                time.sleep(1.0 + attempt)
        return {"vlm": float("nan")}
