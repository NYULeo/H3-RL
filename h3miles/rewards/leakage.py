"""Anti-white-model-leakage and realism rewards.

``LeakageReward`` is cheap and verifiable. Leaked regions keep the render's gray, untextured, diffusely lit look,
so per region (object / scene) it scores, each in ``[0, 1]``:

* saturation: generated saturation relative to the matching references (gray -> 0);
* texture:    high-frequency (Laplacian) energy relative to the references (smooth clay -> 0). Only the part that moves
  with the scene from one frame to the next counts: grain and flicker are new in every frame, so they earn nothing;
* shading:    ``sqrt(1 - corr^2)`` of generated vs render luminance (an affine copy of the render's shading -> 0).

Where the row has the real clip, all three are compared with that clip's own values at the same moment instead, and too
much costs as much as too little: sharp reference pictures are no longer the ideal for a scene in motion.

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


def laplacian(gray: torch.Tensor) -> torch.Tensor:
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
    return F.conv2d(F.pad(gray[:, None], (1, 1, 1, 1), mode="replicate"), k)[:, 0]


def laplacian_energy(gray: torch.Tensor) -> torch.Tensor:
    return laplacian(gray).abs()


def warp_back(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """``x`` ``(N, H, W)`` of the next frames, brought to the current ones along ``flow`` ``(N, 2, H, W)`` (pixels)."""
    h, w = x.shape[-2:]
    ys, xs = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing="ij")
    grid = torch.stack([(xs + flow[:, 0]) * 2 / max(w - 1, 1) - 1, (ys + flow[:, 1]) * 2 / max(h - 1, 1) - 1], -1)
    return F.grid_sample(x[:, None], grid, mode="bicubic", padding_mode="border", align_corners=True)[:, 0]


def stable_detail(now: torch.Tensor, following: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """``(N, H, W)`` map whose mean is the energy of the detail both frames share. Independent noise averages to 0."""
    return laplacian(now) * warp_back(laplacian(following), flow)


def _region_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return values.flatten(1).mean(1)
    m = mask.float().flatten(1)
    return (values.flatten(1) * m).sum(1) / m.sum(1).clamp_min(1)


def _reference_stats(refs) -> tuple[float, float, float] | None:
    """Mean saturation, mean |Laplacian| and RMS Laplacian of the references."""
    if not refs:
        return None
    sats, texs, rms = [], [], []
    for ref in refs:
        img = ref.image[None]
        mask = None if ref.mask is None else ref.mask[None]
        sats.append(float(_region_mean(saturation(img), mask)))
        texs.append(float(_region_mean(laplacian_energy(grayscale(img)), mask)))
        rms.append(float(_region_mean(laplacian(grayscale(img)) ** 2, mask).sqrt()))
    return float(np.mean(sats)), float(np.mean(texs)), float(np.mean(rms))


def _match(value: torch.Tensor, real: torch.Tensor, floor: float) -> float:
    """1 where ``value`` equals ``real``, falling to 0 both below and above it."""
    ratio = value.clamp_min(floor) / real.clamp_min(floor)
    return torch.minimum(ratio, 1 / ratio).mean().item()


class LeakageReward:
    def __init__(self, cfg: LeakageRewardConfig, flow=None):
        if cfg.texture_detail not in ("stable", "any"):
            raise ValueError(f"leakage.texture_detail must be 'stable' or 'any', got {cfg.texture_detail!r}")
        if cfg.texture_detail == "stable" and cfg.texture_weight and flow is None:
            raise ValueError("leakage.texture_detail 'stable' needs an optical-flow model")
        self.cfg, self.flow = cfg, flow
        self.stable = cfg.texture_detail == "stable" and cfg.texture_weight > 0
        self._ref_stats: dict[str, tuple] = {}
        self._target: tuple[str, dict] | None = None

    def _measure(self, frames, following, render, flow, regions) -> dict[str, tuple[torch.Tensor, ...]]:
        """Per region, each ``(N,)``: saturation, texture, correlation of the luminance with the render's."""
        gray = grayscale(frames)
        sat = saturation(frames)
        if self.stable:
            tex = stable_detail(gray, grayscale(following), self.flow(frames, following) if flow is None else flow)
        else:
            tex = laplacian_energy(gray)
        out = {}
        for name, mask, _ in regions:
            t = _region_mean(tex, mask)
            corr = pearson(gray, grayscale(render), mask).clamp(-1, 1)
            out[name] = (_region_mean(sat, mask), t.clamp_min(0).sqrt() if self.stable else t, corr)
        return out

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

        following = ctx.frames[ctx.next_indices]
        measured = self._measure(gen, following, render, ctx.cache.get("gen_flow"), regions)
        real = None
        if aux.target_frames is not None:
            if self._target is None or self._target[0] != aux.sample_id:
                target = aux.target_frames
                self._target = (
                    aux.sample_id,
                    self._measure(target[idx], target[ctx.next_indices], render, None, regions),
                )
            real = self._target[1]

        out, totals = {}, []
        weights = (cfg.saturation_weight, cfg.texture_weight, cfg.shading_weight)
        for name, _, stats in regions:
            sat, tex, corr = measured[name]
            if real is not None:
                # as colorful, as detailed and as unlike the render as the real clip at that moment: no less, no more
                real_sat, real_tex, real_corr = real[name]
                s_sat, s_tex = _match(sat, real_sat, 1e-3), _match(tex, real_tex, 1e-4)
                s_shade = (1 - (corr - real_corr).abs()).clamp(0, 1).mean().item()
            elif stats is not None:
                ref_sat, ref_tex, ref_rms = stats
                s_sat = (sat / max(ref_sat, 1e-3)).clamp(0, 1).mean().item()
                s_tex = (tex / max(ref_rms if self.stable else ref_tex, 1e-4)).clamp(0, 1).mean().item()
                s_shade = torch.sqrt(1 - corr**2).mean().item()
            else:
                continue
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
