"""Geometry / white-model alignment reward: punishes view copy-paste.

A pasted 2D reference has the wrong depth ordering and moves like a sticker, so it disagrees with the render on
three verifiable signals, each scored in ``[0, 1]``:

* depth:  per-frame Pearson correlation between the generated video's relative inverse depth (Depth Anything V2) and
          the render's (its own depth if the manifest provides it, else Depth Anything on the render);
          correlation is invariant to the unknown scale/shift of monocular depth.
* flow:   RAFT flow of generated frames t -> t+1 against the render's, ``exp(-EPE / (|flow| + 1) / tau)``.
* edges:  recall of the render's geometric edges by (dilated) generated edges. Texture edges in the generated
          video are not penalized; missing silhouettes and creases are.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .backends import DepthFn, FlowFn
from .config import GeometryRewardConfig
from .context import RewardContext


def pearson(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Per-item correlation of ``(N, ...)`` tensors over the (masked) remaining dims."""
    a, b = a.flatten(1).float(), b.flatten(1).float()
    m = torch.ones_like(a, dtype=torch.bool) if mask is None else mask.flatten(1)
    count = m.sum(1).clamp_min(2)
    ma = (a * m).sum(1) / count
    mb = (b * m).sum(1) / count
    da, db = (a - ma[:, None]) * m, (b - mb[:, None]) * m
    cov = (da * db).sum(1)
    return cov / (da.pow(2).sum(1).sqrt() * db.pow(2).sum(1).sqrt()).clamp_min(1e-8)


def grayscale(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]


def sobel_magnitude(gray: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    g = F.pad(gray[:, None], (1, 1, 1, 1), mode="replicate")
    return torch.sqrt(F.conv2d(g, kx) ** 2 + F.conv2d(g, ky) ** 2)[:, 0]


def edge_map(gray: torch.Tensor, quantile: float) -> torch.Tensor:
    mag = sobel_magnitude(gray)
    mag[:, :2], mag[:, -2:], mag[:, :, :2], mag[:, :, -2:] = 0, 0, 0, 0
    thresh = torch.quantile(mag.flatten(1), quantile, dim=1).view(-1, 1, 1)
    return (mag > thresh) & (mag > 1e-3)


def edge_recall(generated: torch.Tensor, render: torch.Tensor, tolerance: int) -> torch.Tensor:
    render_edges = edge_map(grayscale(render), 0.90)
    gen_edges = edge_map(grayscale(generated), 0.85).float()
    gen_dilated = F.max_pool2d(gen_edges[:, None], 2 * tolerance + 1, stride=1, padding=tolerance)[:, 0] > 0
    hits = (render_edges & gen_dilated).flatten(1).sum(1).float()
    return hits / render_edges.flatten(1).sum(1).clamp_min(1).float()


class GeometryReward:
    def __init__(self, cfg: GeometryRewardConfig, depth: DepthFn | None, flow: FlowFn | None):
        self.cfg, self.depth, self.flow = cfg, depth, flow

    def __call__(self, ctx: RewardContext) -> dict[str, float]:
        cfg, aux, idx = self.cfg, ctx.aux, ctx.frame_indices
        gen, render = ctx.frames[idx], aux.white_frames[idx]
        terms: dict[str, tuple[float, float]] = {}

        if cfg.depth_weight > 0 and self.depth is not None:
            gen_disp = self.depth(gen)
            if aux.white_depth is not None:
                depth = aux.white_depth[idx].float()
                valid = depth > 0
                ref_disp = torch.where(valid, 1.0 / depth.clamp_min(1e-6), torch.zeros_like(depth))
            else:
                ref_disp = self.depth(render)
                valid = None
            corr = pearson(gen_disp, ref_disp, valid).mean().item()
            terms["depth"] = (max(corr, 0.0), cfg.depth_weight)

        if cfg.flow_weight > 0 and self.flow is not None:
            nxt = ctx.next_indices
            gen_flow = ctx.cache["gen_flow"] = self.flow(gen, ctx.frames[nxt])
            ref_flow = self.flow(render, aux.white_frames[nxt])
            epe = (gen_flow - ref_flow).norm(dim=1).flatten(1).mean(1)
            # the share of the render's motion that is reproduced: a still video gets 0 wherever the render moves
            scale = ref_flow.norm(dim=1).flatten(1).mean(1) + cfg.flow_floor_px
            score = (1 - epe / scale).clamp(0, 1).mean().item()
            terms["flow"] = (score, cfg.flow_weight)

        if cfg.edge_weight > 0:
            terms["edge"] = (edge_recall(gen, render, cfg.edge_tolerance_px).mean().item(), cfg.edge_weight)

        out = {f"geometry/{k}": v for k, (v, _) in terms.items()}
        total_w = sum(w for _, w in terms.values())
        out["geometry"] = sum(v * w for v, w in terms.values()) / total_w if total_w else 0.0
        return out
