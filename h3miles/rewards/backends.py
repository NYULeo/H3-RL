"""Frozen perception models behind the rewards, loaded lazily. Each is a plain callable, so tests inject stubs.

* depth:    Depth Anything V2 (transformers) -> relative inverse depth
* flow:     RAFT (torchvision)                -> optical flow in pixels
* features: DINOv2 (transformers)             -> CLS token and the patch-token grid
"""

from __future__ import annotations

from typing import Protocol

import torch
import torch.nn.functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DepthFn(Protocol):
    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        """``(N, 3, H, W)`` in [0, 1] -> ``(N, H, W)`` relative inverse depth (larger = nearer)."""


class FlowFn(Protocol):
    def __call__(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        """Two ``(N, 3, H, W)`` batches in [0, 1] -> ``(N, 2, H, W)`` flow from first to second, in pixels."""


class FeatureFn(Protocol):
    def __call__(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(N, 3, H, W)`` in [0, 1] -> ``(cls (N, C), patches (N, h, w, C))``."""


def _resize_multiple(x: torch.Tensor, short_side: int, multiple: int) -> torch.Tensor:
    h, w = x.shape[-2:]
    scale = short_side / min(h, w)
    nh = max(multiple, round(h * scale / multiple) * multiple)
    nw = max(multiple, round(w * scale / multiple) * multiple)
    return F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)


class DepthAnythingV2:
    def __init__(self, model_id: str, device: torch.device, input_short_side: int = 518, batch: int = 8):
        self.model_id, self.device, self.short, self.batch = model_id, device, input_short_side, batch
        self.model = None

    def load(self):
        if self.model is not None:
            return
        from transformers import AutoModelForDepthEstimation

        self.model = AutoModelForDepthEstimation.from_pretrained(self.model_id).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        self.load()
        out = []
        for chunk in frames.split(self.batch):
            x = chunk.to(self.device).float()
            x = (_resize_multiple(x, self.short, 14) - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
            pred = self.model(pixel_values=x).predicted_depth[:, None]
            out.append(F.interpolate(pred, size=frames.shape[-2:], mode="bilinear", align_corners=False)[:, 0])
        return torch.cat(out).float().cpu()


class RAFTFlow:
    def __init__(self, variant: str, device: torch.device, batch: int = 4):
        self.variant, self.device, self.batch = variant, device, batch
        self.model = None

    def load(self):
        if self.model is not None:
            return
        from torchvision.models import optical_flow

        if self.variant == "raft_small":
            weights = optical_flow.Raft_Small_Weights.DEFAULT
            self.model = optical_flow.raft_small(weights=weights)
        else:
            weights = optical_flow.Raft_Large_Weights.DEFAULT
            self.model = optical_flow.raft_large(weights=weights)
        self.model = self.model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        self.load()
        h, w = first.shape[-2:]
        nh, nw = (h + 7) // 8 * 8, (w + 7) // 8 * 8
        out = []
        for a, b in zip(first.split(self.batch), second.split(self.batch), strict=True):
            a = F.interpolate(a.to(self.device).float(), size=(nh, nw), mode="bilinear", align_corners=False) * 2 - 1
            b = F.interpolate(b.to(self.device).float(), size=(nh, nw), mode="bilinear", align_corners=False) * 2 - 1
            flow = self.model(a, b)[-1]
            flow = F.interpolate(flow, size=(h, w), mode="bilinear", align_corners=False)
            flow[:, 0] *= w / nw
            flow[:, 1] *= h / nh
            out.append(flow)
        return torch.cat(out).float().cpu()


class DINOv2Features:
    def __init__(self, model_id: str, device: torch.device, input_short_side: int = 224, batch: int = 16):
        self.model_id, self.device, self.short, self.batch = model_id, device, input_short_side, batch
        self.model = None

    def load(self):
        if self.model is not None:
            return
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(self.model_id).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.load()
        cls_out, patch_out = [], []
        for chunk in images.split(self.batch):
            x = _resize_multiple(chunk.to(self.device).float(), self.short, 14)
            gh, gw = x.shape[-2] // 14, x.shape[-1] // 14
            x = (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
            hidden = self.model(pixel_values=x).last_hidden_state
            cls_out.append(hidden[:, 0])
            # DINOv2 may prepend register tokens; the patch tokens are always the last gh * gw.
            patch_out.append(hidden[:, -gh * gw :].reshape(x.shape[0], gh, gw, -1))
        return torch.cat(cls_out).float().cpu(), torch.cat(patch_out).float().cpu()


# --------------------------------------------------------------------------------------------------------------
# Weight-free stand-ins (rewards.backends: stub) for smoke runs and tests. They are *not* meaningful rewards.
# --------------------------------------------------------------------------------------------------------------


class StubDepth:
    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        return frames.mean(1)


class StubFlow:
    def __call__(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        diff = (second - first).mean(1, keepdim=True)
        return torch.cat([diff, -diff], dim=1)


class StubFeatures:
    def __init__(self, grid: int = 8):
        self.grid = grid

    def __call__(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.adaptive_avg_pool2d(images.float(), self.grid)  # (N, 3, g, g)
        patches = torch.cat([x, x**2, x.mean(1, keepdim=True)], dim=1).permute(0, 2, 3, 1)
        return patches.mean((1, 2)), patches
