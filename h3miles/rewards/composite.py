"""The composite reward: named components, weighted, every sub-score kept for logging.

The three Feishu-plan rewards check each other: geometry alone is satisfied by a gray render (leakage catches it),
appearance alone by a pasted reference (geometry catches it), leakage alone by color in the wrong place
(appearance catches it).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from .config import RewardsConfig
from .context import RewardContext

COMPONENTS = ("geometry", "appearance", "leakage", "quality", "vlm")


@dataclass
class RewardResult:
    total: float
    components: dict[str, float]
    details: dict[str, float]

    def flat(self) -> dict[str, float]:
        """One flat ``{name: float}``: what miles logs as ``rollout/reward/<name>_mean``."""
        out = {"total": self.total}
        for key, value in self.details.items():
            out[key.replace("/", "_")] = float(value)
        return out


class CompositeReward:
    def __init__(
        self,
        weights: dict[str, float],
        fns: dict[str, Callable[[RewardContext], dict[str, float]]],
        models: tuple = (),
    ):
        unknown = set(weights) - set(COMPONENTS)
        if unknown:
            raise ValueError(f"unknown reward components {sorted(unknown)}; expected {COMPONENTS}")
        self.weights = {k: float(v) for k, v in weights.items() if v}
        missing = [k for k in self.weights if k not in fns]
        if missing:
            raise ValueError(f"reward components {missing} have a weight but no implementation")
        self.fns = fns
        self.models = [m for m in models if hasattr(m, "load")]

    def load(self) -> None:
        """Load the perception models now (they load lazily otherwise); raises if one is unavailable."""
        for model in self.models:
            model.load()

    @property
    def names(self) -> list[str]:
        return list(self.weights)

    def __call__(self, ctx: RewardContext) -> RewardResult:
        details, components = {}, {}
        for name in self.weights:
            t0 = time.perf_counter()
            out = self.fns[name](ctx)
            details.update(out)
            # wall seconds per component: logged next to the scores, read by h3miles.tools.profile_report
            details[f"time/{name}"] = time.perf_counter() - t0
            components[name] = out[name]
        valid = {k: v for k, v in components.items() if not math.isnan(v)}
        total_w = sum(self.weights[k] for k in valid)
        total = sum(self.weights[k] * v for k, v in valid.items()) / total_w if total_w else 0.0
        return RewardResult(total=total, components=components, details=details)


def build_reward(cfg: RewardsConfig, device: torch.device, depth=None, flow=None, features=None) -> CompositeReward:
    from .appearance import AppearanceReward
    from .backends import DepthAnythingV2, DINOv2Features, RAFTFlow, StubDepth, StubFeatures, StubFlow
    from .geometry import GeometryReward
    from .leakage import LeakageReward, QualityReward, VLMJudge

    if cfg.backends == "stub":
        depth, flow, features = depth or StubDepth(), flow or StubFlow(), features or StubFeatures()
    elif cfg.backends != "real":
        raise ValueError(f"backends must be 'real' or 'stub', got {cfg.backends!r}")
    weights = {k: v for k, v in cfg.weights.items() if v}
    fns: dict[str, Callable] = {}
    g = cfg.geometry
    if flow is None and (
        ("geometry" in weights and g.flow_weight)
        or ("leakage" in weights and cfg.leakage.texture_weight and cfg.leakage.texture_detail == "stable")
    ):
        flow = RAFTFlow(g.flow_model, device)
    if "geometry" in weights:
        depth = depth if depth is not None else (DepthAnythingV2(g.depth_model, device) if g.depth_weight else None)
        fns["geometry"] = GeometryReward(g, depth, flow)
    if "appearance" in weights:
        features = features if features is not None else DINOv2Features(cfg.appearance.feature_model, device)
        fns["appearance"] = AppearanceReward(cfg.appearance, features)
    if "leakage" in weights:
        fns["leakage"] = LeakageReward(cfg.leakage, flow)
    if "quality" in weights:
        fns["quality"] = QualityReward(cfg.quality)
    if "vlm" in weights:
        fns["vlm"] = VLMJudge(cfg.vlm)
    return CompositeReward(weights, fns, (depth, flow, features))
