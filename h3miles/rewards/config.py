"""Reward configuration, read from the YAML passed as ``--custom-rm-args``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .. import typed_yaml


@dataclass
class GeometryRewardConfig:
    depth_model: str = "depth-anything/Depth-Anything-V2-Small-hf"
    flow_model: str = "raft_small"  # torchvision RAFT
    depth_weight: float = 1.0
    flow_weight: float = 1.0
    edge_weight: float = 0.5
    flow_floor_px: float = 0.5  # added to the render's mean motion, so clips that hardly move can still score
    edge_tolerance_px: int = 3


@dataclass
class AppearanceRewardConfig:
    feature_model: str = "facebook/dinov2-small"
    view_temperature: float = 0.1
    crosstalk_weight: float = 0.5
    hand_weight: float = 0.5
    panorama_fov_degrees: float = 70.0


@dataclass
class LeakageRewardConfig:
    saturation_weight: float = 1.0
    shading_weight: float = 1.0
    texture_weight: float = 1.0
    # which fine detail counts as texture. "stable": only detail that moves with the scene from one frame to the next.
    # "any": all of it, so grain and flicker score like real texture (a run learned to exploit that)
    texture_detail: str = "stable"


@dataclass
class QualityRewardConfig:
    callable: str | None = None  # "package.module:function(frames (T,3,H,W) in [0,1], caption) -> float"


@dataclass
class VLMRewardConfig:
    endpoint: str | None = None  # OpenAI-compatible /v1/chat/completions
    model: str = "Qwen/Qwen2.5-VL-72B-Instruct"
    api_key_env: str = "H3MILES_VLM_API_KEY"
    num_frames: int = 6
    timeout_s: float = 60.0
    max_retries: int = 2


@dataclass
class PoolConfig:
    """How the reward actors are placed. Rewards cannot join miles' colocated reward slots (those are reserved for
    the built-in rewards), so they run either on CPU (``gpus_per_worker: 0``) or on GPUs left outside the training
    placement group."""

    num_workers: int = 16
    gpus_per_worker: float = 0.0
    batch_size: int = 1
    cpu_threads_per_worker: int = 4


@dataclass
class RewardsConfig:
    weights: dict[str, float] = field(
        default_factory=lambda: {"geometry": 1.0, "appearance": 1.0, "leakage": 1.0, "quality": 0.0, "vlm": 0.0}
    )
    backends: str = "real"  # real | stub (weight-free stand-ins for smoke runs)
    frame_stride: int = 4
    max_frames: int = 16
    # judge look and detail against the real clip, frame by frame, where the row has one. Against the reference pictures
    # alone the best video is the reference itself, held still: a run learned exactly that
    use_target: bool = True
    resize_short_side: int = 256  # rewards look at frames resized to this short side (0 = native)
    geometry: GeometryRewardConfig = field(default_factory=GeometryRewardConfig)
    appearance: AppearanceRewardConfig = field(default_factory=AppearanceRewardConfig)
    leakage: LeakageRewardConfig = field(default_factory=LeakageRewardConfig)
    quality: QualityRewardConfig = field(default_factory=QualityRewardConfig)
    vlm: VLMRewardConfig = field(default_factory=VLMRewardConfig)
    pool: PoolConfig = field(default_factory=PoolConfig)
    # Pref-GRPO-style pairwise advantages (h3miles.advantages.pairwise_post_process)
    advantage_clip: float = 5.0
    # stop the run when more than this share of a step's videos could not be scored (they would train on noise)
    max_failed_fraction: float = 0.25


def load_rewards_config(path: str | Path | None) -> RewardsConfig:
    return typed_yaml.load(RewardsConfig, path)
