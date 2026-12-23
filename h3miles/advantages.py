"""miles plug-in: Pref-GRPO-style pairwise advantages, as ``--custom-reward-post-process-path``.

    --custom-reward-post-process-path h3miles.advantages.pairwise_post_process

Each rollout's score is its *win rate* against the other rollouts of its group (``--n-samples-per-prompt``
consecutive samples), decided per reward component and weighted with the ``weights`` of the rewards YAML
(``--custom-rm-args``). The win rates are then normalized within the group. A component with a larger numeric range
cannot dominate, and near-identical rollouts are not blown apart by a tiny group std - the two problems the plan
flags for multi-reward GRPO under strong conditioning.

Returns ``(raw_rewards, advantages)`` as miles expects; ``raw_rewards`` is the composite ``total``.
"""

from __future__ import annotations

import torch

COMPONENTS = ("geometry", "appearance", "leakage", "quality", "vlm")


def pairwise_win_rates(components: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    """``components (G, C)`` -> each rollout's weighted win rate in ``[0, 1]`` (ties count half)."""
    g, c = components.shape
    if g < 2:
        return torch.full((g,), 0.5)
    w = torch.ones(c) if weights is None else weights.float()
    w = w / w.sum().clamp_min(1e-12)
    diff = components[:, None, :] - components[None, :, :]
    wins = (diff > 0).float() + 0.5 * (diff == 0).float()
    pair = (wins * w).sum(-1)
    off_diag = ~torch.eye(g, dtype=torch.bool)
    return (pair * off_diag).sum(1) / (g - 1)


def group_normalize(x: torch.Tensor, eps: float = 1e-4, clip: float | None = None) -> torch.Tensor:
    x = x.float()
    std = x.std(unbiased=False)
    out = torch.zeros_like(x) if std < 1e-6 else (x - x.mean()) / (std + eps)
    return out.clamp(-clip, clip) if clip else out


def _flatten(samples):
    if samples and isinstance(samples[0], list):
        return [s for group in samples for s in group]
    return list(samples)


def _reward_dict(sample) -> dict:
    if not isinstance(sample.reward, dict):
        raise TypeError("pairwise_post_process needs dict rewards (use h3miles.rewards.miles_rm.task_rm)")
    return sample.reward


def pairwise_post_process(args, samples) -> tuple[list[float], list[float]]:
    from .rewards.config import load_rewards_config

    cfg = load_rewards_config(args.custom_rm_args)
    names = [k for k, v in cfg.weights.items() if v and k in COMPONENTS]
    weights = torch.tensor([cfg.weights[k] for k in names])
    flat = _flatten(samples)
    group = args.n_samples_per_prompt
    if len(flat) % group:
        raise ValueError(f"{len(flat)} samples do not split into groups of {group}")
    failed = sum(bool(_reward_dict(s).get("failed")) for s in flat)
    if failed > cfg.max_failed_fraction * len(flat):
        raise RuntimeError(
            f"the reward failed on {failed} of {len(flat)} videos of this step (max_failed_fraction "
            f"{cfg.max_failed_fraction}); look for 'task reward failed for' in the log"
        )
    raw: list[float] = []
    advantages: list[float] = []
    for start in range(0, len(flat), group):
        members = flat[start : start + group]
        totals = torch.tensor([float(_reward_dict(s).get("total", float("nan"))) for s in members])
        # miles logs the raw rewards: a NaN total (no component computable) reads as its group's mean, else 0
        fill = torch.nan_to_num(torch.nanmean(totals), nan=0.0)
        raw += torch.where(torch.isnan(totals), fill, totals).tolist()
        mat = torch.tensor([[float(_reward_dict(s).get(n, float("nan"))) for n in names] for s in members])
        col_mean = torch.nanmean(mat, dim=0)
        mat = torch.nan_to_num(torch.where(torch.isnan(mat), col_mean.expand_as(mat), mat), nan=0.0)
        advantages += group_normalize(pairwise_win_rates(mat, weights), clip=cfg.advantage_clip).tolist()
    return raw, advantages
