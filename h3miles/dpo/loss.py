"""Flow-DPO as a miles custom loss.

    --loss-type custom_loss
    --custom-prepare-train-batch-path h3miles.dpo.loss.prepare_dpo_batch
    --custom-loss-function-path       h3miles.dpo.loss.dpo_loss_formula
    --train-pipeline-config-path      h3miles.dpo.config.H3DPOTrainPipelineConfig
    --ref-mode ref --ref-load MiniMaxAI/MiniMax-H3 --ref-lora-adapter-path <SFT PEFT adapter dir>

One train pair carries a winner and a loser for the *same* conditioning. The prepare hook noises both at one shared
grid index with one shared noise draw (per stream), and stacks them into a batch of two; the trunk runs the policy
on it with grad and the reference without, and the formula is

    loss = -log sigmoid( -beta/2 * [ (e_w - e_w^ref) - (e_l - e_l^ref) ] ) + sft_weight * e_w

with ``e`` the per-item velocity MSE summed over the supervised streams (miles' SFT reduction). miles predicts
``noise - x0`` for every family (H3's data-ward velocity is negated in its config), so the target is the SFT one.

``beta`` and ``sft_weight`` come from ``H3MILES_DPO_BETA`` / ``H3MILES_DPO_SFT_WEIGHT`` (the recipe sets them),
and the trainer divides the returned sum by the number of pairs.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from .config import DPO_BATCH_KEY

DEFAULT_BETA = 2000.0
KINDS = ("wrong_object", "wrong_scene", "drop_refs", "copy_paste", "unknown")
METRIC_KEYS = (
    "dpo_logit",
    "dpo_accuracy",
    "dpo_err_policy_winner",
    "dpo_err_policy_loser",
    "dpo_err_ref_winner",
    "dpo_err_ref_loser",
    *(f"dpo_accuracy_{k}" for k in KINDS),
)


def register_metrics() -> None:
    """miles' metric buffers accept only the keys of a fixed schema, copied from ``metrics.SCHEMA`` per optimizer
    step; the actor loads this module (its hooks) before the first step, so adding the DPO keys here reaches every
    buffer. Each is a MEAN over pairs, reduced over DP like the built-in losses' keys."""
    try:
        from miles.backends.fsdp_utils import metrics
        from miles.utils.metric_buffer import MetricReduce
    except ImportError:  # the pure-torch tests run without miles
        return
    for key in METRIC_KEYS:
        metrics.SCHEMA.setdefault(key, MetricReduce.MEAN)


register_metrics()


def dpo_hyperparameters() -> tuple[float, float]:
    return float(os.environ.get("H3MILES_DPO_BETA", DEFAULT_BETA)), float(os.environ.get("H3MILES_DPO_SFT_WEIGHT", 0.0))


def prepare_dpo_batch(ctx, batch: list[dict], *, microbatch_id: int, optim_step_idx: int, pad_to_len=None):
    from miles.backends.fsdp_utils.loss_hub.sft import select_component
    from miles.backends.fsdp_utils.loss_hub.types import FlowNoiseSchedule, PreparedBatch, PreparedBatches
    from miles.utils.hash_utils import stable_hash

    if len(batch) != 1:
        raise ValueError(f"Flow-DPO takes one pair per micro-batch (--micro-batch-size 1), got {len(batch)}")
    (pair,) = batch
    if "latent_loser" not in pair:
        raise ValueError("train pair has no loser; use h3miles.dpo.rollout as the rollout/convert functions")
    device, config = ctx.device, ctx.train_pipeline_config
    streams = sorted(pair["latent"])
    if set(pair["latent_loser"]) != set(streams):
        raise ValueError(f"winner streams {streams} != loser streams {sorted(pair['latent_loser'])}")

    schedules = {s: FlowNoiseSchedule.shifted(ctx.args.fsdp_flow_shift[s], config.num_train_timesteps) for s in streams}
    component_name, model, visual_pool = select_component(ctx, schedules["visual"], device, microbatch_id=microbatch_id)
    seed_parts = ("dpo", int(ctx.args.seed), ctx.rollout_id, microbatch_id, ctx.dp_rank)
    generators = {
        s: torch.Generator(device=device).manual_seed(
            stable_hash(*seed_parts) if s == "visual" else stable_hash(*seed_parts, s)
        )
        for s in streams
    }
    # One grid index and one noise draw for both members: the comparison is then about the targets alone.
    idx = visual_pool[torch.randint(len(visual_pool), (1,), device=device, generator=generators["visual"])].repeat(2)

    latents, timesteps, sigmas, targets = {}, {}, {}, {}
    for s in streams:
        winner = pair["latent"][s].to(device=device, dtype=torch.float32)
        loser = pair["latent_loser"][s].to(device=device, dtype=torch.float32)
        if winner.shape != loser.shape:
            raise ValueError(f"stream {s!r}: winner {tuple(winner.shape)} and loser {tuple(loser.shape)} differ")
        x0 = torch.stack([winner, loser])
        schedule = schedules[s]
        timesteps[s] = schedule.timesteps.to(device=device, dtype=torch.float32)[idx]
        sigmas[s] = schedule.sigmas.to(device=device, dtype=torch.float32)[idx]
        noise = torch.randn(winner.shape, device=device, dtype=torch.float32, generator=generators[s])
        noise = noise.unsqueeze(0).expand_as(x0)
        sig = sigmas[s].view(2, *([1] * (x0.ndim - 1)))
        latents[s] = (1.0 - sig) * x0 + sig * noise
        targets[s] = noise - x0

    cond = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in pair["cond_kwargs"].items()}
    pos_cond = config.collate_cond_for_sample_batch([cond], device, pad_to_len=pad_to_len)
    pos_cond[DPO_BATCH_KEY] = 2  # tells H3DPOTrainPipelineConfig to run both members against the one cond

    actor = PreparedBatch(
        latents=latents,
        timesteps=timesteps,
        timesteps_for_model={s: config.process_timestep_as_input(t) for s, t in timesteps.items()},
        model=model,
        component_name=component_name,
        guidance_scale=0.0,
        use_cfg=False,
        cfg_batching=False,
        true_cfg_scale=None,
        pos_cond=pos_cond,
        neg_cond=None,
        joint_cond=None,
        advantage=torch.ones(2, device=device, dtype=torch.float32),
        extras={"target": targets, "sigmas": sigmas, "dpo_kind": pair.get("dpo_kind", "unknown")},
    )
    return PreparedBatches(actor=actor)


def per_item_error(pred: dict, targets: dict, supervised: list[str]) -> torch.Tensor:
    """``(2,)``: per-item velocity MSE, summed over the supervised streams (each stream averaged over its rows)."""
    total = None
    for s, target in targets.items():
        if s not in pred or s not in supervised:
            continue
        if pred[s].shape != target.shape:
            raise ValueError(f"stream {s!r}: prediction {tuple(pred[s].shape)} != target {tuple(target.shape)}")
        err = (pred[s].float() - target).square().reshape(target.shape[0], -1).mean(dim=1)
        total = err if total is None else total + err
    if total is None:
        raise ValueError("no supervised stream; set --fsdp-supervised-streams visual")
    return total


def flow_dpo_logit(err_policy: torch.Tensor, err_ref: torch.Tensor, beta: float) -> torch.Tensor:
    """``-beta/2 * [(e_w - e_w^ref) - (e_l - e_l^ref)]`` for ``(2,)`` errors ordered (winner, loser)."""
    return -0.5 * beta * ((err_policy[0] - err_ref[0]) - (err_policy[1] - err_ref[1]))


def dpo_loss_formula(ctx, batch, prepared, *, new_pred, old_pred=None, ref_pred=None, metrics, **kwargs):
    if ref_pred is None:
        raise ValueError("Flow-DPO needs a reference forward: pass --ref-mode ref (SFT adapter) or lora_base")
    beta, sft_weight = dpo_hyperparameters()
    supervised = list(ctx.args.fsdp_supervised_streams)
    targets = prepared.extras["target"]
    err_policy = per_item_error(new_pred, targets, supervised)
    with torch.no_grad():
        err_ref = per_item_error(ref_pred, targets, supervised)
    logit = flow_dpo_logit(err_policy, err_ref, beta)
    loss = -F.logsigmoid(logit) + sft_weight * err_policy[0]

    with torch.no_grad():
        win = (logit > 0).float()
        metrics.emit_mean("loss", total=loss.detach(), count=1)
        metrics.emit_mean("dpo_logit", total=logit.detach(), count=1)
        metrics.emit_mean("dpo_accuracy", total=win, count=1)
        kind = prepared.extras.get("dpo_kind", "unknown")
        metrics.emit_mean(f"dpo_accuracy_{kind if kind in KINDS else 'unknown'}", total=win, count=1)
        metrics.emit_mean("dpo_err_policy_winner", total=err_policy[0].detach(), count=1)
        metrics.emit_mean("dpo_err_policy_loser", total=err_policy[1].detach(), count=1)
        metrics.emit_mean("dpo_err_ref_winner", total=err_ref[0], count=1)
        metrics.emit_mean("dpo_err_ref_loser", total=err_ref[1], count=1)
    return loss
