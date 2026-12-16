"""Flow-DPO through miles' real H3 train-pipeline config, on a real (tiny) SGLang Ref2VA packed layout.

What the trunk does per micro-batch (``FSDPTrainRayActor._train_microbatch``) is replayed here: the prepare hook,
``PreparedBatch.model_inputs`` with miles' input-dtype casting, ``compute_noise_pred`` for the policy and the
reference, the formula, and backward - with a stand-in for the H3 DiT that has the native model's call signature.
"""

from __future__ import annotations

import math
from argparse import Namespace

import pytest
import torch
from conftest import needs_miles

from h3miles.dpo.loss import flow_dpo_logit, per_item_error

pytestmark = needs_miles


class TinyH3(torch.nn.Module):
    """Native-H3 call signature; the velocity is a per-channel affine map of each row (plus the conditioning mean),
    so prediction errors depend on the weights and the gradient reaches them."""

    def __init__(self, scale: float = 0.5):
        super().__init__()
        self.visual = torch.nn.Parameter(torch.full((96,), scale))
        self.audio = torch.nn.Parameter(torch.full((32,), scale))
        self.calls = []

    def forward(
        self,
        *,
        hidden_states,
        audio_hidden_states,
        encoder_hidden_states,
        timestep,
        timestep_indices,
        token_tags,
        position_ids,
        video_indices,
        audio_indices,
        text_indices,
    ):
        self.calls.append(hidden_states.shape[0])
        cond = encoder_hidden_states.mean()
        return hidden_states * self.visual + cond, audio_hidden_states * self.audio


def make_pair(seed: int = 0, kind: str = "wrong_object") -> dict:
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
        minimax_h3_packed_sequence_ref2va_blocks,
    )

    g = torch.Generator().manual_seed(seed)
    layout = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=4,
        latent_t=2,
        latent_h=2,
        latent_w=2,
        audio_t=3,
        ref_blocks=[
            {"kind": "image", "latent_h": 2, "latent_w": 2},
            {"kind": "video_audio", "ref_audio_t": 3, "latent_t": 2, "latent_h": 2, "latent_w": 2},
        ],
    )
    nv, na = int(layout["update_mask"].sum()), int(layout["audio_update_mask"].sum())
    rv, ra = int((~layout["update_mask"]).sum()), int((~layout["audio_update_mask"]).sum())
    cond = {
        "encoder_hidden_states": torch.randn(1, 4, 8, generator=g).bfloat16(),
        "h3_packed_layout": layout,
        "h3_token_tags": layout["token_tags"].clone(),
        "h3_reference_visual": torch.randn(rv, 96, generator=g),
        "h3_reference_audio": torch.randn(ra, 32, generator=g),
        "h3_reference_visual_timestep": 0.999,
        "h3_reference_audio_timestep": 1.0,
        "h3_target_has_soundtrack": False,
    }
    return {
        "latent": {"visual": torch.randn(nv, 96, generator=g), "audio": torch.randn(na, 32, generator=g)},
        "latent_loser": {"visual": torch.randn(nv, 96, generator=g), "audio": torch.randn(na, 32, generator=g)},
        "cond_kwargs": cond,
        "prompt": "p",
        "dpo_kind": kind,
    }


def make_ctx(model, rollout_id: int = 0):
    from miles.backends.fsdp_utils.loss_hub.types import DiffusionLossContext

    from h3miles.dpo.config import H3DPOTrainPipelineConfig

    args = Namespace(
        fsdp_flow_shift={"visual": 12.0, "audio": 3.0},
        seed=1234,
        fsdp_supervised_streams=["visual"],
        log_loss_sigma_bucket=0,
    )
    return DiffusionLossContext(
        models={"transformer": model},
        train_pipeline_config=H3DPOTrainPipelineConfig(),
        sde_backends={},
        args=args,
        forward_dtype=torch.float32,
        device=torch.device("cpu"),
        rollout_id=rollout_id,
    )


def forward(ctx, model, prepared):
    """``_compute_noise_pred`` of the trunk, inputs cast as the bf16 recipes cast them."""
    from miles.backends.fsdp_utils.input_dtype_policy import InputDtypes

    dtypes = InputDtypes(latents=torch.float32, timestep=torch.float32, cond=torch.float32)
    return ctx.train_pipeline_config.compute_noise_pred(
        model=model,
        **prepared.model_inputs(dtypes),
        use_cfg=False,
        cfg_batching=False,
        guidance_scale=0.0,
        true_cfg_scale=None,
    )


def test_both_members_share_index_and_noise():
    from h3miles.dpo.loss import prepare_dpo_batch

    pair = make_pair()
    ctx = make_ctx(TinyH3())
    prepared = prepare_dpo_batch(ctx, [pair], microbatch_id=3, optim_step_idx=0).actor
    for s in ("visual", "audio"):
        t = prepared.timesteps[s]
        assert t.shape == (2,) and t[0] == t[1]
        sig = prepared.extras["sigmas"][s].view(2, 1, 1)
        x0 = torch.stack([pair["latent"][s], pair["latent_loser"][s]])
        noise = (prepared.latents[s] - (1 - sig) * x0) / sig
        torch.testing.assert_close(noise[0], noise[1])
        torch.testing.assert_close(prepared.extras["target"][s], noise - x0)
    # another micro-batch draws another index / noise; the same one is reproducible
    again = prepare_dpo_batch(ctx, [pair], microbatch_id=3, optim_step_idx=0).actor
    torch.testing.assert_close(again.latents["visual"], prepared.latents["visual"])
    other = prepare_dpo_batch(ctx, [pair], microbatch_id=4, optim_step_idx=0).actor
    assert not torch.equal(other.latents["visual"], prepared.latents["visual"])


def test_member_loop_matches_single_sample_forwards():
    from h3miles.dpo.loss import prepare_dpo_batch

    model = TinyH3()
    ctx = make_ctx(model)
    prepared = prepare_dpo_batch(ctx, [make_pair()], microbatch_id=0, optim_step_idx=0).actor
    pred = forward(ctx, model, prepared)
    assert model.calls == [1, 1]  # miles' H3 forward is batch-1: one call per member, same conditioning
    assert pred["visual"].shape == prepared.extras["target"]["visual"].shape
    assert "audio" not in pred  # a silent target's audio rows are fed but not predicted (miles' H3 rule)

    # each member equals the parent's own single-sample forward of that member
    parent = type(ctx.train_pipeline_config).__mro__[1]
    for i in range(2):
        single = parent.compute_noise_pred(
            ctx.train_pipeline_config,
            model=model,
            latents_input={k: v[i : i + 1] for k, v in prepared.latents.items()},
            timesteps_input={k: v[i : i + 1] for k, v in prepared.timesteps_for_model.items()},
            pos_cond={k: v for k, v in prepared.pos_cond.items() if not k.startswith("_h3miles")},
            neg_cond=None,
            joint_cond=None,
            use_cfg=False,
            cfg_batching=False,
            guidance_scale=0.0,
            true_cfg_scale=None,
        )
        torch.testing.assert_close(pred["visual"][i : i + 1], single["visual"])


def test_a_plain_batch_still_takes_the_parent_path():
    from miles.backends.fsdp_utils.loss_hub.sft import prepare_sft_batch

    model = TinyH3()
    ctx = make_ctx(model)
    pair = make_pair()
    prepared = prepare_sft_batch(
        ctx, [{k: pair[k] for k in ("latent", "cond_kwargs", "prompt")}], microbatch_id=0, optim_step_idx=0
    ).actor
    forward(ctx, model, prepared)
    assert model.calls == [1]


def test_formula_reduces_to_log2_at_the_reference_and_trains_towards_the_winner():
    from miles.backends.fsdp_utils.metrics import new_metric_buffer

    from h3miles.dpo.loss import METRIC_KEYS, dpo_loss_formula, prepare_dpo_batch

    policy, ref = TinyH3(0.5), TinyH3(0.5)
    ctx = make_ctx(policy)
    batch = [make_pair(kind="drop_refs")]
    metrics = new_metric_buffer(None, torch.device("cpu"), components=["transformer"])
    prepared = prepare_dpo_batch(ctx, batch, microbatch_id=0, optim_step_idx=0).actor
    with torch.no_grad():
        ref_pred = forward(ctx, ref, prepared)
    loss = dpo_loss_formula(
        ctx, batch, prepared, new_pred=forward(ctx, policy, prepared), ref_pred=ref_pred, metrics=metrics
    )
    assert loss.item() == pytest.approx(math.log(2.0), rel=1e-5)
    loss.backward()
    assert policy.visual.grad is not None and policy.visual.grad.abs().sum() > 0
    out = metrics.reduce()
    assert out["dpo_accuracy_drop_refs"] == 0.0 and out["dpo_logit"] == pytest.approx(0.0, abs=1e-6)
    assert set(METRIC_KEYS) <= set(new_metric_buffer(None, torch.device("cpu"), components=["t"])._schema)

    # a few SGD steps on this one pair raise the margin: the winner's error falls relative to the reference's
    opt = torch.optim.SGD(policy.parameters(), lr=1e-4)
    first = None
    for step in range(5):
        prepared = prepare_dpo_batch(ctx, batch, microbatch_id=step % 2, optim_step_idx=step).actor
        with torch.no_grad():
            ref_pred = forward(ctx, ref, prepared)
        m = new_metric_buffer(None, torch.device("cpu"), components=["transformer"])
        loss = dpo_loss_formula(
            ctx, batch, prepared, new_pred=forward(ctx, policy, prepared), ref_pred=ref_pred, metrics=m
        )
        first = loss.item() if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first


def test_logit_sign_and_error_reduction():
    err_ref = torch.tensor([1.0, 1.0])
    assert flow_dpo_logit(torch.tensor([0.9, 1.1]), err_ref, beta=10.0) > 0  # better on the winner, worse on loser
    assert flow_dpo_logit(torch.tensor([1.1, 0.9]), err_ref, beta=10.0) < 0
    pred = {"visual": torch.zeros(2, 3, 4), "audio": torch.ones(2, 5, 2)}
    tgt = {"visual": torch.ones(2, 3, 4), "audio": torch.ones(2, 5, 2)}
    torch.testing.assert_close(per_item_error(pred, tgt, ["visual"]), torch.ones(2))
    torch.testing.assert_close(per_item_error(pred, tgt, ["visual", "audio"]), torch.ones(2))
    with pytest.raises(ValueError, match="no supervised stream"):
        per_item_error(pred, tgt, [])


def test_wrong_micro_batch_size_is_rejected():
    from h3miles.dpo.loss import prepare_dpo_batch

    ctx = make_ctx(TinyH3())
    with pytest.raises(ValueError, match="one pair per micro-batch"):
        prepare_dpo_batch(ctx, [make_pair(), make_pair(1)], microbatch_id=0, optim_step_idx=0)
