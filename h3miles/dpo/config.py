"""``H3DPOTrainPipelineConfig``: miles' H3 config, plus winner/loser micro-batches.

miles' H3 config packs one sample per forward (``compute_noise_pred`` rejects a batch of two). A DPO micro-batch is
one conditioning with two targets, so this subclass runs the inherited single-sample forward once per member,
against the same packed conditioning, and concatenates the predictions. Sequence parallelism, the native packed
model and the reference forward all go through the unchanged parent code path.

    --train-pipeline-config-path h3miles.dpo.config.H3DPOTrainPipelineConfig
"""

from __future__ import annotations

from argparse import Namespace

import torch

DPO_BATCH_KEY = "_h3miles_dpo_members"

try:  # importable without miles for the docs and the pure-torch tests
    from miles.backends.fsdp_utils.configs.h3 import H3TrainPipelineConfig as _Base
except Exception:  # noqa: BLE001
    _Base = object


DPO_PREPARE_HOOK = "h3miles.dpo.loss.prepare_dpo_batch"


class H3DPOTrainPipelineConfig(_Base):  # type: ignore[misc, valid-type]
    @classmethod
    def validate_args(cls, args: Namespace) -> None:
        """A DPO run trains on cached pairs like SFT does: apply the parent's SFT checks (micro-batch 1, both flow
        shifts, the transformer_ref component, SP layout) instead of its rollout checks, which reject any Ref2VA
        loss but Flow-GRPO and DMD2. Every other run is validated exactly as miles' H3 config validates it."""
        is_dpo = args.loss_type == "custom_loss" and args.custom_prepare_train_batch_path == DPO_PREPARE_HOOK
        if not is_dpo:
            return super().validate_args(args)
        if not args.train_only:
            raise ValueError("Flow-DPO trains on offline pairs and runs no rollout engines: pass --train-only")
        if args.micro_batch_size != 1:
            raise ValueError("Flow-DPO takes one winner/loser pair per micro-batch: pass --micro-batch-size 1")
        if args.ref_mode not in ("ref", "lora_base"):
            raise ValueError("Flow-DPO needs a reference model: --ref-mode ref --ref-load ... or --ref-mode lora_base")
        return super().validate_args(Namespace(**{**vars(args), "loss_type": "sft_loss"}))

    def compute_noise_pred(self, *, model, latents_input, timesteps_input, pos_cond, **kwargs):
        members = int((pos_cond or {}).get(DPO_BATCH_KEY, 1))
        cond = pos_cond if members == 1 else {k: v for k, v in pos_cond.items() if k != DPO_BATCH_KEY}
        if members == 1:
            return super().compute_noise_pred(
                model=model, latents_input=latents_input, timesteps_input=timesteps_input, pos_cond=cond, **kwargs
            )
        batch = {int(v.shape[0]) for v in latents_input.values()}
        if batch != {members}:
            raise ValueError(f"DPO micro-batch expects {members} members per stream, got batch sizes {batch}")
        outputs = []
        for i in range(members):
            outputs.append(
                super().compute_noise_pred(
                    model=model,
                    latents_input={k: v[i : i + 1] for k, v in latents_input.items()},
                    timesteps_input={k: t[i : i + 1] for k, t in timesteps_input.items()},
                    pos_cond=cond,
                    **kwargs,
                )
            )
        return {k: torch.cat([o[k] for o in outputs]) for k in outputs[0]}
