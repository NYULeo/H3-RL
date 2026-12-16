"""DPO "rollout": serve the offline-encoded winner/loser pairs, the way miles' SFT rollout serves its cache.

--rollout-function-path                       h3miles.dpo.rollout.generate_rollout
--custom-convert-samples-to-train-data-path   h3miles.dpo.rollout.convert_samples_to_train_data
--custom-rollout-log-function-path            h3miles.dpo.rollout.log_rollout_data
"""

from __future__ import annotations

import collections
import logging

log = logging.getLogger("h3miles.dpo.rollout")


def generate_rollout(args, rollout_id, data_source, evaluation: bool = False):
    import torch
    from miles.rollout.base_types import RolloutFnTrainOutput
    from miles.rollout.sft_rollout import localize_sft_media
    from miles.utils.types import Sample

    from .cache import cache_dir, pair_key

    if evaluation:
        raise ValueError("the DPO rollout has no eval mode; evaluate the exported LoRA with h3miles.tools.sample")
    data_source.dataset.shuffle(data_source.epoch_id)
    groups = data_source.get_samples(args.rollout_batch_size)
    samples = [s for group in groups for s in group]
    directory = cache_dir(args.prompt_data)
    missing, kinds = [], collections.Counter()
    for sample in samples:
        localize_sft_media(sample, directory / "media")
        name, _ = pair_key(args, sample)
        path = directory / name
        if not path.exists():
            missing.append(sample.metadata.get("h3miles", {}).get("sample_id", name))
            continue
        pair = torch.load(path, map_location="cpu")
        kinds[pair.get("dpo_kind", "unknown")] += 1
        sample.train_metadata = {"dpo_pair": pair}
        sample.status = Sample.Status.COMPLETED
    if missing:
        raise RuntimeError(
            f"{len(missing)} DPO pairs are not encoded (e.g. {missing[:3]}). Run, with this run's grid flags:\n"
            f"  python -m h3miles.encode dpo --rows {args.prompt_data} --checkpoint {args.sft_encoder_checkpoint} "
            f"--height {args.diffusion_height} --width {args.diffusion_width} "
            f"--num-frames {args.diffusion_output_num_frames} --seed {args.seed}"
        )
    metrics = {"dpo_epoch": data_source.epoch_id, **{f"dpo_kind_{k}": v for k, v in kinds.items()}}
    return RolloutFnTrainOutput(samples=groups, metrics=metrics)


def convert_samples_to_train_data(args, samples) -> dict:
    return {"train_data": [s.train_metadata["dpo_pair"] for s in samples]}


def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool:
    from miles.rollout.sft_rollout import log_rollout_data as sft_log

    return sft_log(rollout_id, args, samples, rollout_extra_metrics, rollout_time)
