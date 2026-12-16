"""Where an encoded DPO pair lives, so ``h3miles.encode dpo`` (offline) and ``h3miles.dpo.rollout`` (in the run)
agree on it.

The key is miles' own SFT cache key of the winner row, read with the encoder's family (``h3``; a run launched with
``--train-pipeline-config-path`` has ``diffusion_model_family=None``), plus the loser file's fingerprint and kind. The
grid flags in it (canvas, frames, stride, task, seed, encoder checkpoint) must therefore be the same in the encode
command and the training run; the rollout reports a miss with the command to run instead of encoding in-run.
"""

from __future__ import annotations

import copy
import hashlib
import json
from argparse import Namespace
from pathlib import Path

CACHE_DIRNAME = ".dpo_cache"
KEY_ARGS = (
    "sft_encoder_checkpoint",
    "diffusion_height",
    "diffusion_width",
    "diffusion_output_num_frames",
    "sft_frame_stride",
    "diffusion_task",
    "seed",
)


def encoder_args(args) -> Namespace:
    values = {k: getattr(args, k) for k in KEY_ARGS}
    if values["sft_encoder_checkpoint"] is None:
        raise ValueError("Flow-DPO needs --sft-encoder-checkpoint (the same one the pairs were encoded with)")
    return Namespace(diffusion_model_family="h3", **values)


def dpo_info(sample) -> dict:
    info = (sample.metadata or {}).get("h3miles_dpo")
    if not info or "loser" not in info:
        raise ValueError("DPO row has no metadata.h3miles_dpo.loser; build the rows with h3miles.dpo.losers")
    return info


def loser_sample(sample):
    loser = copy.copy(sample)
    loser.target = {"visual": dpo_info(sample)["loser"]}
    return loser


def cache_dir(prompt_data: str) -> Path:
    return Path(prompt_data).parent / CACHE_DIRNAME


def pair_key(args, sample) -> tuple[str, int]:
    """``(file name, seed)``; the seed is the winner's SFT seed, used for both members so their conditioning (which
    includes the seeded reference augmentation) is identical."""
    from miles.rollout.sft_rollout import sft_sample_key
    from miles.utils.media import media_fingerprint

    enc_args = encoder_args(args)
    winner_name, seed = sft_sample_key(enc_args, sample)
    info = dpo_info(sample)
    payload = {"winner": winner_name, "loser": media_fingerprint(info["loser"]), "kind": info.get("kind", "unknown")}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return f"{digest}.pt", seed
