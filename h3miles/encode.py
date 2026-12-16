"""Encode rows offline with miles' own H3 Ref2VA encoder, into the caches the runs read (one process per GPU).

    # SFT rows -> <rows dir>/.sft_cache, under miles' own cache keys: the SFT run then never encodes in-run
    python -m h3miles.encode sft --rows data/h3/sft.jsonl --height 384 --width 672 --num-frames 124

    # DPO pairs -> <pairs dir>/.dpo_cache: both members, the loser with the winner's seed (identical conditioning)
    python -m h3miles.encode dpo --rows data/h3/dpo/dpo_pairs.jsonl --height 384 --width 672 --num-frames 124

    # sharded over 8 GPUs (resumable: encoded rows are skipped)
    for i in $(seq 0 7); do CUDA_VISIBLE_DEVICES=$i python -m h3miles.encode dpo ... --shard $i --num-shards 8 & done

Rows are read with miles' own ``Dataset`` and keyed with its ``sft_sample_key``, so the keys are the ones the run
computes, provided ``--checkpoint``, the grid flags and ``--seed`` match the run's ``--sft-encoder-checkpoint``,
``--diffusion-*`` flags and ``--seed`` (the recipes use the defaults here). miles seats its SFT encoders only for
``--loss-type sft_loss``, so a DPO run (a custom loss) must be pre-encoded; for SFT it is optional, and also avoids
the miles / sglang-miles mismatch described in ``h3miles.compat``.
"""

from __future__ import annotations

import argparse
import logging
import os
from argparse import Namespace
from pathlib import Path

log = logging.getLogger("h3miles.encode")


def encoder_namespace(a) -> Namespace:
    return Namespace(
        diffusion_model_family="h3",
        diffusion_task="ref2va",
        sft_encoder_checkpoint=a.checkpoint,
        diffusion_height=a.height,
        diffusion_width=a.width,
        diffusion_output_num_frames=a.num_frames,
        sft_frame_stride=a.frame_stride,
        seed=a.seed,
        prompt_data=a.rows,
    )


def plan(mode: str, args: Namespace, samples: list, cache: Path) -> list[tuple]:
    from miles.rollout.sft_rollout import localize_sft_media, sft_sample_key

    from .dpo.cache import pair_key

    todo = []
    for sample in samples:
        localize_sft_media(sample, cache / "media")
        name, seed = pair_key(args, sample) if mode == "dpo" else sft_sample_key(args, sample)
        if not (cache / name).exists():
            todo.append((sample, name, seed))
    return todo


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["sft", "dpo"])
    p.add_argument("--rows", required=True, help="the run's --prompt-data (sft.jsonl or dpo_pairs.jsonl)")
    p.add_argument("--checkpoint", default="MiniMaxAI/MiniMax-H3", help="the run's --sft-encoder-checkpoint")
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--num-frames", type=int, required=True)
    p.add_argument("--frame-stride", type=int, default=1, help="the run's --sft-frame-stride")
    p.add_argument("--seed", type=int, default=1234, help="the run's --seed (miles' default 1234)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    import torch
    from miles.rollout.encoder_hub import get_encoder
    from miles.rollout.sft_rollout import read_media_clip
    from miles.utils.diffusion_data import Dataset

    from .compat import patch_reference_request
    from .dpo.cache import CACHE_DIRNAME, loser_sample

    args = encoder_namespace(a)
    module = get_encoder("h3", "ref2va")
    module.validate_args(args)
    patch_reference_request()
    samples = Dataset(a.rows, prompt_key="prompt").origin_samples[a.shard :: a.num_shards]
    cache = Path(a.rows).parent / (CACHE_DIRNAME if a.mode == "dpo" else ".sft_cache")
    cache.mkdir(parents=True, exist_ok=True)
    todo = plan(a.mode, args, samples, cache)
    log.info("%s shard %d/%d: %d rows, %d to encode", a.mode, a.shard, a.num_shards, len(samples), len(todo))
    if not todo:
        return 0

    encoder = module.load_encoder(args, torch.device("cuda"))

    def encode(sample, seed):
        clip = read_media_clip(
            sample.target["visual"],
            height=a.height,
            width=a.width,
            num_frames=a.num_frames,
            frame_stride=a.frame_stride,
        )
        return module.encode_sample(encoder, sample, clip, torch.Generator().manual_seed(seed), args)

    for n, (sample, name, seed) in enumerate(todo):
        pair = encode(sample, seed)
        if a.mode == "dpo":
            loser = encode(loser_sample(sample), seed)
            pair = {
                **pair,
                "latent_loser": loser["latent"],
                "dpo_kind": sample.metadata["h3miles_dpo"].get("kind", "unknown"),
            }
        tmp = cache / (name + ".tmp")
        torch.save(pair, tmp)
        os.replace(tmp, cache / name)
        log.info("[%d/%d] %s", n + 1, len(todo), sample.metadata.get("h3miles", {}).get("sample_id", name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
