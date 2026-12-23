"""The GRPO plug-ins as miles calls them: ``task_rm`` through a real Ray actor pool, and the pairwise post-process;
plus the DPO rollout and the LoRA conversions."""

from __future__ import annotations

import asyncio
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from conftest import GRID, needs_miles, read_rows

from h3miles.advantages import group_normalize, pairwise_post_process, pairwise_win_rates


def stub_rewards_yaml(tmp_path: Path, **pool) -> str:
    cfg = {
        "backends": "stub",
        "weights": {"geometry": 1.0, "appearance": 1.0, "leakage": 1.0},
        "pool": {"num_workers": 1, "gpus_per_worker": 0.0, "batch_size": 2, "cpu_threads_per_worker": 1, **pool},
    }
    path = tmp_path / "rewards.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def visual_from(path: str) -> torch.Tensor:
    """A rollout's ``GeneratedMedia.visual``: ``[C, F, H, W]`` float in [0, 1]."""
    from h3miles.data.media import read_video

    frames, _ = read_video(path)
    return torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255.0


def test_actor_scores_target_above_render(converted, tmp_path):
    """The task reward ranks the ground truth above a copy of the untextured render (white-model leakage)."""
    from h3miles.rewards.miles_rm import TaskRewardActor

    row = read_rows(converted / "grpo.jsonl")[0]
    meta = row["metadata"]["h3miles"]
    actor = TaskRewardActor(config_path=stub_rewards_yaml(tmp_path))
    good = actor.score_one(visual_from(meta["target_video"]), {"meta": meta})
    leak = actor.score_one(visual_from(meta["white_model_video"]), {"meta": meta})
    assert set(good) >= {"total", "geometry", "appearance", "leakage"}
    assert good["leakage"] > leak["leakage"] and good["total"] > leak["total"]


def test_pairwise_post_process_on_groups(tmp_path):
    rewards = [
        {"total": 0.9, "geometry": 0.9, "appearance": 0.8, "leakage": 0.9},
        {"total": 0.5, "geometry": 0.2, "appearance": 0.9, "leakage": 0.4},
        {"total": 0.1, "geometry": 0.1, "appearance": 0.1, "leakage": 0.1},
        {"total": float("nan"), "geometry": float("nan"), "appearance": 0.5, "leakage": 0.5},
    ] * 2
    samples = [Namespace(reward=r) for r in rewards]
    args = Namespace(custom_rm_args=stub_rewards_yaml(tmp_path), n_samples_per_prompt=4)
    raw, adv = pairwise_post_process(args, samples)
    assert len(raw) == len(adv) == 8 and all(np.isfinite(raw)) and all(np.isfinite(adv))
    assert adv[0] > adv[1] > adv[2] and adv[:4] == pytest.approx(adv[4:])
    assert abs(sum(adv[:4])) < 1e-4
    nested = [samples[:4], samples[4:]]  # miles may hand the custom post-process grouped samples
    assert pairwise_post_process(args, nested)[1] == pytest.approx(adv)

    w = pairwise_win_rates(torch.tensor([[1.0], [1.0], [0.0]]))
    torch.testing.assert_close(w, torch.tensor([0.75, 0.75, 0.0]))
    assert torch.all(group_normalize(torch.ones(4)) == 0)


@needs_miles
def test_task_rm_through_a_ray_pool(converted, tmp_path):
    """miles' AsyncRewardActorPool with our actor: per-sample dicts come back (not floats), queue depth recorded."""
    import ray
    from miles.utils.types import Sample

    from h3miles.rewards import miles_rm

    rows = read_rows(converted / "grpo.jsonl")
    samples = []
    for row in rows:
        s = Sample(prompt=row["prompt"], conditions=row["conditions"], metadata=row["metadata"])
        s.generated_output = visual_from(row["metadata"]["h3miles"]["target_video"])
        samples.append(s)
    args = Namespace(custom_rm_args=stub_rewards_yaml(tmp_path), use_output_store=False)
    # address="local": a private cluster even where one is already running or RAY_ADDRESS is set
    ray.init(
        address="local",
        num_cpus=2,
        include_dashboard=False,
        log_to_driver=False,
        runtime_env={"env_vars": {"PYTHONPATH": str(Path(__file__).resolve().parents[1])}},
    )
    try:
        results = asyncio.run(miles_rm.task_rm(args, samples))
    finally:
        ray.shutdown()
    assert len(results) == 2 and all(isinstance(r, dict) and "total" in r and "failed" not in r for r in results)
    assert all(s.reward_max_queue_depth == {"h3miles_task": 0.0} for s in samples)


@needs_miles
def test_dpo_rollout_serves_the_cache_and_names_misses(converted, tmp_path, monkeypatch):
    from miles.rollout.sft_rollout import localize_sft_media
    from miles.utils.diffusion_data import Dataset

    from h3miles.dpo import rollout
    from h3miles.dpo.cache import cache_dir, pair_key
    from h3miles.dpo.losers import pair_row

    meta_rows = [r for r in read_rows(converted / "sft.jsonl") if r["metadata"]["h3miles"]["variant"] == 0]
    loser = Path(meta_rows[1]["metadata"]["h3miles"]["target_video"])  # any grid-exact clip will do
    pairs = tmp_path / "dpo_pairs.jsonl"
    pairs.write_text("".join(json.dumps(pair_row(r, loser, "wrong_scene")) + "\n" for r in meta_rows))

    args = Namespace(
        prompt_data=str(pairs),
        rollout_batch_size=2,
        sft_encoder_checkpoint="MiniMaxAI/MiniMax-H3",
        diffusion_height=GRID["height"],
        diffusion_width=GRID["width"],
        diffusion_output_num_frames=GRID["num_frames"],
        sft_frame_stride=1,
        diffusion_task="ref2va",
        seed=1234,
        diffusion_model_family=None,
    )
    dataset = Dataset(str(pairs), prompt_key="prompt")

    class Source:
        epoch_id = 0

        def __init__(self):
            self.dataset = dataset

        def get_samples(self, n):
            return [[s] for s in dataset.samples[:n]]

    with pytest.raises(RuntimeError, match="python -m h3miles.encode dpo"):
        rollout.generate_rollout(args, 0, Source())

    directory = cache_dir(str(pairs))
    directory.mkdir()
    for s in dataset.origin_samples:
        localize_sft_media(s, directory / "media")
        name, seed = pair_key(args, s)
        torch.save(
            {
                "latent": {"visual": torch.zeros(1)},
                "latent_loser": {"visual": torch.ones(1)},
                "cond_kwargs": {},
                "prompt": s.prompt,
                "dpo_kind": "wrong_scene",
                "seed": seed,
            },
            directory / name,
        )
    out = rollout.generate_rollout(args, 0, Source())
    flat = [s for g in out.samples for s in g]
    data = rollout.convert_samples_to_train_data(args, flat)["train_data"]
    assert len(data) == 2 and all(p["dpo_kind"] == "wrong_scene" for p in data)
    assert out.metrics["dpo_kind_wrong_scene"] == 2
    # the loser's identity is in the key: another loser file is another pair
    other = Namespace(**vars(args))
    s0 = dataset.origin_samples[0]
    s0.metadata["h3miles_dpo"]["loser"] = meta_rows[0]["metadata"]["h3miles"]["white_model_video"]
    assert pair_key(other, s0)[0] not in {p.name for p in directory.glob("*.pt")}


@needs_miles
def test_lora_conversions(tmp_path):
    """miles' DCP layout -> a PEFT adapter that loads onto the same module tree, and a diffusers file whose
    metadata carries the training alpha."""
    import torch.distributed.checkpoint as dcp
    from peft import PeftModel
    from safetensors import safe_open

    from h3miles.tools import lora

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = torch.nn.Module()
            self.attn.to_q = torch.nn.Linear(16, 16, bias=False)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block(), Block()])

        def forward(self, x):
            return self.blocks[1].attn.to_q(self.blocks[0].attn.to_q(x))

    g = torch.Generator().manual_seed(0)
    flat = {}
    for i in range(2):
        flat[f"base_model.model.blocks.{i}.attn.to_q.lora_A.default.weight"] = torch.randn(4, 16, generator=g)
        flat[f"base_model.model.blocks.{i}.attn.to_q.lora_B.default.weight"] = torch.randn(16, 4, generator=g)
    ckpt = tmp_path / "iter_0000010"
    dcp.save({"model_state": {"model": flat}}, checkpoint_id=str(ckpt / "model"), no_dist=True)

    assert (
        lora.main(
            [
                "peft",
                "--ckpt-dir",
                str(ckpt),
                "--out",
                str(tmp_path / "peft"),
                "--rank",
                "4",
                "--alpha",
                "8",
                "--target-modules",
                "attn.to_q",
            ]
        )
        == 0
    )
    model = PeftModel.from_pretrained(Net(), str(tmp_path / "peft"))
    a = model.base_model.model.blocks[1].attn.to_q.lora_A["default"].weight
    torch.testing.assert_close(a, flat["base_model.model.blocks.1.attn.to_q.lora_A.default.weight"])
    assert model.peft_config["default"].lora_alpha == 8 and model.peft_config["default"].r == 4

    out = tmp_path / "lora.safetensors"
    assert lora.main(["diffusers", "--ckpt-dir", str(ckpt), "--out", str(out), "--rank", "4", "--alpha", "8"]) == 0
    with safe_open(str(out), "pt") as f:
        assert f.metadata()["alpha"] == "8"
        assert "transformer.blocks.0.attn.to_q.lora_A.weight" in set(f.keys())


def test_reward_failures_stop_the_run(converted, tmp_path):
    """A reward model that does not load, or many unscored videos, must not train on zeros."""
    from h3miles.rewards.miles_rm import TaskRewardActor

    meta = read_rows(converted / "grpo.jsonl")[0]["metadata"]["h3miles"]
    actor = TaskRewardActor(config={"geometry": {"depth_model": "/nowhere/depth"}})
    with pytest.raises(Exception, match="nowhere"):
        actor.score_batch([Namespace(visual=visual_from(meta["target_video"]))], [json.dumps({"meta": meta})])

    good = {"total": 0.5, "geometry": 0.5, "appearance": 0.5, "leakage": 0.5}
    args = Namespace(custom_rm_args=stub_rewards_yaml(tmp_path), n_samples_per_prompt=4)
    few = [Namespace(reward=r) for r in [{"total": 0.0, "failed": 1.0}, good, good, good]]
    assert pairwise_post_process(args, few)[1] == pytest.approx([0.0] * 4)  # unscored: the group's mean, no advantage
    many = [Namespace(reward=r) for r in [{"total": 0.0, "failed": 1.0}] * 2 + [good] * 2]
    with pytest.raises(RuntimeError, match="failed on 2 of 4"):
        pairwise_post_process(args, many)
