"""Each recipe's command line passes miles' own argument parsing and validation, as ``parse_args`` runs it.

The recipes are executed with ``execute_train`` captured instead of launched; the captured arguments then go through
``load_fsdp_args``, ``set_default_diffusion_args`` and ``miles_validate_args`` with the real train-pipeline
configs (miles' H3 config for SFT and GRPO, ``H3DPOTrainPipelineConfig`` for DPO). This is what fails on the launch
node when a flag is wrong, without the launch node.
"""

from __future__ import annotations

import importlib
import json
import shlex
import sys
from pathlib import Path

import pytest
import torch
from conftest import needs_miles

pytestmark = needs_miles

RECIPES = Path(__file__).resolve().parents[1] / "recipes"


@pytest.fixture
def data_dir(tmp_path):
    (tmp_path / "index.json").write_text(json.dumps({"height": 384, "width": 672, "num_frames": 124, "fps": 24}))
    for name in ("sft.jsonl", "grpo.jsonl", "eval.jsonl"):
        (tmp_path / name).write_text('{"prompt": "x"}\n')
    (tmp_path / "dpo").mkdir()
    (tmp_path / "dpo" / "dpo_pairs.jsonl").write_text('{"prompt": "x"}\n')
    return tmp_path


@pytest.fixture
def adapter(tmp_path):
    from h3miles.tools.lora import write_peft_adapter

    state = {
        "base_model.model.blocks.0.attn.to_q.lora_A.weight": torch.zeros(64, 8),
        "base_model.model.blocks.0.attn.to_q.lora_B.weight": torch.zeros(8, 64),
    }
    return str(write_peft_adapter(state, tmp_path / "peft", rank=64, alpha=128))


def run_recipe(monkeypatch, name: str, **kwargs) -> dict:
    monkeypatch.syspath_prepend(str(RECIPES))
    import miles.utils.external_utils.command_utils as U

    captured = {}
    monkeypatch.setattr(U, "execute_train", lambda **kw: captured.update(kw))
    module = importlib.import_module(name)
    module.execute(module.ScriptArgs(**kwargs))
    return captured


def parse(monkeypatch, train_args: str):
    from miles.backends.fsdp_utils.arguments import load_fsdp_args
    from miles.utils.arguments import get_miles_extra_args_provider, miles_validate_args, set_default_diffusion_args

    monkeypatch.setattr(sys, "argv", ["train", *shlex.split(train_args)])
    args = load_fsdp_args(extra_args_provider=get_miles_extra_args_provider())
    set_default_diffusion_args(args)
    miles_validate_args(args)
    return args


def test_sft_recipe(monkeypatch, data_dir):
    out = run_recipe(monkeypatch, "sft_ref2va", data_dir=str(data_dir))
    assert out["train_script"] == "train_sft.py" and out["extra_env_vars"]["PYTHONPATH"]
    args = parse(monkeypatch, out["train_args"])
    assert args.loss_type == "sft_loss" and args.diffusion_model_family == "h3"
    assert args.hf_checkpoint_components == {"transformer": "transformer_ref"}
    assert (args.diffusion_height, args.diffusion_width, args.diffusion_output_num_frames) == (384, 672, 124)
    # the offline encoder's cache keys read exactly these
    from h3miles.encode import encoder_namespace

    ns = encoder_namespace(
        type(
            "A",
            (),
            {
                "checkpoint": args.sft_encoder_checkpoint,
                "height": 384,
                "width": 672,
                "num_frames": 124,
                "frame_stride": 1,
                "seed": 1234,
                "rows": "x",
            },
        )()
    )
    from miles.rollout.sft_rollout import SFT_CACHE_KEY_ARGS

    assert {k: vars(ns)[k] for k in SFT_CACHE_KEY_ARGS} == {k: vars(args)[k] for k in SFT_CACHE_KEY_ARGS}


def test_dpo_recipe(monkeypatch, data_dir, adapter):
    out = run_recipe(monkeypatch, "dpo_ref2va", data_dir=str(data_dir), sft_adapter=adapter, beta=500.0)
    assert out["extra_env_vars"]["H3MILES_DPO_BETA"] == "500.0"
    args = parse(monkeypatch, out["train_args"])
    assert args.loss_type == "custom_loss" and args.train_only
    assert args.train_pipeline_config_path == "h3miles.dpo.config.H3DPOTrainPipelineConfig"
    assert args.ref_mode == "ref" and args.ref_lora_adapter_paths == [adapter]
    assert args.lora_adapter_paths == [adapter] and args.fsdp_supervised_streams == ["visual"]
    # the in-run DPO cache key reads the run's own flags, under the encoder's family
    from h3miles.dpo.cache import KEY_ARGS, encoder_args

    assert vars(encoder_args(args)) == {"diffusion_model_family": "h3", **{k: vars(args)[k] for k in KEY_ARGS}}

    base = run_recipe(monkeypatch, "dpo_ref2va", data_dir=str(data_dir), sft_adapter=adapter, ref_to_base=True)
    assert parse(monkeypatch, base["train_args"]).ref_mode == "lora_base"


def test_dpo_config_rejects_what_dpo_cannot_run(monkeypatch, data_dir, adapter):
    out = run_recipe(monkeypatch, "dpo_ref2va", data_dir=str(data_dir), sft_adapter=adapter)
    with pytest.raises(ValueError, match="one winner/loser pair per micro-batch"):
        parse(monkeypatch, out["train_args"] + " --micro-batch-size 2")
    no_ref = out["train_args"].replace(
        f"--ref-mode ref --ref-load MiniMaxAI/MiniMax-H3 --ref-lora-adapter-path {adapter}", ""
    )
    with pytest.raises(ValueError, match="needs a reference model"):
        parse(monkeypatch, no_ref)


def without_gpu_only_flags(train_args: str) -> str:
    """The output store needs the Mooncake transfer plugin and the _flash_4 attention backend flash_attn.cute, both
    of a GPU image; every other flag is validated here."""
    start = train_args.index("--use-output-store")
    end = train_args.index(":50071 ", start) + len(":50071 ")
    return (train_args[:start] + train_args[end:]).replace("--fsdp-attention-backend _flash_4 ", "")


def test_grpo_recipe(monkeypatch, data_dir, adapter):
    out = run_recipe(monkeypatch, "grpo_ref2va", data_dir=str(data_dir), init_adapter=adapter)
    args = parse(monkeypatch, without_gpu_only_flags(out["train_args"]))
    assert args.loss_type == "policy_loss"
    assert args.custom_rm_path == "h3miles.rewards.miles_rm.task_rm" and args.reward_key == "total"
    assert args.custom_reward_post_process_path == "h3miles.advantages.pairwise_post_process"
    assert args.diffusion_sde_type == {"visual": "cps", "audio": "ode"}
    assert args.lora_adapter_paths == [adapter]

    kl = run_recipe(
        monkeypatch, "grpo_ref2va", data_dir=str(data_dir), init_adapter=adapter, kl_beta=0.01, pairwise=False
    )
    args = parse(monkeypatch, without_gpu_only_flags(kl["train_args"]))
    assert args.ref_mode == "ref" and args.custom_reward_post_process_path is None


def test_grpo_trial_recipe(monkeypatch, data_dir, tmp_path):
    out = run_recipe(
        monkeypatch,
        "grpo_trial",
        data_dir=str(data_dir),
        output_dir=str(tmp_path / "runs"),
        reward="stub",
        deterministic=False,
    )
    env = out["extra_env_vars"]
    profile = Path(env["MILES_METRICS_JSONL"]).parent
    trial = json.loads((profile / "trial.json").read_text())
    assert trial["videos_per_step"] == 8 * 8 and trial["num_gpus"] == 8 and trial["warmup_steps"] == 1
    args = parse(monkeypatch, without_gpu_only_flags(out["train_args"]))
    assert args.use_miles_dashboard and args.miles_dashboard_workspace == str(profile / "dashboard")
    assert args.num_rollout == 4 and not args.eval_interval
    assert not args.deterministic_mode and args.actor_num_nodes == 1 and args.rollout_num_gpus == 8
    # per-request shapes are the production ones; below 16 GPUs the batch is 2 prompts per engine
    assert (args.rollout_batch_size, args.n_samples_per_prompt, args.diffusion_num_steps) == (8, 8, 10)
    assert args.fsdp_master_dtype == "fp32"
    import yaml

    assert yaml.safe_load(Path(args.custom_rm_args).read_text())["backends"] == "stub"


def test_grpo_trial_on_two_gpus(monkeypatch, data_dir, tmp_path):
    """One TP-2 engine colocated with 2 FSDP ranks: the layout of miles' 2-GPU H3 recipe."""
    out = run_recipe(
        monkeypatch, "grpo_trial", data_dir=str(data_dir), output_dir=str(tmp_path / "runs"), num_gpus_per_node=2
    )
    assert out["num_gpus_per_node"] == 2
    args = parse(monkeypatch, without_gpu_only_flags(out["train_args"]))
    assert (args.actor_num_gpus_per_node, args.rollout_num_gpus, args.rollout_num_gpus_per_engine) == (2, 2, 2)
    assert args.num_gpus_per_node == 2 and args.colocate and args.sglang_tp_size == 2
    assert (args.fsdp_master_dtype, args.fsdp_reduce_dtype) == ("bf16", "bf16")
    assert args.rollout_batch_size * args.n_samples_per_prompt == 16
    trial = json.loads((Path(out["extra_env_vars"]["MILES_METRICS_JSONL"]).parent / "trial.json").read_text())
    assert trial["engines"] == 1 and trial["videos_per_step"] == 16

    with pytest.raises(SystemExit, match="even number of GPUs"):
        run_recipe(
            monkeypatch, "grpo_trial", data_dir=str(data_dir), output_dir=str(tmp_path / "r"), num_gpus_per_node=1
        )


def test_output_store_and_attention_backend_switches(monkeypatch, data_dir, tmp_path):
    out = run_recipe(
        monkeypatch,
        "grpo_trial",
        data_dir=str(data_dir),
        output_dir=str(tmp_path / "runs"),
        num_gpus_per_node=2,
        output_store=False,
        attention_backend="",
    )
    assert "--use-output-store" not in out["train_args"] and "--fsdp-attention-backend" not in out["train_args"]
    args = parse(monkeypatch, out["train_args"])
    assert not args.use_output_store and args.fsdp_attention_backend is None


def test_two_gpu_trial_with_the_output_store(monkeypatch, data_dir, tmp_path):
    """With radix_transfer_plugins installed, the output store flags pass miles' validation too."""
    from miles.utils.output_store import plugin_keeps_read_buffers

    if not plugin_keeps_read_buffers():
        pytest.skip("radix_transfer_plugins with OutputStore.read_slot is not installed")
    out = run_recipe(
        monkeypatch, "grpo_trial", data_dir=str(data_dir), output_dir=str(tmp_path / "runs"), num_gpus_per_node=2
    )
    args = parse(monkeypatch, out["train_args"].replace("--fsdp-attention-backend _flash_4 ", ""))
    assert args.use_output_store and args.output_store_mooncake_master.endswith(":50071")


def test_preflight_names_the_fix(monkeypatch):
    monkeypatch.syspath_prepend(str(RECIPES))
    import importlib.metadata
    import shutil

    import common

    monkeypatch.setattr(shutil, "which", lambda tool: None if tool == "ffprobe" else f"/usr/bin/{tool}")
    monkeypatch.setitem(sys.modules, "radix_transfer_plugins", None)  # import fails
    real_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: "0.3.10.post2" if name == "mooncake-transfer-engine" else real_version(name),
    )
    monkeypatch.setitem(sys.modules, "flash_attn.cute", None)
    monkeypatch.setitem(sys.modules, "sgl_fa3", None)
    with pytest.raises(SystemExit) as exc:
        common.preflight(True, "_flash_4")
    msg = str(exc.value)
    assert "ffprobe not found" in msg and "ffmpeg and" not in msg and "apt-get install -y ffmpeg" in msg
    assert "pip install -e /sgl-workspace/sglang/radix_transfer_plugins --no-deps" in msg
    assert "mooncake-transfer-engine==0.3.13.post1" in msg
    assert "--attention-backend ''" in msg
    assert "from sgl_kernel.flash_attn import flash_attn_varlen_func" in msg
    monkeypatch.setenv("SGLANG_USE_SGL_FA3_KERNEL", "0")
    monkeypatch.setattr(shutil, "which", lambda tool: f"/usr/bin/{tool}")
    common.preflight(False, "")  # nothing to check


def test_text_encoder_offload_switch(monkeypatch, data_dir, tmp_path):
    on = run_recipe(
        monkeypatch, "grpo_trial", data_dir=str(data_dir), output_dir=str(tmp_path / "a"), num_gpus_per_node=2
    )
    args = parse(monkeypatch, on["train_args"].replace("--fsdp-attention-backend _flash_4 ", ""))
    assert args.sglang_cpu_offload_components == ["text_encoder"]
    off = run_recipe(
        monkeypatch,
        "grpo_trial",
        data_dir=str(data_dir),
        output_dir=str(tmp_path / "b"),
        num_gpus_per_node=2,
        offload_text_encoder=False,
    )
    assert "--sglang-cpu-offload-components" not in off["train_args"]


def test_real_run_on_one_8_gpu_node_and_resume(monkeypatch, data_dir, tmp_path, adapter):
    """What scripts/train_grpo.sh launches: 4 prompts on 8 GPUs, and the same command again after a checkpoint."""
    kwargs = {
        "data_dir": str(data_dir),
        "output_dir": str(tmp_path / "runs"),
        "run_name": "v1",
        "num_nodes": 1,
        "num_gpus_per_node": 8,
        "rollout_batch_size": 4,
        "eval_interval": 10,
        "output_store_protocol": "tcp",
    }
    out = run_recipe(monkeypatch, "grpo_ref2va", **kwargs)
    assert out["extra_env_vars"]["MILES_METRICS_JSONL"] == str(tmp_path / "runs/v1/metrics.jsonl")
    assert "--output-store-protocol tcp" in out["train_args"] and "--load " not in out["train_args"]
    args = parse(monkeypatch, without_gpu_only_flags(out["train_args"]).replace("--output-store-protocol tcp ", ""))
    assert (args.actor_num_gpus_per_node, args.sequence_parallel_size, args.dp_replicate_size) == (8, 2, 1)
    assert args.rollout_batch_size * args.n_samples_per_prompt == 32 and args.fsdp_master_dtype == "fp32"
    assert args.eval_interval == 10 and args.eval_reward_key == "total" and args.load is None

    ckpt = tmp_path / "runs/v1/ckpt"
    (ckpt / "iter_0000005" / "model").mkdir(parents=True)
    (ckpt / "latest_checkpointed_iteration.txt").write_text("5")
    with pytest.raises(SystemExit, match="is missing"):  # half-written: miles would start over without saying so
        run_recipe(monkeypatch, "grpo_ref2va", **kwargs)
    (ckpt / "iter_0000005" / "model" / ".metadata").write_text("x")
    again = run_recipe(monkeypatch, "grpo_ref2va", **kwargs)["train_args"]
    assert f"--save {ckpt} " in again and f"--load {ckpt} " in again
    parsed = parse(monkeypatch, without_gpu_only_flags(again).replace("--output-store-protocol tcp ", ""))
    assert parsed.load == str(ckpt) and parsed.start_rollout_id is None  # miles takes the step from the checkpoint


def test_reward_preflight_stops_on_a_missing_model(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(RECIPES))
    common = importlib.import_module("common")
    bad = tmp_path / "rewards.yaml"
    bad.write_text("geometry: {depth_model: /nowhere/depth}\n")
    with pytest.raises(SystemExit, match="HF_ENDPOINT"):
        common.preflight_rewards(str(bad))
    bad.write_text("backends: stub\n")
    common.preflight_rewards(str(bad))
