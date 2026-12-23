"""A short Flow-GRPO trial of H3 Ref2VA, instrumented for profiling.

    python recipes/grpo_trial.py --data-dir /abs/data/h3 --output-dir /abs/runs/trial --num-gpus-per-node 2  # 2 GPUs
    python recipes/grpo_trial.py --data-dir /abs/data/h3 --output-dir /abs/runs/trial                         # 8 GPUs
    python recipes/grpo_trial.py --data-dir /abs/data/h3 --output-dir /abs/runs/trial --num-nodes 2           # 16

It is ``recipes/grpo_ref2va.py`` with the per-request shapes unchanged (canvas, frames, references, group of 8,
10 steps, SDE window, LoRA, TP-2 engines with 2 requests in flight) and only these differences:

* ``--num-rollout 4``: step 0 warms up engines, allocator and the first weight sync, the report measures the rest;
  no eval, one checkpoint at the end;
* the batch: the production 32 prompts from 16 GPUs up, 2 prompts per engine below (16 videos per engine and step,
  the size of miles' own 2-GPU H3 recipe); ``--rollout-batch-size`` overrides it;
* on 2 GPUs, a bf16 FSDP master copy and gradient reduce, as in miles' 2-GPU H3 recipe (an fp32 copy of the 31B
  DiT does not fit next to it); ``--fsdp-master-dtype`` / ``--fsdp-reduce-dtype`` override it;
* miles' dashboard (``--use-miles-dashboard``): every Timer phase of the rollout manager and the train ranks, every
  sample's generate / deserialize / reward span, and NVML GPU utilization, memory and power of the first node;
* every metric miles logs, mirrored to ``<profile>/metrics.jsonl`` (``MILES_METRICS_JSONL``), including the
  ``perf/*`` timers and the reward's per-component timings;
* when the job ends (or fails), ``h3miles.tools.profile_report`` writes ``report.md`` / ``report.json`` and miles'
  ``timeline.html`` into ``<output-dir>/<run>/profile``.

``--reward stub`` swaps the reward models for weight-free stand-ins, to separate the reward's cost from the rest;
``--no-deterministic`` drops ``--deterministic-mode`` to see what it costs.
"""

import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import common
import grpo_ref2va
import miles.utils.external_utils.command_utils as U
import typer
import yaml


@dataclass
class ScriptArgs(grpo_ref2va.ScriptArgs):
    num_rollout: int = 4
    warmup_steps: int = 1
    eval_interval: int = 0
    save_interval: int = 1_000_000  # miles still saves once after the last step
    num_nodes: int = 1
    rollout_batch_size: int = 0  # 0: 32 from 16 GPUs up, else 2 prompts per engine
    fsdp_master_dtype: str = ""  # "": bf16 on 2 GPUs, else fp32
    fsdp_reduce_dtype: str = ""
    reward: str = "task"  # task: configs/rewards.yaml (or --rewards); stub: weight-free stand-ins
    deterministic: bool = True
    wandb_project: str = "h3miles-trial"


def stub_rewards(src: str, out: Path) -> str:
    cfg = yaml.safe_load(Path(src).read_text()) or {}
    cfg["backends"] = "stub"
    for name in ("quality", "vlm"):
        cfg.setdefault("weights", {})[name] = 0.0
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(out)


def prepare(args: ScriptArgs) -> tuple[str, str, Path]:
    """``(run_name, train_args, profile_dir)``: the GRPO recipe's command line plus the profiling flags."""
    if args.reward not in ("task", "stub"):
        raise SystemExit("--reward must be 'task' or 'stub'")
    run_name = f"h3miles_trial_{U.create_run_id()}"
    profile = Path(args.output_dir).resolve() / run_name / "profile"
    profile.mkdir(parents=True, exist_ok=True)
    if args.reward == "stub":
        args.rewards = stub_rewards(args.rewards, profile / "rewards_stub.yaml")
    num_gpus = args.num_nodes * args.num_gpus_per_node
    engines = num_gpus // 2
    if not args.rollout_batch_size:
        args.rollout_batch_size = 32 if num_gpus >= 16 else 2 * engines
    for name in ("fsdp_master_dtype", "fsdp_reduce_dtype"):
        if not getattr(args, name):
            setattr(args, name, "bf16" if num_gpus <= 2 else "fp32")
    run_name, train_args = grpo_ref2va.build(args, run_name)
    if not args.deterministic:
        train_args = train_args.replace("--deterministic-mode ", "")
    train_args += f" --use-miles-dashboard --miles-dashboard-workspace {profile / 'dashboard'} "
    (profile / "trial.json").write_text(
        json.dumps(
            {
                "run_name": run_name,
                "warmup_steps": args.warmup_steps,
                "videos_per_step": args.rollout_batch_size * args.n_samples_per_prompt,
                "num_gpus": num_gpus,
                "engines": engines,
                "engine_concurrency": 2,
                "grid": common.grid(args.data_dir),
                "script_args": asdict(args),
                "train_args": train_args,
            },
            indent=2,
            default=str,
        )
        + "\n"
    )
    return run_name, train_args, profile


def execute(args: ScriptArgs) -> None:
    _, train_args, profile = prepare(args)
    env = common.env({"MILES_METRICS_JSONL": str(profile / "metrics.jsonl")})
    try:
        U.execute_train(
            train_args=train_args, num_gpus_per_node=args.num_gpus_per_node, config=args, extra_env_vars=env
        )
    finally:
        # a failed or interrupted trial is still worth profiling up to where it got
        subprocess.run(
            [sys.executable, "-m", "h3miles.tools.profile_report", "--profile-dir", str(profile)],
            check=False,
            env={**os.environ, "PYTHONPATH": str(common.REPO)},
        )
        print(f"profile: {profile}", flush=True)


@U.dataclass_cli
def main(args: ScriptArgs) -> None:
    common.preflight(args.output_store, args.attention_backend)
    if args.reward == "task":
        common.preflight_rewards(args.rewards)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
