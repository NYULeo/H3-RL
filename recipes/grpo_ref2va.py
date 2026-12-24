"""Stage 3 - online Flow-GRPO on H3 Ref2VA with the geometry / appearance / anti-leakage reward.

    python recipes/grpo_ref2va.py --data-dir /abs/data/h3 --init-adapter /abs/runs/dpo/peft --num-nodes 2

miles' Ref2VA GRPO recipe (SGLang rollouts, SDE on an early-to-mid window, LoRA IPC weight sync, output store), with
three swaps: the rows are ``grpo.jsonl`` from ``h3miles.data.convert``; the reward is ``h3miles.rewards.miles_rm``
(``--reward-key total``, every sub-score logged); and, unless ``--no-pairwise``, advantages are Pref-GRPO-style
pairwise win rates (``h3miles.advantages``) instead of mean/std-normalized scores.

The rows' media must sit on a filesystem every node mounts at the same absolute path: SGLang workers and the reward
actors read the references, the white-model render and the masks straight from the paths in the rows.
"""

from dataclasses import dataclass
from pathlib import Path

import common
import miles.utils.external_utils.command_utils as U
import typer
from miles.utils.http_utils import get_host_info


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    data_dir: str = ""
    run_name: str = ""  # a fixed name makes the run resumable: the same command continues from its last checkpoint
    init_adapter: str = ""  # PEFT dir of the SFT or DPO stage; empty = start from the base model
    rewards: str = str(common.REPO / "configs" / "rewards.yaml")
    pairwise: bool = True
    kl_beta: float = 0.0  # > 0 anchors to the init adapter's model (a second, frozen copy of H3)
    num_rollout: int = 80
    rollout_batch_size: int = 32
    n_samples_per_prompt: int = 8
    num_steps_per_rollout: int = 2
    num_denoise_steps: int = 10
    num_sde_steps: int = 3
    sde_window: str = "0,6"  # a random 3-step window inside steps 0-5 of 10: early-to-mid (miles: 0,9)
    noise_level: float = 0.8
    lr: float = 3e-4
    lora_rank: int = 64
    lora_alpha: int = 128
    eval_interval: int = 5
    eval_size: int = 16
    save_interval: int = 5
    num_nodes: int = 2
    num_gpus_per_node: int = 8
    # fp32 is miles' default; on 2 GPUs an fp32 master copy of the 31B DiT does not fit (miles' 2-GPU H3 recipe: bf16)
    fsdp_master_dtype: str = "fp32"
    fsdp_reduce_dtype: str = "fp32"
    # rollout tensors through Mooncake instead of Ray's object store (miles' multi-node H3 recipe; its 2-GPU one: off)
    output_store: bool = True
    # rdma needs working RDMA NICs on every node; tcp is slower but works anywhere (a pod whose HCAs fail handshakes
    # ends reads with Mooncake LEASE_EXPIRE)
    output_store_protocol: str = "rdma"
    attention_backend: str = "_flash_4"  # FSDP side; "" keeps diffusers' default
    # keep the engines' Qwen3-VL text encoder (25 GB) in host memory between uses: on 80 GB GPUs it does not fit next
    # to a TP-2 half of the DiT and the Ref2VA activations (ref video + target video + 7 images)
    offload_text_encoder: bool = True
    # each training sample's ~18k tokens split over this many GPUs (Ulysses); the FSDP shard of the DiT is unchanged.
    # 1 runs out of memory in the first backward on 80 GB GPUs; 2 peaked at 60 GB allocated on 2 H800s
    sequence_parallel_size: int = 2
    wandb_project: str = "h3miles-grpo"
    extra_args: str = ""


def _eval_slice(data_dir: str, size: int) -> str:
    rows = Path(data_dir) / "eval.jsonl"
    if not rows.exists() or not rows.read_text().strip():
        return ""
    lines = rows.read_text().splitlines(keepends=True)[:size]
    out = Path(data_dir) / f"eval_{size}.jsonl"
    out.write_text("".join(lines))
    return str(out)


def build(args: ScriptArgs, run_name: str = "") -> tuple[str, str]:
    """``(run_name, train_args)``; ``recipes/grpo_trial.py`` builds on it."""
    if not args.data_dir:
        raise SystemExit("--data-dir is required (the output folder of h3miles.data.convert)")
    g = common.grid(args.data_dir)
    run_name = run_name or args.run_name or f"h3miles_grpo_{U.create_run_id()}"
    num_gpus = args.num_nodes * args.num_gpus_per_node
    if num_gpus < 2 or num_gpus % 2:
        raise SystemExit("Ref2VA engines run tensor-parallel over 2 GPUs: use an even number of GPUs, at least 2")

    ckpt_dir = f"{args.output_dir}/{run_name}/ckpt"
    ckpt_args = (
        common.checkpoint_args()
        + f"--save {ckpt_dir} --save-interval {args.save_interval} "
        + common.resume_args(ckpt_dir)
    )
    rollout_args = (
        "--rollout-function-path miles.rollout.sglang_diffusion_rollout.generate_rollout "
        f"--prompt-data {args.data_dir}/grpo.jsonl --input-key prompt --rollout-shuffle "
        f"--rollout-batch-size {args.rollout_batch_size} --n-samples-per-prompt {args.n_samples_per_prompt} "
        f"--num-steps-per-rollout {args.num_steps_per_rollout} --num-rollout {args.num_rollout} "
        "--rollout-microgroup-size 1 --rollout-parser-num-workers 2 "
        "--micro-batch-size-sample 1 --micro-batch-size-tstep 1 "
        "--diffusion-train-iter-order sample_major --train-dp-split-mode stride "
    )
    diffusion_args = (
        common.grid_args(g)
        + f"--diffusion-num-steps {args.num_denoise_steps} --diffusion-noise-level {args.noise_level} "
        "--diffusion-sde-type visual=cps,audio=ode --fsdp-supervised-streams visual "
        "--diffusion-step-strategy-path miles.rollout.step_strategy_hub.sde_window "
        f"--diffusion-num-sde-steps {args.num_sde_steps} --diffusion-sde-window-range {args.sde_window} "
        "--diffusion-h3-reference-resize-mode match "
        "--diffusion-audio-flow-shift 3.0 --diffusion-flow-shift 12.0 --diffusion-fps 24 "
    )
    eval_args = ""
    eval_data = _eval_slice(args.data_dir, args.eval_size) if args.eval_interval else ""
    if eval_data:
        eval_args = (
            f"--eval-interval {args.eval_interval} --eval-prompt-data h3miles_eval {eval_data} "
            "--n-samples-per-eval-prompt 1 --diffusion-eval-num-steps 20 "
            # the scores cannot show everything: keep the videos too (same clips and seeds, so runs compare one to one)
            f"--save-eval-media-dir {args.output_dir}/{run_name}/eval_videos "
        )
    grpo_args = (
        "--advantage-estimator grpo --globalize-reward-std --diffusion-clip-range 1e-4 "
        # per stream: the KL of the scored (cps) video and of the ode audio differ in scale; audio is not trained
        f"--diffusion-kl-beta visual={args.kl_beta},audio=0.0 "
    )
    if args.kl_beta > 0:
        if not args.init_adapter:
            raise SystemExit("--kl-beta > 0 anchors to --init-adapter's model; pass one (or use --kl-beta 0)")
        grpo_args += (
            f"--ref-mode ref --ref-load {common.MODEL} --ref-lora-adapter-path {args.init_adapter} --ref-cpu-offload "
        )
    reward_args = (
        f"--custom-rm-path h3miles.rewards.miles_rm.task_rm --custom-rm-args {args.rewards} --reward-key total "
    )
    if args.pairwise:
        reward_args += "--custom-reward-post-process-path h3miles.advantages.pairwise_post_process "
    optimizer_args = f"--lr {args.lr} --weight-decay 1e-4 --adam-eps 1e-8 "
    lora = common.lora_args(args.lora_rank, args.lora_alpha, args.init_adapter) + "--lora-ipc-weight-sync "
    wandb_args = U.get_default_wandb_args(__file__, run_id=run_name, project=args.wandb_project, wandb_log_num_images=4)
    sglang_args = (
        "--use-miles-router --sglang-model-variant ref2va --sglang-server-concurrency 2 "
        # merging the LoRA into bf16 engine weights rounds away about half of its update
        "--sglang-lora-merge-mode dynamic "
        "--sglang-tp-size 2 --sglang-sp-degree 1 --sglang-ulysses-degree 1 --sglang-ring-degree 1 "
        "--sglang-dit-precision bf16 --update-weight-buffer-size 2147483648 "
        "--rollout-video-dtype uint8 "
    )
    if args.offload_text_encoder:
        # not --sglang-text-encoder-cpu-offload: miles forwards every --sglang-* field, and sglang reads the forwarded
        # empty --cpu-offload-components as an explicit "keep every component resident", which overrides that flag
        sglang_args += "--sglang-cpu-offload-components text_encoder "
    if args.output_store:
        sglang_args += (
            f"--use-output-store --output-store-mooncake-master {get_host_info()[1]}:50071 "
            f"--output-store-protocol {args.output_store_protocol} "
        )
    attention = f"--fsdp-attention-backend {args.attention_backend} " if args.attention_backend else ""
    train_backend_args = (
        f"--train-backend fsdp --diffusion-forward-dtype bf16 {attention}"
        f"--fsdp-master-dtype {args.fsdp_master_dtype} --fsdp-reduce-dtype {args.fsdp_reduce_dtype} "
        f"--dp-replicate-size {args.num_nodes} --gradient-checkpointing "
        f"--sequence-parallel-size {args.sequence_parallel_size} "
    )
    misc_args = (
        f"--actor-num-nodes {args.num_nodes} --actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--rollout-num-gpus {num_gpus} --rollout-num-gpus-per-engine 2 --num-gpus-per-node {args.num_gpus_per_node} "
        "--colocate --deterministic-mode "
        "--rollout-health-check-interval 60 --miles-router-health-check-failure-threshold 30 "
    )
    train_args = (
        f"{ckpt_args} {rollout_args} {diffusion_args} {eval_args} {grpo_args} {optimizer_args} {lora} "
        f"{reward_args} {wandb_args} {sglang_args} {train_backend_args} {misc_args} {args.extra_args}"
    )
    return run_name, train_args


def execute(args: ScriptArgs) -> None:
    run_name, train_args = build(args)
    run_dir = Path(args.output_dir).resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run: {run_dir}\nwatch it: python -m h3miles.tools.progress {run_dir}", flush=True)
    U.execute_train(
        train_args=train_args,
        num_gpus_per_node=args.num_gpus_per_node,
        config=args,
        # every metric miles logs, also without W&B; h3miles.tools.progress reads it
        extra_env_vars=common.env({"MILES_METRICS_JSONL": str(run_dir / "metrics.jsonl")}),
    )


@U.dataclass_cli
def main(args: ScriptArgs) -> None:
    common.preflight(args.output_store, args.attention_backend)
    common.preflight_rewards(args.rewards)
    execute(args)


if __name__ == "__main__":
    typer.run(main)
