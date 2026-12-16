"""Stage 1 - LoRA SFT of H3 Ref2VA on the converted multi-view rows (miles' own SFT path, unchanged).

    python recipes/sft_ref2va.py --data-dir /abs/data/h3

Trains on ``sft.jsonl`` (clean + augmented reference variants per sample, from ``h3miles.data.convert``) with
``--loss-type sft_loss``: the velocity MSE on both target streams. miles encodes cache misses in-run into
``<data-dir>/.sft_cache``; pre-encoding fills that cache under miles' own keys and sidesteps the encoder mismatch
described in ``h3miles.compat`` (recommended):

    python -m h3miles.encode sft --rows <data-dir>/sft.jsonl --height H --width W --num-frames T

Then export the adapter for the later stages:

    python -m h3miles.tools.lora peft      --ckpt-dir <run>/ckpt/iter_XXXXXXX --out <run>/peft --rank 64 --alpha 128
    python -m h3miles.tools.lora diffusers --ckpt-dir <run>/ckpt/iter_XXXXXXX --out <run>/lora.safetensors \
        --rank 64 --alpha 128
"""

from dataclasses import dataclass

import common
import miles.utils.external_utils.command_utils as U
import typer


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    data_dir: str = ""
    num_epoch: int = 3
    rollout_batch_size: int = 32
    num_steps_per_rollout: int = 4
    lr: float = 3e-5
    lora_rank: int = 64
    lora_alpha: int = 128
    save_interval: int = 20
    num_gpus: int = 8
    resume_ckpt: str = ""
    start_rollout: int = -1
    wandb_project: str = "h3miles-sft"
    extra_args: str = ""


def execute(args: ScriptArgs) -> None:
    if not args.data_dir:
        raise SystemExit("--data-dir is required (the output folder of h3miles.data.convert)")
    g = common.grid(args.data_dir)
    run_name = f"h3miles_sft_{U.create_run_id()}"

    ckpt_args = (
        common.checkpoint_args()
        + f"--sft-encoder-checkpoint {common.MODEL} "
        + f"--save {args.output_dir}/{run_name}/ckpt --save-interval {args.save_interval} "
    )
    if args.resume_ckpt:
        ckpt_args += f"--load {args.resume_ckpt} "
        if args.start_rollout >= 0:
            ckpt_args += f"--start-rollout-id {args.start_rollout} "

    rollout_args = (
        "--rollout-function-path miles.rollout.sft_rollout.generate_rollout "
        f"--prompt-data {args.data_dir}/sft.jsonl --input-key prompt "
        f"--rollout-batch-size {args.rollout_batch_size} --num-epoch {args.num_epoch} "
        f"--num-steps-per-rollout {args.num_steps_per_rollout} " + common.grid_args(g)
    )
    sft_args = (
        "--loss-type sft_loss --train-only "
        "--custom-convert-samples-to-train-data-path miles.rollout.sft_rollout.convert_samples_to_train_data "
        "--custom-rollout-log-function-path miles.rollout.sft_rollout.log_rollout_data "
        "--sft-offload-encoder "
    )
    optimizer_args = f"--lr {args.lr} --adam-beta2 0.999 --weight-decay 0.01 --adam-eps 1e-15 "
    wandb_args = U.get_default_wandb_args(__file__, run_id=run_name, project=args.wandb_project)
    misc_args = f"--actor-num-gpus-per-node {args.num_gpus} --num-gpus-per-node {args.num_gpus} "

    U.execute_train(
        train_args=(
            f"{ckpt_args} {rollout_args} {sft_args} {optimizer_args} "
            f"{common.lora_args(args.lora_rank, args.lora_alpha)} {wandb_args} {common.fsdp_args()} {misc_args} "
            f"{args.extra_args}"
        ),
        num_gpus_per_node=args.num_gpus,
        config=args,
        train_script="train_sft.py",
        extra_env_vars=common.env(),
    )


@U.dataclass_cli
def main(args: ScriptArgs) -> None:
    execute(args)


if __name__ == "__main__":
    typer.run(main)
