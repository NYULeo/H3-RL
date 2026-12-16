"""Stage 2 - Flow-DPO cold start against the SFT model, as a miles custom loss.

    python recipes/dpo_ref2va.py --data-dir /abs/data/h3 --sft-adapter /abs/runs/sft/peft

Before it:

    python -m h3miles.dpo.losers build ... ; python -m h3miles.dpo.losers merge --rows <data-dir>/sft.jsonl
    python -m h3miles.encode dpo --rows <data-dir>/dpo/dpo_pairs.jsonl --height H --width W --num-frames T

The policy continues from the SFT adapter (``--lora-adapter-path``); the reference is the frozen SFT model
(``--ref-mode ref --ref-load <H3> --ref-lora-adapter-path <SFT adapter>``). Pass ``--ref-cpu-offload`` through
``--extra-args`` when GPU memory is short. ``--ref-to-base`` makes the plain base model the reference instead
(``--ref-mode lora_base``: no second model, a weaker anchor).
"""

from dataclasses import dataclass

import common
import miles.utils.external_utils.command_utils as U
import typer


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    data_dir: str = ""
    sft_adapter: str = ""
    pairs: str = ""  # default: <data-dir>/dpo/dpo_pairs.jsonl
    beta: float = 2000.0
    sft_weight: float = 0.0
    num_epoch: int = 2
    rollout_batch_size: int = 32
    num_steps_per_rollout: int = 4
    lr: float = 1e-5
    lora_rank: int = 64
    lora_alpha: int = 128
    seed: int = 1234
    ref_to_base: bool = False
    save_interval: int = 20
    num_gpus: int = 8
    wandb_project: str = "h3miles-dpo"
    extra_args: str = ""


def execute(args: ScriptArgs) -> None:
    if not args.data_dir or not args.sft_adapter:
        raise SystemExit("--data-dir and --sft-adapter (PEFT dir from `h3miles.tools.lora peft`) are required")
    g = common.grid(args.data_dir)
    pairs = args.pairs or f"{args.data_dir}/dpo/dpo_pairs.jsonl"
    run_name = f"h3miles_dpo_{U.create_run_id()}"

    ckpt_args = (
        common.checkpoint_args()
        + f"--sft-encoder-checkpoint {common.MODEL} --seed {args.seed} "
        + f"--save {args.output_dir}/{run_name}/ckpt --save-interval {args.save_interval} "
        + "--train-pipeline-config-path h3miles.dpo.config.H3DPOTrainPipelineConfig "
    )
    ref_args = (
        "--ref-mode lora_base "
        if args.ref_to_base
        else f"--ref-mode ref --ref-load {common.MODEL} --ref-lora-adapter-path {args.sft_adapter} "
    )
    rollout_args = (
        "--rollout-function-path h3miles.dpo.rollout.generate_rollout "
        f"--prompt-data {pairs} --input-key prompt "
        f"--rollout-batch-size {args.rollout_batch_size} --num-epoch {args.num_epoch} "
        f"--num-steps-per-rollout {args.num_steps_per_rollout} " + common.grid_args(g)
    )
    dpo_args = (
        "--loss-type custom_loss --train-only "
        "--custom-prepare-train-batch-path h3miles.dpo.loss.prepare_dpo_batch "
        "--custom-loss-function-path h3miles.dpo.loss.dpo_loss_formula "
        "--custom-convert-samples-to-train-data-path h3miles.dpo.rollout.convert_samples_to_train_data "
        "--custom-rollout-log-function-path h3miles.dpo.rollout.log_rollout_data "
        # the comparison is about the video; the soundtrack stays fed but unscored
        "--fsdp-supervised-streams visual "
    )
    optimizer_args = f"--lr {args.lr} --adam-beta2 0.999 --weight-decay 0.0 --adam-eps 1e-15 "
    wandb_args = U.get_default_wandb_args(__file__, run_id=run_name, project=args.wandb_project)
    misc_args = f"--actor-num-gpus-per-node {args.num_gpus} --num-gpus-per-node {args.num_gpus} "

    U.execute_train(
        train_args=(
            f"{ckpt_args} {ref_args} {rollout_args} {dpo_args} {optimizer_args} "
            f"{common.lora_args(args.lora_rank, args.lora_alpha, args.sft_adapter)} {wandb_args} "
            f"{common.fsdp_args()} {misc_args} {args.extra_args}"
        ),
        num_gpus_per_node=args.num_gpus,
        config=args,
        train_script="train_sft.py",
        extra_env_vars=common.env({"H3MILES_DPO_BETA": str(args.beta), "H3MILES_DPO_SFT_WEIGHT": str(args.sft_weight)}),
    )


@U.dataclass_cli
def main(args: ScriptArgs) -> None:
    execute(args)


if __name__ == "__main__":
    typer.run(main)
