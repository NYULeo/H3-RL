"""Flags the three recipes share (no ``from __future__ import annotations``: typer reads the recipes' types)."""

import json
import os
from pathlib import Path

MODEL = os.environ.get("H3MILES_MODEL", "MiniMaxAI/MiniMax-H3")
REPO = Path(__file__).resolve().parents[1]


def grid(data_dir: str) -> dict:
    """The canvas and frame count the data was converted to (``index.json`` from ``h3miles.data.convert``)."""
    path = Path(data_dir) / "index.json"
    if not path.exists():
        raise SystemExit(f"{path} not found: convert the manifest with `python -m h3miles.data.convert` first")
    return json.loads(path.read_text())


def grid_args(g: dict) -> str:
    return (
        f"--diffusion-height {g['height']} --diffusion-width {g['width']} "
        f"--diffusion-output-num-frames {g['num_frames']} "
        # H3 distilled CFG into the checkpoint; the family rejects guided training.
        "--diffusion-guidance-scale 1.0 --diffusion-task ref2va "
    )


def checkpoint_args() -> str:
    return (
        f"--hf-checkpoint {MODEL} "
        "--update-weight-target-module transformer --hf-checkpoint-component transformer=transformer_ref "
    )


def lora_args(rank: int, alpha: int, init_adapter: str = "") -> str:
    out = f"--use-lora --lora-rank {rank} --lora-alpha {alpha} --lora-init-weights gaussian "
    if init_adapter:
        out += f"--lora-adapter-path {init_adapter} "
    return out


def fsdp_args() -> str:
    return (
        "--train-backend fsdp --fsdp-master-dtype fp32 --fsdp-reduce-dtype fp32 --diffusion-forward-dtype bf16 "
        # each target stream samples sigmas on its own serving schedule: video shift 12, audio shift 3
        "--fsdp-flow-shift visual=12,audio=3 "
        "--micro-batch-size 1 --gradient-checkpointing "
    )


def env(extra: dict | None = None) -> dict:
    """Ray workers import the h3miles plug-ins: put this checkout on their path even if it is not pip-installed."""
    return {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONPATH": str(REPO), **(extra or {})}
