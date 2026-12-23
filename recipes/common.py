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


SGLANG_DIR = os.environ.get("SGLANG_DIR", "/sgl-workspace/sglang")
# read-only output-store clients mount no segment (size 0), which Mooncake accepts from 0.3.12 (miles' Dockerfile)
MOONCAKE_MIN = (0, 3, 12)
MOONCAKE_PIN = "0.3.13.post1"
FLASH_MODULES = {"_flash_3": "flash_attn_interface", "_flash_4": "flash_attn.cute"}


def _version_tuple(version: str) -> tuple:
    out = []
    for part in version.split(".")[:3]:
        digits = "".join(c for c in part if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def preflight(output_store: bool, attention_backend: str) -> None:
    """Fail on the launch node, with the fix, for what the job would only reject after Ray is up.

    miles' official image installs these; its bare-metal installer (``install-miles-diffusion``) does not install
    ``radix_transfer_plugins`` and pins an older Mooncake.
    """
    import importlib
    import importlib.metadata
    import shutil

    problems = []
    # every H3 engine exits at start without them, a minute into the job; miles' bare-metal installer has neither
    media_tools = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if media_tools:
        problems.append(
            f"{' and '.join(media_tools)} not found; SGLang's H3 pipeline needs both:\n    apt-get install -y ffmpeg"
        )
    if output_store:
        try:
            from radix_transfer_plugins import OutputStore

            if not hasattr(OutputStore, "read_slot"):
                raise ImportError
        except ImportError:
            problems.append(
                "radix_transfer_plugins (with OutputStore.read_slot) is not installed; it is in the sglang checkout:\n"
                f"    pip install -e {SGLANG_DIR}/radix_transfer_plugins --no-deps"
            )
        try:
            version = importlib.metadata.version("mooncake-transfer-engine")
        except importlib.metadata.PackageNotFoundError:
            version = None
        if version is None or _version_tuple(version) < MOONCAKE_MIN:
            problems.append(
                f"mooncake-transfer-engine {version or 'is not installed'}; the output store needs >= 0.3.12:\n"
                f"    pip install mooncake-transfer-engine=={MOONCAKE_PIN}"
            )
    # what the SGLang engines import first; a missing package surfaces here instead of a minute into the job
    for name in (
        "sglang.srt.multimodal.processors.base_processor",
        "sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline",
        "miles.backends.sglang_diffusion_utils.sglang_diffusion_engine",
    ):
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001
            problems.append(
                f"{name} does not import ({exc!r}); install what miles' requirements.txt lists and is missing:\n"
                "    pip install --no-deps blake3==1.0.11 zstandard==0.25.0 decord2==3.4.0 scikit-video==1.1.11"
            )
            break
    # SGLang loads FlashAttention-3 from the sgl-fa3 wheel (SGLANG_USE_SGL_FA3_KERNEL, default on); miles' image, on
    # torch 2.11 where that wheel does not exist, exposes the same kernels of the pinned sglang-kernel under its name
    if os.environ.get("SGLANG_USE_SGL_FA3_KERNEL", "1").lower() not in ("0", "false"):
        try:
            importlib.import_module("sgl_fa3")
        except Exception as exc:  # noqa: BLE001
            problems.append(
                f"sgl_fa3 does not import ({exc!r}); the SGLang engines load FlashAttention-3 from it. "
                "Expose sglang-kernel's, as miles' Dockerfile does:\n"
                "    python3 -c \"import pathlib, sysconfig; pathlib.Path(sysconfig.get_paths()['purelib'], "
                "'sgl_fa3.py').write_text('from sgl_kernel.flash_attn import flash_attn_varlen_func, "
                "flash_attn_with_kvcache  # noqa: F401\\n')\""
            )
    module = FLASH_MODULES.get(attention_backend)
    if module:
        try:
            importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001 - a broken CUDA extension raises more than ImportError
            problems.append(
                f"--attention-backend {attention_backend} needs {module}, which does not import ({exc!r});\n"
                "    pass --attention-backend '' for diffusers' default attention"
            )
    if problems:
        raise SystemExit(
            "preflight failed (add --no-output-store to run without the output store):\n- " + "\n- ".join(problems)
        )


def preflight_rewards(rewards_yaml: str) -> None:
    """Load the reward models once on the launch node: this downloads them into the caches the reward actors read, and
    a missing one stops here instead of after the first rollout."""
    import torch

    from h3miles.rewards.composite import build_reward
    from h3miles.rewards.config import load_rewards_config

    cfg = load_rewards_config(rewards_yaml)
    try:
        build_reward(cfg, torch.device("cpu")).load()
    except Exception as exc:  # noqa: BLE001 - hub, network and torchvision errors all mean the same here
        raise SystemExit(
            f"preflight failed: a reward model did not load ({type(exc).__name__}: {exc})\n"
            f"- Hugging Face ({cfg.geometry.depth_model}, {cfg.appearance.feature_model}): if this pod cannot reach "
            "huggingface.co, set HF_ENDPOINT to a mirror your team uses, or copy the two folders over and put "
            f"their absolute paths in {rewards_yaml} (geometry.depth_model, appearance.feature_model)\n"
            "- RAFT: put https://download.pytorch.org/models/raft_small_C_T_V2-01064c6d.pth into "
            f"{torch.hub.get_dir()}/checkpoints/"
        ) from exc
    print(f"reward models ready ({cfg.backends})", flush=True)


def resume_args(ckpt_dir: str) -> str:
    """``--load`` for a run directory that already holds a finished checkpoint, else nothing.

    miles only logs an error when a checkpoint does not load and then trains from scratch, so an incomplete one is
    rejected here.
    """
    tracker = Path(ckpt_dir) / "latest_checkpointed_iteration.txt"
    if not tracker.exists():
        return ""
    step = int(tracker.read_text().strip())
    model = Path(ckpt_dir) / f"iter_{step:07d}" / "model" / ".metadata"
    if not model.exists():
        raise SystemExit(f"{tracker} names step {step}, but {model} is missing: point it at an older complete iter_*")
    print(f"resuming from step {step} of {ckpt_dir}", flush=True)
    return f"--load {ckpt_dir} "


def env(extra: dict | None = None) -> dict:
    """Ray workers import the h3miles plug-ins: put this checkout on their path even if it is not pip-installed."""
    return {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONPATH": str(REPO), **(extra or {})}
