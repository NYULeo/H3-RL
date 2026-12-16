"""Turn a miles LoRA checkpoint into the two formats the recipes hand on.

    # PEFT adapter directory: what --lora-adapter-path / --ref-lora-adapter-path load (DPO and GRPO warm starts)
    python -m h3miles.tools.lora peft --ckpt-dir runs/sft/iter_0000400 --out runs/sft/peft --rank 64 --alpha 128

    # diffusers / SGLang file (miles' exporter + an alpha entry): what h3miles.dpo.losers and h3miles.tools.sample load
    python -m h3miles.tools.lora diffusers --ckpt-dir runs/sft/iter_0000400 --out runs/sft/lora.safetensors \
        --rank 64 --alpha 128

Both read the DCP ``model`` directory every miles LoRA run saves, whose keys are
``model_state.model.base_model.model.<module>.lora_{A,B}.default.weight``.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

DCP_PREFIX = "model_state.model.base_model.model."
# miles' H3TrainPipelineConfig.lora_target_modules (the run's default when --lora-target-modules is unset)
H3_TARGET_MODULES = ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2"]


def _load_dcp(ckpt_dir: str | Path) -> dict:
    import torch
    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

    model_dir = Path(ckpt_dir) / "model"
    if not model_dir.is_dir():
        raise ValueError(f"{model_dir} is not a miles checkpoint model directory (pass the iter_XXXXXXX directory)")
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        dcp_to_torch_save(str(model_dir), tmp.name)
        return torch.load(tmp.name, map_location="cpu", weights_only=False)


def _flatten(tree, prefix=""):
    import torch

    if isinstance(tree, torch.Tensor):
        yield prefix, tree
        return
    for key, value in tree.items():
        yield from _flatten(value, f"{prefix}.{key}" if prefix else key)


def peft_state(flat) -> dict:
    """miles DCP names -> PEFT adapter names (``base_model.model.<module>.lora_{A,B}.weight``)."""
    out = {}
    for name, tensor in _flatten(flat):
        if "lora_" not in name:
            continue
        if not name.startswith(DCP_PREFIX):
            raise ValueError(f"unexpected LoRA key layout: {name}")
        out["base_model.model." + name.removeprefix(DCP_PREFIX).replace(".default.", ".")] = tensor.contiguous()
    if not out:
        raise ValueError("checkpoint holds no LoRA tensors")
    return out


def write_peft_adapter(
    state: dict, out: str | Path, rank: int, alpha: int, target_modules: list[str] | None = None
) -> Path:
    from peft import LoraConfig
    from safetensors.torch import save_file

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    LoraConfig(r=rank, lora_alpha=alpha, target_modules=target_modules or H3_TARGET_MODULES).save_pretrained(out)
    save_file(state, str(out / "adapter_model.safetensors"))
    return out


def write_diffusers_file(flat, out: str | Path, rank: int, alpha: int) -> Path:
    """miles' exporter, plus the ``alpha`` metadata entry diffusers' H3 loader reads as the network alpha (without
    it the adapter loads at ``alpha == rank``, i.e. scaled by ``rank / alpha`` relative to training)."""
    from miles.backends.fsdp_utils.lora_export import convert_lora_state
    from safetensors.torch import save_file

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"lora_rank": str(rank), "lora_alpha": str(alpha), "alpha": str(alpha)}
    save_file(convert_lora_state(flat), str(out), metadata=metadata)
    (out.parent / "adapter_config.json").write_text(json.dumps({"lora_alpha": alpha, "r": rank}, indent=1) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("format", choices=["peft", "diffusers"])
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=int, required=True, help="the run's --lora-rank")
    p.add_argument("--alpha", type=int, required=True, help="the run's --lora-alpha")
    p.add_argument("--target-modules", nargs="+", default=None, help="the run's --lora-target-modules, if set")
    a = p.parse_args(argv)
    if a.format == "diffusers":
        write_diffusers_file(_load_dcp(a.ckpt_dir), a.out, a.rank, a.alpha)
    else:
        state = peft_state(_load_dcp(a.ckpt_dir))
        write_peft_adapter(state, a.out, a.rank, a.alpha, a.target_modules)
    print(json.dumps({"format": a.format, "out": str(Path(a.out).resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
