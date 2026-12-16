"""Render miles Ref2VA rows with diffusers' MiniMax-H3 modular pipeline, optionally with a miles-trained LoRA.

    python -m h3miles.tools.render --rows data/h3/eval.jsonl --lora runs/sft/lora.safetensors \
        --height 384 --width 672 --num-frames 124 --out renders/sft

Used for the DPO losers (``h3miles.dpo.losers``) and for looking at checkpoints outside a run. The conditions of a
row become ``MiniMaxH3ImageReference`` / ``MiniMaxH3VideoReference`` in order, so ``<Picture i>`` / ``<Video k>``
in the prompt name the same media as in training.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("h3miles.render")


class Renderer:
    def __init__(
        self,
        checkpoint: str = "MiniMaxAI/MiniMax-H3",
        lora: str | None = None,
        *,
        height: int,
        width: int,
        device: str = "cuda",
        offload: bool = True,
        steps: int = 50,
        reference_image_short_edge: int | None = None,
    ):
        import torch
        from diffusers import ComponentsManager, ModularPipeline

        self.height, self.width, self.steps, self.device = height, width, steps, device
        manager = None
        if offload:
            manager = ComponentsManager()
            manager.enable_auto_cpu_offload(device=device)
        self.pipe = ModularPipeline.from_pretrained(checkpoint, workflow="ref2va", components_manager=manager)
        self.pipe.load_components(dtype=torch.bfloat16)
        if not offload:
            self.pipe.to(device)
        config = {"canvas_short_edge": min(height, width), "canvas_max_pixels": height * width}
        if reference_image_short_edge:
            config["reference_image_short_edge"] = reference_image_short_edge
        self.pipe.update_components(**config)
        if lora:
            # h3miles.tools.lora diffusers writes the training alpha into the file's metadata; the loader honors it.
            self.pipe.load_lora_weights(lora, adapter_name="h3miles", load_into_transformer_ref=True)

    @staticmethod
    def references(conditions: list[dict]) -> list:
        from diffusers.modular_pipelines.minimax_h3.references import (
            MiniMaxH3ImageReference,
            MiniMaxH3VideoReference,
        )

        refs = []
        for c in conditions:
            if c["type"] == "image":
                refs.append(MiniMaxH3ImageReference.from_file(c["uri"]))
            elif c["type"] == "video":
                refs.append(MiniMaxH3VideoReference.from_file(c["uri"]))
            else:
                raise ValueError(f"unsupported condition type {c['type']!r}")
        return refs

    def __call__(self, prompt: str, conditions: list[dict], num_frames: int, seed: int) -> np.ndarray:
        """-> ``(T, H, W, 3)`` uint8."""
        import torch

        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        video = self.pipe(
            prompt=prompt,
            references=self.references(conditions),
            height=self.height,
            width=self.width,
            num_frames=num_frames,
            num_inference_steps=self.steps,
            generator=generator,
            output_type="np",
            output="videos",
        )
        video = np.asarray(video[0] if isinstance(video, (list, tuple)) or np.ndim(video) == 5 else video)
        if video.dtype != np.uint8:
            video = (np.clip(video, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        if video.shape[1:3] != (self.height, self.width):
            raise ValueError(f"rendered {video.shape[1:3]}, expected {(self.height, self.width)}")
        return video


def main(argv: list[str] | None = None) -> int:
    from ..data.media import write_video

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint", default="MiniMaxAI/MiniMax-H3")
    p.add_argument("--lora", default=None)
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--num-frames", type=int, required=True)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--no-offload", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    rows = [json.loads(line) for line in Path(a.rows).read_text().splitlines() if line.strip()][: a.limit]
    render = Renderer(a.checkpoint, a.lora, height=a.height, width=a.width, offload=not a.no_offload, steps=a.steps)
    out = Path(a.out)
    for i, row in enumerate(rows):
        name = row.get("metadata", {}).get("h3miles", {}).get("sample_id", f"row{i}")
        video = render(row["prompt"], row["conditions"], a.num_frames, a.seed + i)
        write_video(video, out / f"{name}.mp4")
        log.info("rendered %s", name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
