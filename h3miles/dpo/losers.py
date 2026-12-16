"""Build the Flow-DPO pairs: render losers with the SFT policy (diffusers + its exported LoRA), pair them with the
ground-truth targets.

    # one process per GPU
    CUDA_VISIBLE_DEVICES=$i python -m h3miles.dpo.losers build --rows data/h3/sft.jsonl \
        --lora runs/sft/lora.safetensors --rewards configs/rewards.yaml \
        --height 384 --width 672 --num-frames 124 --shard $i --num-shards 8
    python -m h3miles.dpo.losers merge --rows data/h3/sft.jsonl        # -> data/h3/dpo/dpo_pairs.jsonl

Kinds, one per failure mode of the plan (each loser is generated from a *perturbed* request; the pair's
conditioning is always the correct one, so DPO learns "given these references, not that"):

``wrong_object``  the object references of another sample (texture mis-binding)
``wrong_scene``   the scene references and panorama of another sample (scene crosstalk)
``drop_refs``     the white-model render alone, no appearance references (white-model leakage)
``copy_paste``    ``--copy-paste-candidates`` renders of the correct request; the one with the lowest geometry
                  reward (most likely a pasted reference view) loses

Only clean rows (variant 0) with a target are used. Output rows are the correct row plus
``metadata.h3miles_dpo = {"loser": <mp4>, "kind": ...}``; ``python -m h3miles.encode dpo`` encodes them.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from ..data.prompt import build_prompt

log = logging.getLogger("h3miles.dpo.losers")
KINDS = ("wrong_object", "wrong_scene", "drop_refs", "copy_paste")


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:4], "little")


def _meta(row: dict) -> dict:
    return row["metadata"]["h3miles"]


def clean_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if "target" in r and _meta(r).get("variant", 0) == 0]


def split_conditions(row: dict) -> dict[str, list[dict]]:
    roles = _meta(row)["condition_roles"]
    out: dict[str, list[dict]] = {}
    for role, cond in zip(roles, row["conditions"], strict=True):
        out.setdefault(role, []).append(cond)
    return out


def assemble(by_role: dict[str, list[dict]], caption: str) -> tuple[str, list[dict]]:
    """Conditions in the converter's order (scene, object, panorama, then the render) and the matching prompt."""
    roles, conditions = [], []
    for role in ("scene", "object", "panorama", "white_model"):
        for cond in by_role.get(role, []):
            roles.append(role)
            conditions.append(cond)
    if len([c for c in conditions if c["type"] == "image"]) > 9:
        raise ValueError("perturbed request exceeds H3's 9 image references")
    return build_prompt(roles, [c["type"] for c in conditions], caption), conditions


def perturbed_request(row: dict, kind: str, donor: dict | None) -> tuple[str, list[dict]]:
    own = split_conditions(row)
    caption = _meta(row)["caption"]
    if kind == "drop_refs":
        return assemble({"white_model": own["white_model"]}, caption)
    if donor is None:
        raise ValueError(f"{kind} needs a donor sample")
    theirs = split_conditions(donor)
    mixed = dict(own)
    if kind == "wrong_object":
        if not theirs.get("object"):
            raise ValueError("donor has no object references")
        mixed["object"] = theirs["object"]
    elif kind == "wrong_scene":
        if not theirs.get("scene"):
            raise ValueError("donor has no scene references")
        mixed["scene"] = theirs["scene"]
        mixed.pop("panorama", None)
        if theirs.get("panorama"):
            mixed["panorama"] = theirs["panorama"]
    else:
        raise ValueError(f"unknown perturbation {kind!r}")
    return assemble(mixed, caption)


def pick_donor(rows: list[dict], i: int, kind: str, seed: int) -> dict | None:
    role = "object" if kind == "wrong_object" else "scene"
    me = _meta(rows[i])
    candidates = [
        j
        for j, r in enumerate(rows)
        if j != i
        and _meta(r)["sample_id"] != me["sample_id"]
        and split_conditions(r).get(role)
        and {c["uri"] for c in split_conditions(r)[role]} != {c["uri"] for c in split_conditions(rows[i]).get(role, [])}
    ]
    if not candidates:
        return None
    return rows[candidates[_seed(seed, me["sample_id"], kind) % len(candidates)]]


def pair_row(row: dict, loser: Path, kind: str, extra: dict | None = None) -> dict:
    out = copy.deepcopy(row)
    out["metadata"]["h3miles_dpo"] = {"loser": str(loser.resolve()), "kind": kind, **(extra or {})}
    return out


def build(args) -> int:
    import torch

    from ..data.media import write_video
    from ..tools.render import Renderer

    rows = clean_rows([json.loads(x) for x in Path(args.rows).read_text().splitlines() if x.strip()])
    kinds = args.kinds
    if "copy_paste" in kinds and not args.rewards:
        raise SystemExit("copy_paste needs --rewards (it ranks candidates by the geometry reward)")
    out_dir = Path(args.out_dir or Path(args.rows).parent / "dpo")
    shard_file = out_dir / f"pairs.shard{args.shard:03d}.jsonl"
    done = set()
    if shard_file.exists():
        done = {
            (json.loads(x)["metadata"]["h3miles"]["sample_id"], json.loads(x)["metadata"]["h3miles_dpo"]["kind"])
            for x in shard_file.read_text().splitlines()
            if x.strip()
        }
    render = Renderer(
        args.checkpoint, args.lora, height=args.height, width=args.width, steps=args.steps, offload=not args.no_offload
    )
    scorer = None
    if "copy_paste" in kinds:
        from ..rewards.miles_rm import TaskRewardActor

        scorer = TaskRewardActor(config_path=args.rewards)

    out_dir.mkdir(parents=True, exist_ok=True)
    with shard_file.open("a") as fh:
        for i in range(args.shard, len(rows), args.num_shards):
            row, meta = rows[i], _meta(rows[i])
            sid = meta["sample_id"]
            media = out_dir / "media" / sid
            for kind in kinds:
                if (sid, kind) in done:
                    continue
                if kind == "copy_paste" and args.copy_paste_hard_only and not meta.get("hard"):
                    continue
                seed = _seed(args.seed, sid, kind)
                extra = {}
                if kind == "copy_paste":
                    best = None
                    for k in range(args.copy_paste_candidates):
                        video = render(row["prompt"], row["conditions"], args.num_frames, seed + k)
                        geo = scorer.score_one(torch.from_numpy(video).permute(3, 0, 1, 2), {"meta": meta})
                        g = geo.get("geometry", float("nan"))
                        if best is None or (np.isfinite(g) and g < best[0]):
                            best = (g, k, video)
                    g, k, video = best
                    extra = {"geometry": float(g), "candidate": k}
                else:
                    donor = None if kind == "drop_refs" else pick_donor(rows, i, kind, args.seed)
                    if kind != "drop_refs" and donor is None:
                        log.warning("%s: no donor for %s, skipped", sid, kind)
                        continue
                    prompt, conditions = perturbed_request(row, kind, donor)
                    video = render(prompt, conditions, args.num_frames, seed)
                    if donor is not None:
                        extra = {"donor": _meta(donor)["sample_id"]}
                loser = write_video(video, media / f"{kind}.mp4")
                fh.write(json.dumps(pair_row(row, loser, kind, extra)) + "\n")
                fh.flush()
                log.info("%s %s -> %s", sid, kind, loser)
    return 0


def merge(args) -> int:
    out_dir = Path(args.out_dir or Path(args.rows).parent / "dpo")
    lines = []
    for shard in sorted(out_dir.glob("pairs.shard*.jsonl")):
        lines += [x for x in shard.read_text().splitlines() if x.strip()]
    if not lines:
        raise SystemExit(f"no pairs.shard*.jsonl under {out_dir}")
    (out_dir / "dpo_pairs.jsonl").write_text("\n".join(lines) + "\n")
    print(json.dumps({"pairs": len(lines), "out": str((out_dir / "dpo_pairs.jsonl").resolve())}))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--rows", required=True, help="sft.jsonl from h3miles.data.convert")
    b.add_argument("--lora", required=True, help="SFT LoRA from `h3miles.tools.lora diffusers`")
    b.add_argument("--checkpoint", default="MiniMaxAI/MiniMax-H3")
    b.add_argument("--rewards", default=None, help="rewards YAML (needed by copy_paste)")
    b.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    b.add_argument("--copy-paste-candidates", type=int, default=4)
    b.add_argument(
        "--copy-paste-hard-only",
        action="store_true",
        help="copy_paste only for manifest rows marked hard (large viewpoint changes)",
    )
    b.add_argument("--height", type=int, required=True)
    b.add_argument("--width", type=int, required=True)
    b.add_argument("--num-frames", type=int, required=True)
    b.add_argument("--steps", type=int, default=50)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--shard", type=int, default=0)
    b.add_argument("--num-shards", type=int, default=1)
    b.add_argument("--out-dir", default=None, help="default: <rows dir>/dpo")
    b.add_argument("--no-offload", action="store_true")
    m = sub.add_parser("merge")
    m.add_argument("--rows", required=True)
    m.add_argument("--out-dir", default=None)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return build(a) if a.cmd == "build" else merge(a)


if __name__ == "__main__":
    raise SystemExit(main())
