#!/usr/bin/env bash
# The three stages end to end on one 8-GPU node (GRPO on NUM_NODES nodes). Every step is resumable; rerun the
# script after a failure and finished steps are skipped by their own caches.
#
#   MANIFEST=/abs/data/manifest.jsonl DATA=/abs/data/h3 RUNS=/abs/runs bash scripts/run_pipeline.sh
#
# DATA and RUNS must be absolute and on a filesystem every node mounts at the same path.
set -euo pipefail

: "${MANIFEST:?set MANIFEST}" "${DATA:?set DATA}" "${RUNS:?set RUNS}"
H=${H:-384} W=${W:-672} T=${T:-124}          # 16:9 at short edge 384, 124 frames = 5.2 s at 24 fps
LORA_RANK=${LORA_RANK:-64} LORA_ALPHA=${LORA_ALPHA:-128}  # not RANK: torch.distributed reads that
NUM_GPUS=${NUM_GPUS:-8} NUM_NODES=${NUM_NODES:-2}
HERE=$(cd "$(dirname "$0")/.." && pwd)
GRID=(--height "$H" --width "$W" --num-frames "$T")

latest() { ls -d "$1"/*/ckpt/iter_* 2>/dev/null | sort | tail -1; }
shards() { # shards <cmd...>: one process per GPU
  for i in $(seq 0 $((NUM_GPUS - 1))); do CUDA_VISIBLE_DEVICES=$i "$@" --shard "$i" --num-shards "$NUM_GPUS" & done
  wait
}

# 0. data: manifest -> grid-exact media + sft/grpo/eval rows
[ -f "$DATA/index.json" ] || python -m h3miles.data.convert --manifest "$MANIFEST" --out "$DATA" "${GRID[@]}" \
  --variants 4 --eval-size 16

# 1. SFT (pre-encode so the run never encodes in-run), then export the adapter both ways
shards python -m h3miles.encode sft --rows "$DATA/sft.jsonl" "${GRID[@]}"
[ -n "$(latest "$RUNS/sft")" ] || python "$HERE/recipes/sft_ref2va.py" --data-dir "$DATA" --output-dir "$RUNS/sft" \
  --num-gpus "$NUM_GPUS" --lora-rank "$LORA_RANK" --lora-alpha "$LORA_ALPHA"
SFT=$(latest "$RUNS/sft")
python -m h3miles.tools.lora peft --ckpt-dir "$SFT" --out "$RUNS/sft/peft" --rank "$LORA_RANK" --alpha "$LORA_ALPHA"
python -m h3miles.tools.lora diffusers --ckpt-dir "$SFT" --out "$RUNS/sft/lora.safetensors" --rank "$LORA_RANK" --alpha "$LORA_ALPHA"

# 2. Flow-DPO: losers from the SFT policy, encode the pairs, train against the frozen SFT model
shards python -m h3miles.dpo.losers build --rows "$DATA/sft.jsonl" --lora "$RUNS/sft/lora.safetensors" \
  --rewards "$HERE/configs/rewards.yaml" "${GRID[@]}"
python -m h3miles.dpo.losers merge --rows "$DATA/sft.jsonl"
shards python -m h3miles.encode dpo --rows "$DATA/dpo/dpo_pairs.jsonl" "${GRID[@]}"
[ -n "$(latest "$RUNS/dpo")" ] || python "$HERE/recipes/dpo_ref2va.py" --data-dir "$DATA" --sft-adapter "$RUNS/sft/peft" \
  --output-dir "$RUNS/dpo" --num-gpus "$NUM_GPUS" --lora-rank "$LORA_RANK" --lora-alpha "$LORA_ALPHA"
DPO=$(latest "$RUNS/dpo")
python -m h3miles.tools.lora peft --ckpt-dir "$DPO" --out "$RUNS/dpo/peft" --rank "$LORA_RANK" --alpha "$LORA_ALPHA"

# 3. Flow-GRPO from the DPO adapter (multi-node: start ray on every node first, MILES_SCRIPT_EXTERNAL_RAY=1)
python "$HERE/recipes/grpo_ref2va.py" --data-dir "$DATA" --init-adapter "$RUNS/dpo/peft" --output-dir "$RUNS/grpo" \
  --num-nodes "$NUM_NODES" --lora-rank "$LORA_RANK" --lora-alpha "$LORA_ALPHA"
GRPO=$(latest "$RUNS/grpo")
python -m h3miles.tools.lora diffusers --ckpt-dir "$GRPO" --out "$RUNS/grpo/lora.safetensors" --rank "$LORA_RANK" --alpha "$LORA_ALPHA"
python -m h3miles.tools.render --rows "$DATA/eval.jsonl" --lora "$RUNS/grpo/lora.safetensors" "${GRID[@]}" \
  --out "$RUNS/grpo/renders"
