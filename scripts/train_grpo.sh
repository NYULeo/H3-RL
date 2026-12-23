#!/usr/bin/env bash
# Flow-GRPO on real data, one node. Two commands, run inside tmux:
#
#   DATA=/abs/data/h3 RUNS=/abs/runs/grpo bash scripts/train_grpo.sh check   # about 1 h: reward check, 1 step, resume
#   DATA=/abs/data/h3 RUNS=/abs/runs/grpo bash scripts/train_grpo.sh train   # the run; the same line resumes it
#
# DATA is the output folder of h3miles.data.convert. Settings (environment variables):
#   RUN      name of the run, a new name starts a new run         (grpo_v1)
#   GPUS     GPUs on this node, even                              (8)
#   PROMPTS  prompts per step, 8 videos each                      (GPUS / 2: one per engine)
#   STEPS    RL steps                                             (80)
#   LR       learning rate                                        (3e-4)
#   INIT     PEFT folder of an SFT or DPO adapter to start from   (none: the base model)
set -euo pipefail
MODE=${1:-}
[ "$MODE" = check ] || [ "$MODE" = train ] || { sed -n '2,15p' "$0"; exit 2; }
: "${DATA:?set DATA to the output folder of h3miles.data.convert}" "${RUNS:?set RUNS to an output folder}"
cd "$(dirname "$0")/.."
RUN=${RUN:-grpo_v1} GPUS=${GPUS:-8} STEPS=${STEPS:-80} LR=${LR:-3e-4} INIT=${INIT:-}
PROMPTS=${PROMPTS:-$((GPUS / 2))}
export H3MILES_MODEL=${H3MILES_MODEL:-/public-model/data/MiniMax-H3}
stop() { echo "STOP: $*" >&2; exit 1; }

# --- before anything starts -------------------------------------------------------------------------------------
[ -e "$H3MILES_MODEL" ] || stop "no model at $H3MILES_MODEL (set H3MILES_MODEL)"
[ -s "$DATA/grpo.jsonl" ] && [ -s "$DATA/index.json" ] || stop "$DATA has no grpo.jsonl / index.json: run h3miles.data.convert"
[ -s "$DATA/eval.jsonl" ] || stop "$DATA/eval.jsonl is empty: convert again with --eval-size 16, or progress cannot be judged"
found=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | wc -l)
[ "$found" -ge "$GPUS" ] || stop "$found GPUs here, $GPUS wanted (set GPUS)"
# miles' launcher kills every ray and sglang process on the machine, whoever owns it
if [ -z "${KILL_OK:-}" ] && others=$(pgrep -af 'raylet|sglang|sgl_diffusion' | grep -v "$0"); then
  echo "$others" | cut -c1-160 | head
  stop "ray or sglang is already running here, and starting this run kills it. If it is yours, rerun with KILL_OK=1"
fi
if [ -z "${KILL_OK:-}" ]; then
  busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | head -n "$GPUS" | awk -F', ' '$2 > 2000')
  [ -z "$busy" ] || stop "GPUs already in use (index, MiB): $(echo "$busy" | tr '\n' ';')"
fi
mkdir -p "$RUNS"
free_gb=$(df -BG --output=avail "$RUNS" | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge 100 ] || stop "only ${free_gb} GB free in $RUNS; the checkpoints need about 65 GB"
[ -n "${TMUX:-}${STY:-}" ] || echo "WARNING: not inside tmux; the run dies with this terminal"

grpo() { # grpo <run name> <steps> <extra recipe flags...>
  local name=$1 steps=$2
  shift 2
  mkdir -p "$RUNS/$name"
  python3 recipes/grpo_ref2va.py --data-dir "$DATA" --output-dir "$RUNS" --run-name "$name" \
    --num-nodes 1 --num-gpus-per-node "$GPUS" --rollout-batch-size "$PROMPTS" --num-rollout "$steps" --lr "$LR" \
    --output-store-protocol "${STORE_PROTOCOL:-tcp}" ${INIT:+--init-adapter "$INIT"} "$@" 2>&1 | tee -a "$RUNS/$name/train.log"
}

if [ "$MODE" = check ]; then
  rm -f "$RUNS/check_passed"
  echo "== 1/3 does the reward rank the real videos above the fakes?"
  python3 -m h3miles.tools.check_rewards --data-dir "$DATA" --num 8 --out "$RUNS/check_rewards.json"
  name=check_$(date +%m%d_%H%M%S)
  echo "== 2/3 evaluation, one training step, checkpoint ($name)"
  grpo "$name" 1 --eval-interval 2 --eval-size "$PROMPTS" --save-interval 1
  echo "== 3/3 resume from that checkpoint, one more step, evaluation"
  grpo "$name" 2 --eval-interval 2 --eval-size "$PROMPTS" --save-interval 1
  grep -q "\[FSDP\] Loaded model from" "$RUNS/$name/train.log" || stop "the second run did not resume; see $RUNS/$name/train.log"
  python3 -m h3miles.tools.progress "$RUNS/$name" --total 2
  touch "$RUNS/check_passed"
  echo "CHECK PASSED. Start the run with: train"
else
  [ -e "$RUNS/check_passed" ] || [ -n "${SKIP_CHECK:-}" ] || stop "run 'check' first (or set SKIP_CHECK=1)"
  grpo "$RUN" "$STEPS" --eval-interval 10 --eval-size 16 --save-interval 5
fi
