#!/usr/bin/env bash
# A new server, from nothing to ready for GRPO: miles + SGLang at the versions the trial ran on, then setup_pod.sh.
# About 25 minutes the first time. Safe to run again: finished parts are skipped.
#
#   bash scripts/bootstrap_server.sh            # install
#   bash scripts/bootstrap_server.sh --look     # only report what the server has
#
# Needs root on Ubuntu 24.04 with an NVIDIA driver for CUDA 12.9 (575 or newer), as miles' installer does.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
MILES_DIR=${MILES_DIR:-/root/miles_diffusion}
export SGLANG_DIR=${SGLANG_DIR:-/sgl-workspace/sglang}
MODEL=${H3MILES_MODEL:-/public-model/data/MiniMax-H3}
MILES_COMMIT=0c21958a822c20d0a7d787dd69156330d2f1cf8c   # 2026-12-11
SGLANG_COMMIT=d30d08d4c9bbf97416e641179f869d52d11e13ea  # 2026-12-16
bad=0
row() { printf '%-5s %-14s %s\n' "$1" "$2" "$3"; }
need() { row "NO" "$1" "$2"; bad=1; }

# --- what this server has ---------------------------------------------------------------------------------------
. /etc/os-release
[ "${VERSION_ID:-}" = 24.04 ] && row ok system "$PRETTY_NAME" || need system "$PRETTY_NAME; the installer needs Ubuntu 24.04"
[ "$(id -u)" = 0 ] && row ok user root || need user "not root"
if command -v nvidia-smi >/dev/null && gpus=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader); then
  driver=$(echo "$gpus" | head -1 | awk -F', ' '{print $3}')
  gpu="$(echo "$gpus" | wc -l) x $(echo "$gpus" | head -1)"
  [ "${driver%%.*}" -ge 575 ] && row ok GPUs "$gpu" || need GPUs "$gpu; the driver must be 575 or newer"
else
  need GPUs "nvidia-smi does not work here"
fi
[ -e "$MODEL" ] && row ok "H3 model" "$MODEL" || need "H3 model" "not at $MODEL (set H3MILES_MODEL to its folder)"
free=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
[ "$free" -ge 60 ] && row ok disk "${free} GB free on /" || need disk "${free} GB free on /; the install needs about 60"
ram=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$ram" -ge 500 ] && row ok memory "$ram GB" || row "?" memory "$ram GB; 8 GPUs need roughly 500 for the parts kept off the GPU"
for host in github.com pypi.org download.pytorch.org huggingface.co; do
  curl -sSfI -m 15 -o /dev/null "https://$host" 2>/dev/null && row ok "$host" reachable || row "?" "$host" "not reachable from here"
done
have() { python3 -c "import torch, miles, sglang, sglang.multimodal_gen" >/dev/null 2>&1; }
have && row ok miles installed || row "-" miles "not installed yet"
[ "${1:-}" != --look ] || exit 0
[ "$bad" = 0 ] || { echo "STOP: fix the lines marked NO first" >&2; exit 1; }

# --- miles and sglang -------------------------------------------------------------------------------------------
version_of() { # version_of <python module>: the git commit its checkout is at
  local dir
  dir=$(python3 -c "import $1, os; print(os.path.dirname(list($1.__path__)[0]))" 2>/dev/null | tail -1)
  git -C "$dir" rev-parse HEAD 2>/dev/null || echo unknown
}
if have; then
  echo "miles is already installed; keeping it"
  for pair in "miles $MILES_COMMIT" "sglang $SGLANG_COMMIT"; do
    set -- $pair
    now=$(version_of "$1")
    [ "$now" = "$2" ] || echo "WARNING: $1 is at ${now:0:10}; the trial ran on ${2:0:10}"
  done
else
  command -v git >/dev/null || { apt-get update -qq && apt-get install -y --no-install-recommends git ca-certificates; }
  [ -d "$MILES_DIR/.git" ] || git clone https://github.com/radixark/miles_diffusion.git "$MILES_DIR"
  git -C "$MILES_DIR" cat-file -e "$MILES_COMMIT^{commit}" 2>/dev/null || git -C "$MILES_DIR" fetch -q origin main
  git -C "$MILES_DIR" checkout -q "$MILES_COMMIT"
  # miles' installer lays its pinned pip over any pip already in /usr/local; over pip 26.2 or newer the mix cannot start.
  # Without one there it starts from Ubuntu's own pip, which its apt step installs.
  site=$(python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))")
  if [ -d "$site/pip" ]; then
    aside=$(mktemp -d /root/old-pip.XXXX)
    mv "$site/pip" "$site"/pip-*.dist-info "$aside/"
    echo "moved the pip in $site to $aside"
  fi
  # sglang-miles gets rebuilt, and the trial's commit is no longer on it: fetch the commit itself, not the branch
  SGLANG_BRANCH=$SGLANG_COMMIT SGLANG_COMMIT=$SGLANG_COMMIT \
    bash "$MILES_DIR/.claude/skills/install-miles-diffusion/install.sh"
fi

# --- this repo --------------------------------------------------------------------------------------------------
python3 -m pip install --break-system-packages --no-deps -e "$HERE"
bash "$HERE/scripts/setup_pod.sh"
echo "SERVER READY"
