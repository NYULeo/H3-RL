#!/usr/bin/env bash
# Make a pod with a bare-metal miles install ready for the GRPO recipes. Safe to run again: it only installs what is
# missing. miles itself (and its sglang checkout) must already be installed; see the README's Install section.
#
#   bash scripts/setup_pod.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export SGLANG_DIR=${SGLANG_DIR:-/sgl-workspace/sglang}
PIP=(python3 -m pip install --break-system-packages)

python3 - <<'EOF' || { echo "miles or sglang is not installed on this pod: install miles first (README, Install)"; exit 1; }
import importlib.util, sys
missing = [m for m in ("torch", "miles", "sglang", "torchvision", "transformers") if importlib.util.find_spec(m) is None]
if missing:
    sys.exit(f"missing: {missing}")
EOF

# SGLang's H3 pipeline exits at start without these two programs
{ command -v ffmpeg && command -v ffprobe; } >/dev/null \
  || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ffmpeg; }

has() { python3 -c "import $1" >/dev/null 2>&1; }

python3 -c "from radix_transfer_plugins import OutputStore; OutputStore.read_slot" >/dev/null 2>&1 \
  || "${PIP[@]}" -e "$SGLANG_DIR/radix_transfer_plugins" --no-deps
python3 - <<'EOF' || "${PIP[@]}" mooncake-transfer-engine==0.3.13.post1
import importlib.metadata as m, re, sys
try:
    v = tuple(int(re.match(r"\d+", p).group()) for p in m.version("mooncake-transfer-engine").split(".")[:3])
except m.PackageNotFoundError:
    sys.exit(1)
sys.exit(v < (0, 3, 12))
EOF
{ has blake3 && has zstandard && has decord && has skvideo; } \
  || "${PIP[@]}" --no-deps blake3==1.0.11 zstandard==0.25.0 decord2==3.4.0 scikit-video==1.1.11
has sgl_fa3 || python3 -c "import pathlib, sysconfig; pathlib.Path(sysconfig.get_paths()['purelib'], 'sgl_fa3.py').write_text('from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache  # noqa: F401\n')"

echo "checking the engine, the attention kernels and the reward models (downloads them the first time)..."
PYTHONPATH=recipes:. python3 - <<'EOF'
import common
common.preflight(True, "_flash_4")
common.preflight_rewards(str(common.REPO / "configs" / "rewards.yaml"))
EOF
echo "pod ready"
