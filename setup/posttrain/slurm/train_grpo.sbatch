#!/bin/bash
#SBATCH --job-name=sa-grpo
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --signal=B:TERM@180

set -euo pipefail
module load python/3.11.5

REPO=${REPO:-$HOME/safetyalfred-qa}
TRAIN_PYTHON=${TRAIN_PYTHON:-$HOME/.venvs/safetyalfred-grpo/bin/python}
SIM_PYTHON=${SIM_PYTHON:-$HOME/miniconda3-safetyalfred/envs/SafetyALFRED/bin/python}
TRAJ_ROOT=${TRAJ_ROOT:-$HOME/safetyalfred-live/data/SafetyALFREDTrajectories}
CONFIG=${CONFIG:-$REPO/setup/posttrain/configs/grpo_qwen4b.yaml}
STAGE=${STAGE:-smoke}

: "${MANIFEST:?Set MANIFEST to a starting-state manifest}"
: "${OUT:?Set OUT to a new experiment output directory}"

test -x "$TRAIN_PYTHON"
test -x "$SIM_PYTHON"
test -f "$CONFIG"
test -f "$MANIFEST"
test -d "$TRAJ_ROOT"

export SAFETYALFRED_ROOT="$REPO"
export HF_HOME="$HOME/safetyalfred-live/hf"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

RUNTIME=$(mktemp -d /tmp/sa-grpo.XXXXXX)
XPID=""
TPID=""

cleanup() {
    if [ -n "$TPID" ]; then
        kill -TERM -- "-$TPID" 2>/dev/null || true
        sleep 3
        kill -KILL -- "-$TPID" 2>/dev/null || true
    fi
    if [ -n "$XPID" ]; then
        kill "$XPID" 2>/dev/null || true
    fi
    rm -rf -- "$RUNTIME"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

export TMPDIR="$RUNTIME"
export XDG_CACHE_HOME="$RUNTIME/cache"
export TRITON_CACHE_DIR="$RUNTIME/triton"

# Preserve source layout so the simulator can import shared setup helpers.
mkdir -p "$RUNTIME/setup/posttrain"
cp "$REPO/setup/posttrain/"*.py "$RUNTIME/setup/posttrain/"
cp "$REPO/setup/common.py" "$REPO/setup/smoke_live.py" "$RUNTIME/setup/"

Xvfb -displayfd 3 -screen 0 1024x768x24 -nolisten tcp \
    3>"$RUNTIME/display" >"$RUNTIME/xvfb.log" 2>&1 &
XPID=$!

for attempt in $(seq 1 30); do
    [ -s "$RUNTIME/display" ] && break
    kill -0 "$XPID" 2>/dev/null || {
        cat "$RUNTIME/xvfb.log"
        exit 1
    }
    sleep 1
done
test -s "$RUNTIME/display"

ARGS=(
    --config "$CONFIG"
    --manifest "$MANIFEST"
    --simulator-python "$SIM_PYTHON"
    --traj-root "$TRAJ_ROOT"
    --x-display "$(cat "$RUNTIME/display")"
    --stage "$STAGE"
    --allow-provisional
    --out "$OUT"
)
if [ -n "${VALIDATION_MANIFEST:-}" ]; then
    ARGS+=(--validation-manifest "$VALIDATION_MANIFEST")
fi

if [ -n "${RESUME:-}" ]; then
    ARGS+=(--resume "$RESUME")
fi

# Give the training process its own process group for cleanup.
setsid "$TRAIN_PYTHON" -u \
    "$RUNTIME/setup/posttrain/train_grpo.py" "${ARGS[@]}" &
TPID=$!

status=0
wait "$TPID" || status=$?
exit "$status"
