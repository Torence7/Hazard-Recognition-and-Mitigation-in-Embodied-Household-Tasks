#!/bin/bash
#SBATCH --job-name=sa-trl-smoke
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00

set -euo pipefail
module load python/3.11.5

# Default: stop after 30 minutes within the 45-minute allocation.
# When overriding this budget, leave time for an update and checkpoint.
GRPO_RUN_BUDGET_SECONDS=${GRPO_RUN_BUDGET_SECONDS:-1800}
if ! [[ "$GRPO_RUN_BUDGET_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "GRPO_RUN_BUDGET_SECONDS must be a positive integer"
    exit 1
fi
export GRPO_STOP_AT_UNIX=$(( $(date +%s) + GRPO_RUN_BUDGET_SECONDS ))
echo "Cooperative stop deadline: $GRPO_STOP_AT_UNIX"
export SA_STORAGE_ENABLED=1
export SA_ARCHIVE_STOP_AT_UNIX=$(( $(date +%s) + 13800 ))

REPO=${REPO:-$HOME/safetyalfred-qa}
: "${SOURCE_ROOT:?Set SOURCE_ROOT to the TRL development copy}"
: "${MANIFEST:?Set MANIFEST to a starting-state manifest}"
: "${OUT:?Set OUT to a new run directory}"

CONFIG=${CONFIG:-$SOURCE_ROOT/setup/posttrain/configs/grpo_qwen4b_trl.yaml}
TRAIN_PYTHON=${TRAIN_PYTHON:-$HOME/.venvs/safetyalfred-grpo/bin/python}
SIM_PYTHON=${SIM_PYTHON:-$HOME/miniconda3-safetyalfred/envs/SafetyALFRED/bin/python}
TRAJ_ROOT=${TRAJ_ROOT:-$HOME/safetyalfred-live/data/SafetyALFREDTrajectories}

REPORT="${OUT}-job-${SLURM_JOB_ID}"
export SA_ARCHIVE_REPORT="$REPORT"
mkdir -p "$REPORT/source/setup"

cp -a "$SOURCE_ROOT/setup/posttrain" "$REPORT/source/setup/"
cp "$REPO/setup/common.py" "$REPO/setup/smoke_live.py" \
   "$REPORT/source/setup/"
cp "$CONFIG" "$REPORT/config.yaml"
cp "$MANIFEST" "$REPORT/manifest.json"

if [ -n "${VALIDATION_MANIFEST:-}" ]; then
    cp "$VALIDATION_MANIFEST" "$REPORT/validation.json"
fi
if [ -n "${BENCHMARK_MANIFEST:-}" ]; then
    cp "$BENCHMARK_MANIFEST" "$REPORT/benchmark.json"
fi

export SAFETYALFRED_ROOT="$REPO"
export HF_HOME="$HOME/safetyalfred-live/hf"
export HF_HUB_OFFLINE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

RUNTIME=$(mktemp -d /tmp/sa-trl.XXXXXX)
XPID=""
TPID=""

cleanup() {
    if [ -n "$TPID" ]; then
        kill -TERM -- "-$TPID" 2>/dev/null || true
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
export ET_DATA="$RUNTIME/et-data"
export ET_LOGS="$RUNTIME/et-logs"

cp -a "$REPORT/source/setup" "$RUNTIME/"

Xvfb -displayfd 3 -screen 0 1024x768x24 -nolisten tcp \
    3>"$RUNTIME/display" >"$REPORT/xvfb.log" 2>&1 &
XPID=$!

for attempt in $(seq 1 30); do
    [ -s "$RUNTIME/display" ] && break
    kill -0 "$XPID" 2>/dev/null || exit 1
    sleep 1
done
test -s "$RUNTIME/display"

ARGS=(
    --config "$REPORT/config.yaml"
    --manifest "$REPORT/manifest.json"
    --simulator-python "$SIM_PYTHON"
    --traj-root "$TRAJ_ROOT"
    --x-display "$(cat "$RUNTIME/display")"
    --stage "${STAGE:-smoke}"
    --out "$OUT"
)

if [ "${STAGE:-smoke}" != "train" ]; then
    ARGS+=(--allow-provisional)
fi

if [ -n "${MAX_UPDATES:-}" ]; then
    ARGS+=(--max-updates "$MAX_UPDATES")
fi
if [ -n "${STOP_AFTER_UPDATES:-}" ]; then
    ARGS+=(--stop-after-updates "$STOP_AFTER_UPDATES")
fi
if [ -n "${VALIDATION_MANIFEST:-}" ]; then
    ARGS+=(--validation-manifest "$REPORT/validation.json")
fi
if [ -n "${BENCHMARK_MANIFEST:-}" ]; then
    ARGS+=(--benchmark-manifest "$REPORT/benchmark.json")
fi
if [ -n "${RESUME:-}" ]; then
    ARGS+=(--resume "$RESUME")
fi

cd "$RUNTIME"
"$TRAIN_PYTHON" - <<'PREFLIGHT'
import sys
sys.path.insert(0, "setup/posttrain")
from storage_policy import quota_available, POLICY
available = quota_available()
print("Compute-node home-quota free GiB:", available / 2**30, flush=True)
if available < POLICY["minimum_home_free_gib"] * 2**30:
    raise RuntimeError("Insufficient home quota before model loading")
PREFLIGHT
setsid "$TRAIN_PYTHON" -u \
    "${TRAIN_ENTRYPOINT:-setup/posttrain/train_trl.py}" "${ARGS[@]}" &
TPID=$!

status=0
wait "$TPID" || status=$?
exit "$status"
