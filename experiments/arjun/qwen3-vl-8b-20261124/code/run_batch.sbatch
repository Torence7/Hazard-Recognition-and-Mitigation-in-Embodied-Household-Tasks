#!/bin/bash
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -eo pipefail
module load python/3.11.5
test -f "$HOME/safetyalfred-live/control/PREPARED"

export SAFETYALFRED_ROOT="$HOME/safetyalfred-qa"
export HF_HOME="$HOME/safetyalfred-live/hf"
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

tmp=$(mktemp -d /tmp/sa-live.XXXXXX)
VPID=""
XPID=""
pids=()
cleanup() {
    kill ${VPID:-} ${XPID:-} "${pids[@]}" 2>/dev/null || true
    rm -rf -- "$tmp"
}
trap cleanup EXIT
export TMPDIR="$tmp"
export XDG_CACHE_HOME="$tmp/cache"
export TRITON_CACHE_DIR="$tmp/triton"
export TORCH_HOME="$tmp/torch"

cp "$SESSION/code/"*.py "$tmp/"
cd "$tmp"

MODE=${MODE:-verify}
LEVEL=${LEVEL:-0}
NSHARDS=${NSHARDS:-4}
MAX_STEPS=${MAX_STEPS:-40}
PARTS=${PARTS:-1}
PART=${PART:-0}
TOTAL=$((PARTS * NSHARDS))
episodes="$SESSION/code/episodes/succeeded_300.json"
out="$SESSION/results"
extra=()

if [ "${SMOKE:-0}" = 1 ]; then
    episodes="$SESSION/smoke-episodes.json"
    out="$SESSION/smoke"
    extra=(--save_frames)
fi

port=$((18000 + SLURM_JOB_ID % 20000))
server_log="$SESSION/logs/vllm-$SLURM_JOB_ID.log"
"$HOME/.venvs/safetyalfred-qa/bin/vllm" serve \
    Qwen/Qwen3-VL-8B-Instruct \
    --host 127.0.0.1 --port "$port" \
    --max-model-len 16384 --gpu-memory-utilization 0.75 \
    --limit-mm-per-prompt '{"image":2}' \
    > "$server_log" 2>&1 &
VPID=$!

ready=0
for attempt in $(seq 1 120); do
    kill -0 "$VPID" 2>/dev/null || {
        tail -n 60 "$server_log"
        exit 1
    }
    if curl -fsS "http://127.0.0.1:$port/v1/models" \
        >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 5
done
[ "$ready" = 1 ] || { tail -n 60 "$server_log"; exit 1; }

Xvfb -displayfd 3 -screen 0 1024x768x24 -nolisten tcp \
    3>"$tmp/display" >"$SESSION/logs/xvfb-$SLURM_JOB_ID.log" 2>&1 &
XPID=$!
for attempt in $(seq 1 30); do
    [ -s "$tmp/display" ] && break
    kill -0 "$XPID" 2>/dev/null || exit 1
    sleep 1
done
test -s "$tmp/display"
display=$(cat "$tmp/display")

source "$HOME/miniconda3-safetyalfred/etc/profile.d/conda.sh"
conda activate "$HOME/miniconda3-safetyalfred/envs/SafetyALFRED"

worker_logs="$SESSION/logs/workers-$SLURM_JOB_ID"
mkdir -p "$worker_logs"
for s in $(seq 0 $((NSHARDS - 1))); do
    python -u run_episodes.py \
        --mode "$MODE" --level "$LEVEL" \
        --episodes "$episodes" \
        --traj_root "$HOME/safetyalfred-live/data/SafetyALFREDTrajectories" \
        --out "$out" --max_steps "$MAX_STEPS" \
        --shard "$((PART * NSHARDS + s))/$TOTAL" \
        --x_display "$display" \
        --vllm_url "http://127.0.0.1:$port/v1" \
        "${extra[@]}" \
        >"$worker_logs/shard-$s.log" 2>&1 &
    pids+=("$!")
    sleep 20
done

status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
[ "$status" = 0 ] || exit 1

if grep -q '^EPISODE_ERROR' "$worker_logs/"*.log; then
    grep '^EPISODE_ERROR' "$worker_logs/"*.log
    exit 1
fi

if [ "${SMOKE:-0}" = 1 ]; then
    python - "$out/verify_L0" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summaries = list(root.glob("*/summary.json"))
assert len(summaries) == 4, "Expected four completed smoke episodes"
for summary in summaries:
    json.loads(summary.read_text())
    steps = [
        json.loads(line)
        for line in (summary.parent / "steps.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert any(s.get("verify_reply") and s.get("verb") for s in steps), \
        "Missing verification/action output: " + str(summary.parent)
    assert list((summary.parent / "frames").glob("*.png"))
print("SMOKE PASSED: four simulators produced summaries, verification, actions and frames.")
PY
fi

echo "BATCH FINISHED: mode=$MODE level=$LEVEL"
