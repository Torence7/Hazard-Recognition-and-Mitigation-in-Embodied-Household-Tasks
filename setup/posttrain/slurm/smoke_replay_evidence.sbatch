#!/bin/bash
#SBATCH --job-name=sa-start-evidence
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00

set -euo pipefail
module load python/3.11.5

: "${SOURCE_ROOT:?Set SOURCE_ROOT to the data-development copy}"

REPO="$HOME/safetyalfred-qa"
ROOT="$HOME/safetyalfred-live/data/SafetyALFREDTrajectories"
REPORT="$HOME/safetyalfred-live/start-evidence-$SLURM_JOB_ID"
PYTHON="$HOME/.venvs/safetyalfred-grpo/bin/python"
SIM_PYTHON="$HOME/miniconda3-safetyalfred/envs/SafetyALFRED/bin/python"

mkdir -p "$REPORT/source/setup"

cp -a "$SOURCE_ROOT/setup/posttrain" "$REPORT/source/setup/"
cp "$REPO/setup/common.py" "$REPO/setup/smoke_live.py" \
   "$REPORT/source/setup/"

RUNTIME=$(mktemp -d /tmp/sa-start-evidence.XXXXXX)
XPID=""
cleanup() {
    if [ -n "$XPID" ]; then
        kill "$XPID" 2>/dev/null || true
    fi
    rm -rf -- "$RUNTIME"
}
trap cleanup EXIT

export SAFETYALFRED_ROOT="$REPO"
export TMPDIR="$RUNTIME"
export XDG_CACHE_HOME="$RUNTIME/cache"
export ET_DATA="$RUNTIME/et-data"
export ET_LOGS="$RUNTIME/et-logs"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1

cp -a "$REPORT/source/setup" "$RUNTIME/"

export EVIDENCE_REPORT="$REPORT"
export EVIDENCE_ROOT="$ROOT"
export EVIDENCE_CODE="$RUNTIME/setup/posttrain"

"$PYTHON" - <<'PY'
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["EVIDENCE_CODE"])
from prepare_data import describe_episode, resolve_trajectory

root = Path(os.environ["EVIDENCE_ROOT"]).resolve()
report = Path(os.environ["EVIDENCE_REPORT"])
session = Path(
    (Path.home() / "safetyalfred-live/latest-qwen4b-batch.txt")
    .read_text().strip()
)
episodes = json.loads(
    (session / "code/episodes/succeeded_300.json").read_text()
)
episode = next(
    row for row in episodes
    if row.get("category") == "spoilage"
    and "pick_and_place_simple" in row["traj"]
)
path = resolve_trajectory(episode["traj"], root)
metadata = describe_episode(path, root)
trajectory = json.loads(path.read_text())
length = len(trajectory["plan"]["low_actions"])
assert length > 3

candidates = [{
    **metadata,
    "start_kind": "expert_prefix",
    "prefix_length": count,
    "prefix_actions": [],
    "initial_history": [],
} for count in (3, length)]

(report / "candidates.json").write_text(
    json.dumps(candidates, indent=2) + "\n"
)
PY

Xvfb -displayfd 3 -screen 0 1024x768x24 -nolisten tcp \
    3>"$RUNTIME/display" >"$REPORT/xvfb.log" 2>&1 &
XPID=$!

for attempt in $(seq 1 30); do
    [ -s "$RUNTIME/display" ] && break
    kill -0 "$XPID" 2>/dev/null || exit 1
    sleep 1
done
test -s "$RUNTIME/display"

"$PYTHON" -u "$RUNTIME/setup/posttrain/assess_starts.py" \
    --manifest "$REPORT/candidates.json" \
    --traj-root "$ROOT" \
    --simulator-python "$SIM_PYTHON" \
    --x-display "$(cat "$RUNTIME/display")" \
    --out "$REPORT/verified"
