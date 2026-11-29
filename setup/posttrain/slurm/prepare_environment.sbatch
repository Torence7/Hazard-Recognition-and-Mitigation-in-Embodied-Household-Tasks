#!/bin/bash
#SBATCH --job-name=sa-grpo-env
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00

set -euo pipefail
module load python/3.11.5

REPO=${REPO:-$HOME/safetyalfred-qa}
ENV_DIR=${ENV_DIR:-$HOME/.venvs/safetyalfred-grpo}
REPORT_DIR=${REPORT_DIR:-$HOME/safetyalfred-live/grpo-environment-${SLURM_JOB_ID}}

test -f "$REPO/setup/posttrain/requirements.in"
test -f "$REPO/setup/posttrain/tests/test_checkpoint_resume.py"

mkdir -p "$(dirname "$ENV_DIR")"
LOCK="${ENV_DIR}.installing"
mkdir "$LOCK" || {
    echo "Another preparation may be using $ENV_DIR"
    exit 1
}

RUNTIME=""
cleanup() {
    if [ -n "$RUNTIME" ]; then
        rm -rf -- "$RUNTIME"
    fi
    rmdir "$LOCK" 2>/dev/null || true
}
trap cleanup EXIT

if [ -e "$ENV_DIR" ]; then
    echo "Environment path already exists: $ENV_DIR"
    echo "Inspect it or supply a new ENV_DIR before preparing another environment."
    exit 1
fi

mkdir -p "$REPORT_DIR"
RUNTIME=$(mktemp -d /tmp/sa-grpo-env.XXXXXX)
export TMPDIR="$RUNTIME"
export PIP_NO_CACHE_DIR=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Test a consistent copy of the current source.
cp -a "$REPO/setup/posttrain" "$RUNTIME/posttrain"
git -C "$REPO" rev-parse HEAD > "$REPORT_DIR/source-commit.txt"
cp "$RUNTIME/posttrain/requirements.in" "$REPORT_DIR/requirements.in"

python3 -m venv "$ENV_DIR"
PYTHON="$ENV_DIR/bin/python"

"$PYTHON" -m pip install --upgrade pip setuptools wheel

"$PYTHON" -m pip install \
    torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu126

"$PYTHON" -m pip install \
    -r "$RUNTIME/posttrain/requirements.in"

"$PYTHON" -m pip freeze > "$REPORT_DIR/requirements-resolved.txt"
"$PYTHON" -m pip check | tee "$REPORT_DIR/pip-check.txt"

# This CPU job checks imports. CUDA availability is tested later in a GPU job.
"$PYTHON" "$RUNTIME/posttrain/inspect_environment.py" \
    --runtime-check \
    --output "$REPORT_DIR/environment.json"

"$PYTHON" -m unittest discover \
    -s "$RUNTIME/posttrain/tests" \
    -p 'test_*.py' -v \
    2>&1 | tee "$REPORT_DIR/cpu-tests.txt"

printf '%s\n' "$REPORT_DIR" > "$ENV_DIR/CPU_CHECKS_PASSED"
echo "ENVIRONMENT INSTALLED AND CPU CHECKS PASSED"
echo "Environment: $ENV_DIR"
echo "Reports: $REPORT_DIR"
echo "GPU and simulator integration checks remain pending."
