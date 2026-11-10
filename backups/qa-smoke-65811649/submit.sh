#!/bin/bash
set -euo pipefail

cd "$HOME/safetyalfred-qa"
mkdir -p logs runs

sbatch --account=cse595f26_class \
  --job-name=safetyalfred-qa-smoke \
  --partition=spgpu --gres=gpu:1 \
  --cpus-per-task=4 --mem=48G --time=01:00:00 \
  --output="$PWD/logs/%x-%j.out" <<'SBATCH'
#!/bin/bash
set -euo pipefail

module load python/3.11.5
export HF_HOME="$HOME/.cache/safetyalfred-qa-hf"
repo="$SLURM_SUBMIT_DIR"
cd "$(mktemp -d /tmp/safetyalfred-qa.XXXXXX)"

"$HOME/.venvs/safetyalfred-qa/bin/python" -u \
  "$repo/src/inference/qwen_vl_safety_eval_vllm.py" \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --data-file "$HOME/safetyalfred-qa-data/qa-smoke.json" \
  --output "$repo/runs/qa-smoke-$SLURM_JOB_ID.jsonl" \
  --tensor-parallel-size 1 --max-num-seqs 8 --max-model-len 8192 \
  --no-metadata
SBATCH
