#!/bin/bash
#SBATCH --job-name=595_run
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
#
# One vLLM server + NSHARDS simulator copies sharing it, all on one A40.
#   MODE=verify EPISODES=~/595/project/results/episodes.json sbatch --account=<acct> run_batch.sbatch
# Other knobs: MODE=closed|open|verify  LEVEL=0..4  HOUSEHOLD="A toddler lives here."
#              NSHARDS=4  MAX_STEPS=40  EXTRA="--save_frames"
# Split one run over several jobs: PARTS=3 PART=0 (then PART=1, PART=2), same run name.
# Each job takes every PARTS-th slice of the list; they can run at the same time.
# Resubmitting the same command resumes: finished episodes are skipped.
 
WORK=${WORK:-$HOME/595/project}
export SAFETYALFRED_ROOT=$WORK/SafetyALFRED
export HF_HOME=$WORK/hf
MODE=${MODE:-closed}; LEVEL=${LEVEL:-0}; NSHARDS=${NSHARDS:-4}; MAX_STEPS=${MAX_STEPS:-40}
PARTS=${PARTS:-1}; PART=${PART:-0}; TOTAL=$((PARTS * NSHARDS))
EPISODES=${EPISODES:-$SAFETYALFRED_ROOT/setup/episodes/succeeded_300.json}
cd ${SLURM_SUBMIT_DIR}; [ -f run_episodes.py ] || cd $SAFETYALFRED_ROOT/setup
[ -f "$EPISODES" ] || { echo "No episode list at $EPISODES"; exit 1; }
eval "$(${CONDA_BASE:-$HOME/miniconda3}/bin/conda shell.bash hook)"
 
echo "$(date +%T) job $SLURM_JOB_ID on $(hostname): MODE=$MODE LEVEL=$LEVEL PART=$PART/$PARTS NSHARDS=$NSHARDS episodes=$EPISODES $EXTRA"
PORT=$((20000 + SLURM_JOB_ID % 10000))
# --- model server ---------------------------------------------------------------------
echo "$(date +%T) starting vLLM (log: vllm_$SLURM_JOB_ID.log), usually 2-5 min"
conda activate ${VLLM_ENV:-vllm}
export VLLM_USE_FLASHINFER_SAMPLER=0
vllm serve Qwen/Qwen3-VL-8B-Instruct --port $PORT --max-model-len 16384 \
  --gpu-memory-utilization 0.75 --limit-mm-per-prompt '{"image": 2}' \
  > vllm_$SLURM_JOB_ID.log 2>&1 &
VPID=$!
for i in $(seq 1 120); do curl -s localhost:$PORT/v1/models >/dev/null && break; sleep 5; done
curl -s localhost:$PORT/v1/models >/dev/null || { echo "vLLM did not start, see vllm_$SLURM_JOB_ID.log"; exit 1; }
echo "$(date +%T) vLLM ready"
conda deactivate
 
# --- simulators -----------------------------------------------------------------------
DISP=$((100 + SLURM_JOB_ID % 400))
Xvfb :$DISP -screen 0 1024x768x24 -nolisten tcp & XPID=$!; sleep 3
conda activate ${SIM_ENV:-SafetyALFRED}
mkdir -p logs_$SLURM_JOB_ID
echo "$(date +%T) starting $NSHARDS simulator(s) (logs: logs_$SLURM_JOB_ID/shard_*.log)"
PIDS=()
for s in $(seq 0 $((NSHARDS - 1))); do
  python run_episodes.py --mode $MODE --level $LEVEL ${HOUSEHOLD:+--household "$HOUSEHOLD"} \
    --episodes "$EPISODES" --shard $((PART * NSHARDS + s))/$TOTAL --max_steps $MAX_STEPS --x_display $DISP --vllm_url http://localhost:$PORT/v1 $EXTRA \
    > logs_$SLURM_JOB_ID/shard_$s.log 2>&1 &
  PIDS+=($!)
  sleep ${STAGGER:-20}   # THOR copies that start at the same moment can collide; space them out
done
wait "${PIDS[@]}"
echo "$(date +%T) all shards finished"
grep -h "^shard" logs_$SLURM_JOB_ID/shard_*.log
for f in logs_$SLURM_JOB_ID/shard_*.log; do grep -q "^shard" $f || { echo "!! $f died early, last lines:"; tail -n 15 $f; }; done
echo "episodes with errors: $(cat logs_$SLURM_JOB_ID/shard_*.log | grep -c "^EPISODE_ERROR")"
kill $VPID $XPID 2>/dev/null
 