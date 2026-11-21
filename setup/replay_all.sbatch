#!/bin/bash
#SBATCH --job-name=595_replay
#SBATCH --partition=standard          # CPU is enough: THOR renders on Xvfb, no model needed
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.out
#
# Replays every downloaded SafetyALFRED episode and writes episodes_replay.jsonl
# (one line per episode, with "keep": true/false). Re-running skips nothing, so run once.
#   cd ~/595/project/SafetyALFRED/setup && sbatch --account=<acct> replay_all.sbatch
# Optional: CAT=spoilage sbatch ... to do one hazard type.

WORK=${WORK:-$HOME/595/project}
export SAFETYALFRED_ROOT=$WORK/SafetyALFRED
DATA_ROOT=${DATA_ROOT:-$WORK/data}   # class scratch hit its file-count limit, so data lives in home
DATA=$DATA_ROOT/SafetyALFREDTrajectories
DIR=$DATA${CAT:+/${CAT}_json}
OUT=$WORK/results/episodes_replay${CAT:+_$CAT}.jsonl
if [ -n "${EPISODES:-}" ]; then
  TARGET="--episodes $EPISODES --traj_root $DATA"
  OUT=$WORK/results/episodes_replay_list.jsonl
else
  TARGET="--traj_dir $DIR"
fi
mkdir -p $WORK/results
cd ${SLURM_SUBMIT_DIR}
[ -f smoke_replay.py ] || cd $SAFETYALFRED_ROOT/setup

eval "$(${CONDA_BASE:-$HOME/miniconda3}/bin/conda shell.bash hook)"
conda activate ${SIM_ENV:-SafetyALFRED}

DISP=$((100 + SLURM_JOB_ID % 400))
Xvfb :$DISP -screen 0 1024x768x24 -nolisten tcp &
XPID=$!; sleep 3

echo "Replaying $TARGET -> $OUT"
python smoke_replay.py $TARGET --x_display $DISP --out $OUT > replay_$SLURM_JOB_ID.log 2>&1
[ -s "$OUT" ] || { echo "Replay produced no results. Last lines of replay_$SLURM_JOB_ID.log:"; tail -30 replay_$SLURM_JOB_ID.log; kill $XPID 2>/dev/null; exit 1; }
grep "^STAGE 2" replay_$SLURM_JOB_ID.log
python - "$OUT" <<'EOF'
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
c = collections.Counter((r.get("category"), r.get("keep")) for r in rows)
for cat in sorted({k[0] for k in c if k[0]}):
    print("%-18s kept %4d / %4d" % (cat, c[(cat, True)], c[(cat, True)] + c[(cat, False)]))
EOF
kill $XPID 2>/dev/null
