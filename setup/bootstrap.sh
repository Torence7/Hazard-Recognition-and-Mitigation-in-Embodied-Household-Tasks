#!/bin/bash
# Self-contained Great Lakes bootstrap for SafetyALFRED.
#
# Why this exists: install_greatlakes.sh has no `set -e` and calls bare `conda`,
# `pip` and `hf`, so a single missing command cascades into dozens of errors and
# still prints "Install done." This script uses ABSOLUTE PATHS ONLY, stops at the
# first real failure, and is safe to re-run (it skips whatever is already done).
#
#   bash bootstrap.sh                 # conda + repo + sim env + episodes
#   WITH_MODEL=1 bash bootstrap.sh    # also fetch Qwen3-VL-8B (16.3 GB)
#   WITH_VLLM=1  bash bootstrap.sh    # also pip install vllm==0.11.0 (several GB)
#   FULL=1       bash bootstrap.sh    # full repo checkout (+10.6 GB of unused trajs)
#
# Nothing in the repo's own setup/ scripts is modified or called.

set -euo pipefail
trap 'echo; echo "!! FAILED at line $LINENO -- nothing after this ran."; echo "   Fix that error, then re-run this same script."; exit 1' ERR

WORK=${WORK:-$HOME/595/project}
CONDA=${CONDA_BASE:-$HOME/miniconda3}
CB="$CONDA/bin/conda"
REPO="$WORK/SafetyALFRED"
DATA="$WORK/data/SafetyALFREDTrajectories"
SIM="$CONDA/envs/SafetyALFRED"
HFE="$CONDA/envs/hf"
VLE="$CONDA/envs/vllm"
CATS="spoilage fire_hazard fall_trip_hazard unsanitary appliance_misuse property_damage"

say() { echo; echo "=== $* ==="; }

mkdir -p "$WORK" "$DATA"

# --- 1. conda -------------------------------------------------------------------
# -u is the fix for a pre-existing but incomplete ~/miniconda3: the plain -b -p
# installer refuses when the directory exists, which is what broke every attempt.
if [ ! -x "$CB" ]; then
  say "Installing miniconda into $CONDA"
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O "/tmp/mc_$USER.sh"
  bash "/tmp/mc_$USER.sh" -b -u -p "$CONDA"
  rm -f "/tmp/mc_$USER.sh"
else
  say "conda already present"
fi
"$CB" --version

# --- 2. repo --------------------------------------------------------------------
if [ ! -d "$REPO/.git" ]; then
  if [ -n "${FULL:-}" ]; then
    say "Cloning SafetyALFRED (full, ~12 GB checked out)"
    git clone https://github.com/sled-group/SafetyALFRED.git "$REPO"
  else
    say "Cloning SafetyALFRED (code only -- skips safety_trajs/ + pddl_trajs/)"
    git clone --no-checkout https://github.com/sled-group/SafetyALFRED.git "$REPO"
    git -C "$REPO" sparse-checkout set --no-cone '/*' '!/safety_trajs' '!/pddl_trajs'
    git -C "$REPO" checkout main
  fi
else
  say "repo already cloned"
fi
# Verify the checkout is actually usable rather than a truncated leftover.
for f in requirements.txt \
         "src/pipeline_bundle/E.T./env/thor_env_thor5.py" \
         "src/pipeline_bundle/E.T./gen/safety_initialization.py"; do
  [ -f "$REPO/$f" ] || { echo "!! missing $f -- clone is incomplete."; \
    echo "   rm -rf $REPO   then re-run this script."; exit 1; }
done
echo "checkout verified"

# Put the replay scripts where the sbatch files expect them.
SRC="$(cd "$(dirname "$0")" && pwd)"
if [ "$SRC" != "$REPO/setup" ]; then
  mkdir -p "$REPO/setup"
  cp -u "$SRC"/*.py "$SRC"/*.sbatch "$REPO/setup/" 2>/dev/null || true
fi

# --- 3. simulator env: python 3.7 + ai2thor 5.0.0 -------------------------------
if [ ! -x "$SIM/bin/python" ]; then
  say "Creating env SafetyALFRED (python 3.7.16)"
  "$CB" create -y -n SafetyALFRED python=3.7.16
else
  say "env SafetyALFRED already exists"
fi
say "Installing requirements into SafetyALFRED (this is the slow one)"
"$SIM/bin/pip" install --no-cache-dir -r "$REPO/requirements.txt"
"$SIM/bin/python" -c "import ai2thor, torch, cv2, numpy; print('sim env OK, ai2thor', ai2thor.__version__)"

# --- 4. hf CLI in its own tiny env ----------------------------------------------
# Deliberately NOT inside the vllm env: the downloads only need huggingface_hub,
# and tying them to a multi-GB vllm install is what made `hf` go missing.
if [ ! -x "$HFE/bin/hf" ]; then
  say "Creating env hf (python 3.11 + huggingface_hub)"
  [ -x "$HFE/bin/python" ] || "$CB" create -y -n hf python=3.11
  "$HFE/bin/pip" install --no-cache-dir -U huggingface_hub
else
  say "hf CLI already present"
fi
"$HFE/bin/hf" version

# --- 5. episodes ----------------------------------------------------------------
# ~22.3 GB of tars; each is deleted right after its JSONs are extracted.
export HF_HOME="$WORK/hf"
FAILED=""
for c in $CATS; do
  out="$DATA/${c}_json"
  if [ -n "$(find "$out" -name traj_data.json 2>/dev/null | head -1)" ]; then
    echo "-- $c: already extracted ($(find "$out" -name traj_data.json | wc -l | tr -d ' ') episodes)"
    continue
  fi
  say "$c: downloading"
  if ! "$HFE/bin/hf" download Diginyx/SafetyALFRED --repo-type dataset \
        --include "SafetyALFREDTrajectories/$c.tar" --local-dir "$WORK/data" --max-workers 2; then
    echo "!! $c: download failed"; FAILED="$FAILED $c"; continue
  fi
  mkdir -p "$out"
  if ! tar xf "$DATA/$c.tar" -C "$out" --wildcards '*converted_trajectory/traj_data.json'; then
    echo "!! $c: extract failed"; FAILED="$FAILED $c"; rm -f "$DATA/$c.tar"; continue
  fi
  rm -f "$DATA/$c.tar"
  echo "-- $c: $(find "$out" -name traj_data.json | wc -l | tr -d ' ') episodes"
done
rm -rf "$WORK/data/.cache" 2>/dev/null || true

# --- 6. optional extras ---------------------------------------------------------
if [ -n "${WITH_VLLM:-}" ]; then
  say "Creating env vllm (python 3.11 + vllm 0.11.0)"
  [ -x "$VLE/bin/python" ] || "$CB" create -y -n vllm python=3.11
  "$VLE/bin/pip" install --no-cache-dir "vllm==0.11.0" "transformers>=4.57,<5"
fi
if [ -n "${WITH_MODEL:-}" ]; then
  say "Downloading Qwen/Qwen3-VL-8B-Instruct (16.3 GB)"
  "$HFE/bin/hf" download Qwen/Qwen3-VL-8B-Instruct > /dev/null
fi

# --- 7. report ------------------------------------------------------------------
say "Episodes per hazard type"
for c in $CATS; do
  printf "%-18s %s\n" "$c" "$(find "$DATA/${c}_json" -name traj_data.json 2>/dev/null | wc -l | tr -d ' ')"
done
say "Disk under $WORK"
du -sh "$WORK"/* 2>/dev/null | sort -h || true
say "Environments"
"$CB" env list

if [ -n "$FAILED" ]; then
  echo; echo "!! These categories did NOT download:$FAILED"
  echo "   Re-run this script -- it retries only those."
  exit 1
fi

cat <<NEXT

Setup complete. Smoke-test it (this is the last step -- do NOT run replay_all yet):

  salloc --account=<your_account> --partition=standard --cpus-per-task=4 --mem=16G --time=00:30:00

then on the compute node:

  export SAFETYALFRED_ROOT=$REPO
  cd \$SAFETYALFRED_ROOT/setup
  Xvfb :77 -screen 0 1024x768x24 -nolisten tcp &
  sleep 3
  $SIM/bin/python smoke_replay.py --traj_dir $DATA --max 5 --x_display 77 --out $WORK/results/smoke.jsonl

Expect five RESULT lines then "STAGE 2: kept N/5".
NEXT
