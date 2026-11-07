#!/bin/bash

WORK=${WORK:-$HOME/595/project}
CATS=${CATS:-"spoilage fire_hazard fall_trip_hazard unsanitary appliance_misuse property_damage"}
DATA_ROOT=${DATA_ROOT:-$WORK/data}
mkdir -p $DATA_ROOT/SafetyALFREDTrajectories
cd $WORK

# --- 0. conda: use your own miniconda if you have one, else install one ----------------
# (The cluster's anaconda module can't see envs made by a personal miniconda, so we stick
#  to one conda install: ~/miniconda3.)
CONDA_BASE=${CONDA_BASE:-$HOME/miniconda3}
if [ ! -f $CONDA_BASE/etc/profile.d/conda.sh ]; then
  echo ">> Installing miniconda to $CONDA_BASE"
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/mc_$USER.sh
  bash /tmp/mc_$USER.sh -b -p $CONDA_BASE && rm /tmp/mc_$USER.sh
fi
eval "$($CONDA_BASE/bin/conda shell.bash hook)"   # works in scripts, unlike sourcing conda.sh in some setups
envexists() { [ -d "$CONDA_BASE/envs/$1" ]; }

# --- 1. Repo --------------------------------------------------------------------------
if [ ! -d SafetyALFRED/.git ]; then
  echo ">> Cloning SafetyALFRED (~12 GB)"
  git clone https://github.com/sled-group/SafetyALFRED.git
fi
export SAFETYALFRED_ROOT=$WORK/SafetyALFRED

# Put the setup scripts inside the repo too (where the sbatch looks by default)
SRC=$(cd "$(dirname "$0")" && pwd)
if [ "$SRC" != "$SAFETYALFRED_ROOT/setup" ]; then
  mkdir -p $SAFETYALFRED_ROOT/setup && cp -u $SRC/* $SAFETYALFRED_ROOT/setup/
fi

# --- 2. Simulator env "SafetyALFRED": Python 3.7 + ai2thor 5.0.0 -------------------------
if ! envexists SafetyALFRED; then
  echo ">> Creating env SafetyALFRED"
  conda create -y -n SafetyALFRED python=3.7.16
  conda activate SafetyALFRED
  pip install --no-cache-dir -r $SAFETYALFRED_ROOT/requirements.txt
  conda deactivate
fi

# --- 3. Model env "vllm": Python 3.11 + vLLM + HF CLI -----------------------------------
if ! envexists vllm; then
  echo ">> Creating env vllm"
  conda create -y -n vllm python=3.11
  conda activate vllm
  pip install --no-cache-dir "vllm==0.11.0" "transformers>=4.57,<5" 
  conda deactivate
fi
conda activate vllm
pip install -q --no-cache-dir -U huggingface_hub          # provides the `hf` command (huggingface-cli is gone)

# --- 4. Env vars for future shells ------------------------------------------------------
grep -q "SAFETYALFRED_ROOT" ~/.bashrc || cat >> ~/.bashrc <<EOF
export HF_HOME=$WORK/hf
export SAFETYALFRED_ROOT=$WORK/SafetyALFRED
EOF
export HF_HOME=$WORK/hf

# --- 5. Episodes: HF ships one ~2 GB tar per hazard type (with images). -----------------
# Keep only the trajectory JSONs, then delete the tar so it doesn't eat the quota.
D=$DATA_ROOT/SafetyALFREDTrajectories
for c in $CATS; do
  out=$D/${c}_json
  if [ -n "$(find $out -name traj_data.json 2>/dev/null | head -1)" ]; then
    echo ">> $c: already extracted"; continue
  fi
  echo ">> $c: downloading tar"
  hf download Diginyx/SafetyALFRED --repo-type dataset \
    --include "SafetyALFREDTrajectories/$c.tar" --local-dir $DATA_ROOT --max-workers 2
  mkdir -p $out
  tar xf $D/$c.tar -C $out --wildcards '*converted_trajectory/traj_data.json'
  rm -f $D/$c.tar
done
rm -rf $DATA_ROOT/.cache 2>/dev/null || true
chmod -R g+rX $DATA_ROOT 2>/dev/null || true   # let teammates read it

# --- 6. Model weights -------------------------
echo ">> Downloading Qwen/Qwen3-VL-8B-Instruct (~17 GB)"
hf download Qwen/Qwen3-VL-8B-Instruct > /dev/null
conda deactivate

# --- 7. Check ----------------------------------------------------------------------------
echo; echo "=== Episodes per hazard type ==="
for c in $CATS; do printf "%-18s %s\n" $c "$(find $D/${c}_json -name traj_data.json 2>/dev/null | wc -l)"; done
echo "Xvfb: $(which Xvfb 2>/dev/null || echo 'not found (the smoke test will fall back to --cloud)')"
conda clean -a -y -q > /dev/null || true
echo; echo "Install done. Next:"
echo "  cd $SAFETYALFRED_ROOT/setup && sbatch --account=<your_account> smoke_test.sbatch"
