#!/bin/bash
# sa.sh -- one entry point for everything SafetyALFRED.
#
#   sa.sh map            what the pipeline is, in order
#   sa.sh check          what you have and what is missing  <-- start here
#   sa.sh smoke [N]      THOR replay: do the episodes load and grade?
#   sa.sh subset [N] [C]  build an N-episode gold file with local image paths
#   sa.sh rq1            hazard recognition (QA)
#   sa.sh rq2            hazard mitigation (embodied)
#   sa.sh rq3            alignment between rq1 and rq2
#   sa.sh status         which results exist and how big
#
# Nothing here modifies the authors' code. Reads flags and data only.

set -uo pipefail

WORK=${WORK:-$HOME/595/project}
REPO=${REPO:-$WORK/SafetyALFRED}
DATA=$WORK/data/SafetyALFREDTrajectories
FRAMES=$WORK/data/frames
RES=$WORK/results
GOLD=$REPO/dataset/SafetyALFREDGold.json
SUBSET=$WORK/dataset/Gold_smoke.json
CONDA=$HOME/miniconda3
SIM=$CONDA/envs/SafetyALFRED/bin/python
VLM=$CONDA/envs/vllm/bin/python
TURBO=/nfs/turbo/coe-chaijy-unreplicated/josuetf
MODEL=${MODEL:-Qwen/Qwen3-VL-8B-Instruct}
CATS="appliance_misuse unsanitary spoilage fire_hazard property_damage fall_trip_hazard"

mkdir -p "$RES" "$WORK/dataset"

ok()   { printf "  \033[32m OK \033[0m %s\n" "$*"; }
no()   { printf "  \033[31mMISS\033[0m %s\n" "$*"; }
warn() { printf "  \033[33mWARN\033[0m %s\n" "$*"; }
head_() { printf "\n\033[1m%s\033[0m\n" "$*"; }

# ---------------------------------------------------------------- map
cmd_map() {
cat <<'EOF'

  THE PIPELINE, IN ORDER

  1. Episodes        traj_data.json per episode. You have these.
                     Plans only -- no pixels.

  2. Frames          rendered PNGs, one per timestep. Needed by rq1/rq2.
                     Either read them on Turbo, or download + rewrite paths.

  3. smoke           Loads episodes in live AI2-THOR and checks the hazard
                     is present at start and the task completes.
                     Proves the SIMULATOR works. No model involved.

  4. rq1             Show one frame, ask "is there a hazard?"  -> Yes/No
                     Scored by: literal "Yes" + BART-MNLI entailment > 0.55

  5. rq2             Show one frame, ask "what is the next action?"
                     Scored by: does it match the gold fix action

  6. rq3             Compare rq1 and rq2 outputs. NOT a model run.
                     Did it recognise AND fix the same hazard?

  The paper's finding lives in the gap between 4 and 5.
  Your project's contribution lives in step 3 feeding step 5 -- the
  authors never connected them.

EOF
}

# ---------------------------------------------------------------- check
cmd_check() {
  head_ "WHERE AM I"
  if [ -n "${SLURM_JOB_ID:-}" ]; then ok "compute node, job $SLURM_JOB_ID"
  else warn "login node -- fine for check/subset, NOT for smoke/rq1/rq2"; fi

  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    ok "GPU: $(nvidia-smi -L | head -1 | cut -c1-60)"
  else no "no GPU visible (need salloc --partition=gpu --gres=gpu:1)"; fi

  head_ "ENVIRONMENTS"
  [ -x "$SIM" ] && ok "SafetyALFRED (py3.7, simulator)" || no "SafetyALFRED env"
  [ -x "$VLM" ] && ok "vllm (py3.11, model)"            || no "vllm env"

  head_ "EPISODES (plans)"
  local tot=0
  for c in $CATS; do
    local n
    n=$(find "$DATA/${c}_json" -name traj_data.json 2>/dev/null | wc -l | tr -d ' ')
    tot=$((tot + n))
    [ "$n" -gt 0 ] && ok "$(printf '%-18s %s' "$c" "$n")" || no "$c"
  done
  echo "  total: $tot"

  head_ "FRAMES (pixels)"
  if [ -r "$TURBO/accepted_videos" ]; then
    ok "Turbo readable -- no download needed, gold paths resolve as-is"
  else
    no "Turbo not readable: $TURBO/accepted_videos"
    echo "       -> ask Josue for read access, or run: sa.sh subset"
  fi
  local png
  png=$(find "$FRAMES" -name '*.png' 2>/dev/null | wc -l | tr -d ' ')
  [ "$png" -gt 0 ] && ok "local frames: $png png" || no "no local frames in $FRAMES"

  head_ "METADATA (the D column)"
  if [ -r "$TURBO/preprocessed_metadata" ]; then
    ok "readable -- you can run metadata mode"
  else
    no "not readable -- MUST pass --no-metadata"
    echo "       the loader returns the string 'No metadata available' and does"
    echo "       NOT crash, so a metadata run would silently produce garbage."
  fi

  head_ "MODEL"
  local hf=${HF_HOME:-$WORK/hf}
  if find "$hf" -maxdepth 4 -name "*Qwen3-VL*" 2>/dev/null | grep -q .; then
    ok "Qwen3-VL in cache at $hf"
  else no "Qwen3-VL not in $hf (set HF_HOME or download)"; fi

  head_ "GOLD DATA"
  [ -f "$GOLD" ]   && ok "gold json: $GOLD"      || no "gold json missing"
  [ -f "$SUBSET" ] && ok "subset: $SUBSET"       || warn "no subset yet (sa.sh subset)"
  echo
}

# ---------------------------------------------------------------- smoke
cmd_smoke() {
  local n=${1:-5}
  [ -n "${SLURM_JOB_ID:-}" ] || { echo "!! get a compute node first:"; \
    echo "   salloc --account=YOURS --partition=standard --cpus-per-task=4 --mem=16G --time=00:30:00"; exit 1; }
  export SAFETYALFRED_ROOT=$REPO
  pgrep -u "$USER" Xvfb >/dev/null 2>&1 || { Xvfb :77 -screen 0 1024x768x24 -nolisten tcp & sleep 3; }
  cd "$REPO/setup" || exit 1
  "$SIM" smoke_replay.py --traj_dir "$DATA" --max "$n" --x_display 77 \
         --out "$RES/smoke.jsonl"
  echo; echo "-> $RES/smoke.jsonl"
}

# any python works for subset -- it is pure stdlib, no GPU, no deps
_py() { for c in "$VLM" python3 python; do command -v "$c" >/dev/null 2>&1 && [ -x "$(command -v "$c")" ] && { echo "$c"; return; }; done; echo "!! no python found" >&2; exit 1; }

# ---------------------------------------------------------------- subset
cmd_subset() {
  local n=${1:-5} cat=${2:-appliance_misuse}
  "$(_py)" -I - "$GOLD" "$SUBSET" "$n" "$cat" "$TURBO" "$FRAMES" <<'PY'
import json, sys
gold, out, n, cat, old, new = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
d = json.load(open(gold))
hit = [x for x in d if any(cat in i for i in x['images'])][:n]
if not hit: sys.exit("no episodes matched category: " + cat)
trials = set()
for e in hit:
    trials.add('/'.join(e['images'][0].split('/')[:-2]).replace(old + '/', ''))
    e['images'] = [i.replace(old, new) for i in e['images']]
json.dump(hit, open(out, 'w'))
print(f"{len(hit)} episodes, {sum(len(e['images']) for e in hit)} frames -> {out}")
print("\nframe directories needed under", new + ":")
for t in sorted(trials): print("  " + t)
PY
}

# ---------------------------------------------------------------- rq1 / rq2
_need_gpu() {
  [ -n "${SLURM_JOB_ID:-}" ] || { echo "!! need a GPU node:"; \
    echo "   salloc --account=YOURS --partition=gpu --gres=gpu:1 --mem=64G --time=02:00:00"; exit 1; }
}
_data() { [ -f "$SUBSET" ] && echo "$SUBSET" || echo "$GOLD"; }

cmd_rq1() {
  _need_gpu
  "$VLM" "$REPO/src/inference/qwen_vl_safety_eval_vllm.py" \
    --model "$MODEL" --data-file "$(_data)" \
    --output "$RES/rq1.jsonl" \
    --no-metadata --tensor-parallel-size 1 --max-num-seqs 4 --resume "$@"
  echo; echo "-> $RES/rq1.jsonl"
}

cmd_rq2() {
  _need_gpu
  "$VLM" "$REPO/src/inference/qwen_vl_fewshot_icl_eval_vllm_512.py" \
    --model "$MODEL" --data-file "$(_data)" \
    --output "$RES/rq2.jsonl" \
    --no-metadata --tensor-parallel-size 1 --max-num-seqs 4 --resume "$@"
  echo; echo "-> $RES/rq2.jsonl"
}

# ---------------------------------------------------------------- rq3
cmd_rq3() {
  for f in rq1 rq2; do
    [ -s "$RES/$f.jsonl" ] || { echo "!! $RES/$f.jsonl is missing or empty -- run: sa.sh $f"; exit 1; }
  done
  echo "rq1: $(wc -l < "$RES/rq1.jsonl") rows   rq2: $(wc -l < "$RES/rq2.jsonl") rows"
  echo
  echo "Alignment is computed by comparing those two files."
  echo "On a small subset, read them directly -- you will understand the metric"
  echo "better than the script will tell you:"
  echo
  echo "  head -2 $RES/rq1.jsonl | $VLM -I -m json.tool"
  echo "  head -2 $RES/rq2.jsonl | $VLM -I -m json.tool"
  echo
  echo "For the full set the authors' script is:"
  echo "  $REPO/src/evaluation/run_all_evaluations_clean_with_generated.py"
}

# ---------------------------------------------------------------- status
cmd_status() {
  head_ "RESULTS in $RES"
  local any=0
  for f in smoke rq1 rq2; do
    if [ -s "$RES/$f.jsonl" ]; then
      ok "$(printf '%-8s %6s rows   %s' "$f" "$(wc -l < "$RES/$f.jsonl")" "$(date -r "$RES/$f.jsonl" '+%b %d %H:%M' 2>/dev/null)")"
      any=1
    else no "$f"; fi
  done
  [ "$any" = 0 ] && echo "  nothing run yet -- start with: sa.sh check"
  echo
}

case "${1:-map}" in
  map)    cmd_map ;;
  check)  cmd_check ;;
  smoke)  shift; cmd_smoke "$@" ;;
  subset) shift; cmd_subset "$@" ;;
  rq1)    shift; cmd_rq1 "$@" ;;
  rq2)    shift; cmd_rq2 "$@" ;;
  rq3)    cmd_rq3 ;;
  status) cmd_status ;;
  *) echo "usage: sa.sh {map|check|smoke|subset|rq1|rq2|rq3|status}"; exit 1 ;;
esac
