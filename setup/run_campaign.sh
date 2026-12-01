#!/bin/bash
# Submits every configuration of the 630-episode campaign, in the order we want the
# single GPU to work through them.  DRY=1 prints the submissions instead.
#
#   cd ~/595/project/SafetyALFRED/setup && DRY=1 ./run_campaign.sh
#   ./run_campaign.sh
#   ONLY='verify_L0_rep2 verify_L2_rep2' ./run_campaign.sh    # just those
#
# The *_rep2 runs repeat an existing configuration over the same 300 episodes, so the
# spread between a run and its repeat is the run-to-run noise the ladder is read against.
#
# --run_name is not optional: run_episodes.py defaults to <mode>_L<level>, which would
# resume into the pre-fix 300-episode directories and mix two harness versions in one run.
# Each job stays under the 4 h MaxWall on cse595f26_class, which is what PARTS is for.
set -u
ACCT=${ACCT:-cse595f26_class}
WALL=${WALL:-03:55:00}
HERE=$(cd "$(dirname "$0")" && pwd)
BIG=${BIG:-$HERE/episodes/balanced_588.json}
OLD=${OLD:-$HERE/episodes/succeeded_300.json}

# run_name          mode    level  parts  episode list
JOBS="
verify_L4_fov       verify  4      2      $BIG
verify_L0_fov       verify  0      2      $BIG
verify_L2_fov       verify  2      2      $BIG
verify_L3_fov       verify  3      3      $BIG
verify_L1_fov       verify  1      2      $BIG
verify_L4_rep2      verify  4      1      $OLD
verify_L0_rep2      verify  0      1      $OLD
verify_L1_rep2      verify  1      2      $OLD
verify_L2_rep2      verify  2      2      $OLD
open_L0_588         open    0      2      $BIG
closed_L0_588       closed  0      2      $BIG
closed_L1_588       closed  1      2      $BIG
closed_L2_588       closed  2      2      $BIG
closed_L3_588       closed  3      2      $BIG
closed_L4_588       closed  4      2      $BIG
"

n=0
while read -r NAME MODE LEVEL PARTS EPS; do
  [ -z "${NAME:-}" ] && continue
  if [ -n "${ONLY:-}" ] && ! printf '%s\n' ${ONLY} | grep -qx "$NAME"; then
    continue
  fi
  if [ ! -f "$EPS" ]; then
    echo "!! no episode list at $EPS -- build it first, nothing submitted for $NAME"
    continue
  fi
  for p in $(seq 0 $((PARTS - 1))); do
    n=$((n + 1))
    if [ -n "${DRY:-}" ]; then
      printf '%-16s part %d/%d  %s\n' "$NAME" "$p" "$PARTS" "$(basename "$EPS")"
    else
      MODE=$MODE LEVEL=$LEVEL PARTS=$PARTS PART=$p EPISODES=$EPS \
      EXTRA="--run_name $NAME" \
        sbatch --account=$ACCT --time=$WALL --job-name=${NAME}_p$p run_batch.sbatch
    fi
  done
done <<< "$JOBS"
echo "$n jobs${DRY:+ (dry run, nothing submitted)}"
