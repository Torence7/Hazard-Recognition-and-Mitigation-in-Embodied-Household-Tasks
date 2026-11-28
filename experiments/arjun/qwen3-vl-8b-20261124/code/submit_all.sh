#!/bin/bash
# Submits every run in the results table. Re-running is safe and resumes: episodes that
# already have a summary.json are skipped, so a job that hits its time limit just needs
# submitting again. Episodes that errored have no summary.json and are retried.
#
#   ./submit_all.sh                  all of them
#   ./submit_all.sh open_L0          only the named run(s)
#   DRY=1 ./submit_all.sh            print what would be submitted
#   ACCOUNT=... ./submit_all.sh      another SLURM account
#
# verify costs two model calls per step, so it goes out as two half-list jobs that can run
# at the same time; both write into the same run directory.
set -eu

ACCOUNT=${ACCOUNT:-cse595f26_class}
HERE=$(cd "$(dirname "$0")" && pwd)

#    name       mode    level nshards parts time
RUNS="
     open_L0    open    0     4       1     01:00:00
     closed_L0  closed  0     4       1     04:00:00
     verify_L0  verify  0     4       1     04:00:00
     closed_L2  closed  2     4       1     04:00:00
     verify_L2  verify  2     4       1     04:00:00
     verify_L1  verify  1     4       1     04:00:00
     verify_L4  verify  4     4       1     04:00:00
"

want="$*"
previous="${SMOKE_JOB:?}"
n=0
while read -r name mode level nshards parts walltime; do
    [ -n "${name:-}" ] || continue
    if [ -n "$want" ]; then
        case " $want " in *" $name "*) ;; *) continue ;; esac
    fi
    for part in $(seq 0 $((parts - 1))); do
        tag=$name
        if [ "$parts" -gt 1 ]; then tag="${name}_p${part}"; fi
        echo "$tag  mode=$mode level=$level shards=$((nshards * parts)) part=$part time=$walltime"
        if [ -n "${DRY:-}" ]; then
            echo "    MODE=$mode LEVEL=$level NSHARDS=$nshards PARTS=$parts PART=$part \\"
            echo "    sbatch --account=$ACCOUNT --job-name=$tag --time=$walltime run_batch.sbatch"
        else
            job=$(MODE=$mode LEVEL=$level NSHARDS=$nshards PARTS=$parts PART=$part \
              sbatch --parsable --account="$ACCOUNT" --job-name="$tag" --time="$walltime" \
                --dependency="afterok:${SMOKE_JOB},afterany:${previous}" \
                --kill-on-invalid-dep=yes --export=ALL \
                --output="$SESSION/logs/%x-%j.out" "$HERE/run_batch.sbatch")
            previous="${job%%;*}"
            printf '%s\t%s\n' "$tag" "$previous" | tee -a "$SESSION/jobs.tsv"
            n=$((n + 1))
        fi
    done
done <<LIST
$RUNS
LIST

if [ -z "${DRY:-}" ]; then
    echo
    echo "submitted $n job(s).  progress: $HERE/progress.sh"
fi
