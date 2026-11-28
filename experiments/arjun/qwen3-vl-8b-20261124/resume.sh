#!/bin/bash
set -e
export SESSION
SESSION=$(cd "$(dirname "$0")" && pwd)
export SMOKE_JOB
SMOKE_JOB=$(cat "$SESSION/smoke-job.txt")
export ACCOUNT=cse595f26_class
unset SMOKE DRY
bash "$SESSION/code/submit_all.sh" "$@"
