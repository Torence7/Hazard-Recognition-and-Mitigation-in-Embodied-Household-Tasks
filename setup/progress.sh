#!/bin/bash
# How far each run has got, and what is still queued or running.
#   ./progress.sh            counts per run
#   ./progress.sh -e         also print the distinct errors
set -u

OUT=${OUT:-$HOME/595/project/results/runs}
N=${N:-300}

[ -d "$OUT" ] || { echo "no runs yet at $OUT"; exit 0; }

printf '%-14s %10s %8s\n' RUN DONE ERRORS
for d in "$OUT"/*/; do
    [ -d "$d" ] || continue
    ok=$(find "$d" -name summary.json 2>/dev/null | wc -l | tr -d ' ')
    bad=0
    for e in $(find "$d" -name error.json 2>/dev/null); do
        [ -f "$(dirname "$e")/summary.json" ] || bad=$((bad + 1))
    done
    printf '%-14s %10s %8s\n' "$(basename "$d")" "$ok/$N" "$bad"
done

if [ "${1:-}" = "-e" ]; then
    echo
    find "$OUT" -name error.json -exec python3 -c \
      'import json,sys; print(json.load(open(sys.argv[1]))["exception"])' {} \; \
      2>/dev/null | sort | uniq -c | sort -rn | head -20
fi

echo
squeue -u "$USER" -o '%.10i %.14j %.2t %.10M %.10L %R' 2>/dev/null || echo "(squeue unavailable)"
