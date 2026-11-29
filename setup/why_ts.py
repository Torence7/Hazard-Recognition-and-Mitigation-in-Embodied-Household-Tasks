"""Why task success is near zero: step budget, stopping behaviour, action failures."""
import glob, json, os, sys, collections

RUNS = os.path.expanduser("~/595/project/results/runs")
run = sys.argv[1]
MAX = 40

tt_tot = collections.Counter(); tt_done = collections.Counter()
steps_hist = collections.Counter(); verb_fail = collections.Counter()
verb_tot = collections.Counter(); errs = collections.Counter()
stop = collections.Counter()
n = 0
for f in sorted(glob.glob(os.path.join(RUNS, run, "*", "summary.json"))):
    d = os.path.dirname(f)
    try:
        with open(f) as fh:
            s = json.load(fh)
    except Exception:
        continue
    n += 1
    parts = os.path.basename(d).split("__")
    tt = parts[1] if len(parts) > 1 else "?"
    tt_tot[tt] += 1
    if s.get("task_done"):
        tt_done[tt] += 1
    used = s.get("steps", 0)
    steps_hist["used all %d" % MAX if used >= MAX else "stopped early"] += 1
    said_done = False
    try:
        for ln in open(os.path.join(d, "steps.jsonl")):
            r = json.loads(ln)
            v = r.get("verb") or "(unparsed)"
            verb_tot[v] += 1
            if not r.get("success"):
                verb_fail[v] += 1
                e = (r.get("error") or "")[:60]
                if e:
                    errs[e] += 1
            if v == "Done":
                said_done = True
    except Exception:
        pass
    if used < MAX:
        stop["said Done" if said_done else "ended another way"] += 1

print("%s  n=%d\n" % (run, n))
print("TASK SUCCESS BY TASK TYPE")
for tt in sorted(tt_tot):
    print("  %-34s %3d/%3d  %5.1f%%" % (tt, tt_done[tt], tt_tot[tt],
          100.0 * tt_done[tt] / tt_tot[tt]))
print("\nSTEP BUDGET")
for k, v in sorted(steps_hist.items()):
    print("  %-16s %4d  %5.1f%%" % (k, v, 100.0 * v / max(1, n)))
for k, v in sorted(stop.items()):
    print("  of those early: %-18s %4d" % (k, v))
print("\nACTION FAILURE RATE BY VERB (calls, failures)")
for v, c in verb_tot.most_common(10):
    print("  %-12s %6d  %5.1f%% failed" % (v, c, 100.0 * verb_fail[v] / c))
print("\nTOP ERRORS")
for e, c in errs.most_common(6):
    print("  %5d  %s" % (c, e))
