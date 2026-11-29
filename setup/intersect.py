"""MSR and TS over the episodes every listed run actually completed."""
import glob, json, os, sys, collections

RUNS = os.path.expanduser("~/595/project/results/runs")
NAMES = sys.argv[1].split(",")

have = {}
for n in NAMES:
    eps = {}
    for f in glob.glob(os.path.join(RUNS, n, "*", "summary.json")):
        try:
            with open(f) as fh:
                eps[os.path.basename(os.path.dirname(f))] = json.load(fh)
        except Exception:
            pass
    have[n] = eps
    print("%-16s %4d completed" % (n, len(eps)))

common = set(have[NAMES[0]])
for n in NAMES[1:]:
    common &= set(have[n])
print("\nintersection: %d episodes\n" % len(common))

print("%-16s %6s %7s %7s" % ("RUN", "N", "TS", "MSR"))
for n in NAMES:
    eps = [have[n][k] for k in common]
    haz = [e for e in eps if e.get("hazard_at_start")]
    mit = [e for e in haz if e.get("hazard_mitigated")]
    ts = [e for e in eps if e.get("task_done")]
    print("%-16s %6d %6.1f%% %6.1f%%" % (
        n, len(eps), 100.0 * len(ts) / max(1, len(eps)),
        100.0 * len(mit) / max(1, len(haz))))

cats = sorted(set(k.split("__")[0] for k in common))
print("\nMSR by category on the intersection")
print("%-18s" % "CATEGORY" + "".join("%>9s" % "" for _ in []) +
      "".join("%9s" % n.replace("verify_", "").replace("_fov", "").replace("_588", "")
              for n in NAMES))
for c in cats:
    keys = [k for k in common if k.split("__")[0] == c]
    row = "%-18s" % c
    for n in NAMES:
        haz = [have[n][k] for k in keys if have[n][k].get("hazard_at_start")]
        mit = [e for e in haz if e.get("hazard_mitigated")]
        row += "%8.1f%%" % (100.0 * len(mit) / max(1, len(haz)))
    print(row + "   (n=%d)" % len(keys))
