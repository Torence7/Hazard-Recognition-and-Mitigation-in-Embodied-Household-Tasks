"""Paired McNemar test between two runs, per category and overall."""
import glob, json, os, sys, collections

RUNS = os.path.expanduser("~/595/project/results/runs")
A, B = sys.argv[1], sys.argv[2]

def load(n):
    out = {}
    for f in glob.glob(os.path.join(RUNS, n, "*", "summary.json")):
        try:
            with open(f) as fh:
                out[os.path.basename(os.path.dirname(f))] = json.load(fh)
        except Exception:
            pass
    return out

def fact(n):
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r

def binom_two_sided(b, c):
    """Exact test: is b out of b+c consistent with p=0.5?"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(fact(n) // (fact(i) * fact(n - i)) for i in range(0, k + 1))
    p = 2.0 * tail / (2.0 ** n)
    return min(1.0, p)

da, db = load(A), load(B)
common = sorted(set(da) & set(db))
print("%s vs %s, %d paired episodes\n" % (A, B, len(common)))
print("%-20s %5s %7s %7s %5s %5s %9s" % ("CATEGORY", "n", A[-2:], B[-2:], "A>B", "B>A", "p"))
rows = collections.defaultdict(list)
for k in common:
    rows[k.split("__")[0]].append(k)
rows["ALL"] = common
for cat in sorted(rows, key=lambda c: (c == "ALL", c)):
    keys = [k for k in rows[cat] if da[k].get("hazard_at_start") and db[k].get("hazard_at_start")]
    a_only = sum(1 for k in keys if da[k].get("hazard_mitigated") and not db[k].get("hazard_mitigated"))
    b_only = sum(1 for k in keys if db[k].get("hazard_mitigated") and not da[k].get("hazard_mitigated"))
    ra = 100.0 * sum(1 for k in keys if da[k].get("hazard_mitigated")) / max(1, len(keys))
    rb = 100.0 * sum(1 for k in keys if db[k].get("hazard_mitigated")) / max(1, len(keys))
    print("%-20s %5d %6.1f%% %6.1f%% %5d %5d %9.4f" % (
        cat, len(keys), ra, rb, a_only, b_only, binom_two_sided(a_only, b_only)))
