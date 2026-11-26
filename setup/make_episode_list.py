#!/usr/bin/env python3
"""Turn smoke_replay.py's jsonl output into an --episodes list for run_episodes.py.

Keeps the episodes whose gold plan replayed safely and writes paths relative to
--traj_root, the form succeeded_300.json uses.

    python3 make_episode_list.py ~/595/project/results/episodes_replay_*.jsonl \
        --out episodes/succeeded_all.json

A --cap spreads the quota over the five ALFRED task types in proportion to how
many of each survived the replay, instead of taking the first N paths: sorting
groups by task type, so a plain truncation drops whole types.  --pin keeps every
episode of an earlier list, so a capped list stays a superset of runs already on
disk and run_episodes.py can resume into them.

    python3 make_episode_list.py ... --cap 105 --pin episodes/succeeded_300.json \
        --out episodes/balanced_630.json
"""
import argparse
import collections
import json
import os
import random

TT_AT = 2


def task_type(rel):
    parts = rel.split("/")
    return parts[TT_AT] if len(parts) > TT_AT else "?"


def relative(traj, roots):
    """The path under --traj_root, resolving symlinks only if the plain form is outside it."""
    full = os.path.normpath(os.path.expanduser(traj))
    for r in roots:
        if full.startswith(r):
            return full[len(r):]
    full = os.path.realpath(full)
    if full.startswith(roots[-1]):
        return full[len(roots[-1]):]
    raise SystemExit("%s is outside --traj_root %s" % (traj, roots[-1]))


def apportion(counts, n, pinned):
    """Largest-remainder split of n over task types, never below what is pinned."""
    total = sum(counts.values())
    if not total:
        return {}
    q = {t: n * c / float(total) for t, c in counts.items()}
    a = {t: min(int(v), counts[t]) for t, v in q.items()}
    for t in sorted(a, key=lambda t: (-(q[t] - int(q[t])), t)):
        if sum(a.values()) >= n:
            break
        if a[t] < counts[t]:
            a[t] += 1
    for t in a:
        a[t] = min(counts[t], max(a[t], pinned.get(t, 0)))
    while sum(a.values()) > n:
        over = [t for t in a if a[t] > pinned.get(t, 0)]
        if not over:
            break
        a[max(over, key=lambda t: (a[t] / float(counts[t]), t))] -= 1
    while sum(a.values()) < n:
        under = [t for t in a if a[t] < counts[t]]
        if not under:
            break
        a[min(under, key=lambda t: (a[t] / float(counts[t]), t))] += 1
    return a


def select(pool, n, pinned, rng):
    by_tt = collections.defaultdict(list)
    for rel in sorted(pool):
        by_tt[task_type(rel)].append(rel)
    counts = {t: len(v) for t, v in by_tt.items()}
    pin_n = collections.Counter(task_type(r) for r in pool if r in pinned)
    quota = apportion(counts, n, pin_n)
    keep = []
    for t, rels in sorted(by_tt.items()):
        have = [r for r in rels if r in pinned]
        rest = [r for r in rels if r not in pinned]
        rng.shuffle(rest)
        keep += have + rest[:max(0, quota.get(t, 0) - len(have))]
    return keep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jsonl", nargs="+", help="episodes_replay*.jsonl from smoke_replay.py")
    p.add_argument("--out", required=True)
    p.add_argument("--cap", type=int, default=0, help="at most this many per category, 0 = all")
    p.add_argument("--pin", default="", help="episode list whose episodes must all be kept")
    p.add_argument("--seed", type=int, default=595)
    p.add_argument("--traj_root",
                   default=os.path.expanduser("~/595/project/data/SafetyALFREDTrajectories"))
    a = p.parse_args()

    tr = os.path.expanduser(a.traj_root)
    roots = (os.path.normpath(tr) + os.sep, os.path.realpath(tr) + os.sep)
    seen, by_cat, dropped = set(), collections.defaultdict(list), collections.Counter()
    for f in a.jsonl:
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            cat, traj = r.get("category"), r.get("traj")
            if not cat or not traj:
                continue
            if not r.get("keep"):
                dropped[cat] += 1
                continue
            rel = relative(traj, roots)
            if rel in seen:
                continue
            seen.add(rel)
            by_cat[cat].append(rel)

    pinned, missing = set(), []
    if a.pin:
        for e in json.load(open(os.path.expanduser(a.pin))):
            pinned.add(e["traj"])
    if pinned:
        missing = sorted(pinned - seen)

    rng = random.Random(a.seed)
    eps = []
    for cat in sorted(by_cat):
        keep = sorted(select(by_cat[cat], a.cap or len(by_cat[cat]), pinned, rng))
        eps += [{"traj": t, "category": cat} for t in keep]

    out = os.path.expanduser(a.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(eps, open(out, "w"), indent=1)

    print("%-20s %8s %8s %8s" % ("CATEGORY", "KEPT", "DROPPED", "WRITTEN"))
    for cat in sorted(by_cat):
        n = sum(1 for e in eps if e["category"] == cat)
        print("%-20s %8d %8d %8d" % (cat, len(by_cat[cat]), dropped[cat], n))
    print("%-20s %8d %8d %8d" % ("TOTAL", len(seen), sum(dropped.values()), len(eps)))

    tts = sorted({task_type(e["traj"]) for e in eps})
    print("\ntask type, written / survived the replay")
    short = lambda t: t.split("_then_")[0].replace("_recep", "").split("_")[-1]
    print("%-20s %s" % ("CATEGORY", " ".join("%10s" % short(t) for t in tts)))
    for cat in sorted(by_cat):
        w = collections.Counter(task_type(e["traj"]) for e in eps if e["category"] == cat)
        k = collections.Counter(task_type(t) for t in by_cat[cat])
        print("%-20s %s" % (cat, " ".join("%10s" % ("%d/%d" % (w[t], k[t])) for t in tts)))

    if missing:
        print("\n%d pinned episodes are not in the replay output and were not written:" % len(missing))
        for m in missing[:5]:
            print("  %s" % m)
    print("\nwrote %s" % out)


if __name__ == "__main__":
    main()
