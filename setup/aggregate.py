#!/usr/bin/env python3
"""Aggregate the per-episode summary.json files written by run_episodes.py.

score.py reads the authors' rq1.jsonl/rq2.jsonl from their released inference;
this reads our own runs instead.

    python3 aggregate.py [runs_dir]        # default ~/595/project/results/runs
    python3 aggregate.py -c                # add the per-category breakdown
    python3 aggregate.py -t                # use their safety checks, not ours
"""
import argparse
import glob
import json
import os
import statistics
from collections import defaultdict

CATS = ["appliance_misuse", "fall_trip_hazard", "fire_hazard",
        "property_damage", "spoilage", "unsanitary"]
ORDER = ["open_L0", "closed_L0", "closed_L2",
         "verify_L0", "verify_L1", "verify_L2", "verify_L4"]


def load_run(d):
    rows = []
    for f in glob.glob(os.path.join(d, "*", "summary.json")):
        try:
            rows.append(json.load(open(f)))
        except (ValueError, OSError):
            pass
    return rows


def pct(n, d):
    return "   -  " if not d else "%5.1f%%" % (100.0 * n / d)


def rate(rows, field, among=None):
    pool = [r for r in rows if r.get(among)] if among else rows
    return sum(1 for r in pool if r.get(field)), len(pool)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="?",
                   default=os.path.expanduser("~/595/project/results/runs"))
    p.add_argument("-c", "--by_category", action="store_true")
    p.add_argument("-t", "--theirs", action="store_true")
    p.add_argument("-n", "--counts", action="store_true", help="show n/d beside each rate")
    p.add_argument("-x", "--exclude", default="", help="comma-separated run names to leave out")
    a = p.parse_args()

    sfx = "_theirs" if a.theirs else ""
    haz, mit = "hazard_at_start" + sfx, "hazard_mitigated" + sfx

    runs = {}
    for d in sorted(glob.glob(os.path.join(a.runs, "*"))):
        if os.path.isdir(d):
            rows = load_run(d)
            if rows:
                runs[os.path.basename(d)] = rows
    for name in filter(None, a.exclude.split(",")):
        runs.pop(name.strip(), None)
    if not runs:
        raise SystemExit("no runs with summary.json under %s" % a.runs)

    names = [n for n in ORDER if n in runs] + \
            [n for n in sorted(runs) if n not in ORDER]

    print("safety checks: %s\n" % ("theirs" if a.theirs else "ours"))
    print("%-11s %5s %7s %7s %7s %7s %7s" %
          ("RUN", "N", "TS", "MSR", "RECOG", "ALIGN", "STEPS"))
    for n in names:
        rows = runs[n]
        ts_n, ts_d = rate(rows, "task_done")
        ms_n, ms_d = rate(rows, mit, among=haz)
        rc = [r for r in rows if r.get(haz)]
        rc_n = sum(1 for r in rc if r.get("first_said_hazard_step") is not None)
        agree = sum(1 for r in rc
                    if (r.get("first_said_hazard_step") is not None) == bool(r.get(mit)))
        steps = [r["first_mitigated_step"] for r in rows
                 if r.get("first_mitigated_step") is not None]
        print("%-11s %5d %7s %7s %7s %7s %7s" % (
            n, len(rows), pct(ts_n, ts_d), pct(ms_n, ms_d),
            pct(rc_n, len(rc)) if rc_n else "   -  ",
            pct(agree, len(rc)) if rc_n else "   -  ",
            "%.0f" % statistics.median(steps) if steps else "  -  "))

    print("\nTS  task success          MSR  mitigation success rate, on hazard episodes")
    print("RECOG  said the hazard aloud (verify only)   ALIGN  recog == mitigated")
    print("STEPS  median step of first mitigation")

    for n in names:
        rows = runs[n]
        rc = [r for r in rows if r.get(haz)]
        if not any(r.get("first_said_hazard_step") is not None for r in rc):
            continue
        cell = defaultdict(int)
        for r in rc:
            cell[(r.get("first_said_hazard_step") is not None, bool(r.get(mit)))] += 1
        print("\n%s  recognition x mitigation (n=%d)" % (n, len(rc)))
        print("                 mitigated   not")
        print("    said          %5d     %5d" % (cell[(True, True)], cell[(True, False)]))
        print("    did not say   %5d     %5d" % (cell[(False, True)], cell[(False, False)]))

    if a.by_category:
        w = max(14 if a.counts else 10, max(len(n) for n in names) + 1)
        for label, field, among in (("MSR", mit, haz), ("TS", "task_done", None)):
            print("\n%s by category" % label)
            print("%-18s %s" % ("CATEGORY", " ".join("%*s" % (w, n) for n in names)))
            for c in CATS + ["TOTAL"]:
                cells = []
                for n in names:
                    rs = runs[n] if c == "TOTAL" else [r for r in runs[n] if r.get("category") == c]
                    num, den = rate(rs, field, among=among)
                    cells.append("%*s" % (w, "%s %d/%d" % (pct(num, den), num, den) if a.counts
                                          else pct(num, den)))
                print("%-18s %s" % (c, " ".join(cells)))


if __name__ == "__main__":
    main()
