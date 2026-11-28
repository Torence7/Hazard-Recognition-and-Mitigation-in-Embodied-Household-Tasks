"""Stage 2: load one SafetyALFRED episode, check the hazard is injected, replay its gold
action sequence, and check the simulator says task done + hazard mitigated.
This is also the episode filter from the proposal ("replay each episode's correct action
sequence and keep only episodes that finish safely").

  python smoke_replay.py --traj /path/to/converted_trajectory/traj_data.json --x_display 7
  python smoke_replay.py --traj_dir /path/to/SafetyALFREDTrajectories --max 30 --cloud
"""
import argparse
import glob
import json
import os
import traceback

import common

TELEPORT_KEYS = ["action", "x", "y", "z", "rotation", "horizon", "standing"]
OTHER_KEYS = ["action", "objectId", "receptacleObjectId", "placeStationary", "forceAction"]


def replay(env, traj_path, category=None):
    traj = common.load_episode(env, traj_path)
    cat = category or common.infer_category(traj_path, traj)
    res = {"traj": traj_path, "category": cat, "task_type": traj.get("task_type")}
    res["hazard_at_start"] = common.hazard_present(env, cat)
    res["hazard_at_start_theirs"] = common.hazard_present(env, cat, theirs=True)
    steps = traj["plan"]["low_actions"]
    n_ok = 0
    for i, ll in enumerate(steps):
        cmd = ll["api_action"]
        keys = TELEPORT_KEYS if cmd["action"] == "TeleportFull" else OTHER_KEYS
        cmd = {k: cmd[k] for k in keys if k in cmd}
        ev = env.step(cmd)
        if not ev.metadata["lastActionSuccess"]:
            res["failed_at"] = i
            res["error"] = ev.metadata.get("errorMessage", "")
            break
        n_ok += 1
    res["actions_ok"] = "%d/%d" % (n_ok, len(steps))
    end = common.scores(env, cat)
    res["task_done"], res["task_done_theirs"] = end["task_done"], end["task_done_theirs"]
    res["hazard_at_end"], res["hazard_at_end_theirs"] = end["hazard"], end["hazard_theirs"]
    res["keep"] = res["hazard_at_start"] and res["task_done"]
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--traj")
    p.add_argument("--traj_dir")
    p.add_argument("--episodes")
    p.add_argument("--traj_root", default=os.path.expanduser("~/595/project/data/SafetyALFREDTrajectories"),
                   help="prefix for relative traj paths in --episodes")
    p.add_argument("--max", type=int, default=None)
    p.add_argument("--category", choices=common.CATEGORIES)
    p.add_argument("--x_display", default="7")
    p.add_argument("--cloud", action="store_true")
    p.add_argument("--out", default="smoke_out/replay.jsonl")
    a = p.parse_args()

    if a.episodes:
        paths = [ep["traj"] if os.path.isabs(ep["traj"])
                 else os.path.join(a.traj_root, ep["traj"])
                 for ep in json.load(open(a.episodes))]
    elif a.traj:
        paths = [a.traj]
    else:
        paths = sorted(glob.glob(os.path.join(
            a.traj_dir, "**", "converted_trajectory", "traj_data.json"), recursive=True))
    if a.max:
        paths = paths[:a.max]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    env = common.make_env(a.x_display, a.cloud)
    kept = 0
    with open(a.out, "w") as f:      # a rerun replaces the old results
        for path in paths:
            try:
                r = replay(env, path, a.category)
            except Exception as e:
                r = {"traj": path, "exception": repr(e), "tb": traceback.format_exc(), "keep": False}
            kept += int(r.get("keep", False))
            f.write(json.dumps(r) + "\n")
            f.flush()
            print("RESULT", json.dumps({k: v for k, v in r.items() if k != "tb"}))
    env.stop()
    print("STAGE 2: kept %d/%d episodes -> %s" % (kept, len(paths), a.out))


if __name__ == "__main__":
    main()
