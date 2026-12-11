"""Build candidate prefix records from a previously split episode manifest."""

import argparse
import json
from pathlib import Path

from prefix_candidates import make_candidates
from prepare_data import describe_episode, resolve_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--traj-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-starts-per-episode", type=int, default=6)
    parser.add_argument("--seed", type=int, default=595)
    args = parser.parse_args()

    if args.max_starts_per_episode < 1:
        parser.error("--max-starts-per-episode must be positive")

    root = args.traj_root.expanduser().resolve()
    episodes = json.loads(args.episodes.read_text())
    if not isinstance(episodes, list) or not episodes:
        parser.error("Episode manifest must be a nonempty list")

    candidates = []
    seen = set()
    split = None

    for episode in episodes:
        current_split = episode.get("split")
        if current_split not in ("train", "validation"):
            raise ValueError(
                "Use an explicitly assigned train or validation manifest"
            )
        if split is None:
            split = current_split
        elif current_split != split:
            raise ValueError("Input manifest mixes split assignments")

        path = resolve_trajectory(episode["traj"], root)
        description = describe_episode(path, root)

        for key in (
            "traj", "category", "scene",
            "trial_group", "trajectory_sha256",
        ):
            if episode.get(key) != description[key]:
                raise ValueError(
                    "Episode metadata differs from trajectory: "
                    + key + " / " + episode["traj"]
                )

        if description["traj"] in seen:
            raise ValueError("Duplicate input episode: " + description["traj"])
        seen.add(description["traj"])

        trajectory = json.loads(path.read_text())
        candidates.extend(make_candidates(
            episode,
            trajectory,
            max_starts=args.max_starts_per_episode,
            seed=args.seed,
        ))

    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(candidates, handle, indent=2)
        handle.write("\n")

    print(json.dumps({
        "split": split,
        "unique_episodes": len(seen),
        "candidate_starts": len(candidates),
        "seed": args.seed,
        "max_starts_per_episode": args.max_starts_per_episode,
        "status": "candidates_only_replay_verification_required",
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
