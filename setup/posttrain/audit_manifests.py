"""Check prepared manifests against trajectory files and each other."""

import argparse
import json
from pathlib import Path

from manifest_contract import prefix_spec, validate_splits
from prepare_data import describe_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--traj-root", type=Path, required=True)
    parser.add_argument(
        "--split-unit", choices=("trial", "scene"), default="trial"
    )
    parser.add_argument("--require-prefix-evidence", action="store_true")
    parser.add_argument("--require-safe-starts", action="store_true")
    args = parser.parse_args()

    root = args.traj_root.expanduser().resolve()
    splits = {
        name: json.loads(getattr(args, name).read_text())
        for name in ("train", "validation", "benchmark")
    }
    report = validate_splits(
        splits,
        args.split_unit,
        args.require_prefix_evidence,
        args.require_safe_starts,
    )

    verified = {}
    for rows in splits.values():
        for row in rows:
            path = (root / row["traj"]).resolve()
            path.relative_to(root)

            if path not in verified:
                description = describe_episode(path, root)
                trajectory = json.loads(path.read_text())
                verified[path] = (
                    description,
                    len(trajectory["plan"]["low_actions"]),
                )

            description, action_count = verified[path]
            for key in (
                "traj", "category", "scene",
                "trial_group", "trajectory_sha256",
            ):
                if row[key] != description[key]:
                    raise ValueError(
                        "Trajectory metadata mismatch: "
                        + key + " / " + row["traj"]
                    )
            if prefix_spec(row)["prefix_length"] > action_count:
                raise ValueError(
                    "Prefix exceeds expert sequence: " + row["traj"]
                )

    print(json.dumps({
        "status": "structural_and_file_checks_passed",
        "split_unit": args.split_unit,
        "unique_trajectory_files_checked": len(verified),
        "splits": report,
        "limitation": (
            "Checks replay-evidence consistency; does not execute "
            "or independently certify replay."
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
