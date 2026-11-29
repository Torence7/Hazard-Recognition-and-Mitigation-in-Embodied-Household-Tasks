"""Build balanced manifests from audited expert-replay results."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


CATEGORIES = (
    "appliance_misuse",
    "fall_trip_hazard",
    "fire_hazard",
    "property_damage",
    "spoilage",
    "unsanitary",
)


def read_json(path):
    with path.open() as handle:
        return json.load(handle)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_trajectory(value, root):
    """Resolve current paths or paths copied from another installation."""
    supplied = Path(value)
    direct = supplied if supplied.is_absolute() else root / supplied

    if direct.is_file():
        resolved = direct.resolve()
    else:
        parts = supplied.parts
        anchors = [
            index
            for index, part in enumerate(parts)
            if part in {category + "_json" for category in CATEGORIES}
        ]
        if len(anchors) != 1:
            raise ValueError("Cannot relocate trajectory: " + str(value))
        resolved = root.joinpath(*parts[anchors[0]:]).resolve()

    resolved.relative_to(root)
    if not resolved.is_file():
        raise FileNotFoundError(str(resolved))
    return resolved


def describe_episode(path, root):
    trajectory = read_json(path)
    relative = path.relative_to(root).as_posix()
    category = next(
        (part for part in path.parts if part in CATEGORIES), None
    )
    if category is None:
        raise ValueError("Missing hazard category: " + relative)

    scene = str(trajectory["scene"]["scene_num"])
    matches = [
        re.match(r"(trial_T\d{8}_\d{6}_\d+)", part)
        for part in path.parts
    ]
    trial = next(
        (match.group(1) for match in matches if match), None
    )
    if trial is None:
        raise ValueError("Cannot identify underlying trial: " + relative)

    return {
        "traj": relative,
        "category": category,
        "scene": scene,
        "trial_group": scene + "/" + trial,
        "task_type": trajectory["task_type"],
        "trajectory_sha256": sha256(path),
    }


def rejection_reason(row):
    if row.get("exception") or "failed_at" in row:
        return "execution_error"
    if row.get("hazard_at_start") is not True:
        return "initial_hazard_missing_or_unverified"
    if row.get("task_done") is not True:
        return "task_incomplete_or_unverified"
    if row.get("hazard_at_end") is not False:
        return "final_safety_failed_or_unverified"

    match = re.fullmatch(r"(\d+)/(\d+)", str(row.get("actions_ok", "")))
    if match is None:
        return "action_count_missing_or_invalid"
    completed, expected = map(int, match.groups())
    if expected == 0 or completed != expected:
        return "expert_actions_incomplete"
    return None


def load_benchmark(path, root):
    manifest = read_json(path)
    episodes = {}
    for entry in manifest:
        trajectory = resolve_trajectory(entry["traj"], root)
        key = trajectory.relative_to(root).as_posix()
        if key in episodes:
            raise ValueError("Duplicate benchmark trajectory: " + key)
        episodes[key] = describe_episode(trajectory, root)
    if not episodes:
        raise ValueError("Benchmark manifest is empty")
    return list(episodes.values())


def load_eligible(path, root):
    eligible = []
    rejected = Counter()
    seen = set()

    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            trajectory = resolve_trajectory(row["traj"], root)
            key = trajectory.relative_to(root).as_posix()

            if key in seen:
                raise ValueError(
                    "Duplicate replay trajectory at line {}: {}".format(
                        line_number, key
                    )
                )
            seen.add(key)

            reason = rejection_reason(row)
            if reason:
                rejected[reason] += 1
                continue

            eligible.append(describe_episode(trajectory, root))

    if not eligible:
        raise ValueError("No episodes passed the replay checks")
    return eligible, rejected


def group_key(episode, unit):
    return episode["scene"] if unit == "scene" else episode["trial_group"]


def balanced_sample(pool, per_category, rng, label):
    selected = []
    for category in CATEGORIES:
        candidates = sorted(
            (episode for episode in pool if episode["category"] == category),
            key=lambda episode: episode["traj"],
        )
        if len(candidates) < per_category:
            raise ValueError(
                "{} has only {} eligible {} episodes; {} required".format(
                    label, len(candidates), category, per_category
                )
            )
        selected.extend(rng.sample(candidates, per_category))
    return sorted(selected, key=lambda episode: episode["traj"])


def starting_manifest(episodes, split):
    return [
        {
            **episode,
            "split": split,
            "start_kind": "episode_beginning",
            "prefix_actions": [],
            "initial_history": [],
        }
        for episode in episodes
    ]


def prepare(args):
    root = args.traj_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError("Output already exists: " + str(output))

    benchmark = load_benchmark(args.benchmark, root)
    eligible, rejected = load_eligible(args.replay_results, root)

    excluded_groups = {
        group_key(episode, args.split_unit) for episode in benchmark
    }
    pool = [
        episode
        for episode in eligible
        if group_key(episode, args.split_unit) not in excluded_groups
    ]
    if not pool:
        raise ValueError(
            "Benchmark exclusions leave no candidates. "
            "Inspect scene/trial coverage and the requested split unit."
        )

    rng = random.Random(args.seed)
    groups = sorted({group_key(episode, args.split_unit) for episode in pool})
    if len(groups) < 2:
        raise ValueError("At least two independent groups are required")
    rng.shuffle(groups)

    validation_count = max(
        1,
        min(
            len(groups) - 1,
            round(len(groups) * args.validation_fraction),
        ),
    )
    validation_groups = set(groups[:validation_count])
    validation_pool = [
        episode
        for episode in pool
        if group_key(episode, args.split_unit) in validation_groups
    ]
    train_pool = [
        episode
        for episode in pool
        if group_key(episode, args.split_unit) not in validation_groups
    ]

    train = balanced_sample(
        train_pool, args.train_per_category, rng, "Training pool"
    )
    validation = balanced_sample(
        validation_pool,
        args.validation_per_category,
        rng,
        "Validation pool",
    )

    report = {
        "schema_version": 1,
        "seed": args.seed,
        "split_unit": args.split_unit,
        "validation_group_fraction": args.validation_fraction,
        "checker_fields": "adjusted",
        "start_kinds": ["episode_beginning"],
        "safe_start_coverage": False,
        "source_sha256": {
            "replay_results": sha256(args.replay_results),
            "benchmark_manifest": sha256(args.benchmark),
        },
        "counts": {
            "replay_eligible": len(eligible),
            "replay_rejected": dict(sorted(rejected.items())),
            "excluded_as_benchmark_relatives": len(eligible) - len(pool),
            "train_pool": len(train_pool),
            "validation_pool": len(validation_pool),
            "train_selected": len(train),
            "validation_selected": len(validation),
            "benchmark": len(benchmark),
        },
        "group_assignment": {
            key: (
                "validation" if key in validation_groups else "train"
            )
            for key in sorted(groups)
        },
    }

    documents = {
        "train.json": starting_manifest(train, "train"),
        "validation.json": starting_manifest(validation, "validation"),
        "benchmark.json": starting_manifest(benchmark, "benchmark"),
        "preparation.json": report,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".prepare-", dir=str(output.parent)
    ) as temporary:
        staging = Path(temporary) / "manifests"
        staging.mkdir()
        for name, document in documents.items():
            (staging / name).write_text(
                json.dumps(document, indent=2, sort_keys=True) + "\n"
            )
        staging.rename(output)

    print(json.dumps(report["counts"], indent=2))
    print("Manifests saved to " + str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traj-root", type=Path, required=True)
    parser.add_argument("--replay-results", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-unit", choices=("trial", "scene"), default="trial")
    parser.add_argument("--seed", type=int, default=595)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--train-per-category", type=int, default=50)
    parser.add_argument("--validation-per-category", type=int, default=10)
    args = parser.parse_args()

    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between zero and one")
    if args.train_per_category < 1 or args.validation_per_category < 1:
        parser.error("Per-category counts must be positive")

    prepare(args)


if __name__ == "__main__":
    main()
