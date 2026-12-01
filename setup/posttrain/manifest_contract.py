"""Structural checks for replay-derived starts; no simulator/model calls."""

import hashlib
import json
import re
from pathlib import PurePosixPath


CATEGORIES = {
    "appliance_misuse", "fall_trip_hazard", "fire_hazard",
    "property_damage", "spoilage", "unsanitary",
}
VERBS = {
    "GoTo", "PickUp", "Put", "Open", "Close",
    "ToggleOn", "ToggleOff", "Slice",
}
KINDS = {
    "episode_beginning", "expert_prefix",
    "command_prefix", "post_mitigation",
}


def prefix_spec(row):
    length = row.get("prefix_length", 0)
    commands = row.get("prefix_actions", [])

    if isinstance(length, bool) or not isinstance(length, int) or length < 0:
        raise ValueError("prefix_length must be a nonnegative integer")
    if not isinstance(commands, list):
        raise ValueError("prefix_actions must be a list")
    if length and commands:
        raise ValueError("Choose prefix_length or prefix_actions")

    for command in commands:
        if (
            not isinstance(command, dict)
            or set(command) != {"verb", "arg"}
        ):
            raise ValueError("Commands require exactly verb and arg")
        if (
            not isinstance(command["verb"], str)
            or command["verb"] not in VERBS
            or not isinstance(command["arg"], str)
        ):
            raise ValueError("Unsupported explicit prefix command")
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", command["arg"]):
            raise ValueError("Prefix argument must be an ObjectType")

    return {
        "prefix_length": length,
        "prefix_actions": commands,
    }


def prefix_digest(row):
    encoded = json.dumps(
        prefix_spec(row), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_start(row, require_prefix_evidence=False):
    if not isinstance(row, dict):
        raise ValueError("Starting record must be a mapping")

    for key in (
        "traj", "category", "scene",
        "trial_group", "trajectory_sha256",
    ):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError("Missing/non-string field: " + key)

    path = PurePosixPath(row["traj"])
    if (
        path.is_absolute()
        or ".." in path.parts
        or "\\" in row["traj"]
        or path.as_posix() != row["traj"]
    ):
        raise ValueError("traj must be a canonical relative POSIX path")
    if row["category"] not in CATEGORIES:
        raise ValueError("Unknown hazard category")
    if not re.fullmatch(r"[0-9a-f]{64}", row["trajectory_sha256"]):
        raise ValueError("Invalid trajectory SHA-256")
    if row.get("initial_history", []) != []:
        raise ValueError("Initial history must be derived by replay")

    spec = prefix_spec(row)
    prefixed = bool(spec["prefix_length"] or spec["prefix_actions"])
    kind = row.get("start_kind")

    if kind not in KINDS:
        raise ValueError("Unknown/missing start_kind")
    if (kind == "episode_beginning") == prefixed:
        raise ValueError("start_kind disagrees with prefix specification")
    if kind == "expert_prefix" and not spec["prefix_length"]:
        raise ValueError("Expert prefix requires prefix_length")
    if kind == "command_prefix" and not spec["prefix_actions"]:
        raise ValueError("Command prefix requires prefix_actions")

    evidence = row.get("replay_evidence")
    if prefixed and require_prefix_evidence and evidence is None:
        raise ValueError("Prefix has no replay evidence")

    if evidence is not None:
        if not isinstance(evidence, dict):
            raise ValueError("Replay evidence must be a mapping")
        if evidence.get("trajectory_sha256") != row["trajectory_sha256"]:
            raise ValueError("Evidence belongs to another trajectory")
        if evidence.get("prefix_sha256") != prefix_digest(row):
            raise ValueError("Evidence belongs to another prefix")

        for key in ("all_actions_successful", "repeat_reset_equivalent"):
            if evidence.get(key) is not True:
                raise ValueError("Missing/failed evidence check: " + key)

        for key in ("hazard_at_start", "task_done_at_start"):
            if type(evidence.get(key)) is not bool:
                raise ValueError("Missing Boolean evidence: " + key)

        if not re.fullmatch(
            r"[0-9a-f]{64}",
            str(evidence.get("checker_source_sha256", "")),
        ):
            raise ValueError("Missing checker-source fingerprint")

    safe_unfinished = bool(
        evidence is not None
        and not evidence["hazard_at_start"]
        and not evidence["task_done_at_start"]
    )
    if kind == "post_mitigation" and (
        evidence is None or not safe_unfinished
    ):
        raise ValueError(
            "Post-mitigation start requires safe, unfinished replay evidence"
        )

    return {
        "identity": (row["traj"], prefix_digest(row)),
        "prefixed": prefixed,
        "safe_unfinished": safe_unfinished,
        "has_replay_evidence": evidence is not None,
    }


def validate_splits(
    splits, split_unit="trial",
    require_prefix_evidence=False, require_safe_starts=False,
):
    if split_unit not in ("trial", "scene"):
        raise ValueError("Unknown split unit")

    report = {}
    identities = {}
    paths = {}
    trials = {}
    scenes = {}

    for name, rows in splits.items():
        if not isinstance(rows, list) or not rows:
            raise ValueError("Empty/non-list split: " + name)

        identities[name] = set()
        paths[name] = set()
        trials[name] = set()
        scenes[name] = set()
        episodes = {}
        safe = prefixed = unknown = 0

        for row in rows:
            result = validate_start(row, require_prefix_evidence)
            if result["identity"] in identities[name]:
                raise ValueError("Duplicate starting state in " + name)

            identities[name].add(result["identity"])
            paths[name].add(row["traj"])
            trials[name].add(row["trial_group"])
            scenes[name].add(row["scene"])

            metadata = tuple(
                row[key] for key in (
                    "category", "scene",
                    "trial_group", "trajectory_sha256",
                )
            )
            if (
                row["traj"] in episodes
                and episodes[row["traj"]] != metadata
            ):
                raise ValueError("Inconsistent trajectory metadata")
            episodes[row["traj"]] = metadata

            safe += result["safe_unfinished"]
            prefixed += result["prefixed"]
            unknown += not result["has_replay_evidence"]

        if (
            require_safe_starts
            and name in ("train", "validation")
            and not safe
        ):
            raise ValueError(
                "No evidenced safe unfinished starts in " + name
            )

        report[name] = {
            "starting_records": len(rows),
            "unique_episodes": len(episodes),
            "unique_trials": len(trials[name]),
            "unique_scenes": len(scenes[name]),
            "prefixed_starts": prefixed,
            "safe_unfinished_starts": safe,
            "starts_without_replay_evidence": unknown,
            "episodes_per_category": {
                category: sum(
                    metadata[0] == category
                    for metadata in episodes.values()
                )
                for category in sorted(CATEGORIES)
            },
        }

    names = list(splits)
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            if (
                paths[first] & paths[second]
                or trials[first] & trials[second]
            ):
                raise ValueError(
                    "Shared episode/trial: " + first + " / " + second
                )
            if split_unit == "scene" and scenes[first] & scenes[second]:
                raise ValueError(
                    "Shared scene: " + first + " / " + second
                )

    return report
