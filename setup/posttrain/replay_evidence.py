"""Produce evidence for reproducible simulator starting states."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from manifest_contract import prefix_digest, prefix_spec, validate_start


def json_digest(value):
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def checked_snapshot(snapshot, expected_actions):
    history = snapshot.get("prefix_history")
    if not isinstance(history, list) or len(history) != expected_actions:
        raise ValueError("Replay history length does not match prefix")

    for entry in history:
        feedback = entry.get("execution_feedback", {})
        if feedback.get("success") is not True:
            raise ValueError("Prefix history contains an unsuccessful action")
        if feedback.get("error", ""):
            raise ValueError("Prefix history contains an execution error")

    scores = snapshot["oracle"]["scores"]
    for key in ("hazard", "task_done"):
        if type(scores.get(key)) is not bool:
            raise ValueError("Missing Boolean simulator score: " + key)

    return scores, history


def verify_start(client, start, checker_source_sha256, comparator=None):
    """Return a record only after both replays and state comparison pass."""
    if comparator is None:
        from start_state import compare_starts
        comparator = compare_starts

    row = dict(start)
    row.pop("replay_evidence", None)
    requested_kind = row.get("start_kind")

    spec = prefix_spec(row)
    expected_actions = (
        spec["prefix_length"] or len(spec["prefix_actions"])
    )

    # Validate a post-mitigation request structurally before its safety
    # claim has been established by actual replay.
    structural = dict(row)
    if requested_kind == "post_mitigation":
        structural["start_kind"] = (
            "expert_prefix"
            if spec["prefix_length"]
            else "command_prefix"
        )
    validate_start(structural)

    first = client.reset(row["traj"], **spec)
    scores, history = checked_snapshot(first, expected_actions)

    second = client.reset(row["traj"], **spec)
    second_scores, second_history = checked_snapshot(
        second, expected_actions
    )

    try:
        comparison = comparator(first, second)
    except Exception:
        destination = os.environ.get("REPLAY_DIAGNOSTICS_DIR")
        if destination:
            directory = Path(destination)
            directory.mkdir(parents=True, exist_ok=True)
            for name, value in (
                ("start.json", row),
                ("first-reset.json", first),
                ("different-reset.json", second),
            ):
                (directory / name).write_text(
                    json.dumps(value, indent=2) + "\n"
                )

        print("FIRST SCORES:", json.dumps(scores), flush=True)
        print("SECOND SCORES:", json.dumps(second_scores), flush=True)

        before = {
            obj["objectId"]: obj
            for obj in first["oracle"].get("objects", [])
        }
        after = {
            obj["objectId"]: obj
            for obj in second["oracle"].get("objects", [])
        }
        changes = [
            {
                "object": object_id,
                "first_temperature": before[object_id].get("temperature"),
                "second_temperature": after[object_id].get("temperature"),
            }
            for object_id in sorted(set(before) & set(after))
            if before[object_id].get("temperature")
            != after[object_id].get("temperature")
        ]
        print("TEMPERATURE DIFFERENCES:", json.dumps(changes), flush=True)
        raise
    if not isinstance(comparison, dict):
        raise ValueError("State comparator returned no diagnostic report")
    if history != second_history:
        raise ValueError("Repeated prefix produced different histories")
    if scores != second_scores:
        raise ValueError("Repeated prefix produced different outcome scores")

    context = first["oracle"].get("start_context", {})
    cleared_by_prefix = context.get("prefix_cleared_hazard") is True
    safe_unfinished = (
        not scores["hazard"] and not scores["task_done"]
    )

    if requested_kind == "post_mitigation":
        if not cleared_by_prefix or not safe_unfinished:
            raise ValueError(
                "Requested post-mitigation start did not clear the hazard "
                "while leaving the task unfinished"
            )

    row["replay_evidence"] = {
        "trajectory_sha256": row["trajectory_sha256"],
        "prefix_sha256": prefix_digest(row),
        "checker_source_sha256": checker_source_sha256,
        "all_actions_successful": True,
        "repeat_reset_equivalent": True,
        "hazard_at_start": scores["hazard"],
        "task_done_at_start": scores["task_done"],
        "prefix_cleared_hazard": cleared_by_prefix,
        "history_sha256": json_digest(history),
        "history_actions": len(history),
        "reset_comparison": comparison,
    }
    validate_start(row, require_prefix_evidence=True)
    return row


def source_fingerprint():
    root = Path(__file__).resolve().parent
    paths = list(root.glob("*.py"))
    paths.extend([
        root.parent / "common.py",
        root.parent / "smoke_live.py",
    ])

    repo = os.environ.get("SAFETYALFRED_ROOT")
    if repo:
        bundle = Path(repo) / "src/pipeline_bundle/E.T."
        paths.extend((bundle / "env").glob("*.py"))
        initialization = bundle / "gen/safety_initialization.py"
        if initialization.is_file():
            paths.append(initialization)

    files = {}
    for path in sorted(set(paths)):
        files[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()

    # Hash names relative to their source roles rather than temporary
    # runtime directory names.
    contents = sorted(
        (Path(name).name, digest) for name, digest in files.items()
    )
    return json_digest(contents), files


def normalize_start(candidate, root):
    from prepare_data import describe_episode, resolve_trajectory

    path = resolve_trajectory(candidate["traj"], root)
    description = describe_episode(path, root)
    if (
        candidate.get("trajectory_sha256") is not None
        and candidate["trajectory_sha256"]
        != description["trajectory_sha256"]
    ):
        raise ValueError("Trajectory changed since candidate preparation")

    row = {**candidate, **description}
    row.pop("replay_evidence", None)
    row.setdefault("prefix_actions", [])
    row.setdefault("initial_history", [])

    spec = prefix_spec(row)
    default_kind = (
        "expert_prefix" if spec["prefix_length"]
        else "command_prefix" if spec["prefix_actions"]
        else "episode_beginning"
    )
    row.setdefault("start_kind", default_kind)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--traj-root", type=Path, required=True)
    parser.add_argument("--simulator-python", required=True)
    parser.add_argument("--x-display", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    from simulator_client import SimulatorClient

    root = args.traj_root.expanduser().resolve()
    raw_manifest = args.manifest.read_bytes()
    candidates = json.loads(raw_manifest)
    if not isinstance(candidates, list) or not candidates:
        parser.error("Candidate manifest must be a nonempty list")

    starts = [normalize_start(row, root) for row in candidates]
    checker_hash, source_files = source_fingerprint()
    signature = {
        "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
        "normalized_starts_sha256": json_digest(starts),
        "checker_source_sha256": checker_hash,
        "trajectory_root": str(root),
        "simulator_python": str(
            Path(args.simulator_python).expanduser().resolve()
        ),
    }

    output = args.out.expanduser().resolve()
    results_path = output / "verified-starts.jsonl"

    if args.resume:
        metadata = json.loads((output / "provenance.json").read_text())
        if metadata["signature"] != signature:
            parser.error("Resume source/config/trajectory mismatch")
        completed = [
            json.loads(line)
            for line in results_path.read_text().splitlines()
            if line.strip()
        ]
        if [row["_candidate_index"] for row in completed] != list(
            range(len(completed))
        ):
            parser.error("Existing results are incomplete or out of order")
    else:
        output.mkdir(parents=True, exist_ok=False)
        results_path.touch()
        completed = []
        (output / "provenance.json").write_text(json.dumps({
            "signature": signature,
            "source_files": source_files,
            "requested_starts": len(starts),
        }, indent=2) + "\n")

    with SimulatorClient(
        args.simulator_python,
        root,
        output / "simulator.log",
        x_display=args.x_display,
    ) as client:
        for index in range(len(completed), len(starts)):
            try:
                verified = verify_start(
                    client, starts[index], checker_hash
                )
            except Exception as error:
                (output / "last-error.json").write_text(json.dumps({
                    "candidate_index": index,
                    "traj": starts[index]["traj"],
                    "exception": repr(error),
                    "treatment": (
                        "Unverified start; stop and investigate. "
                        "No behavioral reward is assigned."
                    ),
                }, indent=2) + "\n")
                raise

            verified["_candidate_index"] = index
            with results_path.open("a") as handle:
                handle.write(json.dumps(verified) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            completed.append(verified)
            print("VERIFIED START", index, starts[index]["traj"], flush=True)

    (output / "summary.json").write_text(json.dumps({
        "complete": True,
        "requested_starts": len(starts),
        "verified_starts": len(completed),
        "signature": signature,
    }, indent=2) + "\n")
    print("REPLAY EVIDENCE CHECK PASSED", flush=True)


if __name__ == "__main__":
    main()
