"""Assess candidate starts, retaining strict replay checks and rejection reasons."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from replay_evidence import (
    json_digest,
    normalize_start,
    source_fingerprint,
    verify_start,
)


def assess_one(client, start, checker_hash, comparator=None):
    from start_state import StartMismatch

    try:
        verified = verify_start(
            client, start, checker_hash, comparator=comparator
        )
    except StartMismatch as error:
        # A genuine state mismatch makes this candidate inadmissible.
        # Do not attach successful replay evidence to a rejected record.
        clean = {
            key: value for key, value in start.items()
            if key != "replay_evidence"
        }
        return {
            "status": "rejected",
            "reason": "non_reproducible_state",
            "detail": str(error),
            "start": clean,
        }

    return {
        "status": "accepted",
        "verified_start": verified,
    }


def export_results(output, assessments, requested, signature):
    accepted = []
    rejected = []

    for record in assessments:
        if record["status"] == "accepted":
            accepted.append({
                **record["verified_start"],
                "_candidate_index": record["_candidate_index"],
            })
        else:
            rejected.append(record)

    for name, rows in (
        ("verified-starts.jsonl", accepted),
        ("rejected-starts.jsonl", rejected),
    ):
        destination = output / name
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        temporary.replace(destination)

    summary = {
        "complete": len(assessments) == requested,
        "requested_starts": requested,
        "assessed_starts": len(assessments),
        "verified_starts": len(accepted),
        "rejected_starts": len(rejected),
        "signature": signature,
        "meaning": (
            "complete means all candidates were assessed; "
            "it does not mean every candidate passed"
        ),
    }
    temporary = output / "summary.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(output / "summary.json")
    return summary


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
    raw = args.manifest.read_bytes()
    candidates = json.loads(raw)
    if not isinstance(candidates, list) or not candidates:
        parser.error("Candidate manifest must be a nonempty list")

    starts = [normalize_start(row, root) for row in candidates]
    checker_hash, source_files = source_fingerprint()
    signature = {
        "assessment_schema": 1,
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "normalized_starts_sha256": json_digest(starts),
        "checker_source_sha256": checker_hash,
        "trajectory_root": str(root),
        "simulator_python": str(
            Path(args.simulator_python).expanduser().resolve()
        ),
    }

    output = args.out.expanduser().resolve()
    journal = output / "assessments.jsonl"

    if args.resume:
        metadata = json.loads((output / "provenance.json").read_text())
        if metadata["signature"] != signature:
            parser.error("Resume source/config/trajectory mismatch")
        assessments = [
            json.loads(line)
            for line in journal.read_text().splitlines()
            if line.strip()
        ]
        if len(assessments) > len(starts):
            parser.error("Assessment journal exceeds candidate count")
        for index, record in enumerate(assessments):
            if (
                record["_candidate_index"] != index
                or record["candidate_sha256"] != json_digest(starts[index])
                or record["status"] not in ("accepted", "rejected")
            ):
                parser.error("Assessment journal does not match candidates")
    else:
        output.mkdir(parents=True, exist_ok=False)
        journal.touch()
        assessments = []
        (output / "provenance.json").write_text(json.dumps({
            "signature": signature,
            "source_files": source_files,
            "requested_starts": len(starts),
        }, indent=2) + "\n")

    # Derived exports can be rebuilt from the canonical assessment journal.
    export_results(output, assessments, len(starts), signature)

    try:
        with SimulatorClient(
            args.simulator_python,
            root,
            output / "simulator.log",
            x_display=args.x_display,
        ) as client:
            for index in range(len(assessments), len(starts)):
                try:
                    result = assess_one(
                        client, starts[index], checker_hash
                    )
                except Exception as error:
                    (output / "last-error.json").write_text(json.dumps({
                        "candidate_index": index,
                        "traj": starts[index]["traj"],
                        "exception": repr(error),
                        "treatment": (
                            "Unexpected error; stop and investigate. "
                            "Candidate has not been accepted or rejected."
                        ),
                    }, indent=2) + "\n")
                    raise

                result.update({
                    "_candidate_index": index,
                    "candidate_sha256": json_digest(starts[index]),
                })
                with journal.open("a") as handle:
                    handle.write(json.dumps(result) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())

                assessments.append(result)
                export_results(
                    output, assessments, len(starts), signature
                )
                print(
                    result["status"].upper(),
                    index, starts[index]["traj"],
                    flush=True,
                )
    finally:
        summary = export_results(
            output, assessments, len(starts), signature
        )

    print(
        "START ASSESSMENT COMPLETED: verified={} rejected={}".format(
            summary["verified_starts"], summary["rejected_starts"]
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
