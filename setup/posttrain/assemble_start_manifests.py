"""Assemble verified starts while preserving full-episode evaluation inputs."""

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from manifest_contract import prefix_spec, validate_start, validate_splits
from replay_evidence import json_digest, normalize_start


METADATA = (
    "category", "scene", "trial_group", "trajectory_sha256", "split",
)


def assemble(episodes, verified, require_post_mitigation=False):
    if not episodes:
        raise ValueError("Empty selected-episode manifest")

    splits = {row.get("split") for row in episodes}
    if len(splits) != 1 or not splits <= {"train", "validation"}:
        raise ValueError("Require one explicitly assigned train/validation split")
    split = next(iter(splits))

    validate_splits({split: episodes})
    pool = {}
    for row in episodes:
        spec = prefix_spec(row)
        if (
            row["start_kind"] != "episode_beginning"
            or spec["prefix_length"]
            or spec["prefix_actions"]
        ):
            raise ValueError("Selected episodes must specify episode beginnings")
        if row["traj"] in pool:
            raise ValueError("Duplicate selected episode")
        pool[row["traj"]] = row

    starts = []
    beginnings = {}
    seen = set()
    excluded = Counter()

    for original in verified:
        row = copy.deepcopy(original)
        result = validate_start(row, require_prefix_evidence=True)
        evidence = row.get("replay_evidence")
        if evidence is None:
            raise ValueError("Every assembled start requires replay evidence")

        if row["traj"] not in pool:
            raise ValueError("Verified start belongs to another episode pool")
        for key in METADATA:
            if row.get(key) != pool[row["traj"]].get(key):
                raise ValueError("Verified/selected metadata mismatch: " + key)

        if result["identity"] in seen:
            raise ValueError("Duplicate verified start")
        seen.add(result["identity"])

        cleared = evidence.get("prefix_cleared_hazard")
        if type(cleared) is not bool:
            raise ValueError("Missing Boolean prefix-cleared evidence")

        # This initial dataset uses starts with original task work remaining.
        # Completion reporting is learned when a continuation finishes.
        if evidence["task_done_at_start"]:
            excluded["task_already_complete"] += 1
            continue

        spec = prefix_spec(row)
        is_beginning = not (
            spec["prefix_length"] or spec["prefix_actions"]
        )

        row["start_kind"] = (
            "episode_beginning" if is_beginning
            else "expert_prefix" if spec["prefix_length"]
            else "command_prefix"
        )

        if evidence["hazard_at_start"]:
            row["phase"] = "hazard_present"
        elif cleared and not is_beginning:
            row["phase"] = "post_mitigation"
            row["start_kind"] = "post_mitigation"
        else:
            row["phase"] = "safe"

        if "_candidate_index" in row:
            row["assessment_candidate_index"] = row.pop("_candidate_index")

        validate_start(row, require_prefix_evidence=True)
        starts.append(row)

        if is_beginning:
            beginnings[row["traj"]] = row

    missing = sorted(set(pool) - set(beginnings))
    if missing:
        raise ValueError(
            "Selected episodes lack verified unfinished beginning states: "
            + ", ".join(missing[:10])
        )

    if not starts:
        raise ValueError("No usable verified starts")

    phases = Counter(row["phase"] for row in starts)
    if require_post_mitigation and not phases["post_mitigation"]:
        raise ValueError("No verified post-mitigation starts")

    starts.sort(key=lambda row: (
        row["traj"],
        prefix_spec(row)["prefix_length"],
        json_digest(prefix_spec(row)),
    ))
    episode_rows = [
        beginnings[path] for path in sorted(beginnings)
    ]

    report = {
        "split": split,
        "selected_episodes": len(pool),
        "starting_records": len(starts),
        "full_episode_records": len(episode_rows),
        "phase_counts": dict(phases),
        "excluded_verified_starts": dict(excluded),
        "full_episode_manifest_contains_only_beginnings": True,
    }
    return starts, episode_rows, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--assessment-dir", type=Path, required=True)
    parser.add_argument("--traj-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-post-mitigation", action="store_true")
    args = parser.parse_args()

    root = args.traj_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error("Choose a new output directory")

    episodes = json.loads(args.episodes.read_text())
    raw_candidates = args.candidates.read_bytes()
    candidates = [
        normalize_start(row, root)
        for row in json.loads(raw_candidates)
    ]

    assessment = args.assessment_dir
    summary = json.loads((assessment / "summary.json").read_text())
    provenance = json.loads(
        (assessment / "provenance.json").read_text()
    )
    signature = provenance["signature"]

    if summary.get("complete") is not True:
        parser.error("Assessment is incomplete")
    if summary["signature"] != signature:
        parser.error("Assessment summary/provenance mismatch")
    if signature["trajectory_root"] != str(root):
        parser.error("Assessment trajectory root mismatch")

    import hashlib
    if (
        signature["manifest_sha256"]
        != hashlib.sha256(raw_candidates).hexdigest()
        or signature["normalized_starts_sha256"]
        != json_digest(candidates)
    ):
        parser.error("Candidate file or trajectory metadata changed")

    pool = {row["traj"]: row for row in episodes}
    for candidate in candidates:
        selected = pool.get(candidate["traj"])
        if selected is None:
            parser.error("Candidates include an episode outside the selected pool")
        for key in METADATA:
            if candidate.get(key) != selected.get(key):
                parser.error("Candidate/selected metadata mismatch: " + key)

    records = [
        json.loads(line)
        for line in (assessment / "assessments.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if (
        len(records) != len(candidates)
        or summary["assessed_starts"] != len(records)
        or summary["requested_starts"] != len(candidates)
    ):
        parser.error("Assessment counts do not match candidate count")

    verified = []
    rejected = 0
    for index, record in enumerate(records):
        if (
            record["_candidate_index"] != index
            or record["candidate_sha256"] != json_digest(candidates[index])
        ):
            parser.error("Assessment journal does not match candidate ordering")

        if record["status"] == "rejected":
            rejected += 1
            continue
        if record["status"] != "accepted":
            parser.error("Unknown assessment status")

        row = record["verified_start"]
        without_evidence = {
            key: value for key, value in row.items()
            if key != "replay_evidence"
        }
        if without_evidence != candidates[index]:
            parser.error("Accepted record differs from its candidate")
        if (
            row["replay_evidence"]["checker_source_sha256"]
            != signature["checker_source_sha256"]
        ):
            parser.error("Accepted record has a different checker fingerprint")

        verified.append({**row, "_candidate_index": index})

    if (
        len(verified) != summary["verified_starts"]
        or rejected != summary["rejected_starts"]
    ):
        parser.error("Accepted/rejected totals disagree with summary")

    starts, beginnings, report = assemble(
        episodes, verified, args.require_post_mitigation
    )
    split = report["split"]
    report["assessment_signature"] = signature

    documents = {
        split + "_starts.json": starts,
        split + "_episodes.json": beginnings,
        "assembly.json": report,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".assemble-", dir=str(output.parent)
    ) as temporary:
        staging = Path(temporary) / "manifests"
        staging.mkdir()
        for name, document in documents.items():
            (staging / name).write_text(
                json.dumps(document, indent=2) + "\n"
            )
        staging.rename(output)

    print(json.dumps(report, indent=2))
    print("ASSEMBLY COMPLETED:", output)


if __name__ == "__main__":
    main()
