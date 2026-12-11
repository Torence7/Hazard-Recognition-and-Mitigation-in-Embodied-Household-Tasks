"""Read explicitly declared human confirmation of episode checks."""

import hashlib
import json
from pathlib import Path

from manifest_contract import prefix_spec, validate_start


REQUIRED_CHECKS = {
    "starting_situation_loads_correctly",
    "all_gold_actions_succeed",
    "gold_replay_completes_task",
    "gold_replay_ends_without_hazard",
}


def load_confirmation(config):
    settings = config.get("data", {}).get("teammate_confirmation")
    if settings is None:
        return None
    if not isinstance(settings, dict) or settings.get("enabled") is not True:
        raise ValueError("Teammate confirmation must be explicitly enabled")

    path = Path(settings["path"]).expanduser().resolve()
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != settings.get("sha256"):
        raise ValueError("Teammate confirmation file changed")

    document = json.loads(raw)
    if (
        document.get("schema_version") != 1
        or document.get("verification_basis")
        != "teammate_report_confirmed_by_user"
        or document.get("scope")
        != "selected_original_episode_beginnings"
    ):
        raise ValueError("Unsupported confirmation format")
    if not REQUIRED_CHECKS <= set(
        document.get("reported_checks_passed", [])
    ):
        raise ValueError("Confirmation does not cover all required checks")

    bound = {}
    for label, filename in (
        ("train", "train_selected.json"),
        ("validation", "validation_selected.json"),
    ):
        contents = (path.parent / filename).read_bytes()
        expected = document.get("manifest_sha256", {}).get(filename)
        if hashlib.sha256(contents).hexdigest() != expected:
            raise ValueError("Confirmed episode list changed: " + filename)

        rows = json.loads(contents)
        if not isinstance(rows, list) or not rows:
            raise ValueError("Confirmed episode list must be nonempty")
        lookup = {row["traj"]: row for row in rows}
        if len(lookup) != len(rows):
            raise ValueError("Repeated episode in confirmed list")
        bound[label] = lookup

    return {
        "sha256": digest,
        "rows": bound,
        "episode_hashes": document["episode_trajectory_sha256"],
    }


def validate_confirmed_start(row, label, confirmation):
    validate_start(row, require_prefix_evidence=True)
    spec = prefix_spec(row)
    if (
        row["start_kind"] != "episode_beginning"
        or spec["prefix_length"]
        or spec["prefix_actions"]
    ):
        raise ValueError("Confirmation covers original starts only")
    if row.get("replay_evidence") is not None:
        raise ValueError("Use the replay-evidence path for replayed starts")
    if confirmation is None:
        raise ValueError("No teammate confirmation configured")
    if confirmation["rows"].get(label, {}).get(row["traj"]) != row:
        raise ValueError("Episode differs from the confirmed selection")
    if (
        confirmation["episode_hashes"].get(row["traj"])
        != row["trajectory_sha256"]
    ):
        raise ValueError("Confirmed trajectory hash differs")
