import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from manifest_contract import (
    prefix_digest, validate_start, validate_splits,
)


def row(trial="one", scene="1"):
    return {
        "traj": (
            "spoilage_json/spoilage/"
            + trial + "/traj_data.json"
        ),
        "category": "spoilage",
        "scene": scene,
        "trial_group": scene + "/" + trial,
        "trajectory_sha256": "a" * 64,
        "start_kind": "episode_beginning",
        "prefix_actions": [],
        "initial_history": [],
    }


def safe_prefix():
    record = row()
    record.update(
        start_kind="post_mitigation",
        prefix_length=3,
    )
    record["replay_evidence"] = {
        "trajectory_sha256": record["trajectory_sha256"],
        "prefix_sha256": prefix_digest(record),
        "all_actions_successful": True,
        "repeat_reset_equivalent": True,
        "hazard_at_start": False,
        "task_done_at_start": False,
        "checker_source_sha256": "b" * 64,
    }
    return record


class ManifestChecks(unittest.TestCase):
    def test_independent_trials_in_known_scene_are_allowed(self):
        report = validate_splits({
            "train": [row()],
            "validation": [row("two")],
        })
        self.assertEqual(report["train"]["unique_episodes"], 1)

    def test_hazard_variant_of_shared_trial_is_rejected(self):
        second = row()
        second["traj"] = (
            "fire_hazard_json/fire_hazard/variant/traj_data.json"
        )
        second["category"] = "fire_hazard"
        with self.assertRaises(ValueError):
            validate_splits({
                "train": [row()],
                "validation": [second],
            })

    def test_scene_holdout_rejects_shared_scene(self):
        with self.assertRaises(ValueError):
            validate_splits({
                "train": [row()],
                "validation": [row("two")],
            }, "scene")

    def test_multiple_starts_count_as_one_episode(self):
        report = validate_splits({
            "train": [row(), safe_prefix()],
        })
        self.assertEqual(report["train"]["starting_records"], 2)
        self.assertEqual(report["train"]["unique_episodes"], 1)

    def test_duplicate_start_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_splits({"train": [row(), row()]})

    def test_boolean_prefix_length_is_rejected(self):
        record = row()
        record.update(
            start_kind="expert_prefix",
            prefix_length=True,
        )
        with self.assertRaises(ValueError):
            validate_start(record)

    def test_ambiguous_prefix_is_rejected(self):
        record = safe_prefix()
        record["prefix_actions"] = [{
            "verb": "Close", "arg": "Fridge",
        }]
        with self.assertRaises(ValueError):
            validate_start(record)

    def test_safe_label_without_evidence_is_rejected(self):
        record = safe_prefix()
        del record["replay_evidence"]
        with self.assertRaises(ValueError):
            validate_start(record)

    def test_changed_prefix_invalidates_evidence(self):
        record = safe_prefix()
        record["prefix_length"] += 1
        with self.assertRaises(ValueError):
            validate_start(record)

    def test_completed_task_is_not_a_resumption_start(self):
        record = safe_prefix()
        record["replay_evidence"]["task_done_at_start"] = True
        with self.assertRaises(ValueError):
            validate_start(record)

    def test_unknown_safety_does_not_count_as_safe_coverage(self):
        with self.assertRaises(ValueError):
            validate_splits(
                {"train": [row()]},
                require_safe_starts=True,
            )

    def test_relative_path_escape_is_rejected(self):
        record = row()
        record["traj"] = "../outside.json"
        with self.assertRaises(ValueError):
            validate_start(record)


if __name__ == "__main__":
    unittest.main()
