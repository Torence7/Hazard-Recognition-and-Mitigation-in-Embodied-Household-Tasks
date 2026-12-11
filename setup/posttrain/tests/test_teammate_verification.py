import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_experiment_policy as fixtures
from experiment_policy import validate_training_manifests
from teammate_verification import (
    REQUIRED_CHECKS, load_confirmation, validate_confirmed_start,
)


class TeammateChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = fixtures.config()
        self.training, self.validation, self.benchmark = fixtures.manifests()

        # Retain machine evidence for the intermediate start.
        for row in self.training + self.validation:
            if row["start_kind"] == "episode_beginning":
                row.pop("replay_evidence", None)

        hashes = {}
        episodes = {}
        for label, rows, filename in (
            ("train", self.training, "train_selected.json"),
            ("validation", self.validation, "validation_selected.json"),
        ):
            originals = [
                row for row in rows
                if row["start_kind"] == "episode_beginning"
            ]
            path = self.root / filename
            path.write_text(json.dumps(originals))
            hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
            episodes.update({
                row["traj"]: row["trajectory_sha256"]
                for row in originals
            })

        self.document = {
            "schema_version": 1,
            "verification_basis": "teammate_report_confirmed_by_user",
            "scope": "selected_original_episode_beginnings",
            "reported_checks_passed": sorted(REQUIRED_CHECKS),
            "manifest_sha256": hashes,
            "episode_trajectory_sha256": episodes,
        }
        self.write_confirmation()

    def write_confirmation(self):
        path = self.root / "teammate_confirmation.json"
        path.write_text(json.dumps(self.document))
        self.config["data"]["teammate_confirmation"] = {
            "enabled": True,
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    def test_confirmation_and_machine_prefix_can_coexist(self):
        report = validate_training_manifests(
            self.config, self.training, self.validation, self.benchmark
        )
        self.assertEqual(report["teammate_confirmed_starts"], 12)
        self.assertEqual(report["training_post_mitigation_starts"], 1)

    def test_missing_opt_in_is_rejected(self):
        del self.config["data"]["teammate_confirmation"]
        with self.assertRaises(ValueError):
            validate_training_manifests(
                self.config, self.training, self.validation, self.benchmark
            )

    def test_changed_confirmation_is_rejected(self):
        self.config["data"]["teammate_confirmation"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            load_confirmation(self.config)

    def test_changed_episode_list_is_rejected(self):
        with (self.root / "train_selected.json").open("a") as handle:
            handle.write(" ")
        with self.assertRaises(ValueError):
            load_confirmation(self.config)

    def test_changed_row_is_rejected(self):
        confirmation = load_confirmation(self.config)
        row = copy.deepcopy(self.training[0])
        row["trial_group"] = "different-trial"
        with self.assertRaises(ValueError):
            validate_confirmed_start(row, "train", confirmation)

    def test_prefix_cannot_use_original_start_confirmation(self):
        confirmation = load_confirmation(self.config)
        row = copy.deepcopy(self.training[0])
        row.update(start_kind="expert_prefix", prefix_length=1)
        with self.assertRaises(ValueError):
            validate_confirmed_start(row, "train", confirmation)

    def test_post_mitigation_requirement_is_preserved(self):
        with self.assertRaises(ValueError):
            validate_training_manifests(
                self.config,
                self.training[:-1],
                self.validation,
                self.benchmark,
            )

    def test_missing_reported_check_is_rejected(self):
        self.document["reported_checks_passed"] = []
        self.write_confirmation()
        with self.assertRaises(ValueError):
            load_confirmation(self.config)


if __name__ == "__main__":
    unittest.main()
