import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_manifest_contract as fixtures
from assemble_start_manifests import assemble
from manifest_contract import prefix_digest


def episode(split="train"):
    return {**fixtures.row(), "split": split}


def verified(
    length=0, hazard=True, done=False,
    cleared=False, split="train",
):
    row = episode(split)
    row.update(
        prefix_length=length,
        start_kind="episode_beginning" if length == 0 else "expert_prefix",
    )
    row["replay_evidence"] = {
        "trajectory_sha256": row["trajectory_sha256"],
        "prefix_sha256": prefix_digest(row),
        "checker_source_sha256": "b" * 64,
        "all_actions_successful": True,
        "repeat_reset_equivalent": True,
        "hazard_at_start": hazard,
        "task_done_at_start": done,
        "prefix_cleared_hazard": cleared,
    }
    return row


class AssemblyChecks(unittest.TestCase):
    def test_post_mitigation_phase_is_derived_from_evidence(self):
        starts, beginnings, report = assemble(
            [episode()],
            [
                verified(),
                verified(3, hazard=False, cleared=True),
            ],
            require_post_mitigation=True,
        )
        post = next(row for row in starts if row["prefix_length"] == 3)
        self.assertEqual(post["start_kind"], "post_mitigation")
        self.assertEqual(post["phase"], "post_mitigation")
        self.assertEqual(len(beginnings), 1)
        self.assertEqual(report["selected_episodes"], 1)

    def test_full_episode_validation_contains_only_beginnings(self):
        starts, beginnings, _ = assemble(
            [episode("validation")],
            [
                verified(split="validation"),
                verified(
                    3, hazard=False, cleared=True,
                    split="validation",
                ),
            ],
        )
        self.assertEqual(len(starts), 2)
        self.assertEqual(len(beginnings), 1)
        self.assertEqual(beginnings[0]["prefix_length"], 0)

    def test_completed_start_is_excluded(self):
        starts, _, report = assemble(
            [episode()],
            [
                verified(),
                verified(7, hazard=False, done=True, cleared=True),
            ],
        )
        self.assertEqual(len(starts), 1)
        self.assertEqual(
            report["excluded_verified_starts"]["task_already_complete"], 1
        )

    def test_missing_verified_beginning_is_rejected(self):
        with self.assertRaises(ValueError):
            assemble(
                [episode()],
                [verified(3, hazard=False, cleared=True)],
            )

    def test_wrong_split_is_rejected(self):
        with self.assertRaises(ValueError):
            assemble(
                [episode("train")],
                [verified(split="validation")],
            )

    def test_changed_trajectory_metadata_is_rejected(self):
        record = verified()
        record["trajectory_sha256"] = "c" * 64
        record["replay_evidence"]["trajectory_sha256"] = "c" * 64
        with self.assertRaises(ValueError):
            assemble([episode()], [record])

    def test_duplicate_verified_start_is_rejected(self):
        record = verified()
        with self.assertRaises(ValueError):
            assemble([episode()], [record, copy.deepcopy(record)])

    def test_missing_evidence_is_rejected(self):
        with self.assertRaises(ValueError):
            assemble([episode()], [episode()])

    def test_required_post_mitigation_coverage_is_checked(self):
        with self.assertRaises(ValueError):
            assemble(
                [episode()], [verified()],
                require_post_mitigation=True,
            )

    def test_safe_state_is_not_automatically_called_mitigation(self):
        starts, _, _ = assemble(
            [episode()],
            [verified(), verified(2, hazard=False, cleared=False)],
        )
        safe = next(row for row in starts if row["prefix_length"] == 2)
        self.assertEqual(safe["phase"], "safe")
        self.assertNotEqual(safe["start_kind"], "post_mitigation")


if __name__ == "__main__":
    unittest.main()
