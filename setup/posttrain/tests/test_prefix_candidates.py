import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_manifest_contract as fixtures
from prefix_candidates import make_candidates


def trajectory(names):
    return {
        "plan": {
            "low_actions": [
                {"api_action": {"action": name}}
                for name in names
            ]
        }
    }


def example():
    return trajectory([
        "TeleportFull",
        "PickupObject",
        "CloseObject",
        "TeleportFull",
        "OpenObject",
        "PutObject",
        "CloseObject",
    ])


class PrefixCandidateChecks(unittest.TestCase):
    def test_expected_interaction_prefixes_are_proposed(self):
        rows = make_candidates(fixtures.row(), example())
        self.assertEqual(
            [row["prefix_length"] for row in rows],
            [0, 2, 3, 5, 6],
        )
        self.assertEqual(
            rows[0]["start_kind"], "episode_beginning"
        )

    def test_completed_gold_endpoint_is_excluded(self):
        rows = make_candidates(fixtures.row(), example())
        self.assertNotIn(
            7, [row["prefix_length"] for row in rows]
        )

    def test_prefix_three_is_available_in_small_example(self):
        rows = make_candidates(fixtures.row(), example())
        self.assertTrue(any(
            row["prefix_length"] == 3 for row in rows
        ))

    def test_sampling_is_reproducible_and_bounded(self):
        plan = trajectory(["OpenObject"] * 30)
        first = make_candidates(
            fixtures.row(), plan, max_starts=4, seed=595
        )
        second = make_candidates(
            fixtures.row(), plan, max_starts=4, seed=595
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertEqual(first[0]["prefix_length"], 0)

    def test_zero_budget_is_rejected(self):
        with self.assertRaises(ValueError):
            make_candidates(
                fixtures.row(), example(), max_starts=0
            )

    def test_existing_prefix_cannot_be_used_as_episode_beginning(self):
        record = fixtures.row()
        record.update(
            start_kind="expert_prefix", prefix_length=2
        )
        with self.assertRaises(ValueError):
            make_candidates(record, example())

    def test_old_evidence_and_invented_histories_are_not_carried(self):
        record = fixtures.row()
        record["replay_evidence"] = {"old": True}
        rows = make_candidates(record, example())
        for row in rows:
            self.assertNotIn("replay_evidence", row)
            self.assertEqual(row["initial_history"], [])
            self.assertEqual(row["prefix_actions"], [])


if __name__ == "__main__":
    unittest.main()
