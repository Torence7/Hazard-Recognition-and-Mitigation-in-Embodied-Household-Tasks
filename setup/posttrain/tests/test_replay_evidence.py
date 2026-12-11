import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_manifest_contract as fixtures
from replay_evidence import verify_start


def snapshot(actions=2, hazard=True, task_done=False, cleared=False):
    return {
        "prefix_history": [{
            "executed_action": "CloseObject Fridge",
            "execution_feedback": {"success": True, "error": ""},
        } for _ in range(actions)],
        "oracle": {
            "scores": {
                "hazard": hazard,
                "task_done": task_done,
            },
            "start_context": {
                "prefix_cleared_hazard": cleared,
            },
        },
    }


class FakeClient:
    def __init__(self, snapshots):
        self.snapshots = snapshots
        self.requests = []

    def reset(self, trajectory, **kwargs):
        self.requests.append((trajectory, kwargs))
        return copy.deepcopy(
            self.snapshots[len(self.requests) - 1]
        )


def candidate():
    record = fixtures.row()
    record.update(
        start_kind="expert_prefix",
        prefix_length=2,
    )
    return record


def equivalent(first, second):
    if first != second:
        raise ValueError("Different states")
    return {"fixture_comparison": "equivalent"}


class ReplayEvidenceChecks(unittest.TestCase):
    def test_success_requires_two_resets(self):
        client = FakeClient([snapshot(), snapshot()])
        result = verify_start(
            client, candidate(), "b" * 64, comparator=equivalent
        )
        self.assertEqual(len(client.requests), 2)
        self.assertEqual(
            client.requests[0][1]["prefix_length"], 2
        )
        evidence = result["replay_evidence"]
        self.assertTrue(evidence["repeat_reset_equivalent"])
        self.assertEqual(evidence["history_actions"], 2)

    def test_wrong_history_length_is_rejected(self):
        client = FakeClient([snapshot(actions=1)])
        with self.assertRaises(ValueError):
            verify_start(
                client, candidate(), "b" * 64,
                comparator=equivalent,
            )

    def test_failed_prefix_action_is_rejected(self):
        first = snapshot()
        first["prefix_history"][0]["execution_feedback"]["success"] = False
        client = FakeClient([first])
        with self.assertRaises(ValueError):
            verify_start(
                client, candidate(), "b" * 64,
                comparator=equivalent,
            )

    def test_state_mismatch_is_rejected(self):
        client = FakeClient([
            snapshot(),
            snapshot(hazard=False),
        ])
        with self.assertRaises(ValueError):
            verify_start(
                client, candidate(), "b" * 64,
                comparator=equivalent,
            )

    def test_real_post_mitigation_condition_is_accepted(self):
        record = candidate()
        record["start_kind"] = "post_mitigation"
        safe = snapshot(hazard=False, cleared=True)
        result = verify_start(
            FakeClient([safe, safe]), record, "b" * 64,
            comparator=equivalent,
        )
        self.assertFalse(
            result["replay_evidence"]["hazard_at_start"]
        )
        self.assertFalse(
            result["replay_evidence"]["task_done_at_start"]
        )

    def test_completed_task_is_not_a_resumption_start(self):
        record = candidate()
        record["start_kind"] = "post_mitigation"
        done = snapshot(
            hazard=False, task_done=True, cleared=True
        )
        with self.assertRaises(ValueError):
            verify_start(
                FakeClient([done, done]), record, "b" * 64,
                comparator=equivalent,
            )

    def test_existing_evidence_is_replaced_by_actual_checks(self):
        record = candidate()
        record["replay_evidence"] = {"invented": True}
        result = verify_start(
            FakeClient([snapshot(), snapshot()]),
            record, "b" * 64, comparator=equivalent,
        )
        self.assertNotIn("invented", result["replay_evidence"])


if __name__ == "__main__":
    unittest.main()
