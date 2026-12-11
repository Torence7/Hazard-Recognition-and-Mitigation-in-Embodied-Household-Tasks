import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_replay_evidence as fixtures
from assess_starts import assess_one, export_results
from start_state import StartMismatch


class AssessmentChecks(unittest.TestCase):
    def test_reproducible_start_is_accepted(self):
        client = fixtures.FakeClient([
            fixtures.snapshot(), fixtures.snapshot(),
        ])
        result = assess_one(
            client, fixtures.candidate(), "b" * 64,
            comparator=fixtures.equivalent,
        )
        self.assertEqual(result["status"], "accepted")
        self.assertTrue(
            result["verified_start"]["replay_evidence"]
            ["repeat_reset_equivalent"]
        )

    def test_state_mismatch_is_rejected_without_success_evidence(self):
        def mismatch(first, second):
            raise StartMismatch("Temperature differs")

        record = fixtures.candidate()
        record["replay_evidence"] = {"invented": True}
        client = fixtures.FakeClient([
            fixtures.snapshot(), fixtures.snapshot(),
        ])
        result = assess_one(
            client, record, "b" * 64,
            comparator=mismatch,
        )
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "non_reproducible_state")
        self.assertNotIn("replay_evidence", result["start"])
        self.assertNotIn("verified_start", result)

    def test_unexpected_error_is_not_disguised_as_rejection(self):
        def broken(first, second):
            raise RuntimeError("Unexpected checker failure")

        client = fixtures.FakeClient([
            fixtures.snapshot(), fixtures.snapshot(),
        ])
        with self.assertRaises(RuntimeError):
            assess_one(
                client, fixtures.candidate(), "b" * 64,
                comparator=broken,
            )

    def test_exports_keep_accepted_and_rejected_records_separate(self):
        client = fixtures.FakeClient([
            fixtures.snapshot(), fixtures.snapshot(),
        ])
        accepted = assess_one(
            client, fixtures.candidate(), "b" * 64,
            comparator=fixtures.equivalent,
        )
        accepted["_candidate_index"] = 0
        rejected = {
            "_candidate_index": 1,
            "status": "rejected",
            "reason": "non_reproducible_state",
            "start": fixtures.candidate(),
        }

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            summary = export_results(
                output, [accepted, rejected], 2, {"fixture": True}
            )
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["verified_starts"], 1)
            self.assertEqual(summary["rejected_starts"], 1)

            verified = [
                json.loads(line)
                for line in (
                    output / "verified-starts.jsonl"
                ).read_text().splitlines()
            ]
            self.assertEqual(len(verified), 1)
            self.assertIn("replay_evidence", verified[0])


if __name__ == "__main__":
    unittest.main()
