"""Durability, resumed counters, and group aggregation tests."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_recording import EventJournal, group_summary


class Tokens:
    def __init__(self, count):
        self.count = count

    def numel(self):
        return self.count


def candidate(reward, calls=1, tokens=2, chars=4):
    return {
        "start_key": "same",
        "reward": {
            "total": reward,
            "components": {"progress": reward},
        },
        "calls": [{
            "completion_ids": Tokens(tokens),
            "text": "x" * chars,
            "generation_end": "eos",
            "parsed": {"errors": [], "verb": "GoTo"},
            "before": {
                "oracle": {
                    "scores": {"hazard": True, "task_done": False}
                }
            },
            "after": {
                "oracle": {
                    "scores": {"hazard": False, "task_done": False}
                }
            },
        } for _ in range(calls)],
    }


class RecordingChecks(unittest.TestCase):
    def test_response_weighting_is_per_call_not_per_candidate(self):
        result = group_summary([
            candidate(1, calls=1, chars=10),
            candidate(-1, calls=3, chars=2),
        ])
        self.assertEqual(result["responses"], 4)
        self.assertEqual(result["mean_response_chars"], 4)
        self.assertEqual(result["generated_tokens"], 8)
        self.assertEqual(result["reward_std"], 1)
        self.assertIsNone(result["recognition_accuracy"])

    def test_equal_groups_include_skipped_work_and_survive_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            log = EventJournal(path)
            log.record_group(
                group_summary([candidate(1), candidate(1)]), 0
            )
            state = log.state_dict()
            log = EventJournal.restore(path, state)
            record = log.record_group(
                group_summary([candidate(1), candidate(-1)]), 0
            )
            self.assertEqual(record["frac_groups_all_same"], .5)
            self.assertEqual(record["collected_group"], 2)
            self.assertEqual(record["cumulative_generated_tokens"], 8)

    def test_resume_archives_tail_without_duplicate_active_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            log = EventJournal(path)
            log.write("update", 1, loss=.1)
            state = log.state_dict()
            log.write("update", 2, loss=.2)

            log = EventJournal.restore(path, state)
            log.write("update", 2, loss=.3)

            rows = [
                json.loads(line) for line in path.read_text().splitlines()
            ]
            self.assertEqual([row["loss"] for row in rows], [.1, .3])
            self.assertEqual(
                len(list(path.parent.glob("*superseded*"))), 1
            )

    def test_nonfinite_value_is_not_written(self):
        with tempfile.TemporaryDirectory() as directory:
            log = EventJournal(Path(directory) / "events.jsonl")
            with self.assertRaises(ValueError):
                log.write("update", 1, loss=float("nan"))
            self.assertEqual(log.path.stat().st_size, 0)

    def test_existing_log_requires_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            log = EventJournal(path)
            log.write("update", 1)
            with self.assertRaises(ValueError):
                EventJournal(path)

    def test_partial_record_offset_is_rejected_without_modification(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            log = EventJournal(path)
            log.write("update", 1)
            before = path.read_bytes()
            state = log.state_dict()
            state["byte_offset"] -= 1

            with self.assertRaises(ValueError):
                EventJournal.restore(path, state)
            self.assertEqual(path.read_bytes(), before)

    def test_modified_prefix_is_rejected_without_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            log = EventJournal(path)
            log.write("update", 1, loss=.1)
            state = log.state_dict()
            changed = path.read_bytes().replace(b"0.1", b"0.9")
            path.write_bytes(changed)

            with self.assertRaises(ValueError):
                EventJournal.restore(path, state)
            self.assertEqual(path.read_bytes(), changed)


if __name__ == "__main__":
    unittest.main()
