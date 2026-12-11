import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpoint_retention import retention_plan, prune_checkpoints


class RetentionChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def checkpoint(self, number, complete=True):
        path = self.root / f"checkpoint-{number}"
        path.mkdir()
        if complete:
            for name in (
                "safety-state.pt", "trainer_state.json",
                "optimizer.pt", "scheduler.pt",
            ):
                (path / name).write_text("test fixture")
        return path

    def test_keeps_latest_three_numerically(self):
        for number in (1, 2, 9, 10, 20):
            self.checkpoint(number)
        self.assertEqual(
            [path.name for path in retention_plan(self.root, 3)],
            ["checkpoint-1", "checkpoint-2"],
        )

    def test_preserves_older_best(self):
        best = self.checkpoint(1)
        for number in (2, 3, 4):
            self.checkpoint(number)
        (self.root / "best-checkpoint.txt").write_text(str(best))
        self.assertEqual(retention_plan(self.root, 3), [])

    def test_incomplete_checkpoint_is_untouched(self):
        incomplete = self.checkpoint(1, complete=False)
        self.checkpoint(2)
        self.assertEqual(prune_checkpoints(self.root, 1), [])
        self.assertTrue(incomplete.exists())

    def test_external_best_pointer_is_rejected(self):
        (self.root / "best-checkpoint.txt").write_text(
            str(self.root.parent / "checkpoint-1")
        )
        with self.assertRaises(ValueError):
            retention_plan(self.root, 3)

    def test_missing_best_is_rejected(self):
        (self.root / "best-checkpoint.txt").write_text("checkpoint-99")
        with self.assertRaises(ValueError):
            retention_plan(self.root, 3)

    def test_pruning_removes_only_planned_checkpoints(self):
        old = self.checkpoint(1)
        newest = self.checkpoint(2)
        unrelated = self.root / "results"
        unrelated.mkdir()
        self.assertEqual(
            prune_checkpoints(self.root, 1), ["checkpoint-1"]
        )
        self.assertFalse(old.exists())
        self.assertTrue(newest.exists())
        self.assertTrue(unrelated.exists())

    def test_invalid_retention_count_is_rejected(self):
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                retention_plan(self.root, value)


if __name__ == "__main__":
    unittest.main()
