import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validation_store import ValidationStore


class ValidationStoreChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "validation"
        self.binding = {
            "model": "weights-sha",
            "config": "config-sha",
            "manifest": "manifest-sha",
            "source": "source-sha",
        }

    def store(self):
        return ValidationStore(self.root, self.binding, 2)

    def test_completed_episode_survives_reopen(self):
        store = self.store()
        store.complete(0, {"task_done": True})
        self.assertEqual(
            self.store().load(0), {"task_done": True}
        )

    def test_changed_binding_is_rejected(self):
        self.store()
        for field in self.binding:
            changed = dict(self.binding, **{field: "different"})
            with self.assertRaises(ValueError):
                ValidationStore(self.root, changed, 2)

    def test_changed_episode_count_is_rejected(self):
        self.store()
        with self.assertRaises(ValueError):
            ValidationStore(self.root, self.binding, 3)

    def test_partial_attempt_is_not_completed(self):
        store = self.store()
        attempt = store.new_attempt(0)
        (attempt / "steps.jsonl").write_text("partial diagnostic")
        restored = self.store()
        self.assertIsNone(restored.load(0))
        self.assertNotEqual(restored.new_attempt(0), attempt)

    def test_completed_episode_cannot_be_overwritten(self):
        store = self.store()
        store.complete(0, {"task_done": False})
        with self.assertRaises(ValueError):
            store.complete(0, {"task_done": True})

    def test_invalid_indices_are_rejected(self):
        store = self.store()
        for index in (-1, 2, True):
            with self.assertRaises(ValueError):
                store.load(index)

    def test_unbound_existing_directory_is_rejected(self):
        self.root.mkdir()
        with self.assertRaises(ValueError):
            self.store()

    def test_nonfinite_summary_is_not_committed(self):
        store = self.store()
        with self.assertRaises(ValueError):
            store.complete(0, {"score": float("nan")})
        self.assertIsNone(store.load(0))


if __name__ == "__main__":
    unittest.main()
