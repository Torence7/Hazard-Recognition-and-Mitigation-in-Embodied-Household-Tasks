"""Exercise verification/deletion failure paths without GPU or network."""

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import storage_policy as storage


class StorageChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.directory = self.run / "checkpoint-59"
        self.directory.mkdir()
        (self.directory / "weights").write_bytes(b"checkpoint weights")
        self.calls = []

    def runner(self, arguments, **kwargs):
        self.calls.append(arguments)
        return SimpleNamespace(returncode=0)

    def archive(self, runner=None):
        return storage.DriveArchive(self.run, remote="test:archive", runner=runner or self.runner, clock=lambda: 100)

    def environment(self):
        return patch.dict(os.environ, {"SA_ARCHIVE_STOP_AT_UNIX": "1000"})

    def test_quota_units(self):
        self.assertEqual(storage.parse_quota("Avail: 9.59 GiB, Files: 123"), 9.59 * 2**30)
        self.assertEqual(storage.parse_quota("Avail: 617.61 MiB, Files: 123"), 617.61 * 2**20)
        self.assertEqual(storage.parse_quota("Avail: 0 bytes, Files: 123"), 0)

    def test_invalid_quota_is_rejected(self):
        with self.assertRaises(RuntimeError):
            storage.parse_quota("filesystem has plenty of space")

    def test_failed_quota_measurement_stops(self):
        with patch.object(storage, "_quota_cache", None), patch.object(storage, "quota_available", side_effect=OSError("unavailable")):
            self.assertIn("failed", storage.quota_stop_reason())

    def test_low_quota_stops(self):
        with patch.object(storage, "_quota_cache", None), patch.object(storage, "quota_available", return_value=3 * 2**30):
            self.assertIsNotNone(storage.quota_stop_reason())

    def test_upload_then_download_verification_then_marker(self):
        with self.environment():
            receipt = self.archive().archive(self.directory, "checkpoints/checkpoint-59")
        self.assertEqual([row[1] for row in self.calls], ["copy", "check", "copyto"])
        self.assertIn("--download", self.calls[1])
        self.assertEqual(receipt["manifest"], storage.manifest(self.directory))
        self.assertTrue(self.directory.exists())

    def test_upload_failure_preserves_local_files_and_no_receipt(self):
        def fail(arguments, **kwargs):
            raise subprocess.CalledProcessError(1, arguments)
        with self.environment(), self.assertRaises(subprocess.CalledProcessError):
            self.archive(fail).archive(self.directory, "checkpoints/checkpoint-59")
        self.assertTrue(self.directory.exists())
        self.assertFalse((self.run / "archive-receipts/checkpoints--checkpoint-59.json").exists())

    def test_verification_failure_preserves_local_files_and_no_marker(self):
        def fail_check(arguments, **kwargs):
            self.calls.append(arguments)
            if arguments[1] == "check":
                raise subprocess.CalledProcessError(1, arguments)
        with self.environment(), self.assertRaises(subprocess.CalledProcessError):
            self.archive(fail_check).archive(self.directory, "checkpoints/checkpoint-59")
        self.assertTrue(self.directory.exists())
        self.assertEqual([row[1] for row in self.calls], ["copy", "check"])

    def test_change_during_upload_rejects_backup(self):
        def mutate(arguments, **kwargs):
            if arguments[1] == "check":
                (self.directory / "weights").write_bytes(b"changed")
        with self.environment(), self.assertRaises(RuntimeError):
            self.archive(mutate).archive(self.directory, "checkpoints/checkpoint-59")
        self.assertTrue(self.directory.exists())

    def test_deadline_prevents_starting_transfer(self):
        with patch.dict(os.environ, {"SA_ARCHIVE_STOP_AT_UNIX": "110"}), self.assertRaises(RuntimeError):
            self.archive().archive(self.directory, "checkpoints/checkpoint-59")
        self.assertEqual(self.calls, [])

    def test_repeat_unchanged_archive_skips_transfer(self):
        archive = self.archive()
        with self.environment():
            archive.archive(self.directory, "checkpoints/checkpoint-59")
            archive.archive(self.directory, "checkpoints/checkpoint-59")
        self.assertEqual(len(self.calls), 3)

    def test_only_verified_unchanged_checkpoint_can_be_removed(self):
        archive = self.archive()
        with self.environment():
            receipt = archive.archive(self.directory, "checkpoints/checkpoint-59")
        (self.directory / "weights").write_bytes(b"changed later")
        with self.assertRaises(RuntimeError):
            archive.remove_verified(self.directory, receipt)
        self.assertTrue(self.directory.exists())

    def test_directory_outside_run_cannot_be_deleted(self):
        with self.assertRaises(ValueError):
            self.archive().remove_verified(self.root, {})

    def test_symbolic_links_are_rejected(self):
        (self.directory / "link").symlink_to(self.directory / "weights")
        with self.assertRaises(ValueError):
            storage.manifest(self.directory)

    def test_nonsampled_group_creates_no_file(self):
        self.assertIsNone(storage.save_group_artifact([], self.run, 1, 1))
        self.assertFalse((self.run / "groups").exists())

    def test_uncommitted_validation_is_preserved_separately(self):
        for label in ("baseline", "update-40", "update-60"):
            directory = self.run / "validation" / label
            directory.mkdir(parents=True)
            (directory / "episode.json").write_text(label)
        storage.prepare_resume_validation(self.run, 59)
        self.assertTrue((self.run / "validation/update-40/episode.json").exists())
        self.assertFalse((self.run / "validation/update-60").exists())
        saved = list((self.run / "validation-superseded").glob("update-60-*/episode.json"))
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0].read_text(), "update-60")

    def test_migration_rejects_unrecorded_signature(self):
        old, new = {"source": "old"}, {"source": "new"}
        receipt = self.root / "migration.json"
        receipt.write_text(json.dumps({
            "old_signature": old, "new_signature": new,
            "resume_checkpoint": str(self.directory),
            "checkpoint_sha256": {"weights": storage.file_hash(self.directory / "weights")},
        }))
        with patch.dict(os.environ, {"SA_STORAGE_MIGRATION": str(receipt)}):
            storage.validate_resume_signature(old, new, self.directory, self.run)
            with self.assertRaises(ValueError):
                storage.validate_resume_signature(old, {"source": "unexpected"}, self.directory, self.run)
            (self.directory / "weights").write_bytes(b"different")
            with self.assertRaises(ValueError):
                storage.validate_resume_signature(old, new, self.directory, self.run)

    def test_marker_upload_failure_does_not_create_receipt(self):
        def fail_marker(arguments, **kwargs):
            if arguments[1] == "copyto":
                raise subprocess.CalledProcessError(1, arguments)
        with self.environment(), self.assertRaises(subprocess.CalledProcessError):
            self.archive(fail_marker).archive(self.directory, "checkpoints/checkpoint-59")
        self.assertTrue(self.directory.exists())
        self.assertFalse((self.run / "archive-receipts/checkpoints--checkpoint-59.json").exists())

    def test_archive_pipeline_preserves_latest_two_and_best(self):
        required = ("safety-state.pt", "trainer_state.json", "optimizer.pt", "scheduler.pt")
        for number in (0, 55, 58, 59, 60):
            directory = self.run / ("checkpoint-" + str(number))
            directory.mkdir(exist_ok=True)
            for name in required:
                (directory / name).write_text("saved " + str(number))
        (self.run / "best-checkpoint.txt").write_text(str(self.run / "checkpoint-0"))
        (self.run / "events.jsonl").write_text('{}\n')
        (self.run / "run-trl.json").write_text('{}\n')
        report = self.root / "report"
        (report / "source").mkdir(parents=True)
        (report / "source/code.py").write_text("# source")
        (report / "config.yaml").write_text("seed: 595")
        groups = self.run / "groups"
        groups.mkdir()
        (groups / "group-000010.pt").write_bytes(b"rollout")
        trainer = SimpleNamespace(
            args=SimpleNamespace(output_dir=str(self.run)),
            state=SimpleNamespace(global_step=60),
            run_signature={"source": "test-source"},
            control=SimpleNamespace(should_training_stop=False),
        )
        retention = types.ModuleType("checkpoint_retention")
        def plan(run, keep):
            self.assertEqual(keep, 2)
            return [Path(run) / "checkpoint-55", Path(run) / "checkpoint-58"]
        retention.retention_plan = plan
        with self.environment(), patch.dict(os.environ, {"SA_ARCHIVE_REPORT": str(report)}), patch.dict(sys.modules, {"checkpoint_retention": retention}):
            self.archive().after_save(trainer, self.run / "checkpoint-60")
        for number in (0, 59, 60):
            self.assertTrue((self.run / ("checkpoint-" + str(number))).exists())
        for number in (55, 58):
            self.assertFalse((self.run / ("checkpoint-" + str(number))).exists())
        self.assertFalse((groups / "group-000010.pt").exists())
        self.assertTrue((self.run / "archive-receipts/groups--group-000010.pt.json").exists())


if __name__ == "__main__":
    unittest.main()
