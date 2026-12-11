"""Quota-aware stopping and verified Drive archives; no learning calculations."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


POLICY = {
    "version": 1,
    "checkpoint_every_updates": 5,
    "keep_latest": 2,
    "detailed_group_every": 10,
    "minimum_home_free_gib": 4,
    "remote_base": os.environ.get("SA_ARCHIVE_REMOTE", "drive:training-archives/automatic"),
    "per_command_timeout_seconds": 480,
    "verification": "download_and_compare",
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def parse_quota(text):
    match = re.search(r"Avail:\s*([\d.,]+)\s*(bytes|[KMGT]iB)\b", text)
    if not match:
        raise RuntimeError("Could not parse home-quota available bytes")
    power = {"bytes": 0, "KiB": 1, "MiB": 2, "GiB": 3, "TiB": 4}
    return float(match[1].replace(",", "")) * 1024 ** power[match[2]]


def quota_available():
    result = subprocess.run(
        ["home-quota", "-u", os.environ["USER"]],
        text=True, capture_output=True, timeout=15, check=True,
    )
    return parse_quota(result.stdout)


_quota_cache = None


def quota_stop_reason():
    """Fail closed when quota cannot be measured; reserve space for a save."""
    global _quota_cache
    now = time.monotonic()
    if _quota_cache is None or now - _quota_cache[0] >= 30:
        try:
            available = quota_available()
            reason = (
                "home_quota_below_4_GiB"
                if available < POLICY["minimum_home_free_gib"] * 2**30
                else None
            )
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            reason = "home_quota_check_failed: " + str(error)
        _quota_cache = (now, reason)
        if reason:
            print("STORAGE STOP: " + reason, flush=True)
    return _quota_cache[1]


def configure_storage(config):
    config["checkpoint"]["every_optimizer_updates"] = POLICY["checkpoint_every_updates"]
    config["checkpoint"]["keep_latest"] = POLICY["keep_latest"]
    config["storage"] = dict(POLICY)


def validate_resume_signature(previous, current, checkpoint, output):
    """Permit only the exact, recorded migration, never a generic mismatch."""
    if previous == current:
        return
    receipt_path = os.environ.get("SA_STORAGE_MIGRATION")
    if not receipt_path:
        raise ValueError("Storage migration receipt is required")
    receipt = json.loads(Path(receipt_path).read_text())
    if receipt["old_signature"] != previous or receipt["new_signature"] != current:
        raise ValueError("Signature differs from the audited storage migration")
    checkpoint = Path(checkpoint).resolve()
    if str(checkpoint) != receipt["resume_checkpoint"]:
        raise ValueError("Storage migration is restricted to its recorded checkpoint")
    if checkpoint.parent != Path(output).resolve():
        raise ValueError("Storage migration output changed")
    for name, expected in receipt["checkpoint_sha256"].items():
        if file_hash(checkpoint / name) != expected:
            raise ValueError("Recovery file changed: " + name)


def prepare_resume_validation(output, update):
    """Preserve, but do not reuse, validation from uncommitted later updates."""
    output = Path(output)
    validation = output / "validation"
    if not validation.is_dir():
        return
    for path in sorted(validation.iterdir()):
        match = re.fullmatch(r"update-(\d+)", path.name)
        if match and int(match[1]) > update:
            if path.is_symlink():
                raise ValueError("Symbolic link in validation cache")
            destination = output / "validation-superseded" / (
                path.name + "-" + str(time.time_ns())
            )
            destination.parent.mkdir(exist_ok=True)
            path.rename(destination)
            print("Preserved uncommitted validation separately: " + str(destination), flush=True)


def save_group_artifact(group, output_dir, cursor, group_number):
    if group_number % POLICY["detailed_group_every"]:
        return None
    import torch

    directory = Path(output_dir) / "groups"
    directory.mkdir(exist_ok=True)
    path = directory / "group-{:06d}.pt".format(cursor)
    suffix = 0
    while path.exists():
        suffix += 1
        path = directory / "group-{:06d}-attempt{}.pt".format(cursor, suffix)
    temporary = path.with_suffix(".tmp")
    torch.save(group, temporary)
    temporary.replace(path)
    return path


def manifest(directory):
    result = {}
    for path in sorted(Path(directory).rglob("*")):
        if path.is_symlink():
            raise ValueError("Refusing archive containing a symbolic link: " + str(path))
        if path.is_file():
            result[path.relative_to(directory).as_posix()] = {
                "size": path.stat().st_size, "sha256": file_hash(path),
            }
    if not result:
        raise ValueError("Refusing empty archive")
    return result


class DriveArchive:
    def __init__(self, run, remote=None, runner=subprocess.run, clock=time.time):
        self.run = Path(run).resolve()
        self.remote = remote or (
            POLICY["remote_base"] + "/" + self.run.parent.name
        )
        self.runner = runner
        self.clock = clock
        self.rclone = str(Path.home() / ".local/bin/rclone")
        self.receipts = self.run / "archive-receipts"

    def command(self, *arguments):
        deadline = os.environ.get("SA_ARCHIVE_STOP_AT_UNIX")
        if deadline is None:
            raise RuntimeError("Missing archive deadline; refusing unbounded transfers")
        remaining = float(deadline) - self.clock()
        if remaining < 30:
            raise RuntimeError("Archive deadline is near; preserving local files")
        timeout = min(POLICY["per_command_timeout_seconds"], remaining - 10)
        started = self.clock()
        self.runner(
            [self.rclone, *map(str, arguments), "--contimeout", "30s",
             "--timeout", "60s", "--retries", "2"],
            check=True, timeout=timeout,
        )
        print("DRIVE {}: {:.1f} seconds".format(arguments[0], self.clock() - started), flush=True)

    def archive(self, directory, logical_name):
        directory = Path(directory)
        before = manifest(directory)
        identifier = digest(before)
        receipt_path = self.receipts / (logical_name.replace("/", "--") + ".json")
        destination = self.remote + "/" + logical_name + "/" + identifier
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt.get("manifest") == before and receipt.get("destination") == destination:
                return receipt

        self.command("copy", directory, destination, "--transfers", "2", "--checkers", "2")
        self.command("check", directory, destination, "--download", "--checkers", "2")
        if manifest(directory) != before:
            raise RuntimeError("Files changed during upload; local copy retained")
        receipt = {
            "local_directory": str(directory.resolve()),
            "destination": destination, "manifest": before,
            "verified_unix": self.clock(), "verification": POLICY["verification"],
        }
        # Remote completion marker is outside the directory being compared.
        with tempfile.TemporaryDirectory() as temporary:
            marker = Path(temporary) / "receipt.json"
            atomic_json(marker, receipt)
            marker_dest = self.remote + "/_verified/" + identifier + ".json"
            self.command("copyto", marker, marker_dest)
        atomic_json(receipt_path, receipt)
        print("DRIVE VERIFIED: " + destination, flush=True)
        return receipt

    def remove_verified(self, directory, receipt):
        directory = Path(directory)
        if directory.resolve().parent != self.run:
            raise ValueError("Refusing deletion outside this run")
        if not re.fullmatch(r"checkpoint-\d+", directory.name):
            raise ValueError("Only eligible checkpoint directories can be removed")
        if manifest(directory) != receipt["manifest"]:
            raise RuntimeError("Checkpoint changed after verification")
        shutil.rmtree(directory)
        print("Removed verified local checkpoint: " + directory.name, flush=True)

    def after_save(self, trainer, checkpoint):
        """Called only after the project checkpoint marker has been written."""
        from checkpoint_retention import retention_plan

        try:
            # Upload small reproducibility records from a stable local snapshot.
            with tempfile.TemporaryDirectory() as temporary:
                snapshot = Path(temporary)
                for name in ("events.jsonl", "run-trl.json", "best-checkpoint.txt"):
                    path = self.run / name
                    if path.exists():
                        shutil.copy2(path, snapshot / name)
                self.archive(snapshot, "records/update-" + str(trainer.state.global_step))

            report = Path(os.environ["SA_ARCHIVE_REPORT"])
            self.archive(report / "source", "source/" + trainer.run_signature["source"])
            with tempfile.TemporaryDirectory() as temporary:
                snapshot = Path(temporary)
                for name in ("config.yaml", "manifest.json", "validation.json", "benchmark.json"):
                    path = report / name
                    if path.exists():
                        shutil.copy2(path, snapshot / name)
                migration = os.environ.get("SA_STORAGE_MIGRATION")
                if migration:
                    shutil.copy2(migration, snapshot / "storage-migration.json")
                self.archive(snapshot, "inputs")

            checkpoints = []
            required = ("safety-state.pt", "trainer_state.json", "optimizer.pt", "scheduler.pt")
            for path in self.run.glob("checkpoint-*"):
                if (not path.is_symlink() and path.is_dir()
                        and re.fullmatch(r"checkpoint-\d+", path.name)
                        and all((path / name).is_file() for name in required)):
                    checkpoints.append(path)
            verified = {}
            # Secure the just-completed checkpoint first, then any backlog.
            checkpoints.sort(key=lambda p: (p != checkpoint, -int(p.name.split("-")[1])))
            for path in checkpoints:
                verified[path] = self.archive(path, "checkpoints/" + path.name)

            for path in retention_plan(self.run, POLICY["keep_latest"]):
                if path in verified:
                    self.remove_verified(path, verified[path])

            groups = self.run / "groups"
            if groups.is_dir() and any(groups.iterdir()):
                # Snapshot one file at a time without duplicating the rollout bytes.
                for path in sorted(groups.glob("*.pt")):
                    if path.is_symlink():
                        raise ValueError("Symbolic link in rollout archive")
                    with tempfile.TemporaryDirectory(dir=str(groups)) as temporary:
                        link = Path(temporary) / path.name
                        os.link(path, link)
                        receipt = self.archive(Path(temporary), "groups/" + path.name)
                        if manifest(Path(temporary)) != receipt["manifest"]:
                            raise RuntimeError("Rollout changed after verification")
                    path.unlink()
                    print("Removed verified local rollout: " + path.name, flush=True)

            validation = self.run / "validation"
            if validation.is_dir():
                for directory in sorted(validation.iterdir()):
                    evaluation = directory / "evaluation.json"
                    if evaluation.is_file() and json.loads(evaluation.read_text()).get("complete"):
                        self.archive(directory, "validation/" + directory.name)
                        # Keep validation caches locally; resume may read them again.
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
            print("DRIVE ARCHIVE INCOMPLETE; unverified files retained: " + str(error), flush=True)
            if quota_stop_reason():
                trainer.control.should_training_stop = True


def after_save(trainer, checkpoint):
    archive = getattr(trainer, "_drive_archive", None)
    if archive is None:
        archive = trainer._drive_archive = DriveArchive(trainer.args.output_dir)
    archive.after_save(trainer, checkpoint)
