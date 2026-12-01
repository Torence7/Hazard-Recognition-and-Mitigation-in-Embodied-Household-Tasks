"""Durable episode-level validation progress, bound to one evaluation."""

import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with temporary.open("x") as handle:
            handle.write(canonical(value) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


class ValidationStore:
    """One writer per directory; only completed episodes are reusable."""

    def __init__(self, directory, binding, episode_count):
        if type(episode_count) is not int or episode_count < 1:
            raise ValueError("episode_count must be a positive integer")

        self.root = Path(directory)
        self.count = episode_count
        encoded = canonical(binding)
        self.signature = hashlib.sha256(encoded.encode()).hexdigest()
        expected = {
            "schema": 1,
            "binding": json.loads(encoded),
            "signature": self.signature,
            "episode_count": episode_count,
        }
        metadata = self.root / "binding.json"

        if self.root.exists():
            if not metadata.is_file():
                raise ValueError("Existing validation directory lacks binding")
            if json.loads(metadata.read_text()) != expected:
                raise ValueError("Validation model/config/data binding changed")
        else:
            self.root.mkdir(parents=True)
            atomic_json(metadata, expected)

        (self.root / "completed").mkdir(exist_ok=True)
        (self.root / "attempts").mkdir(exist_ok=True)

    def _path(self, index):
        if type(index) is not int or not 0 <= index < self.count:
            raise ValueError("Episode index is out of range")
        return self.root / "completed" / f"{index:04d}.json"

    def load(self, index):
        path = self._path(index)
        if not path.exists():
            return None
        record = json.loads(path.read_text())
        if (
            record["signature"] != self.signature
            or record["index"] != index
            or not isinstance(record["summary"], dict)
        ):
            raise ValueError("Invalid completed-episode record")
        return record["summary"]

    def new_attempt(self, index):
        self._path(index)
        if self.load(index) is not None:
            raise ValueError("Episode already completed")
        directory = (
            self.root / "attempts" / f"{index:04d}-{uuid4().hex}"
        )
        directory.mkdir()
        return directory

    def complete(self, index, summary):
        path = self._path(index)
        if not isinstance(summary, dict):
            raise ValueError("Episode summary must be a dictionary")
        if path.exists():
            raise ValueError("Completed episode must not be overwritten")
        atomic_json(path, {
            "signature": self.signature,
            "index": index,
            "summary": summary,
        })
