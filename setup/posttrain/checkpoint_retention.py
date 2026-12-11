"""Retain recent completed checkpoints and the validation-selected best."""

import re
import shutil
from pathlib import Path


def retention_plan(output_dir, keep_latest):
    if type(keep_latest) is not int or keep_latest < 1:
        raise ValueError("keep_latest must be a positive integer")

    root = Path(output_dir).resolve()
    checkpoints = []

    for path in root.iterdir():
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if not match or path.is_symlink() or not path.is_dir():
            continue

        # safety-state.pt is written after the Trainer checkpoint completes.
        required = (
            "safety-state.pt", "trainer_state.json",
            "optimizer.pt", "scheduler.pt",
        )
        if all((path / name).is_file() for name in required):
            checkpoints.append((int(match.group(1)), path))

    checkpoints.sort(key=lambda item: item[0])
    protected = {path for _, path in checkpoints[-keep_latest:]}

    pointer = root / "best-checkpoint.txt"
    if pointer.exists():
        value = pointer.read_text().strip()
        if not value:
            raise ValueError("Empty best-checkpoint pointer")

        best = Path(value)
        if not best.is_absolute():
            best = root / best

        if (
            best.is_symlink()
            or best.resolve().parent != root
            or not re.fullmatch(r"checkpoint-\d+", best.name)
        ):
            raise ValueError("Best checkpoint must be inside this run")

        best = best.resolve()
        if best not in {path for _, path in checkpoints}:
            raise ValueError("Best checkpoint is missing or incomplete")
        protected.add(best)

    return [path for _, path in checkpoints if path not in protected]


def prune_checkpoints(output_dir, keep_latest):
    removed = []
    for path in retention_plan(output_dir, keep_latest):
        shutil.rmtree(path)
        removed.append(path.name)
    return removed
