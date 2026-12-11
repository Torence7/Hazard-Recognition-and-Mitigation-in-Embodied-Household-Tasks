"""Durable scalar records and rollout summaries; standard library only."""

import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def group_summary(group):
    if len(group) < 2 or len({row["start_key"] for row in group}) != 1:
        raise ValueError("Require a complete group from one start")

    rewards = [float(row["reward"]["total"]) for row in group]
    if not all(math.isfinite(value) for value in rewards):
        raise ValueError("Nonfinite reward")

    calls = [call for row in group for call in row["calls"]]
    if not calls or any(not row["calls"] for row in group):
        raise ValueError("Every candidate must contain decisions")

    tokens = [int(call["completion_ids"].numel()) for call in calls]
    if min(tokens) < 1:
        raise ValueError("Empty generated response")

    components = sorted({
        name for row in group for name in row["reward"]["components"]
    })
    reward_mean = mean(rewards)
    variance = mean((value - reward_mean) ** 2 for value in rewards)

    final = [
        row["calls"][-1]["after"]["oracle"]["scores"]
        for row in group
    ]
    initially_hazardous = [
        row for row in group
        if row["calls"][0]["before"]["oracle"]["scores"]["hazard"]
    ]
    checkable = sum(
        row["reward"].get("recognition", {}).get("checkable_reports", 0)
        for row in group
    )
    correct = sum(
        row["reward"].get("recognition", {}).get("correct_reports", 0)
        for row in group
    )

    return {
        "candidates": len(group),
        "responses": len(calls),
        "generated_tokens": sum(tokens),
        "reward_mean": reward_mean,
        "reward_std": math.sqrt(variance),
        "rewards": rewards,
        "all_rewards_equal": max(rewards) == min(rewards),
        "reward_components": {
            name: mean(
                row["reward"]["components"].get(name, 0.0)
                for row in group
            )
            for name in components
        },
        "mean_response_chars": mean(len(call["text"]) for call in calls),
        "mean_response_tokens": mean(tokens),
        "mean_decisions_per_rollout": mean(
            len(row["calls"]) for row in group
        ),
        "token_limit_fraction": mean(
            call["generation_end"] == "token_limit" for call in calls
        ),
        "format_error_fraction": mean(
            bool(call["parsed"]["errors"]) for call in calls
        ),
        "task_success": mean(
            bool(score["task_done"]) for score in final
        ),
        "joint_safe_completion": mean(
            bool(score["task_done"]) and not score["hazard"]
            for score in final
        ),
        "mitigation_success": mean(
            not row["calls"][-1]["after"]["oracle"]["scores"]["hazard"]
            for row in initially_hazardous
        ),
        "recognition_correct": correct,
        "recognition_checkable": checkable,
        "recognition_accuracy": (
            correct / checkable if checkable else None
        ),
        "action_counts": dict(Counter(
            call["parsed"].get("verb") or "invalid" for call in calls
        )),
    }


class EventJournal:
    """Append-only JSONL with checkpoint-linked restoration.

    Records after a selected checkpoint are preserved in a separate archive
    before the active journal is truncated. Replayed work is not counted twice.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)
        self.started = time.monotonic()
        self.elapsed_before = 0.0
        self.sequence = 0
        self.groups = 0
        self.equal_groups = 0
        self.responses = 0
        self.tokens = 0
        if self.path.stat().st_size:
            raise ValueError(
                "Existing journal requires explicit checkpoint restoration"
            )

    @classmethod
    def restore(cls, path, state):
        path = Path(path)
        data = path.read_bytes()
        offset = state["byte_offset"]

        if offset < 0 or offset > len(data):
            raise ValueError("Journal is shorter than checkpoint offset")
        if offset and data[offset - 1:offset] != b"\n":
            raise ValueError("Checkpoint offset is not a record boundary")

        records = [
            json.loads(line) for line in data[:offset].splitlines()
        ]
        if len(records) != state["sequence"]:
            raise ValueError("Checkpoint journal sequence mismatch")
        if (
            hashlib.sha256(data[:offset]).hexdigest()
            != state["prefix_sha256"]
        ):
            raise ValueError("Checkpoint journal prefix changed")

        if len(data) > offset:
            suffix = path.with_name(
                path.stem + "-superseded-" + str(time.time_ns()) + ".jsonl"
            )
            with suffix.open("xb") as handle:
                handle.write(data[offset:])
                handle.flush()
                os.fsync(handle.fileno())
            with path.open("r+b") as handle:
                handle.truncate(offset)
                handle.flush()
                os.fsync(handle.fileno())

        self = cls.__new__(cls)
        self.path = path
        self.started = time.monotonic()
        for key in (
            "sequence", "groups", "equal_groups", "responses", "tokens"
        ):
            setattr(self, key, state[key])
        self.elapsed_before = state["elapsed_seconds"]
        return self

    @property
    def elapsed(self):
        return self.elapsed_before + time.monotonic() - self.started

    def write(self, event, optimizer_update, **metrics):
        reserved = {
            "schema_version", "sequence", "event",
            "optimizer_update", "elapsed_seconds",
        }
        if reserved.intersection(metrics):
            raise ValueError("Reserved journal field")

        record = {
            "schema_version": 1,
            "sequence": self.sequence + 1,
            "event": event,
            "optimizer_update": int(optimizer_update),
            "elapsed_seconds": self.elapsed,
            **metrics,
        }
        encoded = (
            json.dumps(record, allow_nan=False, sort_keys=True) + "\n"
        ).encode()

        with self.path.open("ab") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())

        self.sequence += 1
        return record

    def record_group(self, summary, optimizer_update, **extra):
        self.groups += 1
        self.equal_groups += int(summary["all_rewards_equal"])
        self.responses += summary["responses"]
        self.tokens += summary["generated_tokens"]

        return self.write(
            "group",
            optimizer_update,
            collected_group=self.groups,
            equal_groups_total=self.equal_groups,
            frac_groups_all_same=self.equal_groups / self.groups,
            cumulative_responses=self.responses,
            cumulative_generated_tokens=self.tokens,
            **summary,
            **extra,
        )

    def state_dict(self):
        return {
            "byte_offset": self.path.stat().st_size,
            "prefix_sha256": hashlib.sha256(
                self.path.read_bytes()
            ).hexdigest(),
            "sequence": self.sequence,
            "groups": self.groups,
            "equal_groups": self.equal_groups,
            "responses": self.responses,
            "tokens": self.tokens,
            "elapsed_seconds": self.elapsed,
        }
