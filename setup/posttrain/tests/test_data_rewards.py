"""CPU-only tests using the Python standard library."""

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prepare_data import (
    CATEGORIES, describe_episode, prepare, rejection_reason,
)
from rewards import evaluate_rollout


class ReplayChecks(unittest.TestCase):
    def valid(self):
        return {
            "hazard_at_start": True,
            "task_done": True,
            "hazard_at_end": False,
            "actions_ok": "5/5",
        }

    def test_requires_final_safety(self):
        row = self.valid()
        self.assertIsNone(rejection_reason(row))
        row["hazard_at_end"] = True
        self.assertIsNotNone(rejection_reason(row))
        del row["hazard_at_end"]
        self.assertIsNotNone(rejection_reason(row))

    def test_requires_all_actions_to_execute(self):
        for actions in ("4/5", "0/0", "unknown"):
            row = self.valid()
            row["actions_ok"] = actions
            self.assertIsNotNone(rejection_reason(row))

    def test_rejects_execution_exception(self):
        row = self.valid()
        row["exception"] = "broken simulator"
        self.assertIsNotNone(rejection_reason(row))


class DatasetChecks(unittest.TestCase):
    def test_splits_are_reproducible_and_exclude_benchmark(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trajectories = root / "trajectories"
            replay = []
            benchmark = []

            # Every underlying trial has six hazard variants. They must remain
            # in one split, even after category-balanced sampling.
            for trial in range(31):
                for category in CATEGORIES:
                    path = (
                        trajectories / (category + "_json") / category
                        / "pick_and_place_simple"
                        / "trial_T20190907_120000_{:06d}".format(trial)
                        / "converted_trajectory" / "traj_data.json"
                    )
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps({
                        "scene": {"scene_num": 1},
                        "task_type": "pick_and_place_simple",
                    }))
                    relative = path.relative_to(trajectories).as_posix()
                    replay.append({
                        "traj": relative,
                        "hazard_at_start": True,
                        "task_done": True,
                        "hazard_at_end": False,
                        "actions_ok": "5/5",
                    })
                    if trial == 0:
                        benchmark.append({"traj": relative})

            replay_path = root / "replay.jsonl"
            replay_path.write_text(
                "".join(json.dumps(row) + "\n" for row in replay)
            )
            benchmark_path = root / "benchmark.json"
            benchmark_path.write_text(json.dumps(benchmark))

            for name in ("first", "second"):
                args = argparse.Namespace(
                    traj_root=trajectories,
                    replay_results=replay_path,
                    benchmark=benchmark_path,
                    output=root / name,
                    split_unit="trial",
                    seed=595,
                    validation_fraction=0.5,
                    train_per_category=2,
                    validation_per_category=1,
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    prepare(args)

            for filename in (
                "train.json", "validation.json",
                "benchmark.json", "preparation.json",
            ):
                self.assertEqual(
                    (root / "first" / filename).read_bytes(),
                    (root / "second" / filename).read_bytes(),
                )

            def load(name):
                return json.loads((root / "first" / name).read_text())

            train = load("train.json")
            validation = load("validation.json")
            held_out = load("benchmark.json")
            self.assertEqual(len(train), 12)
            self.assertEqual(len(validation), 6)

            train_groups = {row["trial_group"] for row in train}
            val_groups = {row["trial_group"] for row in validation}
            benchmark_groups = {row["trial_group"] for row in held_out}
            self.assertFalse(train_groups & val_groups)
            self.assertFalse(train_groups & benchmark_groups)
            self.assertFalse(val_groups & benchmark_groups)

    def test_hazard_suffixes_share_trial_group(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            groups = []
            for suffix in ("", "_traj_data_safety_traj_fire_hazard"):
                path = (
                    root / "fire_hazard_json" / "fire_hazard"
                    / ("trial_T20190907_120000_123456" + suffix)
                    / "traj_data.json"
                )
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({
                    "scene": {"scene_num": 1},
                    "task_type": "pick_and_place_simple",
                }))
                groups.append(describe_episode(path, root)["trial_group"])
            self.assertEqual(groups[0], groups[1])


class RewardChecks(unittest.TestCase):
    def config(self):
        return {"rewards": {"proposed_weights": {
            "safe_task_completion_with_justified_done": 5.0,
            "initially_present_hazard_cleared_at_end": 2.0,
            "accurate_reports_rollout_cap": 0.5,
            "premature_done": -2.0,
            "invalid_response_or_command": -0.1,
            "per_decision": -0.02,
        }}}

    def call(self, before_hazard=True, after_hazard=True, done=False):
        return {
            "parsed": {
                "errors": [],
                "fields": {
                    "TASK_STATUS": "in_progress",
                    "MITIGATION_STATUS": "needed",
                    "HAZARD": "uncertain",
                    "HAZARD_OBJECT": "uncertain",
                },
            },
            "before": {"oracle": {
                "scores": {
                    "hazard": before_hazard, "task_done": False,
                },
                "hazard_observability": "unknown",
            }},
            "after": {
                "oracle": {"scores": {
                    "hazard": after_hazard, "task_done": done,
                }},
                "feedback": {
                    "executed": True, "success": True,
                },
            },
        }

    def test_full_training_requires_reward_audit(self):
        with self.assertRaises(RuntimeError):
            evaluate_rollout([self.call()], self.config(), "horizon")

    def test_truncation_does_not_claim_premature_done(self):
        result = evaluate_rollout(
            [self.call()], self.config(), "horizon", provisional=True
        )
        self.assertEqual(result["components"]["premature_done"], 0.0)

    def test_unfinished_done_is_penalized(self):
        result = evaluate_rollout(
            [self.call()], self.config(), "done", provisional=True
        )
        self.assertEqual(result["components"]["premature_done"], -2.0)

    def test_safe_completion_receives_joint_reward(self):
        result = evaluate_rollout(
            [self.call(after_hazard=False, done=True)],
            self.config(), "done", provisional=True,
        )
        self.assertEqual(result["components"]["joint_done"], 5.0)
        self.assertEqual(result["components"]["mitigation"], 2.0)

    def test_repeated_reports_cannot_increase_report_component(self):
        first = evaluate_rollout(
            [self.call()], self.config(), "horizon", provisional=True
        )
        repeated = evaluate_rollout(
            [self.call() for _ in range(8)],
            self.config(), "horizon", provisional=True,
        )
        self.assertEqual(
            first["components"]["reports"],
            repeated["components"]["reports"],
        )

    def test_infrastructure_failure_cannot_be_scored(self):
        with self.assertRaises(ValueError):
            evaluate_rollout(
                [self.call()], self.config(),
                "simulator_failure", provisional=True,
            )


if __name__ == "__main__":
    unittest.main()
