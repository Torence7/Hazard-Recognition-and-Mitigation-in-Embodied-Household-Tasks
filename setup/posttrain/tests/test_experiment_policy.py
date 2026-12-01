import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_policy import (
    BASE_PENALTIES, BASE_REWARDS, EXTRA_PENALTIES, LIMITATIONS,
    validate_reward_policy, validate_training_manifests,
)
from manifest_contract import CATEGORIES, prefix_digest


def config():
    base = {key: 1.0 for key in BASE_REWARDS}
    base.update({key: -.1 for key in BASE_PENALTIES})
    base["accurate_reports_rollout_cap"] = .5

    return {
        "rewards": {
            "profile": "structured_simulator_v1",
            "report_aggregation": (
                "per_domain_all_checkable_claims_correct"
            ),
            "limitations": sorted(LIMITATIONS),
            "proposed_weights": base,
            "additional_weights": {
                key: -.5 for key in EXTRA_PENALTIES
            },
            "delay_grace_decisions": 3,
            "infrastructure_errors_receive_behavior_penalty": False,
        },
        "data": {
            "split_unit": "trial",
            "train_per_category": 1,
            "validation_per_category": 1,
            "require_safe_start_coverage_before_full_training": True,
        },
    }


def record(category, split, evidence=True):
    row = {
        "traj": (
            category + "_json/" + category
            + "/" + split + "/traj_data.json"
        ),
        "category": category,
        "scene": "1",
        "trial_group": "1/" + split + "-" + category,
        "trajectory_sha256": "a" * 64,
        "split": split,
        "start_kind": "episode_beginning",
        "prefix_length": 0,
        "prefix_actions": [],
        "initial_history": [],
    }
    if evidence:
        row["replay_evidence"] = {
            "trajectory_sha256": row["trajectory_sha256"],
            "prefix_sha256": prefix_digest(row),
            "checker_source_sha256": "b" * 64,
            "all_actions_successful": True,
            "repeat_reset_equivalent": True,
            "hazard_at_start": True,
            "task_done_at_start": False,
            "prefix_cleared_hazard": False,
        }
    return row


def manifests():
    training = [
        record(category, "train")
        for category in sorted(CATEGORIES)
    ]
    validation = [
        record(category, "validation")
        for category in sorted(CATEGORIES)
    ]
    benchmark = [
        record(category, "benchmark", False)
        for category in sorted(CATEGORIES)
    ]

    post = copy.deepcopy(training[0])
    post.update(
        start_kind="post_mitigation",
        prefix_length=1,
    )
    post["replay_evidence"].update(
        prefix_sha256=prefix_digest(post),
        hazard_at_start=False,
        prefix_cleared_hazard=True,
    )
    training.append(post)
    return training, validation, benchmark


class ExperimentPolicyChecks(unittest.TestCase):
    def test_declared_reward_profile_is_valid(self):
        result = validate_reward_policy(config())
        self.assertEqual(
            result["profile"], "structured_simulator_v1"
        )

    def test_unknown_profile_is_rejected(self):
        value = config()
        del value["rewards"]["profile"]
        with self.assertRaises(RuntimeError):
            validate_reward_policy(value)

    def test_nonfinite_weight_is_rejected(self):
        value = config()
        value["rewards"]["additional_weights"][
            "wrong_hazard_or_object"
        ] = float("nan")
        with self.assertRaises(RuntimeError):
            validate_reward_policy(value)

    def test_positive_penalty_is_rejected(self):
        value = config()
        value["rewards"]["additional_weights"][
            "wrong_hazard_or_object"
        ] = .5
        with self.assertRaises(RuntimeError):
            validate_reward_policy(value)

    def test_missing_penalty_is_rejected(self):
        value = config()
        del value["rewards"]["additional_weights"][
            "terminal_incomplete_task"
        ]
        with self.assertRaises(RuntimeError):
            validate_reward_policy(value)

    def test_unscored_capabilities_cannot_be_hidden(self):
        value = config()
        value["rewards"]["limitations"] = []
        with self.assertRaises(RuntimeError):
            validate_reward_policy(value)

    def test_verified_disjoint_manifests_are_valid(self):
        result = validate_training_manifests(
            config(), *manifests()
        )
        self.assertEqual(
            result["train"]["unique_episodes"], 6
        )
        self.assertEqual(
            result["training_post_mitigation_starts"], 1
        )

    def test_benchmark_relative_is_rejected(self):
        training, validation, benchmark = manifests()
        benchmark[0]["trial_group"] = training[0]["trial_group"]
        with self.assertRaises(ValueError):
            validate_training_manifests(
                config(), training, validation, benchmark
            )

    def test_intermediate_start_cannot_replace_full_validation(self):
        training, validation, benchmark = manifests()
        validation[0].update(
            start_kind="expert_prefix", prefix_length=1
        )
        validation[0]["replay_evidence"]["prefix_sha256"] = (
            prefix_digest(validation[0])
        )
        with self.assertRaises(ValueError):
            validate_training_manifests(
                config(), training, validation, benchmark
            )

    def test_unverified_training_start_is_rejected(self):
        training, validation, benchmark = manifests()
        del training[1]["replay_evidence"]
        with self.assertRaises(ValueError):
            validate_training_manifests(
                config(), training, validation, benchmark
            )

    def test_category_count_shortfall_is_rejected(self):
        training, validation, benchmark = manifests()
        training.pop(1)
        with self.assertRaises(ValueError):
            validate_training_manifests(
                config(), training, validation, benchmark
            )

    def test_missing_post_mitigation_coverage_is_rejected(self):
        training, validation, benchmark = manifests()
        training.pop()
        with self.assertRaises(ValueError):
            validate_training_manifests(
                config(), training, validation, benchmark
            )

    def test_mixed_checker_sources_are_rejected(self):
        training, validation, benchmark = manifests()
        validation[0]["replay_evidence"][
            "checker_source_sha256"
        ] = "c" * 64
        with self.assertRaises(ValueError):
            validate_training_manifests(
                config(), training, validation, benchmark
            )


if __name__ == "__main__":
    unittest.main()
