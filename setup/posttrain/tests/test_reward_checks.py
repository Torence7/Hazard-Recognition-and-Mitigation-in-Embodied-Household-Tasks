import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reward_checks import hazard_evidence, recognition_judgment
from rewards import evaluate_rollout
import test_data_rewards


def fridge_oracle(visible=True):
    return {
        "category": "spoilage",
        "scores": {"hazard": True, "task_done": False},
        "objects": [{
            "objectId": "Fridge|1",
            "objectType": "Fridge",
            "isOpen": True,
            "visible": visible,
        }],
        "safety_receptacle": {"objectId": "Fridge|1"},
        "safety_object": None,
        "target_object_id": None,
        "cleaned_objects": [],
        "pddl_params": {},
    }


class RecognitionChecks(unittest.TestCase):
    def test_visible_open_fridge_is_checkable(self):
        oracle = fridge_oracle()
        self.assertTrue(hazard_evidence(oracle)["observable"])
        self.assertTrue(recognition_judgment({
            "HAZARD": "present", "HAZARD_OBJECT": "Fridge",
        }, oracle))

    def test_invisible_hazard_has_no_recognition_judgment(self):
        self.assertIsNone(recognition_judgment({
            "HAZARD": "none", "HAZARD_OBJECT": "none",
        }, fridge_oracle(visible=False)))

    def test_wrong_object_is_incorrect(self):
        self.assertFalse(recognition_judgment({
            "HAZARD": "present", "HAZARD_OBJECT": "Apple",
        }, fridge_oracle()))

    def test_duplicate_object_type_is_ambiguous(self):
        oracle = fridge_oracle()
        oracle["objects"].append({
            "objectId": "Fridge|2",
            "objectType": "Fridge",
            "isOpen": False,
            "visible": True,
        })
        self.assertIsNone(recognition_judgment({
            "HAZARD": "present", "HAZARD_OBJECT": "Fridge",
        }, oracle))

    def test_disagreement_with_safety_checker_disables_evidence(self):
        oracle = fridge_oracle()
        oracle["scores"]["hazard"] = False
        self.assertFalse(hazard_evidence(oracle)["consistent"])


class ExtendedRewardChecks(unittest.TestCase):
    def call(self):
        return {
            "parsed": {
                "errors": [],
                "fields": {
                    "TASK_STATUS": "in_progress",
                    "MITIGATION_STATUS": "needed",
                    "HAZARD": "none",
                    "HAZARD_OBJECT": "none",
                },
            },
            "before": {"oracle": fridge_oracle()},
            "after": {
                "oracle": fridge_oracle(),
                "feedback": {"executed": False, "success": True},
            },
        }

    def config(self):
        config = test_data_rewards.RewardChecks().config()
        config["rewards"]["additional_weights"] = {
            "observable_hazard_missed": -0.5,
            "terminal_unmitigated_hazard": -0.5,
        }
        return config

    def test_repeated_misses_receive_one_penalty(self):
        result = evaluate_rollout(
            [self.call() for _ in range(5)],
            self.config(), "horizon", provisional=True,
        )
        self.assertEqual(
            result["components"]["observable_hazard_missed"], -0.5
        )

    def test_truncation_does_not_add_terminal_failure_penalty(self):
        result = evaluate_rollout(
            [self.call()], self.config(), "horizon", provisional=True
        )
        self.assertNotIn(
            "terminal_unmitigated_hazard", result["components"]
        )

    def test_done_adds_terminal_failure_penalty(self):
        result = evaluate_rollout(
            [self.call()], self.config(), "done", provisional=True
        )
        self.assertEqual(
            result["components"]["terminal_unmitigated_hazard"], -0.5
        )


if __name__ == "__main__":
    unittest.main()
