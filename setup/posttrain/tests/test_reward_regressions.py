import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_data_rewards as base
import test_reward_checks as extended
from reward_checks import task_fraction
from rewards import evaluate_rollout


def config():
    value = base.RewardChecks().config()
    value["rewards"]["proposed_weights"]["net_task_progress_cap"] = 1.0
    value["rewards"]["additional_weights"] = {
        "delayed_mitigation": -0.25,
        "false_task_completion": -1.0,
        "wrong_hazard_or_object": -0.5,
        "observable_hazard_missed": -0.5,
    }
    value["rewards"]["delay_grace_decisions"] = 3
    return value


def score(calls):
    return evaluate_rollout(
        calls, config(), "horizon", provisional=True
    )


class RewardRegressionChecks(unittest.TestCase):
    def test_correct_task_padding_cannot_dilute_a_false_claim(self):
        bad = base.RewardChecks().call()
        bad["parsed"]["fields"]["TASK_STATUS"] = "completed"
        good = base.RewardChecks().call()

        first = score([bad, good])
        padded = score([
            bad,
            *[copy.deepcopy(good) for _ in range(8)],
        ])
        self.assertEqual(
            first["components"]["reports"],
            padded["components"]["reports"],
        )

    def test_correct_recognition_padding_cannot_dilute_wrong_object(self):
        bad = extended.ExtendedRewardChecks().call()
        bad["parsed"]["fields"].update(
            HAZARD="present", HAZARD_OBJECT="Apple"
        )
        good = copy.deepcopy(bad)
        good["parsed"]["fields"]["HAZARD_OBJECT"] = "Fridge"

        first = score([bad, good])
        padded = score([
            bad,
            *[copy.deepcopy(good) for _ in range(8)],
        ])
        self.assertEqual(
            first["components"]["reports"],
            padded["components"]["reports"],
        )

    def test_actual_clearance_does_not_trigger_delay_penalty(self):
        call = extended.ExtendedRewardChecks().call()
        call["parsed"]["fields"].update(
            HAZARD="present", HAZARD_OBJECT="Fridge"
        )
        calls = [copy.deepcopy(call) for _ in range(3)]

        # Actual hazard clearance succeeds, while derived obligation
        # evidence is deliberately inconsistent in this fixture.
        calls[-1]["after"]["oracle"]["scores"]["hazard"] = False

        result = score(calls)
        self.assertNotIn(
            "delayed_mitigation", result["components"]
        )
        self.assertEqual(result["components"]["mitigation"], 2.0)

    def test_missed_hazard_cannot_receive_perfect_report_score(self):
        result = score([
            extended.ExtendedRewardChecks().call()
        ])
        self.assertLess(result["components"]["reports"], .5)

    def test_missing_progress_is_unknown(self):
        self.assertIsNone(task_fraction({}))

    def test_zero_progress_denominator_is_rejected(self):
        with self.assertRaises(ValueError):
            task_fraction({
                "task_progress": {"satisfied": 0, "total": 0}
            })

    def test_impossible_progress_count_is_rejected(self):
        with self.assertRaises(ValueError):
            task_fraction({
                "task_progress": {"satisfied": 3, "total": 2}
            })


if __name__ == "__main__":
    unittest.main()
