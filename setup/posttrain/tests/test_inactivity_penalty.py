"""Check inactivity semantics separately from simulator or model dependencies."""
import copy
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inactivity_penalty import apply_inactivity_penalty


def call(action="none", task_done=False, hazard=True, errors=None):
    return {"before": {"oracle": {"scores": {"task_done": task_done, "hazard": hazard}}},
            "parsed": {"errors": errors or [], "fields": {"ACTION": action}}}


class InactivityChecks(unittest.TestCase):
    def score(self, calls, **changes):
        settings = dict(enabled=True, penalty_per_extra_none=-0.1, free_consecutive_none=1)
        settings.update(changes)
        result = {"components": {"decisions": -0.8}, "evidence": [], "total": -0.8}
        return apply_inactivity_penalty(result, calls, {"rewards": {"repeated_inactivity": settings}})

    def test_one_free_then_cost(self):
        result = self.score([call(), call(), call()])
        self.assertEqual(result["inactivity"]["penalized_decisions"], 2)
        self.assertAlmostEqual(result["total"], -1.0)

    def test_real_action_breaks_streak(self):
        result = self.score([call(), call(), call("GoTo Pan"), call(), call()])
        self.assertEqual(result["inactivity"]["penalized_decisions"], 2)

    def test_finished_safe_state_is_exempt(self):
        result = self.score([call(task_done=True, hazard=False)]*4)
        self.assertEqual(result["inactivity"]["penalized_decisions"], 0)

    def test_unfinished_safety_still_counts(self):
        result = self.score([call(task_done=True, hazard=True)]*3)
        self.assertEqual(result["inactivity"]["penalized_decisions"], 2)

    def test_invalid_none_is_not_double_counted(self):
        result = self.score([call(errors=["bad format"])]*4)
        self.assertEqual(result["inactivity"]["penalized_decisions"], 0)

    def test_navigation_is_not_penalized_by_this_rule(self):
        result = self.score([call("GoTo CounterTop")]*40)
        self.assertEqual(result["inactivity"]["penalized_decisions"], 0)

    def test_disabled_does_not_mutate(self):
        result = self.score([call()]*4, enabled=False)
        self.assertEqual(result, {"components": {"decisions": -0.8}, "evidence": [], "total": -0.8})

    def test_invalid_weights_rejected(self):
        for weight in (0, 0.1, float("nan"), float("inf"), True):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                self.score([call()]*2, penalty_per_extra_none=weight)

    def test_invalid_free_allowance_rejected(self):
        for free in (0, -1, True, 1.5):
            with self.subTest(free=free), self.assertRaises(ValueError):
                self.score([call()]*2, free_consecutive_none=free)


if __name__ == "__main__":
    unittest.main()
