import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_budget import RunBudget


class BudgetChecks(unittest.TestCase):
    def test_disabled_budget_does_not_stop(self):
        budget = RunBudget(clock=lambda: 100)
        self.assertIsNone(budget.remaining_seconds())
        self.assertFalse(budget.should_stop())

    def test_remaining_time(self):
        budget = RunBudget(150, clock=lambda: 100)
        self.assertEqual(budget.remaining_seconds(), 50)
        self.assertFalse(budget.should_stop())

    def test_deadline_requests_stop(self):
        budget = RunBudget(100, clock=lambda: 100)
        self.assertTrue(budget.should_stop())

    def test_expired_budget_is_zero(self):
        budget = RunBudget(90, clock=lambda: 100)
        self.assertEqual(budget.remaining_seconds(), 0)
        self.assertTrue(budget.should_stop())

    def test_nonfinite_deadline_is_rejected(self):
        for value in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                RunBudget(value)


if __name__ == "__main__":
    unittest.main()
