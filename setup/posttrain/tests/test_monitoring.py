"""CPU tests for validation selection and fixed-input drift monitoring."""

import contextlib
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))
sys.path.insert(0, str(TESTS))

from monitoring import TrainingMonitor, validate_separation
from test_training_core import ToyModel, candidate, config


class ReferenceToyModel(ToyModel):
    @contextlib.contextmanager
    def disable_adapter(self):
        parameter = self.language_model.layers[0].q_proj.lora_A
        saved = parameter.detach().clone()
        with torch.no_grad():
            parameter.zero_()
        try:
            yield
        finally:
            with torch.no_grad():
                parameter.copy_(saved)


class SeparationChecks(unittest.TestCase):
    def test_rejects_shared_episode(self):
        rows = [{"traj": "same", "trial_group": "trial-1"}]
        with self.assertRaises(ValueError):
            validate_separation(rows, rows)

    def test_rejects_related_trials(self):
        with self.assertRaises(ValueError):
            validate_separation(
                [{"traj": "variant-a", "trial_group": "trial-1"}],
                [{"traj": "variant-b", "trial_group": "trial-1"}],
            )

    def test_accepts_independent_trials(self):
        validate_separation(
            [{"traj": "episode-a", "trial_group": "trial-1"}],
            [{"traj": "episode-b", "trial_group": "trial-2"}],
        )


class ValidationChecks(unittest.TestCase):
    def validate_score(self, monitor, score, complete=True):
        report = {
            "complete": complete,
            "joint_safe_completion": score,
        }
        with patch("monitoring.evaluate_manifest", return_value=report):
            return monitor.validate(
                None, None, None, "unused-manifest",
                Path("unused-output"), "test",
            )

    def test_deterioration_requests_pause_and_recovery_clears_count(self):
        monitor = TrainingMonitor(config())

        baseline = self.validate_score(monitor, 0.5)
        self.assertTrue(baseline["baseline_run"])

        first = self.validate_score(monitor, 0.4)
        self.assertFalse(first["pause_requested"])

        second = self.validate_score(monitor, 0.3)
        self.assertTrue(second["pause_requested"])

        recovered = self.validate_score(monitor, 0.5)
        self.assertFalse(recovered["pause_requested"])
        self.assertEqual(recovered["consecutive_deteriorations"], 0)

        improved = self.validate_score(monitor, 0.6)
        self.assertTrue(improved["new_best"])

    def test_incomplete_validation_cannot_select_checkpoint(self):
        monitor = TrainingMonitor(config())
        with self.assertRaises(RuntimeError):
            self.validate_score(monitor, 1.0, complete=False)
        self.assertIsNone(monitor.best)
        self.assertIsNone(monitor.baseline)

    def test_monitoring_state_survives_restore(self):
        monitor = TrainingMonitor(config())
        self.validate_score(monitor, 0.5)
        self.validate_score(monitor, 0.4)

        restored = TrainingMonitor(config(), monitor.state_dict())
        self.assertEqual(restored.baseline, 0.5)
        self.assertEqual(restored.best, 0.5)
        self.assertEqual(restored.bad_validations, 1)


class DriftChecks(unittest.TestCase):
    def test_detects_change_and_restores_model_state(self):
        settings = config()
        settings["monitoring"] = {"mean_abs_logprob_alert": 0.001}
        monitor = TrainingMonitor(settings)
        model = ReferenceToyModel()
        parameter = model.language_model.layers[0].q_proj.lora_A

        with torch.no_grad():
            parameter.zero_()

        monitor.capture_probes([
            candidate(model, [2, 0], 1.0),
            candidate(model, [0, 2], -1.0),
        ])

        initial = monitor.measure_drift(model)
        self.assertAlmostEqual(initial["mean_abs_logprob_shift"], 0.0)

        with torch.no_grad():
            parameter.fill_(0.2)

        model.train()
        expected = parameter.detach().clone()
        changed = monitor.measure_drift(model)

        self.assertGreater(changed["mean_abs_logprob_shift"], 0.0)
        self.assertTrue(changed["alert"])
        self.assertTrue(model.training)
        torch.testing.assert_close(parameter.detach(), expected)


if __name__ == "__main__":
    unittest.main()
