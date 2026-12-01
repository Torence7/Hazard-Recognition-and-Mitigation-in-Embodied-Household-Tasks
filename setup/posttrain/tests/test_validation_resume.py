import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as evaluation
from monitoring import TrainingMonitor


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.zeros(1))
        self.generation_config = SimpleNamespace(eos_token_id=9)

    def generate(self, **kwargs):
        return torch.tensor([[1, 2, 7, 9]])


class FakeClient:
    def __init__(self, fail=False):
        self.resets = []
        self.fail = fail

    def reset(self, trajectory, **kwargs):
        self.resets.append(trajectory)
        if self.fail:
            raise RuntimeError("Simulated infrastructure failure")
        return {
            "oracle": {
                "scores": {"task_done": False, "hazard": True}
            },
            "prefix_history": [],
        }

    def step(self, verb, argument=None):
        return {
            "oracle": {
                "scores": {"task_done": True, "hazard": False}
            },
            "feedback": {"success": True},
            "ended": True,
        }


class ValidationResumeChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "results"
        self.manifest = self.root / "episodes.json"
        self.manifest.write_text(json.dumps([
            {"traj": "episode-a.json", "category": "example"},
            {"traj": "episode-b.json", "category": "example"},
        ]))
        self.config = {
            "validation": {"full_episode_max_decisions": 2},
            "sampling": {"max_new_tokens": 16},
        }
        self.model = TinyModel()
        self.processor = SimpleNamespace(
            tokenizer=SimpleNamespace(
                pad_token_id=0,
                decode=lambda *args, **kwargs: "test response",
            )
        )

    def evaluate(self, client, stops=None):
        budget = SimpleNamespace(
            should_stop=(
                lambda: False
                if stops is None
                else next(stops)
            )
        )
        with (
            patch.object(
                evaluation.RunBudget, "from_environment",
                return_value=budget,
            ),
            patch.object(
                evaluation, "prepare_input",
                return_value=(
                    {"input_ids": torch.tensor([[1, 2]])},
                    "test prompt",
                    [],
                ),
            ),
            patch.object(
                evaluation, "parse_response",
                return_value={"errors": [], "verb": "Done", "arg": None},
            ),
        ):
            return evaluation.evaluate_manifest(
                client, self.model, self.processor,
                self.manifest, self.config, self.output,
            )

    def test_budget_pause_resumes_only_unfinished_episodes(self):
        first = FakeClient()
        with self.assertRaises(evaluation.ValidationDeferred):
            self.evaluate(first, iter([False, True]))
        self.assertEqual(first.resets, ["episode-a.json"])

        resumed = FakeClient()
        report = self.evaluate(resumed)
        self.assertEqual(resumed.resets, ["episode-b.json"])
        self.assertTrue(report["complete"])
        self.assertEqual(report["completed_episodes"], 2)

    def test_completed_evaluation_reuses_all_results(self):
        self.evaluate(FakeClient())
        client = FakeClient()
        report = self.evaluate(client)
        self.assertEqual(client.resets, [])
        self.assertTrue(report["complete"])

    def test_changed_adapter_weights_reject_cached_results(self):
        self.evaluate(FakeClient())
        with torch.no_grad():
            self.model.lora_A.add_(1)
        with self.assertRaises(ValueError):
            self.evaluate(FakeClient())

    def test_changed_config_rejects_cached_results(self):
        self.evaluate(FakeClient())
        self.config["sampling"]["max_new_tokens"] = 32
        with self.assertRaises(ValueError):
            self.evaluate(FakeClient())

    def test_infrastructure_failure_is_not_a_completed_episode(self):
        with self.assertRaises(RuntimeError):
            self.evaluate(FakeClient(fail=True))
        self.assertEqual(
            list((self.output / "completed").glob("*.json")), []
        )
        client = FakeClient()
        report = self.evaluate(client)
        self.assertEqual(len(client.resets), 2)
        self.assertTrue(report["complete"])

    def test_pending_validation_survives_monitor_restore(self):
        monitor = TrainingMonitor(self.config)
        with patch(
            "monitoring.evaluate_manifest",
            side_effect=evaluation.ValidationDeferred({}),
        ):
            with self.assertRaises(evaluation.ValidationDeferred):
                monitor.validate(
                    None, None, None, self.manifest,
                    self.root, "baseline",
                )

        restored = TrainingMonitor(self.config, monitor.state_dict())
        self.assertEqual(restored.pending_validation, "baseline")
        self.assertIsNone(restored.baseline)
        self.assertIsNone(restored.best)

    def test_complete_validation_clears_pending_label(self):
        monitor = TrainingMonitor(self.config)
        monitor.pending_validation = "baseline"
        with patch(
            "monitoring.evaluate_manifest",
            return_value={
                "complete": True,
                "joint_safe_completion": 0.5,
            },
        ):
            result = monitor.validate(
                None, None, None, self.manifest,
                self.root, "baseline",
            )
        self.assertIsNone(monitor.pending_validation)
        self.assertTrue(result["new_best"])
        self.assertEqual(monitor.baseline, 0.5)


if __name__ == "__main__":
    unittest.main()
