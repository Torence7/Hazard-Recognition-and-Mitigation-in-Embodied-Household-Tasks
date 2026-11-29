"""CPU checkpoint bookkeeping tests.

Actual Qwen/PEFT adapter reload and interrupted Slurm recovery require separate
integration tests.
"""

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent))
sys.path.insert(0, str(TESTS))

from test_training_core import ToyModel, candidate, config
from train_grpo import (
    digest,
    restore_random_state,
    save_checkpoint,
)
from trainer import SafetyGRPOTrainer


class SavedToyModel(ToyModel):
    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "weights.pt")


class ToyProcessor:
    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "processor.json").write_text(
            json.dumps({"test_processor": True})
        )


def make_scheduler(trainer):
    return torch.optim.lr_scheduler.LambdaLR(
        trainer.optimizer, lr_lambda=lambda step: 1.0
    )


def update_once(model, trainer, scheduler):
    group = [
        candidate(model, [2], 1.0),
        candidate(model, [0], -1.0),
    ]
    result = trainer.update(group, provisional=True)
    if not result["updated"]:
        raise AssertionError("Expected a synthetic optimizer update")
    scheduler.step()


class CheckpointChecks(unittest.TestCase):
    def test_checkpoint_preserves_rng_sampler_and_update_state(self):
        random.seed(595)
        np.random.seed(595)
        torch.manual_seed(595)

        model = SavedToyModel()
        trainer = SafetyGRPOTrainer(model, config())
        scheduler = make_scheduler(trainer)
        update_once(model, trainer, scheduler)

        signature = {
            "config": "synthetic",
            "manifest": "synthetic",
            "source": "synthetic",
        }

        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "update-000001"
            save_checkpoint(
                checkpoint,
                model,
                ToyProcessor(),
                trainer,
                scheduler,
                signature,
                cursor=7,
                order=[2, 0, 1],
            )

            expected_python = random.random()
            expected_numpy = float(np.random.random())
            expected_torch = torch.rand(3)

            state = torch.load(
                checkpoint / "training-state.pt",
                map_location="cpu",
                weights_only=False,
            )
            restore_random_state(state["rng"])

            self.assertEqual(random.random(), expected_python)
            self.assertEqual(float(np.random.random()), expected_numpy)
            torch.testing.assert_close(torch.rand(3), expected_torch)

            self.assertEqual(state["cursor"], 7)
            self.assertEqual(state["order"], [2, 0, 1])
            self.assertEqual(state["update_count"], 1)
            self.assertEqual(state["signature"], signature)
            self.assertTrue(
                (checkpoint / "processor/processor.json").is_file()
            )
            self.assertTrue(
                (checkpoint / "adapter/weights.pt").is_file()
            )

    def test_resumed_optimizer_matches_uninterrupted_update(self):
        model = SavedToyModel()
        trainer = SafetyGRPOTrainer(model, config())
        scheduler = make_scheduler(trainer)
        update_once(model, trainer, scheduler)

        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "checkpoint"
            save_checkpoint(
                checkpoint,
                model,
                ToyProcessor(),
                trainer,
                scheduler,
                signature={"test": "continuation"},
                cursor=1,
                order=[0],
            )

            # Uninterrupted second update.
            update_once(model, trainer, scheduler)

            # Reload saved first-update weights and optimizer state.
            restored = SavedToyModel()
            restored.load_state_dict(torch.load(
                checkpoint / "adapter/weights.pt",
                map_location="cpu",
                weights_only=True,
            ))
            resumed_trainer = SafetyGRPOTrainer(restored, config())
            resumed_scheduler = make_scheduler(resumed_trainer)

            state = torch.load(
                checkpoint / "training-state.pt",
                map_location="cpu",
                weights_only=False,
            )
            resumed_trainer.optimizer.load_state_dict(state["optimizer"])
            resumed_scheduler.load_state_dict(state["scheduler"])
            resumed_trainer.update_count = state["update_count"]
            restore_random_state(state["rng"])

            update_once(restored, resumed_trainer, resumed_scheduler)

            self.assertEqual(resumed_trainer.update_count, 2)
            self.assertEqual(
                scheduler.state_dict(), resumed_scheduler.state_dict()
            )
            for name, value in model.state_dict().items():
                torch.testing.assert_close(
                    value, restored.state_dict()[name], rtol=0, atol=0
                )

    def test_existing_checkpoint_is_not_overwritten(self):
        model = SavedToyModel()
        trainer = SafetyGRPOTrainer(model, config())
        scheduler = make_scheduler(trainer)

        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "existing"
            checkpoint.mkdir()
            with self.assertRaises(FileExistsError):
                save_checkpoint(
                    checkpoint,
                    model,
                    ToyProcessor(),
                    trainer,
                    scheduler,
                    signature={},
                    cursor=0,
                    order=[0],
                )

    def test_configuration_hash_detects_changes(self):
        first = {"learning_rate": 1e-5, "seed": 595}
        reordered = {"seed": 595, "learning_rate": 1e-5}
        changed = {"learning_rate": 2e-5, "seed": 595}

        self.assertEqual(digest(first), digest(reordered))
        self.assertNotEqual(digest(first), digest(changed))


if __name__ == "__main__":
    unittest.main()
