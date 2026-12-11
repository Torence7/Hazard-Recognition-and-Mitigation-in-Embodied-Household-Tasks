"""Check the installed TRL DAPO objective with actual autograd."""

import sys
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
from trl import GRPOTrainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_training_core import ToyModel, candidate
from trl_scoring import score_call
from trl_trainer import SafetyTRLTrainer


def harness(model):
    # Focused objective tests bypass full Trainer initialization.
    # Real initialization and update/resume require separate checks.
    trainer = SafetyTRLTrainer.__new__(SafetyTRLTrainer)
    trainer.model = model
    trainer.temperature = .8
    trainer.beta = 0.0
    trainer.top_entropy_quantile = 1.0
    trainer.importance_sampling_level = "token"
    trainer.epsilon_low = trainer.epsilon_high = .2
    trainer.loss_type = "dapo"
    trainer.use_vllm = False
    trainer.args = SimpleNamespace(delta=None)
    trainer.accelerator = SimpleNamespace(
        num_processes=1, gather=lambda value: value
    )
    trainer._metrics = {
        "train": defaultdict(list),
        "eval": defaultdict(list),
    }
    return trainer


class TRLObjectiveChecks(unittest.TestCase):
    def test_variable_lengths_match_global_loss_and_gradient(self):
        model = ToyModel().eval()
        trainer = harness(model)
        items = [
            candidate(model, [2, 0], 1),
            candidate(model, [0], -1),
        ]
        total = 3
        actual = 0
        expected = 0

        for item, advantage in zip(items, [1., -1.]):
            call = item["calls"][0]
            trainer.active_call = call
            completion = call["completion_ids"][None, :]
            inputs = {
                "prompt_ids": call["inputs"]["input_ids"],
                "prompt_mask": call["inputs"]["attention_mask"],
                "completion_ids": completion,
                "completion_mask": torch.ones_like(completion),
                "old_per_token_logps": call["old_log_probs"][None, :],
                "advantages": torch.tensor([advantage]),
                "num_items_in_batch": total,
            }
            actual = actual + GRPOTrainer._compute_loss(
                trainer, model, inputs
            )
            current, _ = score_call(
                model, call["inputs"], call["completion_ids"], .8
            )
            expected = expected - (
                torch.exp(current - call["old_log_probs"]) * advantage
            ).sum() / total

        torch.testing.assert_close(actual, expected)

        parameter = model.language_model.layers[0].q_proj.lora_A
        actual_gradient = torch.autograd.grad(
            actual, parameter, retain_graph=True
        )[0]
        expected_gradient = torch.autograd.grad(
            expected, parameter
        )[0]
        torch.testing.assert_close(
            actual_gradient, expected_gradient
        )

    def test_active_clipping_matches_hw3_definition(self):
        model = ToyModel().eval()
        trainer = harness(model)
        call = candidate(model, [2], 1)["calls"][0]
        trainer.active_call = call

        # Force ratio 2 only for this objective test.
        old = call["old_log_probs"] - torch.log(torch.tensor(2.))
        inputs = {
            "prompt_ids": call["inputs"]["input_ids"],
            "prompt_mask": call["inputs"]["attention_mask"],
            "completion_ids": call["completion_ids"][None, :],
            "completion_mask": torch.ones(
                1, 1, dtype=torch.long
            ),
            "old_per_token_logps": old[None, :],
            "advantages": torch.tensor([1.]),
            "num_items_in_batch": 1,
        }
        loss = GRPOTrainer._compute_loss(
            trainer, model, inputs
        )
        self.assertAlmostEqual(float(loss.detach()), -1.2, places=5)
        self.assertEqual(
            trainer._metrics["eval"]["clip_ratio/region_mean"][-1],
            1,
        )

    def test_entropy_uses_full_vocabulary_and_temperature(self):
        model = ToyModel().eval()
        call = candidate(model, [2, 0], 1)["calls"][0]
        _, entropy = score_call(
            model, call["inputs"], call["completion_ids"], .8
        )
        ids = torch.cat([
            call["inputs"]["input_ids"],
            call["completion_ids"][None, :],
        ], 1)
        batch = dict(
            call["inputs"],
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
        )
        logits = model(**batch).logits[0, 1:3].float() / .8
        log_probs = logits.log_softmax(-1)
        expected = -(log_probs.exp() * log_probs).sum(-1)

        torch.testing.assert_close(entropy, expected)
        self.assertFalse(entropy.requires_grad)

    def test_changed_context_is_rejected(self):
        model = ToyModel().eval()
        trainer = harness(model)
        trainer.active_call = candidate(
            model, [2], 1
        )["calls"][0]

        with self.assertRaises(ValueError):
            trainer._get_per_token_logps_and_entropies(
                model,
                torch.tensor([[1, 1, 2]]),
                torch.ones(1, 3),
                1,
            )


if __name__ == "__main__":
    unittest.main()
