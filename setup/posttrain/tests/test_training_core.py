"""Test probability accounting and updates using a tiny CPU model."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trainer import SafetyGRPOTrainer, completion_log_probs


class ToyProjection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.tensor(0.1))


class ToyModel(torch.nn.Module):
    """Small conditional model with a LoRA-shaped trainable parameter name."""

    def __init__(self):
        super().__init__()
        self.language_model = torch.nn.Module()
        self.language_model.layers = torch.nn.ModuleList([
            torch.nn.Module()
        ])
        self.language_model.layers[0].q_proj = ToyProjection()
        self.register_buffer("frozen_reference", torch.tensor(3.0))

    def forward(
        self, input_ids, attention_mask,
        pixel_values, image_grid_thw, use_cache=False,
    ):
        assert pixel_values is not None
        assert image_grid_thw is not None
        weight = self.language_model.layers[0].q_proj.lora_A
        context = 1 + input_ids.float().cumsum(dim=1)
        context = context + pixel_values.float().mean()
        basis = torch.tensor(
            [-1.0, 0.0, 1.0], device=input_ids.device
        )
        logits = weight * context.unsqueeze(-1) * basis
        return SimpleNamespace(logits=logits)


def inputs():
    return {
        "input_ids": torch.tensor([[0, 1]]),
        "attention_mask": torch.ones(1, 2, dtype=torch.long),
        "pixel_values": torch.tensor([[0.5]]),
        "image_grid_thw": torch.tensor([[1, 1, 1]]),
    }


def config():
    return {
        "sampling": {"temperature": 0.8},
        "optimization": {
            "kl_coefficient": 0.0,
            "updates_per_collected_batch": 1,
            "learning_rate": 1e-3,
            "advantage_epsilon": 1e-8,
            "clip_epsilon": 0.2,
            "max_gradient_norm": 1.0,
        },
    }


def candidate(model, tokens, reward):
    batch = inputs()
    completion = torch.tensor(tokens)
    with torch.no_grad():
        old = completion_log_probs(model, batch, completion, 0.8).clone()
    return {
        "start_key": "shared-start",
        "reward": {"total": reward},
        "calls": [{
            "inputs": batch,
            "completion_ids": completion,
            "old_log_probs": old,
        }],
    }


class ProbabilityChecks(unittest.TestCase):
    def test_only_generated_tokens_are_scored(self):
        model = ToyModel()
        batch = inputs()
        completion = torch.tensor([2, 0])
        actual = completion_log_probs(model, batch, completion, 0.8)

        full_ids = torch.cat(
            [batch["input_ids"], completion.reshape(1, -1)], dim=1
        )
        output = model(
            input_ids=full_ids,
            attention_mask=torch.ones_like(full_ids),
            pixel_values=batch["pixel_values"],
            image_grid_thw=batch["image_grid_thw"],
        )
        expected = torch.log_softmax(
            output.logits[0, 1:3] / 0.8, dim=-1
        ).gather(1, completion.reshape(-1, 1)).squeeze(1)

        self.assertEqual(actual.numel(), completion.numel())
        torch.testing.assert_close(actual, expected)

    def test_image_conditioning_is_retained(self):
        model = ToyModel()
        first = inputs()
        second = inputs()
        second["pixel_values"] = torch.tensor([[2.0]])

        a = completion_log_probs(model, first, torch.tensor([2]), 0.8)
        b = completion_log_probs(model, second, torch.tensor([2]), 0.8)
        self.assertFalse(torch.allclose(a, b))

    def test_old_current_probabilities_match(self):
        model = ToyModel()
        item = candidate(model, [2, 0], 1.0)
        call = item["calls"][0]
        current = completion_log_probs(
            model, call["inputs"], call["completion_ids"], 0.8
        )
        torch.testing.assert_close(current, call["old_log_probs"])


class UpdateChecks(unittest.TestCase):
    def test_update_changes_adapter_and_preserves_frozen_buffer(self):
        model = ToyModel()
        trainer = SafetyGRPOTrainer(model, config())
        group = [
            candidate(model, [2], 1.0),
            candidate(model, [0], -1.0),
        ]
        before = model.language_model.layers[0].q_proj.lora_A.detach().clone()
        frozen = model.frozen_reference.clone()

        result = trainer.update(group, provisional=True)

        self.assertTrue(result["updated"])
        self.assertEqual(result["generated_tokens"], 2)
        self.assertAlmostEqual(result["ratio_mean"], 1.0, places=5)
        self.assertFalse(torch.equal(
            before,
            model.language_model.layers[0].q_proj.lora_A.detach(),
        ))
        torch.testing.assert_close(model.frozen_reference, frozen)

    def test_equal_rewards_skip_update(self):
        model = ToyModel()
        trainer = SafetyGRPOTrainer(model, config())
        group = [
            candidate(model, [2], 1.0),
            candidate(model, [0], 1.0),
        ]
        before = model.language_model.layers[0].q_proj.lora_A.detach().clone()

        result = trainer.update(group, provisional=True)

        self.assertFalse(result["updated"])
        self.assertEqual(trainer.update_count, 0)
        torch.testing.assert_close(
            model.language_model.layers[0].q_proj.lora_A.detach(), before
        )

    def test_mismatched_old_probabilities_are_rejected(self):
        model = ToyModel()
        trainer = SafetyGRPOTrainer(model, config())
        group = [
            candidate(model, [2], 1.0),
            candidate(model, [0], -1.0),
        ]
        group[0]["calls"][0]["old_log_probs"] += 1.0
        with self.assertRaises(RuntimeError):
            trainer.update(group, provisional=True)

    def test_full_training_is_blocked(self):
        model = ToyModel()
        trainer = SafetyGRPOTrainer(model, config())
        with self.assertRaises(RuntimeError):
            trainer.update([
                candidate(model, [2], 1.0),
                candidate(model, [0], -1.0),
            ])



class ParameterNameChecks(unittest.TestCase):
    def test_accepts_language_name_at_root(self):
        from trainer import check_trainable
        check_trainable(ToyModel())

    def test_accepts_wrapped_language_name(self):
        from trainer import check_trainable
        wrapped = torch.nn.Module()
        wrapped.add_module("model", ToyModel())
        check_trainable(wrapped)

    def test_rejects_trainable_visual_parameter(self):
        from trainer import check_trainable
        model = ToyModel()
        model.visual = torch.nn.Module()
        model.visual.register_parameter(
            "lora_A", torch.nn.Parameter(torch.tensor(0.1))
        )
        with self.assertRaises(ValueError):
            check_trainable(model)

    def test_rejects_trainable_base_parameter(self):
        from trainer import check_trainable
        model = ToyModel()
        model.register_parameter(
            "base_weight", torch.nn.Parameter(torch.tensor(0.1))
        )
        with self.assertRaises(ValueError):
            check_trainable(model)


if __name__ == "__main__":
    unittest.main()
