"""Clipped group-relative loss, with two updates per rollout group."""

import math
from pathlib import Path

import torch
from transformers import TrainerCallback

from pg_trainer import SafetyTRLTrainer as PGTrainer
from pg_scoring import score_call


def clipped_loss(scores, old, advantage, total, epsilon):
    ratio = torch.exp(scores - old)
    direct = ratio * advantage
    bounded = ratio.clamp(1 - epsilon, 1 + epsilon) * advantage
    return -torch.minimum(direct, bounded).sum() / total


class TrialRetention(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        from checkpoint_retention import prune_checkpoints
        removed = prune_checkpoints(args.output_dir, 3)
        if removed:
            print("Pruned trial checkpoints:", removed, flush=True)
        return control


class SafetyTRLTrainer(PGTrainer):
    def __init__(self, **kwargs):
        self._reuse_batch = None
        self._reuse_pending = None
        self._reuse_completed = 0
        super().__init__(**kwargs)
        # Verified Drive retention runs after the project checkpoint save.

    def restore_reuse(self, payload):
        if payload is None:
            self._reuse_batch = None
            self._reuse_pending = None
            self._reuse_completed = 0
            return

        if payload["completed"] != 1:
            raise ValueError("Expected one completed update on saved group")

        batch = payload["batch"]
        if not batch["group"] or batch["num_items_in_batch"] <= 0:
            raise ValueError("Invalid saved rollout group")

        for candidate in batch["group"]:
            for call in candidate["calls"]:
                old = call["old_log_probs"]
                if old.device.type != "cpu":
                    raise ValueError("Saved old probabilities must be on CPU")
                if old.numel() != call["completion_ids"].numel():
                    raise ValueError("Saved probability/token lengths differ")
                if not torch.isfinite(old).all():
                    raise ValueError("Invalid saved old probabilities")

        self._reuse_batch = batch
        self._reuse_pending = dict(payload["pending"])
        self._reuse_completed = payload["completed"]
        print("Restored group: next update is reuse pass 2", flush=True)

    def project_state(self, signature):
        state = super().project_state(signature)
        state["rollout_reuse"] = (
            None if self._reuse_batch is None else {
                "batch": self._reuse_batch,
                "pending": self._reuse_pending,
                "completed": self._reuse_completed,
            }
        )
        return state

    def training_step(self, model, inputs, num_items_in_batch=None):
        if self.args.gradient_accumulation_steps != 1:
            raise RuntimeError("Require one group per optimizer step")

        previous_mode = model.training
        try:
            if self._reuse_batch is None:
                batch = super()._prepare_inputs(inputs)

                # Keep actual generation-policy log-probabilities fixed.
                for candidate in batch["group"]:
                    for call in candidate["calls"]:
                        call["old_log_probs"] = (
                            call["old_log_probs"].detach().cpu().clone()
                        )

                self._reuse_batch = batch
                self._reuse_pending = dict(self.pending)
                self._reuse_completed = 0

            batch = self._reuse_batch
            self.pending = dict(self._reuse_pending)
            reuse_pass = self._reuse_completed + 1
            self.pending.update({
                "objective": "clipped_group_relative_policy_gradient",
                "reuse_pass": reuse_pass,
                "updates_per_rollout": 2,
                "old_probability_source": "recorded_generation",
            })

            total = batch["num_items_in_batch"]
            device = next(model.parameters()).device
            epsilon = float(
                self.safety_config["optimization"]["clip_epsilon"]
            )

            loss_sum = 0.0
            ratio_sum = 0.0
            clipped_count = outside_count = 0
            maximum_log_difference = 0.0

            for candidate, advantage in zip(
                batch["group"], batch["advantages"]
            ):
                for call in candidate["calls"]:
                    scores, _ = score_call(
                        model, call["inputs"],
                        call["completion_ids"], self.temperature,
                    )
                    old = call["old_log_probs"].to(
                        device, dtype=scores.dtype
                    )
                    if scores.shape != old.shape:
                        raise RuntimeError("Probability shapes differ")
                    if not (
                        torch.isfinite(scores).all()
                        and torch.isfinite(old).all()
                    ):
                        raise RuntimeError("Nonfinite probabilities")

                    value = advantage.to(device, dtype=scores.dtype)
                    loss = clipped_loss(
                        scores, old, value, total, epsilon
                    )
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite clipped loss")

                    with torch.no_grad():
                        difference = scores.detach() - old
                        ratio = difference.exp()
                        if not torch.isfinite(ratio).all():
                            raise RuntimeError("Nonfinite probability ratio")

                        maximum_log_difference = max(
                            maximum_log_difference,
                            float(difference.abs().max()),
                        )
                        ratio_sum += float(ratio.sum())
                        outside_count += int((
                            (ratio < 1 - epsilon)
                            | (ratio > 1 + epsilon)
                        ).sum())
                        clipped_count += int((
                            ((ratio < 1 - epsilon) & (value < 0))
                            | ((ratio > 1 + epsilon) & (value > 0))
                        ).sum())

                    self.accelerator.backward(loss)
                    loss_sum += float(loss.detach())
                    del loss, scores, old, ratio, difference

            missing = [
                name
                for name, parameter in model.named_parameters()
                if parameter.requires_grad and parameter.grad is None
            ]
            if missing:
                raise RuntimeError(
                    "Trainable parameters missing gradients: "
                    + repr(missing[:20])
                )

            norms = [
                parameter.grad.detach().float().norm()
                for parameter in model.parameters()
                if parameter.requires_grad and parameter.grad is not None
            ]
            norm = float(torch.stack(norms).norm()) if norms else 0.0
            if not math.isfinite(norm):
                raise RuntimeError("Nonfinite gradient norm")

            self.pending.update({
                "loss": loss_sum,
                "ratio_mean": ratio_sum / total,
                "clip_fraction": clipped_count / total,
                "ratio_outside_clip_bounds_fraction": outside_count / total,
                "current_old_max_abs_logprob": maximum_log_difference,
                "gradient_norm_pre_clip": norm,
            })

            print(
                "Clipped update: pass={}, ratio_mean={:.6f}, "
                "clip_fraction={:.6f}".format(
                    reuse_pass, ratio_sum / total,
                    clipped_count / total,
                ),
                flush=True,
            )

            self._reuse_completed += 1
            if self._reuse_completed == 2:
                self._reuse_batch = None
                self._reuse_pending = None
                self._reuse_completed = 0

            self._metrics["eval"].clear()
            return torch.tensor(loss_sum, device=device)
        finally:
            model.train(previous_mode)
