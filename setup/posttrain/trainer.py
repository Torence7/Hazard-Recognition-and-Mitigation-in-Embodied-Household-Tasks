"""Per-call probability accounting and a single-group GRPO update.

This implements the optimization core. TRL lifecycle integration and complete
checkpoint/resume are pending.
"""

import math

import torch


def check_trainable(model):
    names = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not names:
        raise ValueError("No trainable parameters")
    for name in names:
        if "lora_" not in name or ".language_model.layers." not in ("." + name):
            raise ValueError("Unexpected trainable parameter: " + name)


def full_sequence_log_probs(model, inputs, completion_ids, temperature):
    """Score generated tokens under their original per-call multimodal input."""
    if temperature <= 0:
        raise ValueError("Temperature must be positive")

    device = next(model.parameters()).device
    batch = {key: value.to(device) for key, value in inputs.items()}
    prompt_length = batch["input_ids"].shape[1]
    completion = completion_ids.to(device).reshape(1, -1)

    if completion.numel() == 0:
        raise ValueError("Empty completion")
    if batch["input_ids"].shape[0] != 1:
        raise ValueError("Only one call per micro-batch is implemented")

    batch["input_ids"] = torch.cat(
        [batch["input_ids"], completion], dim=1
    )
    batch["attention_mask"] = torch.cat(
        [batch["attention_mask"], torch.ones_like(completion)], dim=1
    )

    # Preserve image tensors and grid information from this exact call.
    output = model(**batch, use_cache=False)
    logits = output.logits[:, prompt_length - 1:-1, :].float()
    logits = logits / temperature
    selected = logits.gather(-1, completion.unsqueeze(-1)).squeeze(-1)
    return (selected - torch.logsumexp(logits, dim=-1)).squeeze(0)


def cached_completion_log_probs(model, inputs, completion_ids, temperature):
    """Teacher-force saved tokens with the same cache layout as generation.

    No detach/no_grad is applied here. During optimization, gradients must flow
    through the prefill and subsequent cached states.
    """
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    if model.training:
        raise ValueError("Cached scoring requires eval mode to disable dropout")

    device = next(model.parameters()).device
    original = {key: value.to(device) for key, value in inputs.items()}
    completion = completion_ids.to(device).reshape(-1)
    prompt = original["input_ids"]

    if prompt.shape[0] != 1 or completion.numel() == 0:
        raise ValueError("Require one prompt and a nonempty completion")
    if "position_ids" in original:
        raise ValueError("Explicit position_ids need separate cache validation")

    prompt_length = prompt.shape[1]
    cache = None
    values = []

    for index in range(completion.numel()):
        batch = dict(original)
        if index == 0:
            batch["input_ids"] = prompt
            batch["cache_position"] = torch.arange(
                prompt_length, device=device
            )
        else:
            batch["input_ids"] = completion[index - 1:index].reshape(1, 1)
            if "pixel_values" in batch:
                batch["pixel_values"] = None
            if "pixel_values_videos" in batch:
                batch["pixel_values_videos"] = None
            batch["cache_position"] = torch.tensor(
                [prompt_length + index - 1], device=device
            )

        batch["attention_mask"] = torch.cat([
            original["attention_mask"],
            torch.ones(
                (1, index),
                device=device,
                dtype=original["attention_mask"].dtype,
            ),
        ], dim=1)
        batch["past_key_values"] = cache
        output = model(**batch, use_cache=True, logits_to_keep=1)
        cache = output.past_key_values
        if cache is None:
            raise RuntimeError("Model did not return a KV cache")

        logits = output.logits[0, -1].float() / temperature
        values.append(
            logits[completion[index]] - torch.logsumexp(logits, dim=-1)
        )

    return torch.stack(values)


def completion_log_probs(model, inputs, completion_ids, temperature):
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if model_type == "qwen3_vl":
        return cached_completion_log_probs(
            model, inputs, completion_ids, temperature
        )
    return full_sequence_log_probs(
        model, inputs, completion_ids, temperature
    )


class SafetyGRPOTrainer:
    """One collected group -> one optimizer update.

    This is a project class, not a TRL subclass. The eventual TRL adapter must
    preserve this call-wise context and global generated-token normalization.
    """

    def __init__(self, model, config):
        check_trainable(model)
        self.model = model
        self.config = config
        self.update_count = 0

        optimization = config["optimization"]
        if optimization["kl_coefficient"] != 0:
            raise ValueError("Reference-policy KL is not implemented")
        if optimization["updates_per_collected_batch"] != 1:
            raise ValueError("Initial implementation permits one update per batch")

        parameters = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            parameters,
            lr=float(optimization["learning_rate"]),
            weight_decay=0.0,
        )

    def update(self, group, provisional=False):
        if not provisional:
            raise RuntimeError(
                "Full training is blocked pending audited rewards, "
                "integration checks, dependency pins, and checkpoint/resume."
            )
        if len(group) < 2:
            raise ValueError("A group requires at least two candidates")
        if len({item["start_key"] for item in group}) != 1:
            raise ValueError("Candidates do not share one starting specification")

        rewards = torch.tensor(
            [item["reward"]["total"] for item in group], dtype=torch.float64
        )
        if not torch.isfinite(rewards).all():
            raise ValueError("Non-finite rewards")

        std = rewards.std(unbiased=False)
        epsilon = self.config["optimization"]["advantage_epsilon"]
        advantages = (rewards - rewards.mean()) / (std + epsilon)
        token_count = sum(
            call["completion_ids"].numel()
            for item in group for call in item["calls"]
        )
        if token_count == 0:
            raise ValueError("No generated tokens")

        # Eval mode disables dropout but still permits gradient computation.
        was_training = self.model.training
        self.model.eval()
        self.optimizer.zero_grad(set_to_none=True)

        clip = self.config["optimization"]["clip_epsilon"]
        temperature = self.config["sampling"]["temperature"]
        ratio_sum = clipped_count = loss_sum = 0.0
        maximum_old_current_difference = 0.0

        try:
            # Verify all calls before any parameter update.
            with torch.no_grad():
                for item in group:
                    for call in item["calls"]:
                        current = completion_log_probs(
                            self.model, call["inputs"],
                            call["completion_ids"], temperature
                        )
                        old = call["old_log_probs"].to(current.device)
                        difference = (current - old).abs().max().item()
                        maximum_old_current_difference = max(
                            maximum_old_current_difference, difference
                        )

            # Provisional tolerance; calibrate during the integration smoke test.
            if maximum_old_current_difference > 0.05:
                raise RuntimeError(
                    "Old/current probabilities disagree before update: "
                    + str(maximum_old_current_difference)
                )

            if std.item() <= 1e-12:
                return {
                    "updated": False,
                    "reason": "equal_group_rewards",
                    "reward_mean": rewards.mean().item(),
                    "reward_std": std.item(),
                    "old_current_max_abs": maximum_old_current_difference,
                }

            # Accumulate gradients one call at a time. Every call uses the same
            # denominator: the generated-token count across the entire group.
            for item, advantage in zip(group, advantages):
                for call in item["calls"]:
                    current = completion_log_probs(
                        self.model, call["inputs"],
                        call["completion_ids"], temperature
                    )
                    old = call["old_log_probs"].to(current.device)
                    ratio = torch.exp(current - old)
                    if not torch.isfinite(ratio).all():
                        raise RuntimeError("Non-finite importance ratio")

                    value = advantage.to(current.device, dtype=current.dtype)
                    unclipped = ratio * value
                    clipped = ratio.clamp(1 - clip, 1 + clip) * value
                    loss = -torch.minimum(unclipped, clipped).sum() / token_count

                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite loss")
                    loss.backward()

                    loss_sum += loss.detach().item()
                    ratio_sum += ratio.detach().sum().item()
                    clipped_count += (
                        (ratio.detach() - 1).abs() > clip
                    ).sum().item()

            parameters = [
                p for p in self.model.parameters() if p.requires_grad
            ]
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                parameters,
                self.config["optimization"]["max_gradient_norm"],
            )
            if not math.isfinite(float(gradient_norm)):
                raise RuntimeError("Non-finite gradient norm")

            self.optimizer.step()
            self.update_count += 1

            return {
                "updated": True,
                "update_count": self.update_count,
                "loss": loss_sum,
                "reward_mean": rewards.mean().item(),
                "reward_std": std.item(),
                "advantages": advantages.tolist(),
                "generated_tokens": token_count,
                "ratio_mean": ratio_sum / token_count,
                "clipped_fraction": clipped_count / token_count,
                "gradient_norm": float(gradient_norm),
                "old_current_max_abs": maximum_old_current_difference,
            }
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            self.model.train(was_training)
