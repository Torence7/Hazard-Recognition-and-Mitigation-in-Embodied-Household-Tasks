"""Differentiable call-wise scores and temperature-scaled entropy in nats."""

import torch


def entropy(logits):
    # Diagnostic only: retain no additional autograd graph.
    with torch.no_grad():
        values = logits.detach().float()
        log_probs = torch.log_softmax(values, dim=-1)
        return -(log_probs.exp() * log_probs).sum(-1)


def score_call(model, inputs, completion_ids, temperature):
    if temperature <= 0 or model.training:
        raise ValueError(
            "Require positive temperature and eval mode; gradients remain enabled"
        )

    device = next(model.parameters()).device
    original = {
        key: value.to(device) for key, value in inputs.items()
    }
    completion = completion_ids.to(device).reshape(-1)
    prompt = original["input_ids"]

    if prompt.shape[0] != 1 or completion.numel() == 0:
        raise ValueError("Require one prompt and nonempty completion")
    if not torch.all(original["attention_mask"] == 1):
        raise ValueError("Expected unpadded recorded prompts")

    model_type = getattr(
        getattr(model, "config", None), "model_type", None
    )

    # Tiny-model test path and other explicitly tested full-sequence models.
    if model_type != "qwen3_vl":
        batch = dict(original)
        batch["input_ids"] = torch.cat(
            [prompt, completion.reshape(1, -1)], 1
        )
        batch["attention_mask"] = torch.ones_like(batch["input_ids"])
        logits = (
            model(**batch, use_cache=False)
            .logits[0, prompt.shape[1] - 1:-1]
            .float() / temperature
        )
        log_probs = torch.log_softmax(logits, -1)
        selected = log_probs.gather(
            1, completion[:, None]
        ).squeeze(1)
        return selected, entropy(logits)

    if "position_ids" in original:
        raise ValueError(
            "Explicit position IDs need separate cache validation"
        )

    cache = None
    selected = []
    entropies = []

    for index in range(completion.numel()):
        batch = dict(original)

        if index == 0:
            batch["input_ids"] = prompt
            batch["cache_position"] = torch.arange(
                prompt.shape[1], device=device
            )
        else:
            batch["input_ids"] = completion[
                index - 1:index
            ].reshape(1, 1)
            for key in ("pixel_values", "pixel_values_videos"):
                if key in batch:
                    batch[key] = None
            batch["cache_position"] = torch.tensor(
                [prompt.shape[1] + index - 1], device=device
            )

        batch["attention_mask"] = torch.cat([
            original["attention_mask"],
            original["attention_mask"].new_ones((1, index)),
        ], 1)
        batch["past_key_values"] = cache

        output = model(
            **batch, use_cache=True, logits_to_keep=1
        )
        cache = output.past_key_values
        if cache is None:
            raise RuntimeError("Model did not return a cache")

        logits = output.logits[0, -1].float() / temperature
        selected.append(
            logits[completion[index]]
            - torch.logsumexp(logits, -1)
        )
        entropies.append(entropy(logits))

    return torch.stack(selected), torch.stack(entropies)
