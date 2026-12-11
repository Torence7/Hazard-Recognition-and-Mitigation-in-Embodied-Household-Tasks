import os
import torch
from contextlib import nullcontext

def score_call(model, inputs, completion_ids, temperature):
    """Full-sequence scoring with gradients and no generation cache."""
    device = next(model.parameters()).device
    completion = completion_ids.to(device).reshape(1, -1)
    count = completion.shape[1]
    assert count > 0

    batch = {
        key: value.to(device)
        for key, value in inputs.items()
    }
    assert "position_ids" not in batch

    # Predict the recorded answer, without giving each token its own target.
    batch["input_ids"] = torch.cat([
        batch["input_ids"], completion[:, :-1],
    ], dim=1)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])

    if "token_type_ids" in batch:
        values = batch["token_type_ids"]
        batch["token_type_ids"] = torch.cat([
            values, values.new_zeros((1, count - 1)),
        ], dim=1)

    # Standard model checkpointing operates in training mode.
    model.train()
    assert model.is_gradient_checkpointing, (
        "Gradient checkpointing is not enabled"
    )

    # Avoid introducing random dropout differences.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout) and module.p != 0:
            raise RuntimeError("This diagnostic requires dropout zero")

    offload = os.environ.get("PG_OFFLOAD_CPU", "0") == "1"
    context = (
        torch.autograd.graph.save_on_cpu(pin_memory=True)
        if offload else nullcontext()
    )

    with context:
        output = model(
            **batch,
            use_cache=False,
            logits_to_keep=count,
        )
        logits = output.logits[0].float() / temperature
        assert logits.shape[0] == count

        # Gather target logits without constructing a full log-softmax tensor.
        scores = logits.gather(
            1, completion.reshape(-1, 1)
        ).squeeze(1) - torch.logsumexp(logits, dim=-1)

        # Entropy is not needed for this memory diagnostic.
        entropies = scores.detach().new_zeros(scores.shape)

    return scores, entropies
