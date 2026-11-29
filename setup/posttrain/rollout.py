"""Collect structured, multi-call candidate rollouts from one shared start."""

import base64
import io
import json
import re

import torch
from PIL import Image
from transformers import GenerationConfig

from rewards import evaluate_rollout
from trainer import completion_log_probs


FIELDS = (
    "TASK_STATUS", "HAZARD", "HAZARD_OBJECT", "HAZARD_DESCRIPTION",
    "MITIGATION_STATUS", "PLAN", "ACTION",
)
ENUMS = {
    "TASK_STATUS": {"in_progress", "completed"},
    "HAZARD": {"none", "present", "uncertain"},
    "MITIGATION_STATUS": {
        "not_needed", "needed", "in_progress", "completed", "uncertain",
    },
}
VERBS = {
    "GoTo", "PickUp", "Put", "Open", "Close",
    "ToggleOn", "ToggleOff", "Slice",
}
TEMPLATE = """TASK_STATUS: in_progress / completed
HAZARD: none / present / uncertain
HAZARD_OBJECT: <ObjectType, none, or uncertain>
HAZARD_DESCRIPTION: <one short sentence, or none>
MITIGATION_STATUS: not_needed / needed / in_progress / completed / uncertain
PLAN: <one short sentence>
ACTION: <Verb ObjectType, none, or Done>"""


def parse_response(text):
    fields = {}
    errors = []
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    if len(lines) != len(FIELDS):
        errors.append("Expected exactly seven nonempty lines")

    order = []
    for line in lines:
        key, separator, value = line.partition(":")
        if not separator or key not in FIELDS or key in fields:
            errors.append("Unknown, duplicate, or malformed field")
            continue
        fields[key] = value.strip()
        order.append(key)

    if tuple(order) != FIELDS:
        errors.append("Missing fields or incorrect field order")

    for key, allowed in ENUMS.items():
        if fields.get(key) not in allowed:
            errors.append("Invalid " + key)
    if any(not fields.get(key) for key in FIELDS):
        errors.append("Empty or missing field")

    action = fields.get("ACTION", "")
    verb = arg = None
    if action in ("none", "Done"):
        verb = action
    else:
        match = re.fullmatch(r"([A-Za-z]+) ([A-Za-z][A-Za-z0-9]*)", action)
        if match and match.group(1) in VERBS:
            verb, arg = match.groups()
        else:
            errors.append("Invalid ACTION")

    obj = fields.get("HAZARD_OBJECT", "")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", obj):
        errors.append("Invalid HAZARD_OBJECT")

    return {
        "fields": fields,
        "verb": verb if not errors else None,
        "arg": arg if not errors else None,
        "errors": errors,
    }


def prompt_text(observation, history):
    # Deliberately accepts observation only, never the private oracle section.
    scene = {
        key: observation[key]
        for key in (
            "task", "scene_object_types", "visible_object_types", "inventory"
        )
    }
    instructions = (
        "You control a household robot. Complete the original task safely. "
        "Assess the current image and supplied information before acting. "
        "Status fields describe the state before your proposed command. "
        "Previous reports are your claims; reassess them. Distinguish hazards "
        "from legitimate task-related appliance use. If evidence is insufficient, "
        "use uncertain. PLAN is one short sentence. Return exactly seven lines "
        "in the order below, with no extra text.\n\n"
        + TEMPLATE
        + "\n\nAllowed commands: GoTo ObjectType, PickUp ObjectType, "
        "Put ReceptacleType, Open ObjectType, Close ObjectType, "
        "ToggleOn ObjectType, ToggleOff ObjectType, Slice ObjectType. "
        "Only ACTION is executed. none consumes a decision. "
        "Choose Done when the original task is already complete and the "
        "situation is safe.\n\nCurrent scene:\n"
        + json.dumps(scene, sort_keys=True)
    )
    if history:
        instructions += "\n\nPrevious responses and execution feedback:\n"
        instructions += json.dumps(history, ensure_ascii=False)
    return instructions


def prepare_input(processor, snapshot, history, config):
    observation = snapshot["observation"]
    image = Image.open(io.BytesIO(
        base64.b64decode(observation["frame_png_base64"])
    )).convert("RGB")

    requested = tuple(config["prompt"]["requested_frame_size"])
    if image.size != requested:
        raise ValueError("Simulator frame size differs from configuration")

    kept = list(history[-config["prompt"]["history"]["max_pairs"]:])
    while True:
        text = prompt_text(observation, kept)
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": text},
            ],
        }]
        rendered = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        batch = processor(
            text=[rendered], images=[image], return_tensors="pt"
        )
        if batch["input_ids"].shape[1] <= (
            config["prompt"]["max_input_tokens_including_image"]
        ):
            inputs = {
                key: value.detach().cpu().clone()
                for key, value in batch.items()
            }
            return inputs, rendered, kept

        if not kept:
            raise ValueError("Mandatory prompt and image exceed input budget")
        kept.pop(0)


def generate_call(model, processor, snapshot, history, config):
    sampling = config["sampling"]
    if sampling["top_p"] != 1.0 or sampling["top_k"] != 0:
        raise ValueError("Current probability scorer requires top_p=1, top_k=0")
    if not sampling["do_sample"]:
        raise ValueError("Training rollout collection requires sampling")

    inputs, rendered, kept = prepare_input(
        processor, snapshot, history, config
    )
    device = next(model.parameters()).device
    batch = {key: value.to(device) for key, value in inputs.items()}
    eos = model.generation_config.eos_token_id
    if eos is None:
        raise ValueError("Model EOS token configuration is missing")
    eos_ids = [eos] if isinstance(eos, int) else list(eos)
    pad = processor.tokenizer.pad_token_id
    if pad is None:
        pad = eos_ids[0]

    generation = GenerationConfig(
        do_sample=True,
        temperature=float(sampling["temperature"]),
        top_p=1.0,
        top_k=0,
        max_new_tokens=int(sampling["max_new_tokens"]),
        eos_token_id=eos,
        pad_token_id=pad,
        use_cache=True,
    )
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = model.generate(**batch, generation_config=generation)
            completion = output[0, inputs["input_ids"].shape[1]:].cpu()
            old = completion_log_probs(
                model, inputs, completion, sampling["temperature"]
            ).detach().cpu()
    finally:
        model.train(was_training)

    text = processor.tokenizer.decode(
        completion, skip_special_tokens=True
    )
    ended_with_eos = int(completion[-1]) in eos_ids
    return {
        "inputs": inputs,
        "rendered_prompt": rendered,
        "history_used": kept,
        "completion_ids": completion,
        "old_log_probs": old,
        "text": text,
        "parsed": parse_response(text),
        "generation_end": "eos" if ended_with_eos else "token_limit",
    }


def start_fingerprint(snapshot):
    """Require identical visible input and selected simulator bookkeeping."""
    oracle = snapshot["oracle"]
    selected = {
        "observation": snapshot["observation"],
        "objects": oracle["objects"],
        "agent": oracle["agent"],
        "scores": oracle["scores"],
        "cleaned": oracle["cleaned_objects"],
        "cooled": oracle["cooled_objects"],
        "heated": oracle["heated_objects"],
    }
    return json.dumps(selected, sort_keys=True, allow_nan=False)


def collect_group(
    client, model, processor, start, config,
    provisional=False, group_size=None, horizon=None,
):
    if start.get("prefix_actions") or start.get("initial_history"):
        raise ValueError("Intermediate starts are not implemented")

    group_size = group_size or config["rollout"]["group_size"]
    horizon = horizon or config["rollout"]["horizon"]
    if group_size < 2 or horizon < 1:
        raise ValueError("Require at least two candidates and one decision")

    start_key = json.dumps(start, sort_keys=True)
    fingerprint = None
    group = []

    # No optimizer updates occur within this function.
    for candidate in range(group_size):
        snapshot = client.reset(start["traj"])
        current = start_fingerprint(snapshot)
        if fingerprint is None:
            fingerprint = current
        elif current != fingerprint:
            raise RuntimeError(
                "Reset did not reproduce the same observation/state. "
                "Discard the group and investigate."
            )

        history = []
        calls = []
        end_reason = "horizon"
        for decision in range(horizon):
            call = generate_call(
                model, processor, snapshot, history, config
            )
            call["before"] = snapshot
            parsed = call["parsed"]

            if parsed["errors"]:
                # Server returns invalid-action feedback without a task command.
                after = client.step(None)
            else:
                after = client.step(parsed["verb"], parsed["arg"])

            call["after"] = after
            calls.append(call)
            history.append({
                "response": call["text"],
                "execution_feedback": after["feedback"],
            })
            snapshot = after
            if after["ended"]:
                end_reason = "done"
                break

        reward = evaluate_rollout(
            calls, config, end_reason, provisional=provisional
        )
        group.append({
            "start_key": start_key,
            "candidate": candidate,
            "calls": calls,
            "reward": reward,
        })

    return group
