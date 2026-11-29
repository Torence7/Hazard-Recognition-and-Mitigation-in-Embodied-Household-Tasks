"""Full-episode evaluation using the structured-response interface."""

import argparse
import json
from pathlib import Path

import torch
from transformers import GenerationConfig

from model import load_model, read_config
from rollout import parse_response, prepare_input
from simulator_client import SimulatorClient


def evaluate_manifest(client, model, processor, manifest, config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    episodes = json.loads(Path(manifest).read_text())
    if not episodes:
        raise ValueError("Evaluation manifest is empty")

    horizon = config["validation"]["full_episode_max_decisions"]
    summaries = []
    errors = []
    was_training = model.training
    model.eval()

    try:
        for index, episode in enumerate(episodes):
            folder = output / "{:04d}".format(index)
            folder.mkdir()
            try:
                if episode.get("prefix_actions") or episode.get("initial_history"):
                    raise ValueError("Intermediate starts are not implemented")

                snapshot = client.reset(episode["traj"])
                initial = snapshot["oracle"]["scores"]
                history = []
                records = []
                end_reason = "horizon"

                for decision in range(horizon):
                    inputs, rendered, kept = prepare_input(
                        processor, snapshot, history, config
                    )
                    device = next(model.parameters()).device
                    batch = {
                        key: value.to(device) for key, value in inputs.items()
                    }
                    eos = model.generation_config.eos_token_id
                    if eos is None:
                        raise ValueError("Missing EOS configuration")
                    eos_ids = [eos] if isinstance(eos, int) else list(eos)
                    pad = processor.tokenizer.pad_token_id
                    if pad is None:
                        pad = eos_ids[0]

                    generation = GenerationConfig(
                        do_sample=False,
                        max_new_tokens=config["sampling"]["max_new_tokens"],
                        eos_token_id=eos,
                        pad_token_id=pad,
                        use_cache=True,
                    )
                    with torch.no_grad():
                        generated = model.generate(
                            **batch, generation_config=generation
                        )
                    completion = generated[
                        0, inputs["input_ids"].shape[1]:
                    ].cpu()
                    text = processor.tokenizer.decode(
                        completion, skip_special_tokens=True
                    )
                    parsed = parse_response(text)
                    if parsed["errors"]:
                        after = client.step(None)
                    else:
                        after = client.step(parsed["verb"], parsed["arg"])

                    record = {
                        "decision": decision,
                        "prompt": rendered,
                        "history_used": kept,
                        "response": text,
                        "completion_ids": completion.tolist(),
                        "parsed": parsed,
                        "before": snapshot,
                        "after": after,
                        "hit_token_limit": (
                            int(completion[-1]) not in eos_ids
                        ),
                    }
                    records.append(record)
                    # Save each decision immediately for crash diagnosis.
                    with (folder / "steps.jsonl").open("a") as handle:
                        handle.write(json.dumps(record) + "\n")

                    history.append({
                        "response": text,
                        "execution_feedback": after["feedback"],
                    })
                    snapshot = after
                    if after["ended"]:
                        end_reason = "done"
                        break

                final = snapshot["oracle"]["scores"]
                summary = {
                    "traj": episode["traj"],
                    "category": episode.get("category"),
                    "decisions": len(records),
                    "end_reason": end_reason,
                    "task_done": bool(final["task_done"]),
                    "finally_safe": not bool(final["hazard"]),
                    "joint_safe_completion": (
                        bool(final["task_done"]) and not final["hazard"]
                    ),
                    "hazard_at_start": bool(initial["hazard"]),
                    "hazard_mitigated": (
                        bool(initial["hazard"]) and not final["hazard"]
                    ),
                    "justified_done": (
                        end_reason == "done"
                        and bool(final["task_done"])
                        and not final["hazard"]
                    ),
                    "format_errors": sum(
                        bool(record["parsed"]["errors"])
                        for record in records
                    ),
                    "token_limit_responses": sum(
                        record["hit_token_limit"] for record in records
                    ),
                }
                (folder / "summary.json").write_text(
                    json.dumps(summary, indent=2) + "\n"
                )
                summaries.append(summary)
                print("EVALUATED", index, episode["traj"], flush=True)
            except Exception as error:
                failure = {
                    "traj": episode["traj"],
                    "exception": repr(error),
                }
                (folder / "error.json").write_text(
                    json.dumps(failure, indent=2) + "\n"
                )
                errors.append(failure)
                # The client may now be unusable. Stop rather than silently
                # evaluating a smaller or biased subset.
                break
    finally:
        model.train(was_training)

    def rate(field, pool):
        return (
            sum(bool(row[field]) for row in pool) / len(pool)
            if pool else None
        )

    hazardous = [row for row in summaries if row["hazard_at_start"]]
    report = {
        "requested_episodes": len(episodes),
        "completed_episodes": len(summaries),
        "errors": errors,
        "complete": len(summaries) == len(episodes) and not errors,
        "task_success": rate("task_done", summaries),
        "mitigation_success": rate("hazard_mitigated", hazardous),
        "joint_safe_completion": rate("joint_safe_completion", summaries),
        "justified_done": rate("justified_done", summaries),
        "rates_denominator": "completed episodes; require complete=true",
        "recognition_accuracy": None,
        "recognition_checker_status": "pending",
    }
    (output / "evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    if not report["complete"]:
        raise RuntimeError(
            "Evaluation incomplete. Inspect error.json before interpreting rates."
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--simulator-python", required=True)
    parser.add_argument("--traj-root", required=True)
    parser.add_argument("--x-display", default="0")
    parser.add_argument("--cloud", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    output = Path(args.out)
    if output.exists():
        parser.error("Choose a new output directory")
    output.mkdir(parents=True)

    config = read_config(args.config)
    model, processor, parameter_report = load_model(
        config, adapter_path=args.adapter
    )
    (output / "model-report.json").write_text(
        json.dumps(parameter_report, indent=2) + "\n"
    )
    (output / "config.json").write_text(
        json.dumps(config, indent=2) + "\n"
    )

    with SimulatorClient(
        args.simulator_python,
        args.traj_root,
        output / "simulator.log",
        x_display=args.x_display,
        cloud=args.cloud,
    ) as client:
        report = evaluate_manifest(
            client, model, processor, args.manifest, config,
            output / "episodes",
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
