"""Provisional GRPO smoke/pilot entry point.

Full training remains blocked until rewards and integration are audited.
"""

import argparse
import copy
import hashlib
import json
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from model import load_model, read_config
from monitoring import TrainingMonitor, validate_separation
from rollout import collect_group
from simulator_client import SimulatorClient
from trainer import SafetyGRPOTrainer


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True).encode()
    ).hexdigest()


def source_hash():
    """Fingerprint Python sources involved in the training experiment."""
    root = Path(__file__).resolve().parent
    checksum = hashlib.sha256()
    files = list(root.glob("*.py"))
    files += [
        root.parent / "common.py",
        root.parent / "smoke_live.py",
    ]
    for path in sorted(files):
        checksum.update(path.name.encode())
        checksum.update(path.read_bytes())
    return checksum.hexdigest()


def random_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_random_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    path, model, processor, trainer, scheduler,
    signature, cursor, order, monitor_state=None,
):
    if path.exists():
        raise FileExistsError(str(path))
    path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(
        prefix=".checkpoint-", dir=str(path.parent)
    ) as temporary:
        staged = Path(temporary) / "checkpoint"
        staged.mkdir()
        model.save_pretrained(staged / "adapter")
        processor.save_pretrained(staged / "processor")
        torch.save({
            "signature": signature,
            "optimizer": trainer.optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "update_count": trainer.update_count,
            "cursor": cursor,
            "order": order,
            "rng": random_state(),
            "monitor": monitor_state,
        }, staged / "training-state.pt")
        (staged / "metadata.json").write_text(json.dumps({
            "signature": signature,
            "update_count": trainer.update_count,
            "cursor": cursor,
        }, indent=2) + "\n")
        staged.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--validation-manifest")
    parser.add_argument("--simulator-python", required=True)
    parser.add_argument("--traj-root", required=True)
    parser.add_argument("--x-display", default="0")
    parser.add_argument("--cloud", action="store_true")
    parser.add_argument("--stage", choices=("smoke", "pilot"), required=True)
    parser.add_argument("--allow-provisional", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not args.allow_provisional:
        parser.error(
            "Only provisional integration experiments are currently supported. "
            "Use --allow-provisional to acknowledge incomplete rewards/checks."
        )
    if args.out.exists() and not args.resume:
        parser.error("Choose a new output directory for a new experiment")
    if args.resume and not (
        args.resume / "training-state.pt"
    ).is_file():
        parser.error("Resume checkpoint is missing training-state.pt")

    config = copy.deepcopy(read_config(args.config))
    if args.stage == "smoke":
        config["rollout"]["group_size"] = config["budget"]["smoke"]["group_size"]
        config["rollout"]["horizon"] = config["budget"]["smoke"]["horizon"]
        target_updates = config["budget"]["smoke"]["optimizer_updates"]
    else:
        target_updates = config["budget"]["pilot_optimizer_updates"]

    manifest = json.loads(Path(args.manifest).read_text())
    if not manifest:
        parser.error("Manifest is empty")
    for start in manifest:
        if start.get("initial_history"):
            parser.error("Prefix history must be derived from replay")

    validation_manifest = (
        args.validation_manifest
        or config["data"].get("validation_manifest")
    )
    validation_rows = None
    if validation_manifest:
        validation_manifest = str(
            Path(validation_manifest).expanduser().resolve()
        )
        validation_rows = json.loads(Path(validation_manifest).read_text())
        if not validation_rows:
            parser.error("Validation manifest is empty")
        validate_separation(manifest, validation_rows)

    signature = {
        "config": digest(config),
        "manifest": digest(manifest),
        "validation_manifest": (
            digest(validation_rows) if validation_rows else None
        ),
        "source": source_hash(),
        "trajectory_root": str(Path(args.traj_root).expanduser().resolve()),
        "stage": args.stage,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "groups").mkdir(exist_ok=True)

    run_metadata_path = args.out / "run.json"
    if run_metadata_path.exists():
        previous = json.loads(run_metadata_path.read_text())
        if previous["signature"] != signature:
            raise ValueError("Output directory belongs to a different experiment")

    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])

    adapter = args.resume / "adapter" if args.resume else None
    model, processor, parameter_report = load_model(
        config, adapter_path=adapter
    )
    trainer = SafetyGRPOTrainer(model, config)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        trainer.optimizer, lr_lambda=lambda step: 1.0
    )

    order = list(range(len(manifest)))
    random.shuffle(order)
    cursor = 0
    monitor = TrainingMonitor(config)
    if args.resume:
        # Load only our own trusted experiment checkpoint.
        state = torch.load(
            args.resume / "training-state.pt",
            map_location="cpu",
            weights_only=False,
        )
        if state["signature"] != signature:
            raise ValueError("Checkpoint configuration/data/source mismatch")
        trainer.optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        trainer.update_count = state["update_count"]
        cursor, order = state["cursor"], state["order"]
        monitor = TrainingMonitor(config, state.get("monitor"))
        restore_random_state(state["rng"])

    (args.out / "run.json").write_text(json.dumps({
        "signature": signature,
        "config": config,
        "model_report": parameter_report,
        "provisional": True,
        "validation_during_training": (
            "enabled" if validation_manifest else "no_manifest_supplied"
        ),
        "initial_policy_drift_monitoring": "fixed_probe_diagnostic",
    }, indent=2) + "\n")

    initial_cursor = cursor
    max_attempts = max(10, 5 * target_updates)
    torch.cuda.reset_peak_memory_stats()

    with SimulatorClient(
        args.simulator_python,
        args.traj_root,
        args.out / "simulator.log",
        x_display=args.x_display,
        cloud=args.cloud,
    ) as client:
        if validation_manifest and monitor.baseline is None:
            baseline = monitor.validate(
                client, model, processor, validation_manifest,
                args.out, "baseline",
            )
            with (args.out / "monitoring.jsonl").open("a") as handle:
                handle.write(json.dumps({
                    "update": trainer.update_count,
                    "validation": baseline,
                }) + "\n")

        while trainer.update_count < target_updates:

            if cursor - initial_cursor >= max_attempts:
                raise RuntimeError(
                    "Too many groups without completing the update budget. "
                    "Inspect equal rewards and candidate diversity."
                )

            start = manifest[order[cursor % len(order)]]
            group = collect_group(
                client, model, processor, start, config,
                provisional=True,
            )
            group_path = args.out / "groups" / "{:06d}.pt".format(cursor)
            # On resume an unfinished group may be regenerated. Preserve the
            # earlier artifact instead of overwriting it.
            if group_path.exists():
                suffix = 1
                while group_path.with_name(
                    group_path.stem + "-retry{}".format(suffix) + ".pt"
                ).exists():
                    suffix += 1
                group_path = group_path.with_name(
                    group_path.stem + "-retry{}".format(suffix) + ".pt"
                )
            torch.save(group, group_path)

            monitor.capture_probes(group)
            before_update_drift = None
            if trainer.update_count == 0:
                before_update_drift = monitor.measure_drift(model)

            metrics = trainer.update(group, provisional=True)
            if before_update_drift is not None:
                metrics["initial_drift"] = before_update_drift

            cursor += 1
            if metrics["updated"]:
                scheduler.step()
                checkpoint = args.out / "checkpoints" / (
                    "update-{:06d}".format(trainer.update_count)
                )
                validation_result = None
                if (
                    trainer.update_count == 1
                    or trainer.update_count % monitor.drift_interval == 0
                    or trainer.update_count == target_updates
                ):
                    metrics["drift"] = monitor.measure_drift(model)

                interval = config["validation"]["every_optimizer_updates"]
                if validation_manifest and (
                    trainer.update_count % interval == 0
                    or trainer.update_count == target_updates
                ):
                    validation_result = monitor.validate(
                        client, model, processor, validation_manifest,
                        args.out, "update-{}".format(trainer.update_count),
                    )
                    metrics["validation"] = validation_result

                # Provisional smoke/pilot saves every completed update.
                save_checkpoint(
                    checkpoint, model, processor, trainer, scheduler,
                    signature, cursor, order,
                    monitor_state=monitor.state_dict(),
                )

                if validation_result and validation_result["new_best"]:
                    pointer = args.out / "best-checkpoint.txt"
                    temporary = pointer.with_suffix(".tmp")
                    temporary.write_text(str(checkpoint) + "\n")
                    temporary.replace(pointer)

            metrics.update({
                "cursor": cursor,
                "trajectory": start["traj"],
                "group_artifact": str(group_path),
                "peak_cuda_allocated_bytes": (
                    torch.cuda.max_memory_allocated()
                ),
                "peak_cuda_reserved_bytes": (
                    torch.cuda.max_memory_reserved()
                ),
            })
            with (args.out / "metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(metrics) + "\n")
            print(json.dumps(metrics), flush=True)
            validation_result = metrics.get("validation") or {}
            if validation_result.get("pause_requested"):
                raise RuntimeError(
                    "Repeated validation deterioration. Checkpoint saved; "
                    "pause and inspect rewards and policy behavior."
                )

    print("PROVISIONAL EXPERIMENT COMPLETED", flush=True)


if __name__ == "__main__":
    main()
