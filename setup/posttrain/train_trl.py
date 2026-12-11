"""Candidate TRL smoke/pilot entry point; full training remains blocked."""

import argparse
import copy
import importlib.metadata
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import set_seed
from trl import GRPOConfig

from model import load_model, read_config
from monitoring import TrainingMonitor, validate_separation
from run_recording import EventJournal
from simulator_recovery import (
    RestartableSimulatorClient as SimulatorClient,
    RecoveryBudgetStop,
)
from train_grpo import digest, source_hash
from storage_policy import configure_storage, validate_resume_signature, prepare_resume_validation
from pg_trainer import CollectionBudgetStop
from clipped_trainer import SafetyTRLTrainer
from evaluate import ValidationDeferred
from experiment_policy import (
    validate_reward_policy,
    validate_training_manifests,
    validate_trajectory_files,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--validation-manifest")
    parser.add_argument("--benchmark-manifest")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--simulator-python", required=True)
    parser.add_argument("--traj-root", required=True)
    parser.add_argument("--x-display", default="0")
    parser.add_argument("--stage", choices=("smoke", "pilot", "train"), required=True)
    parser.add_argument("--allow-provisional", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--initial-adapter", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--stop-after-updates", type=int)
    args = parser.parse_args()
    import os
    if args.initial_adapter is None and os.environ.get("INITIAL_ADAPTER"):
        args.initial_adapter = Path(os.environ["INITIAL_ADAPTER"])
    if args.resume and args.initial_adapter:
        parser.error("Use resume or initial adapter, not both")

    if args.stage != "train" and not args.allow_provisional:
        parser.error("Smoke/pilot runs require --allow-provisional")
    if args.preflight_only and args.stage != "train":
        parser.error("--preflight-only requires --stage train")

    config = copy.deepcopy(read_config(args.config))
    config["runtime_stage"] = args.stage
    configure_storage(config)
    if os.environ.get("SA_STORAGE_ENABLED") != "1":
        parser.error("Storage-enabled launcher is required")
    checkpoint_interval = config["checkpoint"]["every_optimizer_updates"]
    if type(checkpoint_interval) is not int or checkpoint_interval < 1:
        parser.error("Checkpoint interval must be a positive integer")
    if config["sampling"]["top_p"] != 1 or config["sampling"]["top_k"] != 0:
        parser.error("Scoring requires top_p=1 and top_k=0")
    if (
        config["optimization"]["kl_coefficient"] != 0
        or config["optimization"]["updates_per_collected_batch"] != 2
    ):
        parser.error("Require beta=0 and two updates per group")

    if args.stage == "smoke":
        smoke = config["budget"]["smoke"]
        config["rollout"].update(
            group_size=smoke["group_size"],
            horizon=smoke["horizon"],
        )
        maximum = smoke["optimizer_updates"]
    elif args.stage == "pilot":
        maximum = config["budget"]["pilot_optimizer_updates"]
    else:
        maximum = config["budget"]["initial_total_optimizer_updates"]

    if args.max_updates is not None:
        maximum = args.max_updates
    if maximum < 1 or (
        args.stop_after_updates is not None
        and args.stop_after_updates < 1
    ):
        parser.error("Update counts must be positive")

    starts = json.loads(Path(args.manifest).read_text())
    if not starts or any(row.get("initial_history") for row in starts):
        parser.error("Require a nonempty manifest with replay-derived history")

    validation = (
        args.validation_manifest
        or config["data"].get("validation_manifest")
    )
    validation_rows = (
        json.loads(Path(validation).read_text())
        if validation else None
    )
    if validation_rows is not None:
        if not validation_rows:
            parser.error("Empty validation manifest")
        from one_episode_diagnostic import validate_episode_split
        validate_episode_split(starts, validation_rows, config, args.stage)

    policy_report = None
    manifest_report = None
    benchmark_rows = None

    if args.stage == "train":
        benchmark = (
            args.benchmark_manifest
            or config["data"].get("benchmark_manifest")
        )
        if not benchmark:
            parser.error("Full training requires a benchmark manifest")

        benchmark_rows = json.loads(Path(benchmark).read_text())
        policy_report = validate_reward_policy(config)
        manifest_report = validate_training_manifests(
            config, starts, validation_rows, benchmark_rows
        )
        manifest_report["trajectory_files_checked"] = (
            validate_trajectory_files(
                {
                    "train": starts,
                    "validation": validation_rows,
                    "benchmark": benchmark_rows,
                },
                Path(args.traj_root),
            )
        )

        if args.preflight_only:
            print(json.dumps({
                "reward_policy": policy_report,
                "manifests": manifest_report,
                "full_training_blocked": config["rewards"].get(
                    "block_full_training_until_resolved", True
                ),
            }, indent=2))
            print("FULL-TRAINING DATA/POLICY PREFLIGHT PASSED")
            return

        if config["rewards"].get(
            "block_full_training_until_resolved", True
        ) is not False:
            parser.error(
                "Full training remains blocked while runtime "
                "integration is being completed"
            )

    packages = {
        name: importlib.metadata.version(name)
        for name in (
            "torch", "transformers", "trl", "peft", "accelerate",
            "datasets", "numpy", "Pillow", "PyYAML",
        )
    }
    signature = {
        "backend": "trl-lifecycle-fullsequence-clipped-reuse2-v1",
        "config": digest(config),
        "manifest": digest(starts),
        "validation": digest(validation_rows),
        "benchmark": digest(benchmark_rows),
        "source": source_hash(),
        "packages": packages,
        "trajectory_root": str(
            Path(args.traj_root).expanduser().resolve()
        ),
        "stage": args.stage,
        "max_updates": maximum,
    }

    args.out = args.out.expanduser().resolve()
    state = None
    if args.resume:
        args.resume = args.resume.expanduser().resolve()
        if args.resume.parent != args.out:
            parser.error("Resume in the original output directory")

        state = torch.load(
            args.resume / "safety-state.pt",
            map_location="cpu",
            weights_only=False,
        )
        validate_resume_signature(
            state["signature"], signature, args.resume, args.out
        )

        metadata = json.loads(
            (args.out / "run-trl.json").read_text()
        )
        validate_resume_signature(
            metadata["signature"], signature, args.resume, args.out
        )

        trainer_state = json.loads(
            (args.resume / "trainer_state.json").read_text()
        )
        if trainer_state["global_step"] != state["optimizer_update"]:
            parser.error("Checkpoint counters disagree")
        if (
            state["optimizer_update"] >= maximum
            and not state["monitor"].get("pending_validation")
        ):
            parser.error("Checkpoint already completed the requested budget")

    elif args.out.exists():
        parser.error("Choose a fresh output directory")
    else:
        args.out.mkdir(parents=True)

    if state:
        prepare_resume_validation(args.out, state["optimizer_update"])

    set_seed(config["seed"])
    model, processor, report = load_model(
        config, adapter_path=(args.resume or args.initial_adapter)
    )

    journal = (
        EventJournal.restore(
            args.out / "events.jsonl", state["journal"]
        )
        if state else EventJournal(args.out / "events.jsonl")
    )
    monitor = TrainingMonitor(
        config, state["monitor"] if state else None
    )
    group_size = config["rollout"]["group_size"]

    training_args = GRPOConfig(
        output_dir=str(args.out),
        max_steps=maximum,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        generation_batch_size=group_size,
        num_generations=group_size,
        per_device_eval_batch_size=group_size,
        learning_rate=config["optimization"]["learning_rate"],
        weight_decay=0.0,
        lr_scheduler_type="constant",
        warmup_steps=0,
        max_grad_norm=config["optimization"]["max_gradient_norm"],
        loss_type="dapo",
        beta=0.0,
        num_iterations=1,
        epsilon=config["optimization"]["clip_epsilon"],
        importance_sampling_level="token",
        scale_rewards="group",
        temperature=config["sampling"]["temperature"],
        top_p=1.0,
        top_k=None,
        max_completion_length=config["sampling"]["max_new_tokens"],
        max_prompt_length=None,
        mask_truncated_completions=False,
        use_vllm=False,
        use_liger_loss=False,
        top_entropy_quantile=1.0,
        bf16=True,
        fp16=False,
        # Cached eval-mode scoring does not activate training-mode gradient
        # checkpointing. Measure actual memory usage in the real test.
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        logging_first_step=True,
        report_to=[],
        save_strategy="steps",
        save_steps=(
            config["checkpoint"]["every_optimizer_updates"]
        ),
        save_only_model=False,
        eval_strategy="no",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=config["seed"],
        data_seed=config["seed"],
        ignore_data_skip=True,
        disable_tqdm=False,
    )

    (args.out / "run-trl.json").write_text(json.dumps({
        "signature": signature,
        "config": config,
        "model_report": report,
        "trl_arguments": training_args.to_dict(),
        "status": (
            "structured_experiment"
            if args.stage == "train" else "candidate_provisional"
        ),
        "reward_policy": policy_report,
        "manifest_audit": manifest_report,
        "loss": (
            "clipped group-relative PG; two updates per rollout group"
        ),
        "advantages": (
            "rollout-level population std + configured epsilon"
        ),
        "entropy": (
            "temperature-scaled full vocabulary; generated positions; nats"
        ),
        "checkpoint_interval": (
            config["checkpoint"]["every_optimizer_updates"]
        ),
        "safe_start_coverage_audited": (
            manifest_report is not None
            and manifest_report.get(
                "training_post_mitigation_starts", 0
            ) > 0
        ),
    }, indent=2, default=str) + "\n")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with SimulatorClient(
        args.simulator_python,
        args.traj_root,
        args.out / "simulator.log",
        x_display=args.x_display,
    ) as client:
        trainer = SafetyTRLTrainer(
            safety_config=config,
            starts=starts,
            client=client,
            journal=journal,
            monitor=monitor,
            validation_manifest=validation,
            stop_after_updates=args.stop_after_updates,
            model=model,
            processing_class=processor,
            args=training_args,
            # This row drives the Trainer loop. The simulator collector uses
            # its independently checkpointed starting-manifest cursor.
            train_dataset=Dataset.from_list([{
                "prompt": "simulator-managed rollout group",
            }]),
        )
        trainer.run_signature = signature

        if state:
            trainer.cursor = state["cursor"]
            trainer.order = state["order"]
            trainer.restore_reuse(state["rollout_reuse"])
            journal.write(
                "resume",
                state["optimizer_update"],
                checkpoint=str(args.resume),
            )

        try:
            trainer.train(
                resume_from_checkpoint=(
                    str(args.resume) if args.resume else None
                )
            )
        except (ValidationDeferred, CollectionBudgetStop, RecoveryBudgetStop):
            trainer._save_checkpoint(trainer.model, trial=None)
            trainer.control = trainer.callback_handler.on_save(
                trainer.args, trainer.state, trainer.control
            )
            print(
                "TRAINING BOUNDARY SAVED: update="
                + str(trainer.state.global_step),
                flush=True,
            )
            if trainer.pause_requested:
                raise RuntimeError(
                    "Validation deteriorated; checkpoint saved. "
                    "Diagnose before continuing."
                )
            return
        if trainer.pause_requested:
            raise RuntimeError(
                "Validation deteriorated; checkpoint saved. "
                "Diagnose before continuing."
            )

    print(
        "STRUCTURED TRL RUN COMPLETED"
        if args.stage == "train"
        else "PROVISIONAL TRL RUN COMPLETED",
        flush=True,
    )


if __name__ == "__main__":
    main()
