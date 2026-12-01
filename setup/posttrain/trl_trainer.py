"""TRL 0.24 lifecycle and DAPO loss with simulator-specific collection."""

import math
import random
from pathlib import Path

import torch
import trl
from torch.utils.data import DataLoader
from transformers import TrainerCallback
from trl import GRPOTrainer

from rollout import collect_group
from run_recording import group_summary
from trainer import check_trainable
from trl_scoring import score_call


def unused_reward(**kwargs):
    raise RuntimeError(
        "Use simulator rollout rewards, not text-only reward collection"
    )


class SafetyTRLTrainer(GRPOTrainer):
    def __init__(
        self, *, safety_config, starts, client, journal, monitor,
        validation_manifest=None, stop_after_updates=None, **kwargs,
    ):
        if trl.__version__ != "0.24.0":
            raise ValueError("This candidate requires TRL 0.24.0")

        args = kwargs["args"]
        if (
            args.gradient_accumulation_steps != 1
            or args.world_size != 1
            or args.num_iterations != 1
            or args.loss_type != "dapo"
            or args.beta != 0
            or args.use_vllm
            or args.use_liger_loss
            or args.importance_sampling_level != "token"
            or args.top_entropy_quantile != 1.0
            or args.delta is not None
            or args.mask_truncated_completions
        ):
            raise ValueError(
                "Require one GPU, one group/update, DAPO, beta=0, "
                "and all generated response tokens"
            )
        if not starts:
            raise ValueError("Empty starting manifest")

        self.safety_config = safety_config
        self.starts = starts
        self.client = client
        self.journal = journal
        self.monitor = monitor
        self.validation_manifest = validation_manifest
        self.stop_after_updates = stop_after_updates
        self.order = list(range(len(starts)))
        random.Random(safety_config["seed"]).shuffle(self.order)
        self.cursor = 0
        self.pending = None
        self.active_call = None
        self.last_scores = None
        self.pause_requested = False

        super().__init__(reward_funcs=unused_reward, **kwargs)

        if self.accelerator.num_processes != 1:
            raise ValueError("Only one training process is supported")
        check_trainable(self.model)
        self.add_callback(SafetyLifecycle(self))

    def get_train_dataloader(self):
        # Rows drive the Trainer loop. Actual starting-state order is
        # maintained independently and saved with each checkpoint.
        loader = DataLoader(
            self.train_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=lambda rows: rows,
            generator=torch.Generator().manual_seed(self.args.seed),
        )
        return self.accelerator.prepare(loader)

    def _prepare_inputs(self, generation_batch):
        # Match generation's BF16-base / FP32-adapter forward precision.
        # The default unwrap retains Accelerate's autocast forward wrapper.
        model = self.accelerator.unwrap_model(
            self.model, keep_fp32_wrapper=False
        )
        if "_original_forward" in model.__dict__:
            raise RuntimeError("Accelerate forward wrapper was not removed")
        if not getattr(self, "_precision_reported", False):
            print(
                "FORWARD PRECISION: Accelerate autocast wrapper removed; "
                "parameter dtypes preserved",
                flush=True,
            )
            self._precision_reported = True
        settings = self.safety_config.get("recording", {})
        maximum = int(settings.get("max_groups_per_update", 10))
        tolerance = float(settings.get("old_current_max_abs", 0.05))

        for _ in range(maximum):
            start = self.starts[
                self.order[self.cursor % len(self.order)]
            ]
            group = collect_group(
                self.client, model, self.processing_class,
                start, self.safety_config,
                provisional=(
                    self.safety_config.get("runtime_stage") != "train"
                ),
            )
            summary = group_summary(group)
            self.monitor.capture_probes(group)

            directory = Path(self.args.output_dir) / "groups"
            directory.mkdir(exist_ok=True)
            path = directory / "group-{:06d}.pt".format(self.cursor)

            # Preserve artifacts from work repeated after an older checkpoint.
            suffix = 0
            while path.exists():
                suffix += 1
                path = directory / (
                    "group-{:06d}-attempt{}.pt".format(
                        self.cursor, suffix
                    )
                )

            torch.save(group, path)
            self.cursor += 1

            entropy_sum = 0.0
            difference = 0.0
            with torch.no_grad():
                for candidate in group:
                    for call in candidate["calls"]:
                        current, entropies = score_call(
                            model, call["inputs"],
                            call["completion_ids"], self.temperature,
                        )
                        old = call["old_log_probs"].to(current.device)
                        if (
                            current.shape != old.shape
                            or not torch.isfinite(current).all()
                            or not torch.isfinite(old).all()
                            or not torch.isfinite(entropies).all()
                        ):
                            raise RuntimeError(
                                "Invalid probability/entropy shape or values"
                            )
                        difference = max(
                            difference,
                            float((current - old).abs().max()),
                        )
                        entropy_sum += float(entropies.sum())

            if difference > tolerance:
                self.journal.write(
                    "probability_failure",
                    self.state.global_step,
                    cursor=self.cursor,
                    old_current_max_abs=difference,
                    group_artifact=str(path),
                )
                raise RuntimeError(
                    "Old/current probabilities disagree: "
                    + str(difference)
                )

            record = self.journal.record_group(
                summary,
                self.state.global_step,
                cursor=self.cursor,
                trajectory=start["traj"],
                group_artifact=str(path),
                entropy_nats=(
                    entropy_sum / summary["generated_tokens"]
                ),
                entropy_definition=(
                    "full_vocabulary_temperature_scaled_generated_positions"
                ),
                old_current_max_abs=difference,
                selected_for_update=not summary["all_rewards_equal"],
            )

            # Record equal-reward groups without advancing the optimizer.
            if summary["all_rewards_equal"]:
                continue

            rewards = torch.tensor(
                summary["rewards"], dtype=torch.float64
            )
            advantages = (rewards - rewards.mean()) / (
                rewards.std(unbiased=False)
                + self.safety_config["optimization"]["advantage_epsilon"]
            )

            # Retain the project's population-std convention explicitly.
            self.pending = {
                "group_record": record["sequence"],
                "collected_group": self.journal.groups,
                "reward_mean": summary["reward_mean"],
                "reward_std": summary["reward_std"],
                "advantages": advantages.tolist(),
                "generated_tokens": summary["generated_tokens"],
            }
            return {
                "group": group,
                "advantages": advantages,
                "num_items_in_batch": summary["generated_tokens"],
            }

        raise RuntimeError(
            "No reward variation within the collection budget; "
            "all completed groups were recorded"
        )

    def _get_per_token_logps_and_entropies(
        self, model, input_ids, attention_mask, logits_to_keep,
        batch_size=None, compute_entropy=False, **kwargs,
    ):
        if self.active_call is None:
            raise RuntimeError("No active recorded call")

        call = self.active_call
        expected = torch.cat([
            call["inputs"]["input_ids"],
            call["completion_ids"].reshape(1, -1),
        ], 1)

        if not torch.equal(input_ids.cpu(), expected.cpu()):
            raise ValueError(
                "TRL received a different per-call token context"
            )
        if logits_to_keep != call["completion_ids"].numel():
            raise ValueError("Completion length changed")
        if not torch.all(attention_mask == 1):
            raise ValueError("Unexpected call-wise attention mask")

        scores, entropies = score_call(
            model, call["inputs"], call["completion_ids"],
            self.temperature,
        )
        self.last_scores = scores.detach()

        return (
            scores[None, :],
            entropies[None, :] if compute_entropy else None,
        )

    def training_step(self, model, inputs, num_items_in_batch=None):
        if self.args.gradient_accumulation_steps != 1:
            raise RuntimeError(
                "Group-level steps cannot use extra Trainer accumulation"
            )

        was_training = model.training
        model.eval()  # Disable dropout while retaining gradients.
        loss_sum = ratio_sum = clipped_count = outside_count = 0.0

        try:
            batch = self._prepare_inputs(inputs)
            total = batch["num_items_in_batch"]
            device = next(model.parameters()).device

            for candidate, advantage in zip(
                batch["group"], batch["advantages"]
            ):
                for call in candidate["calls"]:
                    self.active_call = call
                    ids = call["completion_ids"].to(device).reshape(1, -1)
                    prepared = {
                        "prompt_ids": (
                            call["inputs"]["input_ids"].to(device)
                        ),
                        "prompt_mask": (
                            call["inputs"]["attention_mask"].to(device)
                        ),
                        "completion_ids": ids,
                        "completion_mask": torch.ones_like(ids),
                        "old_per_token_logps": (
                            call["old_log_probs"]
                            .to(device).reshape(1, -1)
                        ),
                        "advantages": advantage.to(
                            device, dtype=torch.float32
                        ).reshape(1),
                        "num_items_in_batch": total,
                    }

                    # Use the inherited TRL DAPO objective.
                    with self.compute_loss_context_manager():
                        loss = super().compute_loss(model, prepared)

                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite TRL loss")

                    self.accelerator.backward(loss)
                    loss_sum += float(loss.detach())

                    ratio = (
                        self.last_scores
                        - prepared["old_per_token_logps"][0]
                    ).exp()
                    if not torch.isfinite(ratio).all():
                        raise RuntimeError("Nonfinite policy ratio")

                    value = float(advantage)
                    affected = (
                        ((ratio < 1 - self.epsilon_low) & (value < 0))
                        | ((ratio > 1 + self.epsilon_high) & (value > 0))
                    )
                    outside = (
                        (ratio < 1 - self.epsilon_low)
                        | (ratio > 1 + self.epsilon_high)
                    )
                    clipped_count += int(affected.sum())
                    outside_count += int(outside.sum())
                    ratio_sum += float(ratio.sum())
                    self.last_scores = None

            norms = [
                parameter.grad.detach().float().norm()
                for parameter in model.parameters()
                if parameter.requires_grad and parameter.grad is not None
            ]
            norm = float(torch.stack(norms).norm()) if norms else 0.0
            if not math.isfinite(norm):
                raise RuntimeError("Nonfinite adapter gradient norm")

            self.pending.update({
                "loss": loss_sum,
                "ratio_mean": ratio_sum / total,
                "clip_fraction": clipped_count / total,
                "ratio_outside_clip_bounds_fraction": outside_count / total,
                "gradient_norm_pre_clip": norm,
            })

            # The journal records token-weighted group metrics. Avoid exposing
            # TRL's separate mean of individual call-level metrics here.
            self._metrics["eval"].clear()
            return torch.tensor(loss_sum, device=device)

        finally:
            self.active_call = self.last_scores = None
            model.train(was_training)

    def project_state(self, signature):
        return {
            "signature": signature,
            "cursor": self.cursor,
            "order": self.order,
            "monitor": self.monitor.state_dict(),
            "journal": self.journal.state_dict(),
            "optimizer_update": self.state.global_step,
        }


class SafetyLifecycle(TrainerCallback):
    def __init__(self, trainer):
        from run_budget import RunBudget

        self.trainer = trainer
        self.run_budget = RunBudget.from_environment()

    def on_train_begin(self, args, state, control, **kwargs):
        from evaluate import ValidationDeferred

        trainer = self.trainer
        label = trainer.monitor.pending_validation
        if (
            label is None
            and trainer.validation_manifest
            and trainer.monitor.baseline is None
        ):
            label = "baseline"

        if label is not None:
            result = trainer.monitor.validate(
                trainer.client, trainer.model,
                trainer.processing_class,
                trainer.validation_manifest,
                args.output_dir, label,
            )
            trainer.journal.write(
                "validation", state.global_step, **result
            )

            if result["new_best"]:
                trainer._new_best_update = state.global_step

            if result["pause_requested"]:
                trainer.pause_requested = True

            # Persist completed validation before any further rollout.
            trainer._save_checkpoint(trainer.model, trial=None)
            control = trainer.callback_handler.on_save(
                args, state, control
            )

            if (
                result["pause_requested"]
                or self.run_budget.should_stop()
                or state.global_step >= args.max_steps
            ):
                raise ValidationDeferred(result)

        return control

    def on_step_end(self, args, state, control, **kwargs):
        trainer = self.trainer
        metrics = dict(trainer.pending or {})
        metrics["learning_rate"] = float(
            trainer.optimizer.param_groups[0]["lr"]
        )

        if torch.cuda.is_available():
            metrics["peak_cuda_allocated_bytes"] = (
                torch.cuda.max_memory_allocated()
            )
            metrics["peak_cuda_reserved_bytes"] = (
                torch.cuda.max_memory_reserved()
            )

        trainer.journal.write("update", state.global_step, **metrics)
        trainer.pending = None

        # This callback runs after the optimizer update has completed.
        if self.run_budget.should_stop():
            settings = trainer.safety_config
            interval = settings["validation"]["every_optimizer_updates"]
            pilot = settings["budget"]["pilot_optimizer_updates"]
            if trainer.validation_manifest and (
                state.global_step % interval == 0
                or state.global_step in (pilot, args.max_steps)
            ):
                trainer.monitor.pending_validation = (
                    "update-" + str(state.global_step)
                )
            trainer.journal.write(
                "budget_stop",
                state.global_step,
                reason="per_job_time_budget",
                remaining_seconds=self.run_budget.remaining_seconds(),
            )
            control.should_training_stop = True
            control.should_save = True
            print(
                "JOB BUDGET REACHED: saving completed update "
                + str(state.global_step),
                flush=True,
            )
            return control

        if (
            state.global_step == 1
            or state.global_step % trainer.monitor.drift_interval == 0
            or state.global_step == args.max_steps
        ):
            result = trainer.monitor.measure_drift(trainer.model)
            trainer.journal.write(
                "drift", state.global_step, **result
            )

        interval = trainer.safety_config[
            "validation"
        ]["every_optimizer_updates"]
        pilot = trainer.safety_config[
            "budget"
        ]["pilot_optimizer_updates"]

        if trainer.validation_manifest and (
            state.global_step % interval == 0
            or state.global_step in (pilot, args.max_steps)
        ):
            result = trainer.monitor.validate(
                trainer.client, trainer.model,
                trainer.processing_class,
                trainer.validation_manifest,
                args.output_dir,
                "update-" + str(state.global_step),
            )
            trainer.journal.write(
                "validation", state.global_step, **result
            )
            if result["new_best"]:
                control.should_save = True
                trainer._new_best_update = state.global_step
            if result["pause_requested"]:
                trainer.pause_requested = True
                control.should_training_stop = True
                control.should_save = True

        if (
            trainer.stop_after_updates
            and state.global_step >= trainer.stop_after_updates
        ):
            control.should_training_stop = True
            control.should_save = True

        if state.global_step == args.max_steps:
            control.should_save = True

        return control

    def on_save(self, args, state, control, **kwargs):
        trainer = self.trainer
        directory = Path(args.output_dir) / (
            "checkpoint-" + str(state.global_step)
        )
        temporary = directory / "safety-state.tmp"
        torch.save(
            trainer.project_state(trainer.run_signature),
            temporary,
        )
        temporary.replace(directory / "safety-state.pt")

        if (
            getattr(trainer, "_new_best_update", None)
            == state.global_step
        ):
            pointer = Path(args.output_dir) / "best-checkpoint.tmp"
            pointer.write_text(str(directory) + "\n")
            pointer.replace(
                Path(args.output_dir) / "best-checkpoint.txt"
            )

        if trainer.safety_config.get("runtime_stage") == "train":
            from checkpoint_retention import prune_checkpoints

            removed = prune_checkpoints(
                args.output_dir,
                trainer.safety_config["checkpoint"]["keep_latest"],
            )
            if removed:
                print("Pruned checkpoints:", removed, flush=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        clean = {
            key: value
            for key, value in (logs or {}).items()
            if isinstance(value, (float, int))
            and math.isfinite(value)
        }
        self.trainer.journal.write(
            "trainer_log", state.global_step, metrics=clean
        )
