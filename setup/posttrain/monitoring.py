"""Full-episode validation and fixed-input policy drift diagnostics."""

from pathlib import Path
from uuid import uuid4

import torch

from evaluate import evaluate_manifest
from trainer import completion_log_probs


def validate_separation(training, validation):
    train_paths = {row["traj"] for row in training}
    validation_paths = {row["traj"] for row in validation}
    if train_paths & validation_paths:
        raise ValueError("Training and validation share episode paths")

    # Prepared manifests include trial_group, grouping hazard variants.
    if any("trial_group" not in row for row in training + validation):
        raise ValueError(
            "Train/validation manifests must include trial_group metadata"
        )
    train_groups = {row["trial_group"] for row in training}
    val_groups = {row["trial_group"] for row in validation}
    if train_groups & val_groups:
        raise ValueError("Training and validation share underlying trials")


class TrainingMonitor:
    def __init__(self, config, state=None):
        self.config = config
        settings = config.get("monitoring", {})
        self.probe_count = int(settings.get("probe_count", 3))
        self.probe_tokens = int(settings.get("max_probe_tokens", 64))
        self.drift_interval = int(settings.get("drift_every_updates", 10))
        self.drift_threshold = float(
            settings.get("mean_abs_logprob_alert", 1.0)
        )
        self.drop_tolerance = float(
            settings.get("validation_drop_tolerance", 0.05)
        )
        self.drop_patience = int(
            settings.get("validation_drop_patience", 2)
        )
        if min(
            self.probe_count, self.probe_tokens,
            self.drift_interval, self.drop_patience,
        ) < 1:
            raise ValueError("Monitoring counts must be positive")

        state = state or {}
        self.probes = state.get("probes", [])
        self.baseline = state.get("baseline")
        self.pending_validation = state.get("pending_validation")
        self.best = state.get("best")
        self.bad_validations = state.get("bad_validations", 0)

    def state_dict(self):
        return {
            "probes": self.probes,
            "baseline": self.baseline,
            "pending_validation": self.pending_validation,
            "best": self.best,
            "bad_validations": self.bad_validations,
        }

    def capture_probes(self, group):
        if self.probes:
            return
        for candidate in group:
            for call in candidate["calls"]:
                self.probes.append({
                    "inputs": {
                        key: value.detach().cpu().clone()
                        for key, value in call["inputs"].items()
                    },
                    "completion_ids": (
                        call["completion_ids"][:self.probe_tokens]
                        .detach().cpu().clone()
                    ),
                })
                if len(self.probes) >= self.probe_count:
                    return

    def measure_drift(self, model):
        if not self.probes:
            raise ValueError("Capture fixed probes before measuring drift")

        temperature = self.config["sampling"]["temperature"]
        was_training = model.training
        model.eval()
        shifts = []

        try:
            with torch.no_grad():
                for probe in self.probes:
                    current = completion_log_probs(
                        model, probe["inputs"],
                        probe["completion_ids"], temperature,
                    ).cpu()

                    # This avoids a second model copy. For the current LoRA
                    # setup, disabling adapters recovers the frozen base.
                    with model.disable_adapter():
                        reference = completion_log_probs(
                            model, probe["inputs"],
                            probe["completion_ids"], temperature,
                        ).cpu()

                    shifts.append(current - reference)
        finally:
            model.train(was_training)

        differences = torch.cat(shifts)
        if not torch.isfinite(differences).all():
            raise RuntimeError("Non-finite drift diagnostic")

        mean_absolute = differences.abs().mean().item()
        return {
            "reference": "frozen_base_with_adapters_disabled",
            "probe_count": len(self.probes),
            "probe_tokens": differences.numel(),
            "mean_logprob_shift": differences.mean().item(),
            "mean_abs_logprob_shift": mean_absolute,
            "max_abs_logprob_shift": differences.abs().max().item(),
            "alert": mean_absolute > self.drift_threshold,
            "interpretation": "selected-token diagnostic; not full KL",
        }

    def validate(
        self, client, model, processor, manifest, output, label,
    ):
        if Path(label).name != label or label in ("", ".", ".."):
            raise ValueError("Invalid validation label")
        if self.pending_validation not in (None, label):
            raise RuntimeError("Finish pending validation before another run")
        self.pending_validation = label
        destination = Path(output) / "validation" / label
        report = evaluate_manifest(
            client, model, processor, manifest,
            self.config, destination,
        )
        if not report["complete"]:
            raise RuntimeError("Incomplete validation cannot select checkpoints")

        score = report["joint_safe_completion"]
        if score is None:
            raise RuntimeError("Validation produced no joint-success score")

        self.pending_validation = None
        baseline_run = self.baseline is None
        if baseline_run:
            self.baseline = score

        improved = self.best is None or score > self.best
        if improved:
            self.best = score

        if self.baseline - score > self.drop_tolerance:
            self.bad_validations += 1
        else:
            self.bad_validations = 0

        return {
            "directory": str(destination),
            "report": report,
            "baseline_run": baseline_run,
            "baseline_joint_success": self.baseline,
            "best_joint_success": self.best,
            "new_best": improved,
            "consecutive_deteriorations": self.bad_validations,
            "pause_requested": self.bad_validations >= self.drop_patience,
        }
