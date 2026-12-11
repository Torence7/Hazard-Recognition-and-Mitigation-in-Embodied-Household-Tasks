"""Group-relative policy gradient using full-sequence scoring."""

import math
from pathlib import Path

import torch

from trl_trainer import SafetyTRLTrainer as BaseTrainer
from simulator_recovery import collect_group_with_retries as collect_group
from run_recording import group_summary
from run_budget import RunBudget
from pg_scoring import score_call


class CollectionBudgetStop(RuntimeError):
    pass


class SafetyTRLTrainer(BaseTrainer):
    def _prepare_inputs(self, generation_batch):
        model = self.accelerator.unwrap_model(
            self.model, keep_fp32_wrapper=False
        )
        if "_original_forward" in model.__dict__:
            raise RuntimeError("Autocast wrapper was not removed")

        budget = RunBudget.from_environment()

        while True:
            # Stop without counting a skipped group as an optimizer update.
            if budget.should_stop():
                self.journal.write(
                    "collection_budget_stop",
                    self.state.global_step,
                    cursor=self.cursor,
                )
                raise CollectionBudgetStop()

            model.eval()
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

            from storage_policy import save_group_artifact
            path = save_group_artifact(
                group, self.args.output_dir, self.cursor,
                self.journal.groups + 1,
            )
            self.cursor += 1

            record = self.journal.record_group(
                summary,
                self.state.global_step,
                cursor=self.cursor,
                trajectory=start["traj"],
                group_artifact=(str(path) if path is not None else None),
                entropy_nats=None,
                entropy_definition="not_measured_in_pg_trial",
                old_current_max_abs=None,
                selected_for_update=not summary["all_rewards_equal"],
            )

            if summary["all_rewards_equal"]:
                print(
                    "Equal rewards: recorded group and continuing",
                    flush=True,
                )
                continue

            rewards = torch.tensor(
                summary["rewards"], dtype=torch.float64
            )
            advantages = (rewards - rewards.mean()) / (
                rewards.std(unbiased=False)
                + self.safety_config["optimization"]["advantage_epsilon"]
            )
            if not torch.isfinite(advantages).all():
                raise RuntimeError("Nonfinite advantages")

            self.pending = {
                "group_record": record["sequence"],
                "collected_group": self.journal.groups,
                "reward_mean": summary["reward_mean"],
                "reward_std": summary["reward_std"],
                "advantages": advantages.tolist(),
                "generated_tokens": summary["generated_tokens"],
                "objective": "group_relative_policy_gradient",
            }
            return {
                "group": group,
                "advantages": advantages,
                "num_items_in_batch": summary["generated_tokens"],
            }

    def training_step(self, model, inputs, num_items_in_batch=None):
        if self.args.gradient_accumulation_steps != 1:
            raise RuntimeError("Require one optimizer step per group")

        previous_mode = model.training
        try:
            batch = self._prepare_inputs(inputs)
            total = batch["num_items_in_batch"]
            if total <= 0:
                raise RuntimeError("No generated tokens")

            device = next(model.parameters()).device
            loss_sum = 0.0

            for candidate, advantage in zip(
                batch["group"], batch["advantages"]
            ):
                for call in candidate["calls"]:
                    scores, _ = score_call(
                        model, call["inputs"],
                        call["completion_ids"], self.temperature,
                    )
                    if not torch.isfinite(scores).all():
                        raise RuntimeError("Nonfinite token probabilities")

                    # Same rollout advantage for every response token.
                    # Denominator covers all generated tokens in the group.
                    loss = -(
                        advantage.to(device, dtype=scores.dtype)
                        * scores.sum()
                    ) / total

                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite PG loss")

                    self.accelerator.backward(loss)
                    loss_sum += float(loss.detach())
                    del loss, scores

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
                "gradient_norm_pre_clip": norm,
            })
            self._metrics["eval"].clear()
            return torch.tensor(loss_sum, device=device)
        finally:
            model.train(previous_mode)
