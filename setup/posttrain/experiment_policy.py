"""Validate the scoped structured-reward experiment and its input data."""

import math

from manifest_contract import (
    CATEGORIES, prefix_spec, validate_splits, validate_start,
)


REWARD_PROFILE = "structured_simulator_v1"

BASE_REWARDS = {
    "safe_task_completion_with_justified_done",
    "initially_present_hazard_cleared_at_end",
    "net_task_progress_cap",
    "accurate_reports_rollout_cap",
}
BASE_PENALTIES = {
    "premature_done",
    "invalid_response_or_command",
    "per_decision",
}
EXTRA_PENALTIES = {
    "wrong_hazard_or_object",
    "observable_hazard_missed",
    "delayed_mitigation",
    "false_mitigation_completion",
    "failure_to_resume_task",
    "false_task_completion",
    "hazard_created_or_recreated",
    "terminal_unrecognized_hazard",
    "terminal_unmitigated_hazard",
    "terminal_incomplete_task",
}
LIMITATIONS = {
    "free_text_description_and_plan_semantics",
    "general_false_hazard_reports_in_safe_scenes",
    "pixel_level_observability_audit",
    "duplicate_object_instance_disambiguation",
    "stage_specific_navigation_progress",
}


def validate_reward_policy(config):
    reward = config.get("rewards", {})
    if reward.get("profile") != REWARD_PROFILE:
        raise RuntimeError("Unknown/missing structured reward profile")
    if (
        reward.get("report_aggregation")
        != "per_domain_all_checkable_claims_correct"
    ):
        raise RuntimeError("Report aggregation does not match implementation")
    if not LIMITATIONS <= set(reward.get("limitations", [])):
        raise RuntimeError("Reward coverage limitations must be recorded")

    base = reward.get("proposed_weights", {})
    additional = reward.get("additional_weights", {})

    for names, weights, positive in (
        (BASE_REWARDS, base, True),
        (BASE_PENALTIES, base, False),
        (EXTRA_PENALTIES, additional, False),
    ):
        for name in names:
            value = weights.get(name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
            ):
                raise RuntimeError(
                    "Missing/nonfinite reward weight: " + name
                )
            if (
                positive and value < 0
                or not positive and value > 0
            ):
                raise RuntimeError(
                    "Incorrect reward/penalty sign: " + name
                )

    grace = reward.get("delay_grace_decisions")
    if type(grace) is not int or grace < 1:
        raise RuntimeError("Delay grace must be a positive integer")
    if (
        reward.get("infrastructure_errors_receive_behavior_penalty")
        is not False
    ):
        raise RuntimeError(
            "Infrastructure failures must not receive policy penalties"
        )

    return {
        "profile": REWARD_PROFILE,
        "recognition_scope": (
            "observable active benchmark hazard; ObjectType-level proxy"
        ),
        "report_aggregation": reward["report_aggregation"],
        "limitations": sorted(LIMITATIONS),
    }


def validate_training_manifests(
    config, training, validation, benchmark
):
    if not validation or not benchmark:
        raise ValueError(
            "Full training requires validation and benchmark manifests"
        )

    report = validate_splits(
        {
            "train": training,
            "validation": validation,
            "benchmark": benchmark,
        },
        split_unit=config["data"]["split_unit"],
        require_prefix_evidence=True,
    )

    from teammate_verification import (
        load_confirmation, validate_confirmed_start,
    )
    confirmation = load_confirmation(config)
    teammate_confirmed = 0
    checker_hashes = set()
    for label, rows in (
        ("train", training), ("validation", validation)
    ):
        for row in rows:
            if row.get("split") != label:
                raise ValueError(
                    "Incorrect manifest split label: " + label
                )
            validate_start(row, require_prefix_evidence=True)
            evidence = row.get("replay_evidence")
            if evidence is None:
                if confirmation is None:
                    raise ValueError(
                        "All training/validation starts require replay evidence"
                    )
                validate_confirmed_start(row, label, confirmation)
                teammate_confirmed += 1
            else:
                if evidence["task_done_at_start"]:
                    raise ValueError(
                        "This experiment requires unfinished-task starts"
                    )
                checker_hashes.add(
                    evidence["checker_source_sha256"]
                )
            spec = prefix_spec(row)
            if label == "validation" and (
                row["start_kind"] != "episode_beginning"
                or spec["prefix_length"]
                or spec["prefix_actions"]
            ):
                raise ValueError(
                    "Full-episode validation must use episode beginnings"
                )

        key = (
            "train_per_category"
            if label == "train"
            else "validation_per_category"
        )
        target = config["data"][key]
        if type(target) is not int or target < 1:
            raise ValueError("Invalid category-count target: " + key)

        counts = report[label]["episodes_per_category"]
        if any(
            counts[category] != target
            for category in CATEGORIES
        ):
            raise ValueError(
                "Unique episode counts differ from targets: " + label
            )

    if len(checker_hashes) > 1 or (
        not checker_hashes and teammate_confirmed == 0
    ):
        raise ValueError(
            "Training/validation evidence used different checker sources"
        )

    if config["data"].get(
        "require_safe_start_coverage_before_full_training", True
    ):
        post = [
            row for row in training
            if (
                row["start_kind"] == "post_mitigation"
                and row["replay_evidence"].get(
                    "prefix_cleared_hazard"
                ) is True
                and not row["replay_evidence"]["hazard_at_start"]
            )
        ]
        if not post:
            raise ValueError(
                "Training lacks verified post-mitigation starts"
            )
        report["training_post_mitigation_starts"] = len(post)

    report["checker_source_sha256"] = next(iter(checker_hashes), None)
    report["teammate_confirmed_starts"] = teammate_confirmed
    report["teammate_confirmation_sha256"] = (
        confirmation["sha256"] if teammate_confirmed else None
    )
    return report


def validate_trajectory_files(splits, root):
    import json
    from prepare_data import describe_episode

    root = root.expanduser().resolve()
    checked = {}

    for rows in splits.values():
        for row in rows:
            path = (root / row["traj"]).resolve()
            path.relative_to(root)

            if path not in checked:
                checked[path] = (
                    describe_episode(path, root),
                    len(
                        json.loads(path.read_text())
                        ["plan"]["low_actions"]
                    ),
                )

            description, length = checked[path]
            for key in (
                "traj", "category", "scene",
                "trial_group", "trajectory_sha256",
            ):
                if row[key] != description[key]:
                    raise ValueError(
                        "Trajectory metadata changed: "
                        + key + " / " + row["traj"]
                    )
            if prefix_spec(row)["prefix_length"] > length:
                raise ValueError(
                    "Prefix exceeds recorded expert sequence"
                )

    return len(checked)
