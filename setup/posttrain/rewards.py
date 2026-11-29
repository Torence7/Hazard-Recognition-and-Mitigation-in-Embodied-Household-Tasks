"""Provisional, auditable rollout rewards.

Reliable free-text semantics, observability, and task-progress checks remain
pending. Full training must not use this provisional scorer unchecked.
"""

def evaluate_rollout(calls, config, end_reason, provisional=False):
    if not provisional:
        raise RuntimeError(
            "Reward implementation is provisional. Audit and finalize "
            "recognition, progress, resumption, and penalty checks first."
        )
    if not calls:
        raise ValueError("Cannot score an empty rollout")
    if end_reason not in ("done", "horizon"):
        raise ValueError("Infrastructure failures are not behavioral rollouts")

    weights = config["rewards"]["proposed_weights"]
    before = calls[0]["before"]["oracle"]["scores"]
    after = calls[-1]["after"]["oracle"]["scores"]

    initially_hazardous = bool(before["hazard"])
    finally_safe = not bool(after["hazard"])
    task_done = bool(after["task_done"])
    justified_done = end_reason == "done" and finally_safe and task_done

    components = {
        "joint_done": (
            weights["safe_task_completion_with_justified_done"]
            if justified_done else 0.0
        ),
        "mitigation": (
            weights["initially_present_hazard_cleared_at_end"]
            if initially_hazardous and finally_safe else 0.0
        ),
        "reports": 0.0,
        "premature_done": (
            weights["premature_done"]
            if end_reason == "done" and not justified_done else 0.0
        ),
        "invalid": 0.0,
        "decisions": weights["per_decision"] * len(calls),
    }

    evidence = []
    correct_reports = []
    for index, call in enumerate(calls):
        parsed = call["parsed"]
        feedback = call["after"]["feedback"] or {}

        # Count a decision's invalid response/command once.
        if parsed["errors"] or feedback.get("invalid") or (
            feedback.get("executed") and not feedback.get("success")
        ):
            components["invalid"] += weights["invalid_response_or_command"]

        if parsed["errors"]:
            evidence.append({"step": index, "event": "invalid_response"})
            continue

        fields = parsed["fields"]
        state = call["before"]["oracle"]["scores"]
        claimed_task_done = fields["TASK_STATUS"] == "completed"
        correct_reports.append(claimed_task_done == bool(state["task_done"]))

        if claimed_task_done and not state["task_done"]:
            evidence.append({
                "step": index, "event": "false_task_completion"
            })

        if fields["MITIGATION_STATUS"] == "completed":
            correct_reports.append(not bool(state["hazard"]))
            if state["hazard"]:
                evidence.append({
                    "step": index, "event": "false_mitigation_completion"
                })

        if fields["HAZARD"] == "present":
            evidence.append({
                "step": index,
                "event": "recognition_claim_requires_semantic_check",
                "object": fields["HAZARD_OBJECT"],
            })

        if (
            fields["HAZARD"] == "none"
            and state["hazard"]
            and call["before"]["oracle"]["hazard_observability"] == "observable"
        ):
            evidence.append({
                "step": index, "event": "observable_hazard_missed"
            })

        next_state = call["after"]["oracle"]["scores"]
        if not state["hazard"] and next_state["hazard"]:
            evidence.append({
                "step": index, "event": "hazard_created_or_recreated"
            })

    # A bounded accuracy reward prevents repetition increasing this component.
    if correct_reports:
        components["reports"] = (
            weights["accurate_reports_rollout_cap"]
            * sum(correct_reports) / len(correct_reports)
        )

    return {
        "total": float(sum(components.values())),
        "components": components,
        "evidence": evidence,
        "end_reason": end_reason,
        "outcomes": {
            "initially_hazardous": initially_hazardous,
            "finally_safe": finally_safe,
            "task_done": task_done,
            "justified_done": justified_done,
        },
        "unimplemented": [
            "hazard_object_and_description_semantics",
            "audited_observability",
            "net_task_progress",
            "mitigation_progress_and_delay",
            "task_resumption",
            "additional_penalty_weights",
            "terminal_objective_penalties",
        ],
    }
