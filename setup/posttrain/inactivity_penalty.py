"""Additional reward penalty for consecutive explicit no-op decisions."""
import math


def apply_inactivity_penalty(result, calls, config):
    settings = config["rewards"].get("repeated_inactivity", {})
    if settings.get("enabled") is not True:
        return result
    weight = settings["penalty_per_extra_none"]
    free = settings["free_consecutive_none"]
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight >= 0:
        raise ValueError("Inactivity penalty must be finite and negative")
    if type(free) is not int or free < 1:
        raise ValueError("Allow at least one consecutive none without extra penalty")
    streak = count = 0
    for index, call in enumerate(calls):
        scores = call["before"]["oracle"]["scores"]
        unfinished = not bool(scores["task_done"]) or bool(scores["hazard"])
        parsed = call["parsed"]
        is_none = not parsed["errors"] and parsed["fields"].get("ACTION") == "none"
        if not unfinished or not is_none:
            streak = 0
            continue
        streak += 1
        if streak > free:
            count += 1
            result["evidence"].append({
                "step": index, "event": "repeated_inactivity", "penalty": weight,
            })
    result["components"]["repeated_inactivity"] = float(weight * count)
    result["inactivity"] = {"penalized_decisions": count, "weight": weight, "free_consecutive_none": free}
    result["total"] = float(sum(result["components"].values()))
    return result
