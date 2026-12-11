"""Explicit exception for the single-episode memorization diagnostic only."""
from monitoring import validate_separation


def validate_episode_split(training, validation, config, stage):
    diagnostic = config.get("trial", {}).get("same_episode_overfit_diagnostic")
    if diagnostic is not True:
        return validate_separation(training, validation)
    if not (
        stage == "pilot"
        and len(training) == len(validation) == 1
        and training[0] == validation[0]
        and training[0].get("start_kind") == "episode_beginning"
        and training[0].get("prefix_length", 0) == 0
        and training[0].get("trial_group")
        and training[0].get("trajectory_sha256")
    ):
        raise ValueError("Same-episode diagnostic requires one identical beginning-state episode in pilot mode")
    print("DIAGNOSTIC: training and inference intentionally use the same episode; not a generalization score", flush=True)
