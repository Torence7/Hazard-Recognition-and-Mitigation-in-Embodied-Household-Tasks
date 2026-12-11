"""Propose expert-prefix starts; actual replay must verify each candidate."""

import hashlib
import random

from manifest_contract import prefix_spec, validate_start


INTERACTIONS = {
    "PickupObject",
    "PutObject",
    "OpenObject",
    "CloseObject",
    "ToggleObjectOn",
    "ToggleObjectOff",
    "SliceObject",
    "CleanObject",
}


def make_candidates(episode, trajectory, max_starts=6, seed=595):
    if isinstance(max_starts, bool) or not isinstance(max_starts, int):
        raise ValueError("max_starts must be a positive integer")
    if max_starts < 1:
        raise ValueError("max_starts must be positive")

    base = dict(episode)
    # Evidence for an existing start cannot establish a different prefix.
    base.pop("replay_evidence", None)
    base.pop("_candidate_index", None)
    base.setdefault("start_kind", "episode_beginning")
    base.setdefault("prefix_length", 0)
    base.setdefault("prefix_actions", [])
    base.setdefault("initial_history", [])

    validate_start(base)
    if (
        base["start_kind"] != "episode_beginning"
        or prefix_spec(base)["prefix_length"]
        or prefix_spec(base)["prefix_actions"]
    ):
        raise ValueError("Input episodes must specify episode beginnings")

    actions = trajectory["plan"]["low_actions"]
    if not actions:
        raise ValueError("Expert sequence is empty")

    possible = sorted({
        index + 1
        for index, step in enumerate(actions)
        if step["api_action"]["action"] in INTERACTIONS
        and index + 1 < len(actions)
    })

    available = max_starts - 1
    if len(possible) > available:
        identity = "{}:{}:{}".format(
            seed, base["traj"], base["trajectory_sha256"]
        )
        local_seed = int.from_bytes(
            hashlib.sha256(identity.encode()).digest(), "big"
        )
        rng = random.Random(local_seed)
        possible = sorted(rng.sample(possible, available))

    candidates = []
    for length in [0] + possible:
        record = {
            **base,
            "start_kind": (
                "episode_beginning" if length == 0 else "expert_prefix"
            ),
            "prefix_length": length,
            "prefix_actions": [],
            "initial_history": [],
            "candidate_generation": {
                "strategy": "after_recorded_interactions",
                "seed": seed,
                "max_starts_per_episode": max_starts,
                "terminal_prefix_included": False,
            },
        }
        validate_start(record)
        candidates.append(record)

    return candidates
