"""Reproduce intermediate starts and construct observable prefix history."""

import re


VERBS = {
    "GoTo", "PickUp", "Put", "Open", "Close",
    "ToggleOn", "ToggleOff", "Slice",
}
TELEPORT_KEYS = {
    "action", "x", "y", "z", "rotation", "horizon", "standing",
}
OTHER_KEYS = {
    "action", "objectId", "receptacleObjectId",
    "placeStationary", "forceAction",
}


class PrefixReplayError(RuntimeError):
    """Prefix setup failed; invalidate the starting situation."""


def describe_api(command):
    action = command["action"]
    target = command.get("receptacleObjectId") or command.get("objectId")
    object_type = target.split("|")[0] if target else None
    return action + (" " + object_type if object_type else "")


def apply_prefix(env, trajectory, request, execute, reachable):
    """Return history constructed from successfully executed prefix commands."""
    if request.get("initial_history"):
        raise ValueError(
            "User-supplied initial history is unsupported; derive it from replay"
        )

    length = request.get("prefix_length", 0)
    commands = request.get("prefix_actions") or []
    if isinstance(length, bool) or not isinstance(length, int) or length < 0:
        raise ValueError("prefix_length must be a nonnegative integer")
    if not isinstance(commands, list):
        raise ValueError("prefix_actions must be a list")
    if length and commands:
        raise ValueError("Choose prefix_length or prefix_actions")

    expert = trajectory["plan"]["low_actions"]
    if length > len(expert):
        raise ValueError("prefix_length exceeds the saved expert sequence")

    # Validate explicit commands before modifying the simulator.
    for command in commands:
        if not isinstance(command, dict):
            raise ValueError("Each prefix command must be a mapping")
        if set(command) != {"verb", "arg"}:
            raise ValueError("Prefix commands require exactly verb and arg")
        if command["verb"] not in VERBS:
            raise ValueError("Unsupported prefix command")
        if not isinstance(command["arg"], str) or not re.fullmatch(
            r"[A-Za-z][A-Za-z0-9]*", command["arg"]
        ):
            raise ValueError("Prefix command requires an ObjectType")

    api_commands = []
    for step in expert[:length]:
        raw = step["api_action"]
        keys = TELEPORT_KEYS if raw["action"] == "TeleportFull" else OTHER_KEYS
        api_commands.append({
            key: value for key, value in raw.items() if key in keys
        })

    history = []
    for index, command in enumerate(api_commands):
        event = env.step(command)
        if not event.metadata["lastActionSuccess"]:
            raise PrefixReplayError(
                "Expert prefix failed at action {}: {}".format(
                    index, event.metadata.get("errorMessage", "")
                )
            )
        history.append({
            "source": "recorded_expert_prefix",
            "executed_action": describe_api(command),
            "execution_feedback": {"success": True, "error": ""},
        })

    for index, command in enumerate(commands):
        success, error = execute(
            env, command["verb"], command["arg"], reachable
        )
        if not success:
            raise PrefixReplayError(
                "High-level prefix failed at command {}: {}".format(
                    index, error
                )
            )
        history.append({
            "source": "recorded_command_prefix",
            "executed_action": command["verb"] + " " + command["arg"],
            "execution_feedback": {"success": True, "error": ""},
        })

    return history
