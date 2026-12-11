import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prefix_replay import apply_prefix, PrefixReplayError


class FakeEnvironment:
    def __init__(self, success=True):
        self.commands = []
        self.success = success

    def step(self, command):
        self.commands.append(command)
        return SimpleNamespace(metadata={
            "lastActionSuccess": self.success,
            "errorMessage": "" if self.success else "test failure",
        })


def trajectory():
    return {"plan": {"low_actions": [{
        "api_action": {
            "action": "TeleportFull",
            "x": 1.0, "y": 0.0, "z": 2.0,
            "rotation": {"x": 0, "y": 90, "z": 0},
            "horizon": 0,
            "standing": True,
        },
    }, {
        "api_action": {
            "action": "CloseObject",
            "objectId": "Fridge|1",
        },
    }]}}


class PrefixChecks(unittest.TestCase):
    def test_zero_prefix_does_nothing(self):
        env = FakeEnvironment()
        history = apply_prefix(env, trajectory(), {}, None, [])
        self.assertEqual(history, [])
        self.assertEqual(env.commands, [])

    def test_expert_prefix_executes_requested_actions(self):
        env = FakeEnvironment()
        history = apply_prefix(
            env, trajectory(), {"prefix_length": 2}, None, []
        )
        self.assertEqual(len(env.commands), 2)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[1]["executed_action"], "CloseObject Fridge")
        self.assertNotIn("x", history[0])
        self.assertNotIn("response", history[0])

    def test_failed_prefix_is_rejected(self):
        with self.assertRaises(PrefixReplayError):
            apply_prefix(
                FakeEnvironment(False), trajectory(),
                {"prefix_length": 1}, None, [],
            )

    def test_explicit_prefix_uses_high_level_executor(self):
        executed = []

        def execute(env, verb, arg, reachable):
            executed.append((verb, arg))
            return True, ""

        history = apply_prefix(
            FakeEnvironment(), trajectory(),
            {"prefix_actions": [{"verb": "Close", "arg": "Fridge"}]},
            execute, [],
        )
        self.assertEqual(executed, [("Close", "Fridge")])
        self.assertEqual(history[0]["source"], "recorded_command_prefix")

    def test_ambiguous_prefix_specification_is_rejected(self):
        with self.assertRaises(ValueError):
            apply_prefix(
                FakeEnvironment(), trajectory(),
                {
                    "prefix_length": 1,
                    "prefix_actions": [{"verb": "Close", "arg": "Fridge"}],
                },
                None, [],
            )

    def test_invented_history_is_rejected(self):
        with self.assertRaises(ValueError):
            apply_prefix(
                FakeEnvironment(), trajectory(),
                {"initial_history": [{"response": "invented assessment"}]},
                None, [],
            )


if __name__ == "__main__":
    unittest.main()
