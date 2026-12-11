"""Real simulator bridge smoke test. Requires a compute node and X display."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator_client import SimulatorClient
from reward_checks import hazard_evidence


def check_snapshot(snapshot):
    assert set(snapshot) == {
        "observation", "feedback", "oracle", "ended", "prefix_history"
    }
    observation = snapshot["observation"]
    assert set(observation) == {
        "task", "frame_png_base64", "scene_object_types",
        "visible_object_types", "inventory",
    }
    assert observation["task"]
    assert observation["frame_png_base64"]

    oracle = snapshot["oracle"]
    progress = oracle["task_progress"]
    assert 0 <= progress["satisfied"] <= progress["total"]
    assert progress["total"] > 0
    assert isinstance(oracle["scores"]["hazard"], bool)
    assert isinstance(oracle["scores"]["task_done"], bool)

    evidence = hazard_evidence(oracle)
    assert evidence["consistent"], (
        "Derived hazard evidence disagrees with the safety checker"
    )
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator-python", required=True)
    parser.add_argument("--traj-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--x-display", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=False)
    episodes = json.loads(Path(args.manifest).read_text())
    episode = next(
        row for row in episodes if row.get("category") == "spoilage"
    )

    with SimulatorClient(
        args.simulator_python,
        args.traj_root,
        args.out / "simulator.log",
        x_display=args.x_display,
    ) as client:
        initial = client.reset(episode["traj"])
        evidence = check_snapshot(initial)
        assert initial["oracle"]["scores"]["hazard"], (
            "Selected episode did not start hazardous"
        )
        (args.out / "initial.json").write_text(
            json.dumps(initial, indent=2) + "\n"
        )

        observation_only = client.observe()
        check_snapshot(observation_only)

        idle = client.step("none")
        check_snapshot(idle)
        assert idle["feedback"]["success"]
        assert not idle["feedback"]["executed"]
        assert not idle["ended"]

        invalid = client.step("UnsupportedCommand")
        check_snapshot(invalid)
        assert invalid["feedback"]["invalid"]
        assert not invalid["feedback"]["executed"]
        assert not invalid["ended"]

        done = client.step("Done")
        check_snapshot(done)
        assert done["ended"]
        assert not done["feedback"]["executed"]

        # Done records the model's stopping decision. It does not declare
        # that the task succeeded or erase the hazard.
        assert done["oracle"]["scores"]["hazard"]

        reset = client.reset(episode["traj"])
        check_snapshot(reset)
        assert not reset["ended"]
        assert reset["oracle"]["scores"]["hazard"]

    report = {
        "episode": episode["traj"],
        "initial_hazard_evidence": evidence,
        "checks": [
            "load_episode",
            "private_goal_condition_counts",
            "hazard_evidence_consistency",
            "observation_field_separation",
            "observe",
            "none_feedback",
            "invalid_command_feedback",
            "done_semantics",
            "reset_after_done",
            "clean_client_shutdown",
        ],
        "status": "passed",
    }
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print("SIMULATOR BRIDGE SMOKE PASSED", flush=True)


if __name__ == "__main__":
    main()
