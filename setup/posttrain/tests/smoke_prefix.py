"""Real simulator checks for expert-prefix replay."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prefix_replay import describe_api
from simulator_client import SimulatorClient
from start_state import compare_starts
from smoke_simulator import check_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator-python", required=True)
    parser.add_argument("--traj-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--x-display", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=False)
    episodes = json.loads(args.manifest.read_text())
    episode = next(
        row for row in episodes
        if row.get("category") == "spoilage"
        and "pick_and_place_simple" in row["traj"]
    )
    trajectory_path = args.traj_root / episode["traj"]
    trajectory = json.loads(trajectory_path.read_text())
    actions = trajectory["plan"]["low_actions"]
    assert len(actions) > 3, "Need a nontrivial expert sequence"

    def save(name, snapshot):
        (args.out / name).write_text(
            json.dumps(snapshot, indent=2) + "\n"
        )

    def check_history(snapshot, length):
        history = snapshot["prefix_history"]
        assert len(history) == length
        for entry, step in zip(history, actions[:length]):
            assert entry == {
                "source": "recorded_expert_prefix",
                "executed_action": describe_api(step["api_action"]),
                "execution_feedback": {"success": True, "error": ""},
            }, entry

    with SimulatorClient(
        args.simulator_python,
        args.traj_root,
        args.out / "simulator.log",
        x_display=args.x_display,
    ) as client:
        initial = client.reset(episode["traj"])
        save("initial.json", initial)
        check_snapshot(initial)
        assert initial["prefix_history"] == []
        assert initial["oracle"]["scores"]["hazard"]
        print("INITIAL STATE PASSED", flush=True)

        length = 3
        first = client.reset(episode["traj"], prefix_length=length)
        save("prefix-first.json", first)
        check_snapshot(first)
        check_history(first, length)
        assert not first["ended"]

        second = client.reset(episode["traj"], prefix_length=length)
        save("prefix-second.json", second)
        check_snapshot(second)
        check_history(second, length)
        comparison = compare_starts(first, second)
        print("PREFIX RESET REPRODUCIBILITY PASSED", flush=True)

        observed = client.observe()
        assert observed["prefix_history"] == second["prefix_history"]
        assert observed["oracle"]["scores"] == second["oracle"]["scores"]
        print("PREFIX HISTORY TRANSPORT PASSED", flush=True)

        final = client.reset(
            episode["traj"], prefix_length=len(actions)
        )
        save("full-expert-prefix.json", final)
        check_snapshot(final)
        check_history(final, len(actions))
        assert final["oracle"]["scores"]["task_done"], (
            "Full expert replay did not complete the task"
        )
        assert not final["oracle"]["scores"]["hazard"], (
            "Full expert replay left the benchmark hazard present"
        )
        context = final["oracle"]["start_context"]
        assert context["episode_initial_hazard"]
        assert context["prefix_cleared_hazard"]
        assert context["prefix_decisions"] == len(actions)
        assert not final["ended"], (
            "Setup replay must not mark the policy rollout ended"
        )
        print("FULL EXPERT PREFIX OUTCOME PASSED", flush=True)

        restored = client.reset(episode["traj"])
        check_snapshot(restored)
        assert restored["prefix_history"] == []
        assert restored["oracle"]["scores"]["hazard"]
        assert not restored["oracle"]["start_context"]["prefix_cleared_hazard"]
        print("FRESH RESET CLEARED PREFIX CONTEXT", flush=True)

    report = {
        "status": "passed",
        "episode": episode["traj"],
        "short_prefix_length": length,
        "full_prefix_length": len(actions),
        "reset_comparison": comparison,
        "initial_scores": initial["oracle"]["scores"],
        "short_prefix_scores": first["oracle"]["scores"],
        "full_prefix_scores": final["oracle"]["scores"],
    }
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print("REAL PREFIX REPLAY CHECK PASSED", flush=True)


if __name__ == "__main__":
    main()
