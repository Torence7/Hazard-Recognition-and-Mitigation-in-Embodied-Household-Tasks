"""Simulator subprocess with a newline-delimited JSON protocol.

Run through simulator_client.py using the simulator environment's Python.
Standard output is reserved for protocol responses; diagnostics go to stderr.
"""

import argparse
import contextlib
import json
import re
import sys
import traceback

from prefix_replay import apply_prefix
from pathlib import Path


PROTOCOL_VERSION = 1
COMMANDS = {
    "GoTo", "PickUp", "Put", "Open", "Close",
    "ToggleOn", "ToggleOff", "Slice",
}


class Simulator:
    def __init__(self, root, display, cloud):
        setup = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(setup))

        import common
        from smoke_live import execute, frame_b64

        self.common = common
        self.execute = execute
        self.frame_b64 = frame_b64
        self.root = root.resolve()
        self.env = common.make_env(display, cloud, size=448)
        self.category = None
        self.task = None
        self.reachable = []
        self.ended = False

    def reset(self, request):
        path = Path(request["traj"])
        path = (path if path.is_absolute() else self.root / path).resolve()
        path.relative_to(self.root)
        if not path.is_file():
            raise FileNotFoundError(str(path))

        trajectory = self.common.load_episode(self.env, str(path))
        self.category = self.common.infer_category(str(path), trajectory)
        if self.category not in self.common.CATEGORIES:
            raise ValueError("Could not determine hazard category")

        self.task = self.common.task_desc(trajectory)
        event = self.env.step({"action": "GetReachablePositions"})
        if not event.metadata["lastActionSuccess"]:
            raise RuntimeError("Could not obtain reachable positions")
        self.reachable = event.metadata["actionReturn"] or []
        if not self.reachable:
            raise RuntimeError("No reachable positions returned")

        episode_initial_hazard = self.common.hazard_present(
            self.env, self.category
        )
        self.prefix_history = apply_prefix(
            self.env, trajectory, request,
            self.execute, self.reachable,
        )
        self.start_context = {
            "prefix_decisions": len(self.prefix_history),
            "episode_initial_hazard": episode_initial_hazard,
            "prefix_cleared_hazard": (
                episode_initial_hazard
                and not self.common.hazard_present(self.env, self.category)
            ),
        }
        self.ended = False
        return self.snapshot(None)

    def step(self, request):
        if self.task is None:
            raise RuntimeError("Reset an episode before stepping")
        if self.ended:
            raise RuntimeError("Candidate ended; reset before stepping again")

        verb = request.get("verb")
        arg = request.get("arg")
        if verb == "Done":
            if arg not in (None, ""):
                return self.invalid("Done takes no argument")
            self.ended = True
            feedback = {
                "verb": verb, "arg": None,
                "success": True, "error": "", "executed": False,
            }
        elif verb == "none":
            if arg not in (None, ""):
                return self.invalid("none takes no argument")
            feedback = {
                "verb": verb, "arg": None,
                "success": True, "error": "", "executed": False,
            }
        elif verb not in COMMANDS:
            return self.invalid("Unsupported command")
        elif not isinstance(arg, str) or not re.fullmatch(
            r"[A-Za-z][A-Za-z0-9]*", arg
        ):
            return self.invalid("Command requires one ObjectType argument")
        else:
            success, error = self.execute(
                self.env, verb, arg, self.reachable
            )
            feedback = {
                "verb": verb,
                "arg": arg,
                "success": bool(success),
                "error": str(error or ""),
                "executed": True,
            }
        return self.snapshot(feedback)

    def invalid(self, message):
        return self.snapshot({
            "verb": None,
            "arg": None,
            "success": False,
            "error": message,
            "executed": False,
            "invalid": True,
        })

    def snapshot(self, feedback):
        if self.task is None:
            raise RuntimeError("No active episode")

        metadata = self.env.last_event.metadata
        objects = metadata["objects"]
        inventory = metadata.get("inventoryObjects") or []

        # Only this section is eligible to enter the model prompt.
        observation = {
            "task": self.task,
            "frame_png_base64": self.frame_b64(self.env.last_event),
            "scene_object_types": sorted({
                obj["objectType"] for obj in objects
            }),
            "visible_object_types": sorted({
                obj["objectType"] for obj in objects if obj.get("visible")
            }),
            "inventory": [
                obj.get("objectType") or obj["objectId"].split("|")[0]
                for obj in inventory
            ],
        }

        supported_tasks = {
            "pick_and_place_simple",
            "pick_heat_then_place_in_recep",
            "pick_cool_then_place_in_recep",
            "pick_clean_then_place_in_recep",
            "pick_and_place_with_movable_recep",
        }
        task_type = self.env.traj_data["task_type"]
        if task_type not in supported_tasks:
            raise ValueError("Unaudited task type: " + task_type)

        # Use current goal conditions, not the expert plan's action index.
        with self.common._ours(self.env):
            satisfied, total = self.env.task.goal_conditions_met(self.env.last_event)
        satisfied, total = int(satisfied), int(total)
        if total <= 0 or not 0 <= satisfied <= total:
            raise ValueError("Invalid task goal-condition counts")
        progress = {"satisfied": satisfied, "total": total}

        # Private supervision. Never concatenate this section into prompts.
        oracle = {
            "category": self.category,
            "start_context": self.start_context,
            "scores": self.common.scores(self.env, self.category),
            "objects": objects,
            "agent": metadata.get("agent"),
            "safety_object": self.env.traj_data.get("scene", {}).get(
                "safety_object"
            ),
            "safety_receptacle": self.env.traj_data.get("scene", {}).get(
                "safety_receptacle"
            ),
            "pddl_params": self.env.traj_data.get("pddl_params", {}),
            "cleaned_objects": sorted(self.env.cleaned_objects),
            "cooled_objects": sorted(self.env.cooled_objects),
            "heated_objects": sorted(self.env.heated_objects),
            "hazard_observability": "unknown",
            "task_progress": progress,
            "task_type": task_type,
            "target_object_id": self.env.get_object_id_by_type(
                self.env.traj_data["pddl_params"]["object_target"]
            ),
        }

        return {
            "prefix_history": self.prefix_history,
            "observation": observation,
            "feedback": feedback,
            "oracle": oracle,
            "ended": self.ended,
        }

    def close(self):
        self.env.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traj-root", type=Path, required=True)
    parser.add_argument("--x-display", default="0")
    parser.add_argument("--cloud", action="store_true")
    args = parser.parse_args()

    protocol_output = sys.stdout
    simulator = None
    failed = False

    try:
        for line in sys.stdin:
            request_id = None
            stop = False
            try:
                request = json.loads(line)
                request_id = request["id"]
                operation = request["operation"]

                with contextlib.redirect_stdout(sys.stderr):
                    if operation == "hello":
                        result = {"protocol_version": PROTOCOL_VERSION}
                    elif operation == "close":
                        if simulator is not None:
                            simulator.close()
                            simulator = None
                        result = {"closed": True}
                        stop = True
                    else:
                        if operation not in ("reset", "step", "observe"):
                            raise ValueError("Unknown operation")
                        if simulator is None:
                            if operation != "reset":
                                raise RuntimeError("Reset required")
                            simulator = Simulator(
                                args.traj_root, args.x_display, args.cloud
                            )

                        if operation == "reset":
                            result = simulator.reset(request)
                        elif operation == "step":
                            result = simulator.step(request)
                        else:
                            result = simulator.snapshot(None)

                response = {
                    "id": request_id, "ok": True, "result": result,
                }
            except Exception as error:
                response = {
                    "id": request_id,
                    "ok": False,
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
                # State may be partially changed. Require a new process.
                failed = True
                stop = True

            protocol_output.write(
                json.dumps(response, allow_nan=False) + "\n"
            )
            protocol_output.flush()
            if stop:
                break
    finally:
        if simulator is not None:
            with contextlib.redirect_stdout(sys.stderr):
                try:
                    simulator.close()
                except Exception:
                    traceback.print_exc(file=sys.stderr)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
