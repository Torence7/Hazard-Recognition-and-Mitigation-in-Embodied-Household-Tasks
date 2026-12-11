"""Restart transient simulator failures and retry complete training groups."""

import json
import time
from pathlib import Path

from simulator_client import SimulatorClient, SimulatorError
from rollout import collect_group as _collect_group
from run_budget import RunBudget


class RecoveryBudgetStop(RuntimeError):
    pass


class RestartableSimulatorClient:
    def __init__(self, *args, **kwargs):
        self.arguments = args
        self.options = dict(kwargs)
        log_path = kwargs.get("log_path")
        if log_path is None:
            log_path = args[2]
        self.recovery_log = Path(log_path).with_name(
            "simulator-recovery.jsonl"
        )
        self.client = SimulatorClient(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.client, name)

    def restart(self):
        self.client.abort()
        self.client = SimulatorClient(
            *self.arguments, **self.options
        )

    def abort(self):
        self.client.abort()

    def close(self):
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            self.abort()
        else:
            self.close()


def transient_failure(error):
    if isinstance(error, (BrokenPipeError, ConnectionError, TimeoutError)):
        return True
    if not isinstance(error, SimulatorError):
        return False

    message = str(error).lower()
    return any(fragment in message for fragment in (
        "timed out",
        "timeouterror",
        "simulator exited",
        "broken pipe",
        "connection reset",
    ))


def collect_group_with_retries(
    client, model, processor, start, config, **kwargs
):
    retries = config["rollout"].get("max_infrastructure_retries", 2)
    if type(retries) is not int or retries < 0:
        raise ValueError("Infrastructure retries must be a nonnegative integer")

    budget = RunBudget.from_environment()

    for attempt in range(retries + 1):
        if budget.should_stop():
            raise RecoveryBudgetStop()

        phase = "restart" if attempt else "collection"
        try:
            if attempt:
                client.restart()
            phase = "collection"

            # Only a complete group is returned to the trainer.
            return _collect_group(
                client, model, processor, start, config, **kwargs
            )
        except Exception as error:
            if not transient_failure(error):
                raise

            record = {
                "event": "simulator_infrastructure_failure",
                "time_unix": time.time(),
                "trajectory": start["traj"],
                "attempt": attempt + 1,
                "maximum_attempts": retries + 1,
                "phase": phase,
                "error": str(error),
                "partial_group_discarded": True,
                "retry_available": attempt < retries,
            }
            path = Path(client.recovery_log)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")

            print(
                "SIMULATOR RECOVERY: attempt {}/{} failed during {}".format(
                    attempt + 1, retries + 1, phase
                ),
                flush=True,
            )
            client.abort()

            if attempt == retries:
                raise SimulatorError(
                    "Simulator recovery exhausted after {} attempts: {}".format(
                        retries + 1, start["traj"]
                    )
                ) from error
