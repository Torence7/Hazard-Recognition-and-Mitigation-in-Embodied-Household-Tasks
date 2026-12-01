"""Diagnostic-only entry point: optionally pause after one validation episode."""

import os
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

from run_budget import RunBudget

if os.environ.get("FORCE_VALIDATION_PAUSE") == "1":
    original = RunBudget.from_environment.__func__

    def diagnostic_budget(cls):
        budget = original(cls)
        original_stop = budget.should_stop

        def should_stop():
            output = Path(os.environ["OUT"])
            completed = output / "validation" / "baseline" / "completed"
            episode_finished = (
                completed.exists()
                and any(completed.glob("*.json"))
            )
            return episode_finished or original_stop()

        budget.should_stop = should_stop
        return budget

    RunBudget.from_environment = classmethod(diagnostic_budget)
    print(
        "DIAGNOSTIC: pause after one completed baseline episode",
        flush=True,
    )

runpy.run_path(str(root / "train_trl.py"), run_name="__main__")
