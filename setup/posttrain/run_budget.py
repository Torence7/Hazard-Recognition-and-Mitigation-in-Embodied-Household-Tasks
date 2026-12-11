"""Per-job time budget, independent of saved training progress."""

import math
import os
import time


class RunBudget:
    def __init__(self, deadline=None, clock=time.time):
        self.clock = clock
        if deadline is not None:
            deadline = float(deadline)
            if not math.isfinite(deadline):
                raise ValueError("Deadline must be finite")
        self.deadline = deadline

    @classmethod
    def from_environment(cls):
        value = os.environ.get("GRPO_STOP_AT_UNIX")
        return cls(None if value is None else value)

    def remaining_seconds(self):
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - self.clock())

    def should_stop(self):
        remaining = self.remaining_seconds()
        return self.stop_reason() is not None

    def stop_reason(self):
        remaining = self.remaining_seconds()
        if remaining is not None and remaining <= 0:
            return "per_job_time_budget"
        if os.environ.get("SA_STORAGE_ENABLED") == "1":
            from storage_policy import quota_stop_reason
            return quota_stop_reason()
        return None
