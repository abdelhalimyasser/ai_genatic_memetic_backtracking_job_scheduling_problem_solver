"""Partial schedule state used while the search is running.

The backtracking search builds the schedule operation by operation.
A ScheduleState remembers, for the partial schedule built so far:

- which operation of each job comes next,
- when each job becomes free (end of its last scheduled operation),
- when each machine becomes free,
- the operations scheduled so far with their start/end times.
"""

from __future__ import annotations

from src.models.operation import Operation
from src.models.problem_instance import ProblemInstance
from src.models.scheduled_operation import ScheduledOperation


class ScheduleState:
    def __init__(self, instance: ProblemInstance):
        n = instance.num_jobs
        m = instance.num_machines
        self.next_op = [0] * n        # index of the next unscheduled op of each job
        self.job_ready = [0] * n      # earliest time each job can start its next op
        self.machine_free = [0] * m   # earliest time each machine is free
        self.scheduled: list[ScheduledOperation] = []  # ops placed so far

    def copy(self) -> "ScheduleState":
        new = ScheduleState.__new__(ScheduleState)
        new.next_op = self.next_op[:]
        new.job_ready = self.job_ready[:]
        new.machine_free = self.machine_free[:]
        new.scheduled = self.scheduled[:]
        return new

    def place(self, operation: Operation, start: int) -> None:
        """Schedule the next operation of a job starting at `start`."""
        end = start + operation.duration
        self.scheduled.append(ScheduledOperation(operation, start, end))
        self.next_op[operation.job_id] += 1
        self.job_ready[operation.job_id] = end
        self.machine_free[operation.machine_id] = end

    @property
    def makespan(self) -> int:
        return max(self.machine_free) if self.scheduled else 0
