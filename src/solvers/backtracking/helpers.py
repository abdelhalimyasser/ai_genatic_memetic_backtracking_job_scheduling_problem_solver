"""Helpers for the backtracking solver."""

from __future__ import annotations

from src.models.operation import Operation
from src.models.problem_instance import ProblemInstance


def available_operations(next_op: list[int], instance: ProblemInstance) -> list[Operation]:
    """Next op of each job. These are the only ops we can put right now."""
    return [
        instance.jobs[job][next_op[job]]
        for job in range(instance.num_jobs)
        if next_op[job] < instance.num_machines
    ]


def earliest_start(job_ready: list[int], machine_free: list[int], op: Operation) -> int:
    """The job and the machine must both be free, so take the later time."""
    return max(job_ready[op.job_id], machine_free[op.machine_id])


def remaining_work(job: int, next_op: list[int], instance: ProblemInstance) -> int:
    """Time this job still needs."""
    return sum(op.duration for op in instance.jobs[job][next_op[job]:])


def conflict_operations(
    next_op: list[int],
    job_ready: list[int],
    machine_free: list[int],
    instance: ProblemInstance,
) -> list[Operation]:

    candidates = available_operations(next_op, instance)

    first_machine = None
    first_end = None
    for op in candidates:
        end = earliest_start(job_ready, machine_free, op) + op.duration
        if first_end is None or end < first_end:
            first_end = end
            first_machine = op.machine_id

    conflict = [
        op for op in candidates
        if op.machine_id == first_machine
        and earliest_start(job_ready, machine_free, op) < first_end
    ]

    return sorted(conflict, key=lambda op: remaining_work(op.job_id, next_op, instance), reverse=True)


def lower_bound(
    next_op: list[int],
    job_ready: list[int],
    machine_free: list[int],
    instance: ProblemInstance,
) -> int:

    bound = 0
    for job in range(instance.num_jobs):
        bound = max(bound, job_ready[job] + remaining_work(job, next_op, instance))

    machine_work = [0] * instance.num_machines
    for job in range(instance.num_jobs):
        for op in instance.jobs[job][next_op[job]:]:
            machine_work[op.machine_id] += op.duration
    for machine in range(instance.num_machines):
        bound = max(bound, machine_free[machine] + machine_work[machine])

    return bound
