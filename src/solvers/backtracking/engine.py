from __future__ import annotations

import time

from src.core.validator import validate_schedule
from src.models.problem_instance import ProblemInstance
from src.models.result import ScheduleResult
from src.models.scheduled_operation import ScheduledOperation
from src.solvers.backtracking.helpers import (
    available_operations,
    conflict_operations,
    earliest_start,
    lower_bound,
)


def run_backtracking(
    instance: ProblemInstance,
    initial_depth: int,
    depth_increment: int,
    max_seconds: float = 60.0,
) -> ScheduleResult:
    start_time = time.perf_counter()
    total_depth = instance.total_operations

    # nothing is scheduled yet
    next_op = [0] * instance.num_jobs
    job_ready = [0] * instance.num_jobs
    machine_free = [0] * instance.num_machines
    scheduled: list[ScheduledOperation] = []
    best_makespan = None
    best_schedule: list[ScheduledOperation] = []

    def finish_greedily(next_op, job_ready, machine_free, scheduled):
        # keep taking the op that ends first until the schedule is full
        next_op = list(next_op)
        job_ready = list(job_ready)
        machine_free = list(machine_free)
        schedule = list(scheduled)
        while len(schedule) < total_depth:
            op = min(
                available_operations(next_op, instance),
                key=lambda o: earliest_start(job_ready, machine_free, o) + o.duration,
            )
            start = earliest_start(job_ready, machine_free, op)
            end = start + op.duration
            next_op[op.job_id] += 1
            job_ready[op.job_id] = machine_free[op.machine_id] = end
            schedule.append(ScheduledOperation(op, start, end))
        return max(machine_free), schedule

    def search():
        nonlocal best_makespan, best_schedule

        if time.perf_counter() - start_time > max_seconds:
            return

        # depth reached or schedule full, so finish it and score it
        if len(scheduled) == total_depth or len(scheduled) >= depth_limit:
            makespan, schedule = finish_greedily(next_op, job_ready, machine_free, scheduled)
            if best_makespan is None or makespan < best_makespan:
                best_makespan = makespan
                best_schedule = schedule
            return

        # this branch can't beat what we already have
        if best_makespan is not None and lower_bound(
            next_op, job_ready, machine_free, instance
        ) >= best_makespan:
            return

        for op in conflict_operations(next_op, job_ready, machine_free, instance):
            job = op.job_id
            machine = op.machine_id
            start = earliest_start(job_ready, machine_free, op)
            saved_job = job_ready[job]
            saved_machine = machine_free[machine]

            next_op[job] += 1
            job_ready[job] = machine_free[machine] = start + op.duration
            scheduled.append(ScheduledOperation(op, start, start + op.duration))

            search()

            scheduled.pop()
            next_op[job] -= 1
            job_ready[job] = saved_job
            machine_free[machine] = saved_machine

    depth_limit = min(initial_depth, total_depth)
    while True:
        # every round starts again from an empty schedule, one step deeper
        next_op = [0] * instance.num_jobs
        job_ready = [0] * instance.num_jobs
        machine_free = [0] * instance.num_machines
        scheduled = []

        search()

        if depth_limit >= total_depth or time.perf_counter() - start_time > max_seconds:
            break
        depth_limit = min(depth_limit + depth_increment, total_depth)

    machine_schedules = {m: [] for m in range(instance.num_machines)}
    job_schedules = {j: [] for j in range(instance.num_jobs)}
    for sched in best_schedule:
        machine_schedules[sched.operation.machine_id].append(sched)
        job_schedules[sched.operation.job_id].append(sched)
    for ops in machine_schedules.values():
        ops.sort(key=lambda s: s.start_time)
    for ops in job_schedules.values():
        ops.sort(key=lambda s: s.operation.operation_id)

    is_feasible, _ = validate_schedule(instance, machine_schedules, job_schedules)

    return ScheduleResult(
        instance_name=instance.name,
        algorithm_name="Backtracking Algorithm",
        makespan=max((s.end_time for s in best_schedule), default=0),
        is_feasible=is_feasible,
        runtime_sec=time.perf_counter() - start_time,
        machine_schedules=machine_schedules,
        job_schedules=job_schedules,
    )
