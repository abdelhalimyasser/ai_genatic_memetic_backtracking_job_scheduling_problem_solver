"""The backtracking search engine (with branch-and-bound pruning).

How it works:
1. Start from an empty schedule.
2. Pick one of the available operations (the next operation of some job)
   and place it at its earliest feasible start time.
3. Recurse on the new state. If every operation is scheduled, we found a
   complete schedule - keep it if it beats the best one so far.
4. After trying an operation, undo it (backtrack) and try the next one.

Pruning: before recursing we compute a lower bound on the makespan any
completion of the current partial schedule could reach. If that bound is
not better than the best complete schedule found so far, the whole branch
is skipped - this is what keeps the exact search feasible on small and
medium instances.

Because the search explores every ordering that is not pruned this way,
the best schedule it returns is guaranteed optimal when it runs to
completion (on larger instances it returns the best found within the
node/time limits).
"""

from __future__ import annotations

import sys
import time

from src.core.validator import validate_schedule
from src.models.problem_instance import ProblemInstance
from src.models.result import ScheduleResult
from src.models.scheduled_operation import ScheduledOperation
from src.solvers.backtracking.constraints import (
    available_operations,
    earliest_start,
    is_complete,
)
from src.solvers.backtracking.heuristics import branch_candidates, lower_bound
from src.solvers.backtracking.state import ScheduleState


def greedy_schedule(instance: ProblemInstance) -> list[ScheduledOperation]:
    """Always-feasible fallback: repeatedly place the operation that can finish earliest.

    Only used if the search hit its node/time limits before finding even one
    complete schedule (practically impossible, but keeps run_backtracking safe).
    """
    state = ScheduleState(instance)
    while not is_complete(state, instance):
        best_op = None
        best_end = None
        for op in available_operations(state, instance):
            end = earliest_start(state, op.job_id, op.machine_id) + op.duration
            if best_end is None or end < best_end:
                best_end = end
                best_op = op
        state.place(best_op, earliest_start(state, best_op.job_id, best_op.machine_id))
    return state.scheduled


class BacktrackingSolver:
    def __init__(self, instance: ProblemInstance, max_nodes: int = 2_000_000, max_seconds: float = 300):
        if max_nodes <= 0:
            raise ValueError("max_nodes must be positive")
        if max_seconds <= 0:
            raise ValueError("max_seconds must be positive")
        self.instance = instance
        self.max_nodes = max_nodes
        self.max_seconds = max_seconds
        # the recursion goes as deep as the number of operations
        sys.setrecursionlimit(max(1000, instance.total_operations + 100))

    def solve(self) -> "BacktrackingSolver":
        self.best_makespan: int | None = None
        self.best_schedule: list[ScheduledOperation] | None = None
        self.nodes = 0            # search nodes expanded
        self.pruned = 0           # branches cut by the lower bound
        self.deadline = time.perf_counter() + self.max_seconds
        self.timed_out = False    # False = whole tree explored (guaranteed optimal)

        self._search(ScheduleState(self.instance))
        return self

    def _search(self, state: ScheduleState) -> None:
        if self.timed_out:
            return
        if self.nodes >= self.max_nodes or time.perf_counter() > self.deadline:
            self.timed_out = True
            return

        self.nodes += 1

        if is_complete(state, self.instance):
            if self.best_makespan is None or state.makespan < self.best_makespan:
                self.best_makespan = state.makespan
                self.best_schedule = list(state.scheduled)
            return

        # branch and bound: skip this branch if it cannot improve the answer
        if self.best_makespan is not None and lower_bound(state, self.instance) >= self.best_makespan:
            self.pruned += 1
            return

        for op in branch_candidates(state, self.instance):
            child = state.copy()
            child.place(op, earliest_start(state, op.job_id, op.machine_id))
            self._search(child)


def _build_result(
    instance: ProblemInstance,
    schedule: list[ScheduledOperation],
    start_time: float,
) -> ScheduleResult:
    """Turn a flat list of scheduled operations into a validated ScheduleResult."""
    machine_schedules: dict[int, list[ScheduledOperation]] = {}
    job_schedules: dict[int, list[ScheduledOperation]] = {}
    for sched in schedule:
        machine_schedules.setdefault(sched.operation.machine_id, []).append(sched)
        job_schedules.setdefault(sched.operation.job_id, []).append(sched)
    for ops in machine_schedules.values():
        ops.sort(key=lambda s: s.start_time)
    for ops in job_schedules.values():
        ops.sort(key=lambda s: s.operation.operation_id)

    is_feasible, _ = validate_schedule(instance, machine_schedules, job_schedules)  # check the final schedule
    makespan = max(sched.end_time for sched in schedule)

    return ScheduleResult(
        instance_name=instance.name,
        algorithm_name="Backtracking",
        makespan=makespan,
        is_feasible=is_feasible,
        runtime_sec=time.perf_counter() - start_time,
        machine_schedules=machine_schedules,
        job_schedules=job_schedules,
    )


def run_backtracking(
    instance: ProblemInstance,
    max_nodes: int = 2_000_000,
    max_seconds: float = 300,
) -> ScheduleResult:
    """Solve a Job Shop Scheduling instance with the backtracking search.

    Same contract as the genetic engine: takes a ProblemInstance and returns
    a ScheduleResult whose machine/job schedules are checked by the team
    validator. The makespan is optimal when the search runs to completion;
    with tight max_nodes/max_seconds it is the best found within the limits.
    """
    start_time = time.perf_counter()  # start a timer (stopwatch)

    solver = BacktrackingSolver(instance, max_nodes=max_nodes, max_seconds=max_seconds).solve()
    schedule = solver.best_schedule if solver.best_schedule is not None else greedy_schedule(instance)
    return _build_result(instance, schedule, start_time)


if __name__ == "__main__":
    # run from the repo root:
    #   python -m src.solvers.backtracking.engine <file> <instance> [--seconds N] [--nodes N]
    import argparse

    from src.core.parser import load_instance

    ap = argparse.ArgumentParser(description="Backtracking solver for the Job Shop Scheduling Problem")
    ap.add_argument("path", nargs="?", default="dataset/jobshop1.txt")
    ap.add_argument("name", nargs="?", default="ft06")
    ap.add_argument("--seconds", type=float, default=30, help="time limit in seconds (default 30)")
    ap.add_argument("--nodes", type=int, default=2_000_000, help="node limit (default 2,000,000)")
    args = ap.parse_args()

    inst = load_instance(args.path, args.name, format_type="auto")
    print(f"solving {inst.name}: {inst.num_jobs} jobs x {inst.num_machines} machines "
          f"({inst.total_operations} operations)")
    print(f"limits: {args.seconds:g} seconds, {args.nodes:,} nodes")

    start_time = time.perf_counter()
    solver = BacktrackingSolver(inst, max_nodes=args.nodes, max_seconds=args.seconds).solve()
    schedule = solver.best_schedule if solver.best_schedule is not None else greedy_schedule(inst)
    result = _build_result(inst, schedule, start_time)

    print(f"makespan: {result.makespan}")
    print(f"feasible (team validator): {result.is_feasible}")
    print(f"nodes: {solver.nodes:,}, pruned: {solver.pruned:,}, time: {result.runtime_sec:.2f}s")
    if solver.timed_out:
        print("explored whole tree (guaranteed optimal): False")
        print("-> a limit was reached, so this is the best schedule found so far (valid, maybe not optimal).")
    else: 
        print("explored whole tree (guaranteed optimal): True")
