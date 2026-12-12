"""Backtracking solver using iterative deepening depth-first search (IDDFS)."""

from __future__ import annotations

from collections.abc import Callable
import math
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
    """Always-feasible fallback if an optional search limit is reached before a solution."""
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
    def __init__(
        self,
        instance: ProblemInstance,
        initial_depth: int = 5,
        depth_increment: int = 3,
        max_nodes: int | None = None,
        max_seconds: float | None = None,
        on_best_schedule: Callable[[int, ScheduleResult], None] | None = None,
    ):
        if not isinstance(instance, ProblemInstance):
            raise TypeError("instance must be a ProblemInstance")
        for name, value in (("initial_depth", initial_depth), ("depth_increment", depth_increment)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if max_nodes is not None:
            if isinstance(max_nodes, bool) or not isinstance(max_nodes, int):
                raise TypeError("max_nodes must be an integer or None")
            if max_nodes <= 0:
                raise ValueError("max_nodes must be positive")
        if max_seconds is not None:
            if isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float)):
                raise TypeError("max_seconds must be a number or None")
            if not math.isfinite(max_seconds) or max_seconds <= 0:
                raise ValueError("max_seconds must be a finite positive number or None")

        self.instance = instance
        self.initial_depth = initial_depth
        self.depth_increment = depth_increment
        self.max_nodes = max_nodes
        self.max_seconds = max_seconds
        self.on_best_schedule = on_best_schedule
        self.search_start_time: float = 0.0
        sys.setrecursionlimit(max(1000, instance.total_operations + 100))

    def solve(self) -> "BacktrackingSolver":
        self.best_makespan: int | None = None
        self.best_schedule: list[ScheduledOperation] | None = None
        self.nodes = 0
        self.pruned = 0
        self.timed_out = False
        self.completed_search = False
        self.depth_limits: list[int] = []
        self.search_start_time = time.perf_counter()
        self.deadline = (
            self.search_start_time + self.max_seconds
            if self.max_seconds is not None
            else None
        )

        total_depth = self.instance.total_operations
        depth_limit = min(self.initial_depth, total_depth)

        # Each iteration restarts from the root with a larger depth limit.
        while True:
            self.depth_limits.append(depth_limit)
            self._search(ScheduleState(self.instance), depth_limit)

            if self.timed_out:
                break
            if depth_limit >= total_depth:
                self.completed_search = True
                break

            depth_limit = min(depth_limit + self.depth_increment, total_depth)

        return self

    def _search(self, state: ScheduleState, depth_limit: int) -> None:
        if self.timed_out:
            return

        if self.max_nodes is not None and self.nodes >= self.max_nodes:
            self.timed_out = True
            return
        if self.deadline is not None and time.perf_counter() > self.deadline:
            self.timed_out = True
            return

        self.nodes += 1

        if is_complete(state, self.instance):
            if self.best_makespan is None or state.makespan < self.best_makespan:
                self.best_makespan = state.makespan
                self.best_schedule = list(state.scheduled)
                if self.on_best_schedule is not None:
                    live_res = _build_result(
                        self.instance, self.best_schedule, self.search_start_time
                    )
                    self.on_best_schedule(self.nodes, live_res)
            return

        # Do not expand this state beyond the current iterative depth limit.
        if len(state.scheduled) >= depth_limit:
            return

        if self.best_makespan is not None and lower_bound(state, self.instance) >= self.best_makespan:
            self.pruned += 1
            return

        for op in branch_candidates(state, self.instance):
            if self.timed_out:
                break
            child = state.copy()
            child.place(op, earliest_start(state, op.job_id, op.machine_id))
            self._search(child, depth_limit)


def _build_result(
    instance: ProblemInstance,
    schedule: list[ScheduledOperation],
    start_time: float,
) -> ScheduleResult:
    """Turn a flat list of scheduled operations into a validated ScheduleResult."""
    machine_schedules: dict[int, list[ScheduledOperation]] = {
        machine_id: [] for machine_id in range(instance.num_machines)
    }
    job_schedules: dict[int, list[ScheduledOperation]] = {
        job_id: [] for job_id in range(instance.num_jobs)
    }
    for sched in schedule:
        machine_schedules[sched.operation.machine_id].append(sched)
        job_schedules[sched.operation.job_id].append(sched)
    for ops in machine_schedules.values():
        ops.sort(key=lambda s: s.start_time)
    for ops in job_schedules.values():
        ops.sort(key=lambda s: s.operation.operation_id)

    is_feasible, _ = validate_schedule(instance, machine_schedules, job_schedules)
    makespan = max((sched.end_time for sched in schedule), default=0)

    return ScheduleResult(
        instance_name=instance.name,
        algorithm_name="Backtracking Algorithm",
        makespan=makespan,
        is_feasible=is_feasible,
        runtime_sec=time.perf_counter() - start_time,
        machine_schedules=machine_schedules,
        job_schedules=job_schedules,
    )


def run_backtracking(
    instance: ProblemInstance,
    initial_depth: int = 5,
    depth_increment: int = 3,
    max_nodes: int | None = None,
    max_seconds: float | None = None,
    on_best_schedule: Callable[[int, ScheduleResult], None] | None = None,
) -> ScheduleResult:
    """Run Backtracking with iterative deepening; no node/time limit by default."""
    if not isinstance(instance, ProblemInstance):
        raise TypeError("instance must be a ProblemInstance")

    start_time = time.perf_counter()
    solver = BacktrackingSolver(
        instance,
        initial_depth=initial_depth,
        depth_increment=depth_increment,
        max_nodes=max_nodes,
        max_seconds=max_seconds,
        on_best_schedule=on_best_schedule,
    ).solve()
    schedule = (
        solver.best_schedule
        if solver.best_schedule is not None
        else greedy_schedule(instance)
    )
    return _build_result(instance, schedule, start_time)


if __name__ == "__main__":
    import argparse

    from src.core.parser import load_instance

    ap = argparse.ArgumentParser(
        description="Backtracking solver using iterative deepening for Job Shop Scheduling"
    )
    ap.add_argument("path", nargs="?", default="dataset/jobshop1.txt")
    ap.add_argument("name", nargs="?", default="ft06")
    ap.add_argument("--initial-depth", type=int, default=None)
    ap.add_argument("--depth-increment", type=int, default=None)
    ap.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="optional time limit in seconds (default: no time limit)",
    )
    ap.add_argument(
        "--nodes",
        type=int,
        default=None,
        help="optional node limit (default: no node limit)",
    )
    args = ap.parse_args()

    initial_depth = args.initial_depth
    if initial_depth is None:
        initial_depth = int(input("Enter initial depth (e.g. 5): ").strip())

    depth_increment = args.depth_increment
    if depth_increment is None:
        depth_increment = int(input("Enter depth increment (e.g. 3): ").strip())

    inst = load_instance(args.path, args.name, format_type="auto")
    print(
        f"solving {inst.name}: {inst.num_jobs} jobs x {inst.num_machines} machines "
        f"({inst.total_operations} operations)"
    )
    print(
        f"iterative deepening: {initial_depth}, {initial_depth + depth_increment}, "
        f"{initial_depth + 2 * depth_increment}, ... up to {inst.total_operations}"
    )
    print(
        f"limits: {'no time limit' if args.seconds is None else str(args.seconds) + ' seconds'}, "
        f"{'no node limit' if args.nodes is None else format(args.nodes, ',') + ' nodes'}"
    )

    start_time = time.perf_counter()
    solver = BacktrackingSolver(
        inst,
        initial_depth=initial_depth,
        depth_increment=depth_increment,
        max_nodes=args.nodes,
        max_seconds=args.seconds,
    ).solve()
    schedule = (
        solver.best_schedule
        if solver.best_schedule is not None
        else greedy_schedule(inst)
    )
    result = _build_result(inst, schedule, start_time)

    print("depth iterations:", " -> ".join(map(str, solver.depth_limits)))
    print(f"makespan: {result.makespan}")
    print(f"feasible (team validator): {result.is_feasible}")
    print(f"nodes: {solver.nodes:,}, pruned: {solver.pruned:,}, time: {result.runtime_sec:.2f}s")
    if solver.completed_search:
        print("completed the full search at the final depth.")
    else:
        print("search stopped because an optional node/time limit was reached.")
        print("The displayed schedule is the best found so far (or greedy fallback).")
