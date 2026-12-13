"""
### N5 critical-block neighborhood for active schedules (Nowicki & Smutnicki, 1996).
This neighborhood is used in the memetic algorithm's local search and tabu search.

### How it works:
1. Decode the OBR chromosome into an active schedule.
2. Extract one critical path from the schedule.
3. Identify adjacent critical-block pairs on the critical path.
4. For each pair of operations (u, v) in the critical blocks:
   a. If u and v are on the same machine and belong to different jobs, create a neighbor by swapping their order in the OBR chromosome.
5. Return all unique neighbors generated from the critical-block pairs.

### References:
"""


from __future__ import annotations

import random

from src.models.operation import Operation
from src.models.problem_instance import ProblemInstance
from src.models.scheduled_operation import ScheduledOperation
from src.solvers.genetic.encoding import decode_active_obr


def _build_chromosome_op_positions(
    chromosome: list[int], num_jobs: int
) -> dict[tuple[int, int], int]:
    """Map each (job_id, operation_id) to its index in the OBR chromosome."""

    seen_counts = [0] * num_jobs
    op_positions: dict[tuple[int, int], int] = {}

    for idx, job_id in enumerate(chromosome):
        op_id = seen_counts[job_id]
        seen_counts[job_id] = op_id + 1
        op_positions[(job_id, op_id)] = idx

    return op_positions

def _extract_critical_path(
    machine_schedules: dict[int, list[ScheduledOperation]],
    job_schedules: dict[int, list[ScheduledOperation]],
    makespan: int,
    rng: random.Random | None = None,
) -> list[Operation]:
    """Trace one critical path backwards from a makespan-defining operation."""
    if makespan <= 0:
        return []

    machine_prev: dict[tuple[int, int], ScheduledOperation | None] = {}
    sinks: list[ScheduledOperation] = []

    for ops in machine_schedules.values():
        prev_sched: ScheduledOperation | None = None
        for sched in ops:
            op = sched.operation
            machine_prev[(op.job_id, op.operation_id)] = prev_sched
            if sched.end_time == makespan:
                sinks.append(sched)
            prev_sched = sched

    if not sinks:
        return []

    #select start point
    current = rng.choice(sinks) if rng is not None and len(sinks) > 1 else sinks[0]
    path_reversed: list[Operation] = []
    visited: set[tuple[int, int]] = set()

    while current is not None:
        op = current.operation
        key = (op.job_id, op.operation_id)
        if key in visited:
            break
        visited.add(key)
        path_reversed.append(op)

        if current.start_time == 0:
            break

        job_pred = (
            job_schedules[op.job_id][op.operation_id - 1]
            if op.operation_id > 0
            else None
        )
        mach_pred = machine_prev.get(key)

        if job_pred is not None and job_pred.end_time == current.start_time:
            current = job_pred
        elif mach_pred is not None and mach_pred.end_time == current.start_time:
            current = mach_pred
        else:
            break

    path_reversed.reverse()
    return path_reversed

def _find_n5_swap_pairs(
    critical_path: list[Operation],
) -> list[tuple[Operation, Operation]]:
    """Extract N5 adjacent critical-block pairs (Nowicki & Smutnicki, 1996)."""

    if len(critical_path) < 2:
        return []
    # list of block -> block : list of operation
    blocks: list[list[Operation]] = []
    for op in critical_path:
        if not blocks or blocks[-1][0].machine_id != op.machine_id:
            # create new block for every machine
            blocks.append([op])
        else:
            blocks[-1].append(op)

    num_blocks = len(blocks)
    if num_blocks <= 1:
        return []

    pairs: list[tuple[Operation, Operation]] = []
    seen_pairs: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    for block_idx, block in enumerate(blocks):
        if len(block) < 2:
            continue

        candidates: list[tuple[Operation, Operation]] = []
        # not the first block
        if block_idx > 0:
            candidates.append((block[0], block[1]))
        # not the last block
        if block_idx < num_blocks - 1:
            candidates.append((block[-2], block[-1]))

        for u, v in candidates:
            if u.job_id == v.job_id:
                continue
            pair_key = ((u.job_id, u.operation_id), (v.job_id, v.operation_id))
            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                pairs.append((u, v))

    return pairs

def _apply_n5_swap(
    chromosome: list[int],
    op_positions: dict[tuple[int, int], int],
    u: Operation,
    v: Operation,
    num_machines: int,
) -> tuple[list[int], tuple[int, int]] | tuple[None, None]:
    """Reorder chromosome slice so operation v precedes operation u in OBR."""
    # position of u & v
    p_u = op_positions[(u.job_id, u.operation_id)]
    p_v = op_positions[(v.job_id, v.operation_id)]

    if p_u >= p_v:
        return None, None

    target_job = u.job_id
    others: list[int] = []
    moved_u: list[int] = []

    for gene in chromosome[p_u : p_v + 1]:
        if gene == target_job:
            moved_u.append(gene)
        else:
            others.append(gene)

    neighbor = chromosome[:p_u] + others + moved_u + chromosome[p_v + 1 :]

    uid_u = u.job_id * num_machines + u.operation_id
    uid_v = v.job_id * num_machines + v.operation_id
    move = (min(uid_u, uid_v), max(uid_u, uid_v))
    return neighbor, move

def n5_neighbors(
    instance: ProblemInstance,
    chromosome: list[int],
    rng: random.Random | None = None,
) -> list[tuple[list[int], tuple[int, int]]]:
    """Generate all N5 neighborhood solutions for the decoded active schedule."""
    if len(chromosome) < 2:
        return []
    if len(chromosome) != instance.total_operations:
        raise ValueError(
            f"Expected chromosome length {instance.total_operations}, got {len(chromosome)}"
        )

    makespan, machine_schedules, job_schedules = decode_active_obr(
        instance, chromosome
    )
    critical_path = _extract_critical_path(
        machine_schedules=machine_schedules,
        job_schedules=job_schedules,
        makespan=makespan,
        rng=rng,
    )
    swap_pairs = _find_n5_swap_pairs(critical_path)
    if not swap_pairs:
        return []

    op_positions = _build_chromosome_op_positions(chromosome, instance.num_jobs)
    neighbors: list[tuple[list[int], tuple[int, int]]] = []
    seen_moves: set[tuple[int, int]] = set()

    for u, v in swap_pairs:
        neighbor, move = _apply_n5_swap(
            chromosome=chromosome,
            op_positions=op_positions,
            u=u,
            v=v,
            num_machines=instance.num_machines,
        )
        if neighbor is not None and move is not None and move not in seen_moves:
            seen_moves.add(move)
            neighbors.append((neighbor, move))

    return neighbors

# return a random neighbor
def n5_neighbor(
    instance: ProblemInstance,
    chromosome: list[int],
    rng: random.Random,
) -> tuple[list[int], tuple[int, int]] | tuple[None, None]:
    """Sample a single neighbor from the N5 neighborhood."""
    candidates = n5_neighbors(instance, chromosome, rng=rng)
    if not candidates:
        return None, None
    return rng.choice(candidates)