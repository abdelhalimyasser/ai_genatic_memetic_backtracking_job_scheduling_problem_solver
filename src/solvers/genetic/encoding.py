"""
### Genetic Algorithm Encoding and Decoding for Job Shop Scheduling Problem

using `OBR (Operation-Based Representation)` encoding, 
where each chromosome is a list of job IDs representing the order of operations to be scheduled. 

### How OBR Encoding Works
#### Suppose you have 3 jobs (J1, J2, J3), each with 2 operations:
Chromosome: `[J2, J1, J3, J1, J2, J3]`
 - 1st J2 → Operation 1 of Job 2 (O_{2,1})
 - 1st J1 → Operation 1 of Job 1 (O_{1,1})
 - 1st J3 → Operation 1 of Job 3 (O_{3,1})
 - 2nd J1 → Operation 2 of Job 1 (O_{1,2})
 - 2nd J2 → Operation 2 of Job 2 (O_{2,2})
 - 2nd J3 → Operation 2 of Job 3 (O_{3,2})

### Decoding OBR Chromosome to Schedule
1. Initialize job and machine ready times to 0.
2. For each job ID in the chromosome:
   - Determine the next operation for that job.
   - Find the earliest feasible start time based on job and machine ready times.
   - Schedule the operation and update ready times.

### Fitness Evaluation
- The fitness of a chromosome is evaluated by decoding it into a schedule and calculating the makespan, which is the total time required to complete all jobs. 
- Lower makespan indicates a better solution, so the fitness function returns the makespan as an integer value. 

## References:
- [ANALYSIS OF SELECTION SCHEMES FOR SOLVING JOB SHOP SCHEDULING PROBLEM USING GENETIC ALGORITHM]()
    - **A.Ranjini**, **B.S.E.Zoraida**, `eISSN: 2319-1163`, ` 11, November 2013`

"""

from __future__ import annotations

import random

from src.models.problem_instance import ProblemInstance
from src.models.scheduled_operation import ScheduledOperation


def create_chromosome(instance: ProblemInstance, r: random.Random) -> list[int]:
    chromosome = [    # as it is represented as matrix
        job_id
        for job_id in range(instance.num_jobs)
        for _ in range(instance.num_machines)
    ]
    r.shuffle(chromosome)
    return chromosome


def _find_active_slot(
        machine_ops: list[ScheduledOperation], 
        job_ready_time: int,
        machine_ready_time: int,
        duration: int
) -> tuple[int, int]:

    earliest_start = max(job_ready_time, machine_ready_time)

    prev_end = 0
    for idx, scheduled in enumerate(machine_ops):
        gap_start = prev_end
        gap_end = scheduled.start_time

        candidate_start = max(gap_start, job_ready_time)
        candidate_end = candidate_start + duration

        if candidate_end <= gap_end and candidate_start < earliest_start:
            return candidate_start, idx

        prev_end = max(prev_end, scheduled.end_time)

    return earliest_start, len(machine_ops)


def decode_active_obr(
    instance: ProblemInstance, chromosome: list[int]
) -> tuple[int, dict[int, list[ScheduledOperation]], dict[int, list[ScheduledOperation]]]:
    
    next_op_idx   = [0] * instance.num_jobs
    job_ready     = [0] * instance.num_jobs
    machine_ready = [0] * instance.num_machines
    machine_schedules = {
        m: [] for m in range(instance.num_machines)
    }
    job_schedules = {
        j: [] for j in range(instance.num_jobs)
    }

    for job_id in chromosome:
        op_id = next_op_idx[job_id]
        op = instance.get_operation(job_id, op_id)
        m_id = op.machine_id

        start_time, insert_idx = _find_active_slot(
            machine_ops=machine_schedules[m_id],
            job_ready_time=job_ready[job_id],
            machine_ready_time=machine_ready[m_id],
            duration=op.duration,
        )
        end_time = start_time + op.duration

        scheduled = ScheduledOperation(
            operation=op,
            start_time=start_time,
            end_time=end_time,
        )

        machine_schedules[m_id].insert(insert_idx, scheduled)
        job_schedules[job_id].append(scheduled)

        job_ready[job_id] = max(job_ready[job_id], end_time)
        machine_ready[m_id] = max(machine_ready[m_id], end_time)
        next_op_idx[job_id] += 1

    makespan = max(
        (sched.end_time for ops in machine_schedules.values() for sched in ops),
        default=0,
    )

    return makespan, machine_schedules, job_schedules


def evaluate_fitness(instance: ProblemInstance, chromosome: list[int]) -> int:
    makespan, _, _ = decode_active_obr(instance, chromosome)
    return makespan
