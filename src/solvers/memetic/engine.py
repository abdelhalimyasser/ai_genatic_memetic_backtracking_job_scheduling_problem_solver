"""
Memetic Algorithm Solver for Job Shop Scheduling Problem (JSSP)
This module implements a memetic algorithm to solve the Job Shop Scheduling Problem (JSSP).

How it works:
1. Initialize a population of OBR chromosomes representing potential schedules.
2. For a fixed number of generations:
   a. Evaluate the fitness (makespan) of each chromosome.
   b. Select parents using the configured Tournament, Roulette Wheel, or Rank-Based operator.
   c. Apply crossover and mutation to generate offspring.
   d. Optionally apply local search (tabu search) to improve offspring.
3. Return the best schedule found after all generations.

References:
"""


from __future__ import annotations

from collections.abc import Callable
import random
import time

from src.core.validator import validate_schedule
from src.models.problem_instance import ProblemInstance
from src.models.result import ScheduleResult
from src.solvers.genetic.crossover import job_based_crossover
from src.solvers.genetic.encoding import (
    create_chromosome,
    decode_active_obr,
    evaluate_fitness,
)
from src.solvers.genetic.mutation import swap_mutation
from src.solvers.genetic.selection import SELECTION_METHODS, SelectionMethod, select_parent
from src.solvers.memetic.tabu_search import tabu_search


def _check_positive_integer(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _check_non_negative_integer(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def _check_probability(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be between 0.0 and 1.0")


def run_memetic_algorithm(
    instance: ProblemInstance,
    population_size: int = 50,
    generations: int = 100,
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.1,
    tournament_size: int = 3,
    elitism_count: int = 1,
    local_search_rate: float = 0.3,
    tabu_iterations: int = 20,
    neighbors_per_iter: int = 10,
    tabu_tenure: int = 7,
    seed: int | None = None,
    on_generation: Callable[[int, int, float], None] | None = None,
    on_best_schedule: Callable[[int, ScheduleResult], None] | None = None,
    selection_method: SelectionMethod = "tournament",
) -> ScheduleResult:
    # Step 1: Validate parameters
    _check_positive_integer("population_size", population_size)
    _check_non_negative_integer("generations", generations)
    _check_probability("crossover_rate", crossover_rate)
    _check_probability("mutation_rate", mutation_rate)
    if selection_method not in SELECTION_METHODS:
        choices = ", ".join(SELECTION_METHODS)
        raise ValueError(f"selection_method must be one of: {choices}")
    if selection_method == "tournament":
        _check_positive_integer("tournament_size", tournament_size)
    _check_non_negative_integer("elitism_count", elitism_count)
    if not (0 <= elitism_count <= population_size):
        raise ValueError("elitism_count must be between 0 and population_size")

    _check_probability("local_search_rate", local_search_rate)
    _check_positive_integer("tabu_iterations", tabu_iterations)
    _check_positive_integer("neighbors_per_iter", neighbors_per_iter)
    _check_non_negative_integer("tabu_tenure", tabu_tenure)

    start_time = time.perf_counter()
    rng = random.Random(seed)

    # Step 2: Initialize population and evaluate initial fitness
    population = [create_chromosome(instance, rng) for _ in range(population_size)]
    fitnesses = [evaluate_fitness(instance, chrom) for chrom in population]

    best_idx = min(range(population_size), key=lambda idx: fitnesses[idx])
    best_chromosome = population[best_idx][:]
    best_fitness = fitnesses[best_idx]

    # Step 3: Evolution loop across generations
    for gen in range(generations):
        next_population: list[list[int]] = []
        next_fitnesses: list[int] = []

        # Elitism: carry over the best individuals directly
        if elitism_count > 0:
            elite_indices = sorted(
                range(population_size), key=lambda idx: fitnesses[idx]
            )[:elitism_count]
            for idx in elite_indices:
                next_population.append(population[idx][:])
                next_fitnesses.append(fitnesses[idx])

        while len(next_population) < population_size:
            parent1 = select_parent(
                population,
                fitnesses,
                rng,
                selection_method=selection_method,
                tournament_size=tournament_size,
            )
            parent2 = select_parent(
                population,
                fitnesses,
                rng,
                selection_method=selection_method,
                tournament_size=tournament_size,
            )

            # Crossover
            if rng.random() < crossover_rate:
                child = job_based_crossover(parent1, parent2, instance.num_jobs, rng)
            else:
                child = parent1[:]

            # Mutation
            child = swap_mutation(child, mutation_rate, rng)

            # Local Search (Tabu Search): apply with probability local_search_rate
            if rng.random() < local_search_rate:
                child, child_fitness = tabu_search(
                    instance=instance,
                    chromosome=child,
                    rng=rng,
                    iterations=tabu_iterations,
                    neighbors_per_iter=neighbors_per_iter,
                    tenure=tabu_tenure,
                )
            else:
                child_fitness = evaluate_fitness(instance, child)

            next_population.append(child)
            next_fitnesses.append(child_fitness)

        population = next_population
        fitnesses = next_fitnesses

        # Track the best individual found so far
        gen_best_idx = min(range(population_size), key=lambda idx: fitnesses[idx])
        improved = False
        if fitnesses[gen_best_idx] < best_fitness:
            best_fitness = fitnesses[gen_best_idx]
            best_chromosome = population[gen_best_idx][:]
            improved = True

        if on_generation is not None:
            avg_fitness = sum(fitnesses) / population_size
            on_generation(gen + 1, best_fitness, avg_fitness)

        if on_best_schedule is not None and (gen == 0 or improved):
            live_makespan, live_machines, live_jobs = decode_active_obr(
                instance, best_chromosome
            )
            on_best_schedule(
                gen + 1,
                ScheduleResult(
                    instance_name=instance.name,
                    algorithm_name="Memetic Algorithm",
                    makespan=live_makespan,
                    is_feasible=True,
                    runtime_sec=time.perf_counter() - start_time,
                    machine_schedules=live_machines,
                    job_schedules=live_jobs,
                ),
            )

    # Step 4: Final schedule decoding and validation
    makespan, machine_schedules, job_schedules = decode_active_obr(
        instance, best_chromosome
    )
    is_feasible, _ = validate_schedule(instance, machine_schedules, job_schedules)

    return ScheduleResult(
        instance_name=instance.name,
        algorithm_name="Memetic Algorithm",
        makespan=makespan,
        is_feasible=is_feasible,
        runtime_sec=time.perf_counter() - start_time,
        machine_schedules=machine_schedules,
        job_schedules=job_schedules,
    )
