from __future__ import annotations

import random

from src.models.problem_instance import ProblemInstance
from src.solvers.genetic.encoding import evaluate_fitness
from src.solvers.memetic.neighborhood import n5_neighbors


def tabu_search(
    instance: ProblemInstance,
    chromosome: list[int],
    rng: random.Random,
    iterations: int = 20,
    neighbors_per_iter: int = 10,
    tenure: int = 7,
) -> tuple[list[int], int]:
    """Run N5-based tabu search local improvement on an OBR chromosome."""
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if neighbors_per_iter <= 0:
        raise ValueError("neighbors_per_iter must be positive")
    if tenure < 0:
        raise ValueError("tenure must be non-negative")

    if not chromosome:
        return [], 0

    current_chromosome = chromosome[:]
    current_fitness = evaluate_fitness(instance, current_chromosome)

    best_chromosome = current_chromosome[:]
    best_fitness = current_fitness

    tabu_list: list[tuple[int, int]] = []

    # Tabu search iterations using the N5 critical-block neighborhood
    for _ in range(iterations):
        candidates = n5_neighbors(instance, current_chromosome, rng=rng)
        if not candidates:
            break

        if len(candidates) > neighbors_per_iter:
            candidates = rng.sample(candidates, neighbors_per_iter)

        evaluated_candidates: list[tuple[int, list[int], tuple[int, int]]] = []
        allowed_candidates: list[tuple[int, list[int], tuple[int, int]]] = []

        for neighbor, move in candidates:
            fitness = evaluate_fitness(instance, neighbor)
            entry = (fitness, neighbor, move)
            evaluated_candidates.append(entry)

            is_tabu = move in tabu_list
            # Aspiration criterion: allow if not tabu or strictly better than best_fitness
            if (not is_tabu) or (fitness < best_fitness):
                allowed_candidates.append(entry)

        if allowed_candidates:
            best_candidate = min(allowed_candidates, key=lambda item: item[0])
        else:
            # All N5 moves are tabu and fail aspiration: pick oldest tabu move to avoid stalling
            tabu_rank = {move: idx for idx, move in enumerate(tabu_list)}
            best_candidate = min(
                evaluated_candidates,
                key=lambda item: (tabu_rank[item[2]], item[0]),
            )

        cand_fitness, cand_chromosome, cand_move = best_candidate

        # Move to the chosen neighbor (even if worse than current)
        current_chromosome = cand_chromosome
        current_fitness = cand_fitness

        # Update tabu list with the new move
        if tenure > 0:
            if cand_move in tabu_list:
                tabu_list.remove(cand_move)
            tabu_list.append(cand_move)
            if len(tabu_list) > tenure:
                tabu_list.pop(0)

        # Update global best solution found so far
        if current_fitness < best_fitness:
            best_fitness = current_fitness
            best_chromosome = current_chromosome[:]

    return best_chromosome, best_fitness
