"""
### Tabu search local improvement for OBR using the N5 critical-block neighborhood.
The tabu list stores the last `tenure` moves (pairs of operations swapped).

### How it works
1. Start with an initial OBR chromosome and its fitness (makespan).
2. For a fixed number of iterations:
   a. Generate the N5 neighborhood of the current chromosome.
   b. Evaluate the fitness of each neighbor.
   c. Select the best neighbor that is not tabu, or satisfies the aspiration criterion.
   d. Move to the selected neighbor, update the tabu list, and update the best solution found so far.
3. Return the best chromosome and its fitness after all iterations.
4. If a tabu move results in a strictly better solution than the best found so far, it is allowed.
5. The tenure parameter controls how long a move remains tabu, preventing cycling and encouraging exploration of the search space.

### References:

- A hybrid genetic algorithm for the job shop scheduling problem
    - Jose Fernando Goncßalves a, Jorge Jose de Magalh~aes Mendes b, Maurcio G.C. Resende, `10.1016/j.ejor.2004.03.012`, `24 June 2004`



"""

from __future__ import annotations

import random

from src.models.problem_instance import ProblemInstance
from src.solvers.genetic.encoding import evaluate_fitness
from src.solvers.memetic.neighborhood import n5_neighbors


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
    

def tabu_search(
    instance: ProblemInstance,
    chromosome: list[int],
    rng: random.Random,
    iterations: int = 20,
    neighbors_per_iter: int = 10,
    tenure: int = 7,
) -> tuple[list[int], int]:
    """Run N5-based tabu search local improvement on an OBR chromosome."""
    if not chromosome:
        return [], 0
    
    _check_positive_integer("iterations", iterations)
    _check_positive_integer("neighbors_per_iter", neighbors_per_iter)
    _check_non_negative_integer("tenure", tenure)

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