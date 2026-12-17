"""
Selection operators for the Job Shop Scheduling Genetic and Memetic Algorithms.

The objective in this project is makespan minimization, so all operators treat a
smaller fitness value as a better candidate.

Available methods:
- tournament: sample k candidates and return the one with the lowest makespan.
- roulette_wheel: sample proportionally to a shifted inverse-makespan weight.
- rank_based: sample proportionally to rank, independent of the absolute scale of
  makespan values. Tied candidates receive equal average ranks.
"""

from __future__ import annotations

import math
import random
from typing import Literal

SelectionMethod = Literal["tournament", "roulette_wheel", "rank_based"]
SELECTION_METHODS: tuple[SelectionMethod, ...] = (
    "tournament",
    "roulette_wheel",
    "rank_based",
)


def _validate_selection_inputs(
    population: list[list[int]],
    fitnesses: list[int],
) -> None:
    if not population:
        raise ValueError("population cannot be empty")
    if len(population) != len(fitnesses):
        raise ValueError("population and fitnesses must have the same length")

    try:
        finite_fitnesses = all(math.isfinite(float(value)) for value in fitnesses)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("fitnesses must contain finite numeric values") from exc
    if not finite_fitnesses:
        raise ValueError("fitnesses must contain finite numeric values")


def _copy_selected(population: list[list[int]], selected_index: int) -> list[int]:
    """Return a defensive copy so reproduction cannot mutate the population."""
    return population[selected_index][:]


def tournament_selection(
    population: list[list[int]],
    fitnesses: list[int],
    rng: random.Random,
    tournament_size: int = 3,
) -> list[int]:
    """Select the lowest-makespan candidate from a randomly sampled tournament."""
    _validate_selection_inputs(population, fitnesses)

    # Keep the existing behavior: clamp tournament size into [1, population].
    k = min(max(1, tournament_size), len(population))
    contenders = rng.sample(range(len(population)), k=k)
    winner_idx = min(contenders, key=lambda idx: fitnesses[idx])
    return _copy_selected(population, winner_idx)


def roulette_wheel_selection(
    population: list[list[int]],
    fitnesses: list[int],
    rng: random.Random,
) -> list[int]:
    """
    Select one candidate using roulette-wheel sampling.

    Since makespan is a cost to minimize, raw makespan must not be used directly
    as a probability weight. For the non-negative makespan objective, use

        w_i = 1 / (1 + makespan_i)

    so lower-makespan candidates receive higher probability. Adding one keeps
    the weight finite when a zero-makespan candidate is present.
    """
    _validate_selection_inputs(population, fitnesses)

    if any(fitness < 0 for fitness in fitnesses):
        raise ValueError("makespan fitness values must be non-negative")
    weights = [1.0 / (1.0 + float(fitness)) for fitness in fitnesses]
    selected_idx = rng.choices(range(len(population)), weights=weights, k=1)[0]
    return _copy_selected(population, selected_idx)


def rank_based_selection(
    population: list[list[int]],
    fitnesses: list[int],
    rng: random.Random,
) -> list[int]:
    """
    Select by rank rather than raw makespan.

    Candidates are ordered from worst to best and receive weights 1..N. Ties
    share the average of the rank positions they occupy, avoiding arbitrary
    preference for whichever tied candidate happens to appear first.
    """
    _validate_selection_inputs(population, fitnesses)

    worst_to_best = sorted(
        range(len(population)),
        key=lambda idx: fitnesses[idx],
        reverse=True,
    )
    weights = [0.0] * len(population)

    start = 0
    while start < len(worst_to_best):
        end = start + 1
        tied_fitness = fitnesses[worst_to_best[start]]
        while (
            end < len(worst_to_best)
            and fitnesses[worst_to_best[end]] == tied_fitness
        ):
            end += 1

        # These candidates occupy the 1-based ranks [start + 1, end].
        average_rank = ((start + 1) + end) / 2.0
        for position in range(start, end):
            candidate_idx = worst_to_best[position]
            weights[candidate_idx] = average_rank
        start = end

    selected_idx = rng.choices(range(len(population)), weights=weights, k=1)[0]
    return _copy_selected(population, selected_idx)


def select_parent(
    population: list[list[int]],
    fitnesses: list[int],
    rng: random.Random,
    selection_method: SelectionMethod = "tournament",
    tournament_size: int = 3,
) -> list[int]:
    """Dispatch parent selection to the configured operator."""
    if selection_method == "tournament":
        return tournament_selection(
            population,
            fitnesses,
            rng,
            tournament_size=tournament_size,
        )
    if selection_method == "roulette_wheel":
        return roulette_wheel_selection(population, fitnesses, rng)
    if selection_method == "rank_based":
        return rank_based_selection(population, fitnesses, rng)

    choices = ", ".join(SELECTION_METHODS)
    raise ValueError(
        f"selection_method must be one of: {choices}; got {selection_method!r}"
    )
