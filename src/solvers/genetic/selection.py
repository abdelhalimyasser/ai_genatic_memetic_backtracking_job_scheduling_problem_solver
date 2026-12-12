"""
### Genetic Algorithm Selection Operators
This module implements selection operators for the genetic algorithm, specifically `tournament selection`.

### How Tournament Selection Works
1. Randomly select a subset of chromosomes from the population (the tournament).
2. Evaluate the fitness of each selected chromosome.
3. Choose the chromosome with the best fitness (lowest makespan) as the winner of the tournament.
4. Return the winning chromosome for reproduction.

### References:

- [Heuristic Approaches for Solving Job-Shop Scheduling Problems](../../../docs/references/Heuristic_Approaches_for_Solving_Job-Shop_Scheduling_Problems.pdf)
    - **Sarah M. Nasr**, **Sahar A. Sallam**, and **Rizk M. Rizk-Allah**, `ISSN: 1110-1180`, `1, January 2026`

- [ANALYSIS OF SELECTION SCHEMES FOR SOLVING JOB SHOP SCHEDULING PROBLEM USING GENETIC ALGORITHM](../../../docs/references/ANALYSIS_OF_SELECTION_SCHEMES_FOR_SOLVING_JOB_SHOP_SCHEDULING_PROBLEM_USING_GA.pdf)
    - **A.Ranjini**, **B.S.E.Zoraida**, `eISSN: 2319-1163`, ` 11, November 2013`

- [Genetic Algorithm Performance with Different Selection Strategies in Solving TSP]()
    - **Noraini Mohd Razali**, **John Geraghty**, `ISSN: 2078-0966 (Online)`, `6 - 8, July 2011`
"""

from __future__ import annotations

import random


def tournament_selection(
    population: list[list[int]],
    fitnesses: list[int],
    rng: random.Random,
    tournament_size: int = 3,
) -> list[int]:
    """Select one parent via tournament selection,
    select random ex:3, then select the lower one then it will be the first parent,
    repeat for the second parent, .... 
    """
    if not population:
        raise ValueError("population cannot be empty")
    if len(population) != len(fitnesses):
        raise ValueError("population and fitnesses must have the same length")

    k = min(max(1, tournament_size), len(population))
    contenders = rng.sample(range(len(population)), k=k)
    winner_idx = min(contenders, key=lambda idx: fitnesses[idx])

    return population[winner_idx][:]
