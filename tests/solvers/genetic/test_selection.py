from __future__ import annotations

from collections import Counter
import random

import pytest

from src.solvers.genetic.selection import (
    rank_based_selection,
    roulette_wheel_selection,
    select_parent,
    tournament_selection,
)


class TestTournamentSelection:
    def test_returns_copy_without_mutating_population(self) -> None:
        population = [[0, 1], [1, 0], [0, 0]]
        fitnesses = [15, 10, 20]
        snapshot = [chrom[:] for chrom in population]
        selected = tournament_selection(
            population, fitnesses, random.Random(42), tournament_size=3
        )
        assert selected == [1, 0]
        assert selected is not population[1]
        selected[0] = 999
        assert population == snapshot

    def test_deterministic_for_same_seed(self) -> None:
        population = [[i, i + 1] for i in range(6)]
        fitnesses = [30, 12, 25, 8, 19, 40]
        first = tournament_selection(population, fitnesses, random.Random(77), 3)
        second = tournament_selection(population, fitnesses, random.Random(77), 3)
        assert first == second

    def test_prefers_lower_makespan(self) -> None:
        population = [[0], [1], [2], [3], [4]]
        fitnesses = [10, 20, 30, 40, 50]
        rng = random.Random(123)
        counts = Counter(
            tournament_selection(population, fitnesses, rng, 3)[0]
            for _ in range(200)
        )
        assert counts[0] > counts[2]
        assert counts[1] > counts[3]
        assert counts[4] == 0

    def test_ties_are_handled_validly(self) -> None:
        population = [[0], [1], [2], [3]]
        rng = random.Random(5)
        picks = {
            tournament_selection(population, [10, 10, 10, 10], rng, 2)[0]
            for _ in range(30)
        }
        assert picks.issubset({0, 1, 2, 3})
        assert len(picks) > 1


class TestTournamentSelectionEdgeCases:
    def test_tournament_size_one_can_select_any_individual(self) -> None:
        population = [[0], [1], [2], [3]]
        fitnesses = [10, 20, 30, 40]
        rng = random.Random(11)
        picks = {
            tournament_selection(population, fitnesses, rng, tournament_size=1)[0]
            for _ in range(60)
        }
        assert picks == {0, 1, 2, 3}

    def test_tournament_size_at_least_population_picks_global_best(self) -> None:
        population = [[0], [1], [2], [3]]
        fitnesses = [25, 12, 40, 18]
        for size in (len(population), len(population) + 5):
            for seed in range(10):
                chosen = tournament_selection(
                    population, fitnesses, random.Random(seed), tournament_size=size
                )
                assert chosen == [1]

    @pytest.mark.parametrize("bad_size", [0, -1, -5])
    def test_non_positive_tournament_size_clamps_to_one(self, bad_size: int) -> None:
        population = [[0, 1], [1, 0]]
        chosen = tournament_selection(
            population, [10, 20], random.Random(0), tournament_size=bad_size
        )
        assert chosen in population

    def test_single_element_population_returns_a_copy(self) -> None:
        population = [[0, 1, 0, 1]]
        chosen = tournament_selection(population, [12], random.Random(0), 3)
        assert chosen == [0, 1, 0, 1]
        assert chosen is not population[0]

    def test_extreme_fitness_values(self) -> None:
        population = [[0], [1], [2], [3]]
        fitnesses = [0, 1, 10**6, 10**9]
        rng = random.Random(99)
        counts = Counter(
            tournament_selection(population, fitnesses, rng, 2)[0]
            for _ in range(100)
        )
        assert counts[0] > counts[2]
        assert counts[3] == 0


class TestRouletteWheelSelection:
    def test_prefers_lower_makespan(self) -> None:
        population = [[0], [1], [2]]
        fitnesses = [10, 20, 30]
        rng = random.Random(1234)
        counts = Counter(
            roulette_wheel_selection(population, fitnesses, rng)[0]
            for _ in range(1000)
        )
        assert counts[0] > counts[1] > counts[2]

    def test_zero_and_equal_fitnesses_are_valid(self) -> None:
        population = [[0], [1], [2]]
        for fitnesses in ([0, 1, 2], [0, 0, 0]):
            selected = roulette_wheel_selection(
                population, list(fitnesses), random.Random(7)
            )
            assert selected in population

    def test_negative_makespans_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            roulette_wheel_selection([[0], [1]], [-1, 2], random.Random(0))

    def test_deterministic_for_same_seed_and_returns_copy(self) -> None:
        population = [[0, 1], [1, 0], [2, 2]]
        fitnesses = [12, 8, 15]
        first = roulette_wheel_selection(population, fitnesses, random.Random(91))
        second = roulette_wheel_selection(population, fitnesses, random.Random(91))
        assert first == second
        assert all(first is not chromosome for chromosome in population)


class TestRankBasedSelection:
    def test_prefers_better_rank(self) -> None:
        population = [[0], [1], [2]]
        fitnesses = [10, 20, 30]
        rng = random.Random(1234)
        counts = Counter(
            rank_based_selection(population, fitnesses, rng)[0]
            for _ in range(1000)
        )
        assert counts[0] > counts[1] > counts[2]

    def test_tied_candidates_receive_equal_rank_weights(self) -> None:
        population = [[0], [1], [2], [3]]
        fitnesses = [10, 10, 30, 30]
        rng = random.Random(8)
        counts = Counter(
            rank_based_selection(population, fitnesses, rng)[0]
            for _ in range(1600)
        )
        assert all(counts[index] > 0 for index in range(4))
        assert abs(counts[0] - counts[1]) < 100
        assert abs(counts[2] - counts[3]) < 100

    def test_all_equal_fitnesses_are_sampled_without_bias(self) -> None:
        population = [[0], [1], [2], [3]]
        rng = random.Random(99)
        counts = Counter(
            rank_based_selection(population, [5, 5, 5, 5], rng)[0]
            for _ in range(400)
        )
        assert set(counts) == {0, 1, 2, 3}
        assert max(counts.values()) - min(counts.values()) < 50


class TestSelectionDispatcherAndValidation:
    @pytest.mark.parametrize("method", ["tournament", "roulette_wheel", "rank_based"])
    def test_dispatcher_supports_all_methods(self, method: str) -> None:
        population = [[0], [1], [2]]
        selected = select_parent(
            population,
            [10, 20, 30],
            random.Random(12),
            selection_method=method,  # type: ignore[arg-type]
            tournament_size=2,
        )
        assert selected in population

    def test_dispatcher_rejects_unknown_method(self) -> None:
        with pytest.raises(ValueError, match="selection_method"):
            select_parent(
                [[0]], [1], random.Random(0), selection_method="unknown"  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        "selector",
        [tournament_selection, roulette_wheel_selection, rank_based_selection],
    )
    def test_selectors_reject_invalid_population_or_fitness_lengths(self, selector) -> None:
        with pytest.raises(ValueError, match="empty"):
            selector([], [], random.Random(0))
        with pytest.raises(ValueError, match="same length"):
            selector([[0], [1]], [10], random.Random(0))

    @pytest.mark.parametrize("fitnesses", [[float("nan")], [float("inf")]])
    def test_non_finite_fitness_is_rejected(self, fitnesses) -> None:
        with pytest.raises(ValueError, match="finite"):
            roulette_wheel_selection([[0]], fitnesses, random.Random(0))  # type: ignore[arg-type]
