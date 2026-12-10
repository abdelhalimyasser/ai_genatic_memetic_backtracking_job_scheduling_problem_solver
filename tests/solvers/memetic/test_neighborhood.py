from __future__ import annotations

from collections import Counter
import random

import pytest

from src.core.validator import validate_schedule
from src.models import Operation, ProblemInstance
from src.solvers.genetic.encoding import decode_active_obr
from src.solvers.memetic.neighborhood import n5_neighbor, n5_neighbors


def _make_multi_block_3x3() -> tuple[ProblemInstance, list[int]]:
    instance = ProblemInstance(
        name="multi_block_3x3",
        num_jobs=3,
        num_machines=3,
        jobs=[
            [Operation(0, 0, 0, 3), Operation(0, 1, 1, 10), Operation(0, 2, 2, 12)],
            [Operation(1, 0, 0, 4), Operation(1, 1, 1, 10), Operation(1, 2, 2, 6)],
            [Operation(2, 0, 0, 5), Operation(2, 1, 1, 4), Operation(2, 2, 2, 22)],
        ],
    )
    chromosome = [0, 1, 2, 2, 0, 1, 1, 2, 0]
    return instance, chromosome


class TestN5Neighborhood:
    def test_n5_first_intermediate_and_last_block_rules(self) -> None:
        instance, chromosome = _make_multi_block_3x3()

        neighbors = n5_neighbors(instance, chromosome)
        moves = [move for _, move in neighbors]

        # Critical path blocks:
        # B0 (M0): [(0,0), (1,0), (2,0)] -> back swap ((1,0), (2,0)) => (3, 6)
        # B1 (M1): [(2,1), (0,1), (1,1)] -> front ((2,1), (0,1)) => (1, 7), back ((0,1), (1,1)) => (1, 4)
        # B2 (M2): [(1,2), (2,2), (0,2)] -> front swap ((1,2), (2,2)) => (5, 8)
        assert moves == [(3, 6), (1, 7), (1, 4), (5, 8)]

        expected_counts = Counter(chromosome)
        for neighbor, _ in neighbors:
            assert len(neighbor) == len(chromosome)
            assert Counter(neighbor) == expected_counts
            _, machine_schedules, job_schedules = decode_active_obr(instance, neighbor)
            is_valid, errors = validate_schedule(instance, machine_schedules, job_schedules)
            assert is_valid is True
            assert errors == []

    def test_n5_reverses_operations_even_with_intermediate_same_job_genes(self) -> None:
        instance = ProblemInstance(
            name="intermediate_genes",
            num_jobs=2,
            num_machines=3,
            jobs=[
                [Operation(0, 0, 0, 4), Operation(0, 1, 1, 1), Operation(0, 2, 2, 1)],
                [Operation(1, 0, 1, 3), Operation(1, 1, 0, 5), Operation(1, 2, 2, 4)],
            ],
        )
        # Critical path is [(0,0), (1,1), (1,2)]. (0,0) is at index 0 and (1,1) at index 3,
        # with both (0,1) at index 1 and (1,0) at index 2 in between.
        chromosome = [0, 0, 1, 1, 0, 1]
        neighbors = n5_neighbors(instance, chromosome)

        assert len(neighbors) >= 1
        found_reversed = False
        for neighbor, _ in neighbors:
            _, machine_schedules, _ = decode_active_obr(instance, neighbor)
            m0_order = [
                (s.operation.job_id, s.operation.operation_id)
                for s in machine_schedules[0]
            ]
            if m0_order == [(1, 1), (0, 0)]:
                found_reversed = True
                break
        assert found_reversed is True

    def test_single_critical_block_returns_empty(self) -> None:
        instance = ProblemInstance(
            name="single_block_2x2",
            num_jobs=2,
            num_machines=2,
            jobs=[
                [Operation(0, 0, 0, 5), Operation(0, 1, 1, 1)],
                [Operation(1, 0, 1, 1), Operation(1, 1, 0, 8)],
            ],
        )
        chromosome = [0, 0, 1, 1]

        assert n5_neighbors(instance, chromosome) == []
        assert n5_neighbor(instance, chromosome, random.Random(0)) == (None, None)

    def test_n5_original_chromosome_not_modified(self) -> None:
        instance, chromosome = _make_multi_block_3x3()
        snapshot = chromosome[:]

        n5_neighbors(instance, chromosome)
        n5_neighbor(instance, chromosome, random.Random(42))

        assert chromosome == snapshot

    def test_n5_deterministic_with_same_seed(self) -> None:
        instance, chromosome = _make_multi_block_3x3()

        res1 = n5_neighbor(instance, chromosome, random.Random(123))
        res2 = n5_neighbor(instance, chromosome, random.Random(123))
        assert res1 == res2

    def test_n5_edge_cases_and_validation(self) -> None:
        instance_1x1 = ProblemInstance(
            name="1x1",
            num_jobs=1,
            num_machines=1,
            jobs=[[Operation(0, 0, 0, 5)]],
        )
        assert n5_neighbors(instance_1x1, []) == []
        assert n5_neighbors(instance_1x1, [0]) == []
        assert n5_neighbor(instance_1x1, [0], random.Random(0)) == (None, None)

        instance_zero = ProblemInstance(
            name="zero_2x2",
            num_jobs=2,
            num_machines=2,
            jobs=[
                [Operation(0, 0, 0, 0), Operation(0, 1, 1, 0)],
                [Operation(1, 0, 1, 0), Operation(1, 1, 0, 0)],
            ],
        )
        assert n5_neighbors(instance_zero, [0, 1, 0, 1]) == []

        instance_3x3, _ = _make_multi_block_3x3()
        with pytest.raises(ValueError, match="chromosome length"):
            n5_neighbors(instance_3x3, [0, 1, 2])
