from __future__ import annotations

import io
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.gui.charts import (
    BG_MAIN,
    BG_SURFACE,
    SOLVER_COLORS,
    TEXT_PRIMARY,
    build_gantt_figure,
    build_makespan_comparison_figure,
    build_runtime_comparison_figure,
    close_figure,
    create_convergence_figure,
    draw_convergence_figure,
)
from src.gui.data import (
    HISTORY_COLUMNS,
    SCHEDULE_COLUMNS,
    dataframe_to_csv_bytes,
    discover_instances,
    history_to_dataframe,
    load_selected_instance,
    schedule_to_dataframe,
)
from src.models import Operation, ProblemInstance, ScheduleResult
from src.solvers.backtracking import run_backtracking
from src.solvers.genetic import run_genetic_algorithm
from src.solvers.memetic import run_memetic_algorithm


def _make_3x3_instance() -> ProblemInstance:
    jobs_spec = [
        [(0, 2), (1, 3), (2, 4)],
        [(1, 5), (2, 1), (0, 2)],
        [(2, 3), (0, 4), (1, 2)],
    ]
    jobs = [
        [
            Operation(job_id=j_id, operation_id=op_id, machine_id=m_id, duration=dur)
            for op_id, (m_id, dur) in enumerate(job_ops)
        ]
        for j_id, job_ops in enumerate(jobs_spec)
    ]
    return ProblemInstance(
        name="mini3x3",
        num_jobs=3,
        num_machines=3,
        jobs=jobs,
    )


class TestGenerationAndLiveScheduleCallbacks:
    def test_genetic_callbacks_are_non_breaking_and_accurate(self) -> None:
        inst = _make_3x3_instance()
        baseline = run_genetic_algorithm(inst, population_size=10, generations=8, seed=42)

        events: list[tuple[int, int, float]] = []
        live_schedules: list[tuple[int, ScheduleResult]] = []
        with_cb = run_genetic_algorithm(
            inst,
            population_size=10,
            generations=8,
            seed=42,
            on_generation=lambda g, b, a: events.append((g, b, a)),
            on_best_schedule=lambda g, r: live_schedules.append((g, r)),
        )

        assert with_cb.makespan == baseline.makespan
        assert with_cb.machine_schedules == baseline.machine_schedules
        assert len(events) == 8
        assert [e[0] for e in events] == list(range(1, 9))
        bests = [e[1] for e in events]
        assert all(bests[i] >= bests[i + 1] for i in range(len(bests) - 1))
        assert bests[-1] == with_cb.makespan
        assert all(isinstance(e[2], float) and e[2] >= e[1] for e in events)

        assert len(live_schedules) >= 1
        assert live_schedules[0][0] == 1
        assert live_schedules[-1][1].makespan == with_cb.makespan

    def test_memetic_callbacks_are_non_breaking_and_accurate(self) -> None:
        inst = _make_3x3_instance()
        baseline = run_memetic_algorithm(
            inst,
            population_size=6,
            generations=5,
            local_search_rate=0.4,
            tabu_iterations=5,
            neighbors_per_iter=4,
            tabu_tenure=3,
            seed=99,
        )

        events: list[tuple[int, int, float]] = []
        live_schedules: list[tuple[int, ScheduleResult]] = []
        with_cb = run_memetic_algorithm(
            inst,
            population_size=6,
            generations=5,
            local_search_rate=0.4,
            tabu_iterations=5,
            neighbors_per_iter=4,
            tabu_tenure=3,
            seed=99,
            on_generation=lambda g, b, a: events.append((g, b, a)),
            on_best_schedule=lambda g, r: live_schedules.append((g, r)),
        )

        assert with_cb.makespan == baseline.makespan
        assert with_cb.machine_schedules == baseline.machine_schedules
        assert len(events) == 5
        assert [e[0] for e in events] == list(range(1, 6))
        bests = [e[1] for e in events]
        assert all(bests[i] >= bests[i + 1] for i in range(len(bests) - 1))
        assert bests[-1] == with_cb.makespan
        assert all(isinstance(e[2], float) and e[2] >= e[1] for e in events)

        assert len(live_schedules) >= 1
        assert live_schedules[-1][1].makespan == with_cb.makespan

    def test_backtracking_runs_without_live_schedule_callback(self) -> None:
        inst = _make_3x3_instance()
        result = run_backtracking(
            inst, initial_depth=5, depth_increment=4, max_seconds=1.0
        )

        assert isinstance(result, ScheduleResult)
        assert result.is_feasible
        assert result.makespan >= 0
        assert (
            sum(len(ops) for ops in result.job_schedules.values())
            == inst.total_operations
        )
        assert (
            sum(len(ops) for ops in result.machine_schedules.values())
            == inst.total_operations
        )


class TestGuiDataHelpers:
    def test_discover_and_load_real_instances(self) -> None:
        refs = discover_instances()
        assert "ft06" in refs
        assert "ta01" in refs

        ft06 = load_selected_instance(refs["ft06"])
        assert ft06.name == "ft06"
        assert ft06.num_jobs == 6
        assert ft06.num_machines == 6

    def test_schedule_and_history_dataframes_and_csv_bytes(self) -> None:
        inst = _make_3x3_instance()
        events: list[tuple[int, int, float]] = []
        res = run_genetic_algorithm(
            inst,
            population_size=8,
            generations=4,
            seed=7,
            on_generation=lambda g, b, a: events.append((g, b, a)),
        )

        sched_df = schedule_to_dataframe(res)
        assert list(sched_df.columns) == SCHEDULE_COLUMNS
        assert len(sched_df) == inst.total_operations
        machine_nums = [int(m[1:]) for m in sched_df["Machine"]]
        starts = list(sched_df["Start"])
        assert list(zip(machine_nums, starts)) == sorted(zip(machine_nums, starts))

        hist_df = history_to_dataframe(events)
        assert list(hist_df.columns) == HISTORY_COLUMNS
        assert len(hist_df) == 4

        sched_csv = dataframe_to_csv_bytes(sched_df)
        hist_csv = dataframe_to_csv_bytes(hist_df)
        assert isinstance(sched_csv, bytes)
        assert isinstance(hist_csv, bytes)

        parsed_sched = pd.read_csv(io.BytesIO(sched_csv))
        assert list(parsed_sched.columns) == SCHEDULE_COLUMNS
        assert len(parsed_sched) == inst.total_operations

        parsed_hist = pd.read_csv(io.BytesIO(hist_csv))
        assert list(parsed_hist.columns) == HISTORY_COLUMNS
        assert len(parsed_hist) == 4


class TestGuiCharts:
    def test_convergence_figure_dark_theme_and_cleanup(self) -> None:
        before = set(plt.get_fignums())
        fig = create_convergence_figure(
            [(1, 20, 24.5), (2, 18, 21.0), (3, 16, 19.2)],
            algorithm_name="Genetic Algorithm",
        )
        assert len(fig.axes) == 1
        assert len(fig.axes[0].lines) == 2

        draw_convergence_figure(fig, [(1, 15, 17.0)], algorithm_name="Memetic Algorithm")
        assert len(fig.axes) == 1

        close_figure(fig)
        assert set(plt.get_fignums()) == before

    def test_gantt_figure_structure_interactive_and_dark_theme(self) -> None:
        inst = _make_3x3_instance()
        res = run_backtracking(inst, initial_depth=5, depth_increment=4, max_seconds=1.0)
        fig = build_gantt_figure(res, status_tag="Live · Gen 3")

        assert fig.layout.paper_bgcolor == BG_MAIN
        assert fig.layout.plot_bgcolor == BG_SURFACE
        assert fig.layout.font.color == TEXT_PRIMARY
        assert fig.layout.barmode == "overlay"
        assert fig.layout.uirevision == res.instance_name
        assert "Live · Gen 3" in fig.layout.title.text
        assert list(fig.layout.yaxis.categoryarray) == ["M0", "M1", "M2"]
        assert len(fig.data) == inst.num_jobs

        total_bars = sum(len(trace.x) for trace in fig.data)
        assert total_bars == inst.total_operations
        for trace in fig.data:
            assert trace.orientation == "h"
            assert all(t.startswith("J") and "-O" in t for t in trace.text)
            assert "Job:" in trace.hovertemplate
            assert "Operation:" in trace.hovertemplate
            assert "Machine:" in trace.hovertemplate
            assert "Start:" in trace.hovertemplate
            assert "End:" in trace.hovertemplate
            assert "Duration:" in trace.hovertemplate

    def test_comparison_charts_single_instance_multi_run_and_colors(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "Algorithm": "Backtracking",
                    "Best Makespan": 55,
                    "Worst Makespan": 55,
                    "Average Makespan": 55.0,
                    "STD": 0.0,
                    "Execution Time (sec)": 0.125,
                },
                {
                    "Algorithm": "Genetic Algorithm",
                    "Best Makespan": 57,
                    "Worst Makespan": 62,
                    "Average Makespan": 59.4,
                    "STD": 1.85,
                    "Execution Time (sec)": 0.4521,
                },
                {
                    "Algorithm": "Memetic Algorithm",
                    "Best Makespan": 55,
                    "Worst Makespan": 58,
                    "Average Makespan": 56.2,
                    "STD": 1.1,
                    "Execution Time (sec)": 0.8934,
                },
            ]
        )

        makespan_fig = build_makespan_comparison_figure(df, show_mean=True)
        runtime_fig = build_runtime_comparison_figure(df)

        # Dark theme & layout
        for fig in (makespan_fig, runtime_fig):
            assert fig.layout.paper_bgcolor == BG_MAIN
            assert fig.layout.plot_bgcolor == BG_SURFACE
            assert fig.layout.font.color == TEXT_PRIMARY
            assert fig.layout.barmode == "group"
            assert list(fig.layout.xaxis.categoryarray) == [
                "Backtracking",
                "Genetic Algorithm",
                "Memetic Algorithm",
            ]

        # Chart 1: Best + Mean bars per solver = 6 traces, exact labels on top
        assert len(makespan_fig.data) == 6
        assert "Makespan" in makespan_fig.layout.title.text
        assert "Lower is Better" in makespan_fig.layout.title.text
        makespan_by_name = {trace.name: trace for trace in makespan_fig.data}
        assert makespan_by_name["Backtracking (Best)"].text == ("55",)
        assert makespan_by_name["Genetic Algorithm (Best)"].text == ("57",)
        assert makespan_by_name["Genetic Algorithm (Mean)"].text == ("59.4",)
        assert makespan_by_name["Memetic Algorithm (Mean)"].text == ("56.2",)
        for trace in makespan_fig.data:
            assert trace.textposition == "outside"

        # Chart 2: Runtime bars per solver = 3 traces, exact labels on top
        assert len(runtime_fig.data) == 3
        assert "Execution Time" in runtime_fig.layout.title.text
        runtime_by_name = {trace.name: trace for trace in runtime_fig.data}
        assert runtime_by_name["Backtracking"].text == ("0.1250s",)
        assert runtime_by_name["Genetic Algorithm"].text == ("0.4521s",)
        assert runtime_by_name["Memetic Algorithm"].text == ("0.8934s",)
        for trace in runtime_fig.data:
            assert trace.textposition == "outside"

        # Consistent solver colors across both charts
        for solver in ("Backtracking", "Genetic Algorithm", "Memetic Algorithm"):
            expected = SOLVER_COLORS[solver]
            assert makespan_by_name[f"{solver} (Best)"].marker.color == expected
            assert makespan_by_name[f"{solver} (Mean)"].marker.color == expected
            assert runtime_by_name[solver].marker.color == expected

    def test_comparison_charts_subset_solvers_and_single_run(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "Algorithm": "Genetic Algorithm",
                    "Best Makespan": 60,
                    "Worst Makespan": 60,
                    "Average Makespan": 60.0,
                    "STD": 0.0,
                    "Execution Time (sec)": 0.25,
                },
                {
                    "Algorithm": "Memetic Algorithm",
                    "Best Makespan": 55,
                    "Worst Makespan": 55,
                    "Average Makespan": 55.0,
                    "STD": 0.0,
                    "Execution Time (sec)": 0.6,
                },
            ]
        )

        # Auto-detects single run (Best == Mean and STD == 0) -> only Best bars
        makespan_fig = build_makespan_comparison_figure(df)
        runtime_fig = build_runtime_comparison_figure(df)

        assert list(makespan_fig.layout.xaxis.categoryarray) == [
            "Genetic Algorithm",
            "Memetic Algorithm",
        ]
        assert len(makespan_fig.data) == 2
        assert len(runtime_fig.data) == 2
        assert makespan_fig.data[0].name == "Genetic Algorithm"
        assert makespan_fig.data[1].name == "Memetic Algorithm"
        assert makespan_fig.data[0].marker.color == SOLVER_COLORS["Genetic Algorithm"]
        assert makespan_fig.data[1].marker.color == SOLVER_COLORS["Memetic Algorithm"]
        assert runtime_fig.data[0].marker.color == SOLVER_COLORS["Genetic Algorithm"]
        assert runtime_fig.data[1].marker.color == SOLVER_COLORS["Memetic Algorithm"]

    def test_comparison_charts_adapt_to_multiple_instances_and_empty(self) -> None:
        multi_df = pd.DataFrame(
            [
                {
                    "Instance": "ft06",
                    "Algorithm": "Backtracking",
                    "Best Makespan": 55,
                    "Average Makespan": 55.0,
                    "STD": 0.0,
                    "Execution Time (sec)": 0.12,
                },
                {
                    "Instance": "ft06",
                    "Algorithm": "Genetic Algorithm",
                    "Best Makespan": 58,
                    "Average Makespan": 60.5,
                    "STD": 1.2,
                    "Execution Time (sec)": 0.35,
                },
                {
                    "Instance": "ft06",
                    "Algorithm": "Memetic Algorithm",
                    "Best Makespan": 55,
                    "Average Makespan": 56.0,
                    "STD": 0.8,
                    "Execution Time (sec)": 0.72,
                },
                {
                    "Instance": "la01",
                    "Algorithm": "Genetic Algorithm",
                    "Best Makespan": 680,
                    "Average Makespan": 695.0,
                    "STD": 8.5,
                    "Execution Time (sec)": 1.15,
                },
                {
                    "Instance": "la01",
                    "Algorithm": "Memetic Algorithm",
                    "Best Makespan": 666,
                    "Average Makespan": 671.5,
                    "STD": 4.0,
                    "Execution Time (sec)": 2.40,
                },
            ]
        )

        makespan_fig = build_makespan_comparison_figure(multi_df)
        runtime_fig = build_runtime_comparison_figure(multi_df)

        assert makespan_fig.layout.barmode == "group"
        assert runtime_fig.layout.barmode == "group"
        assert makespan_fig.layout.xaxis.title.text == "Instance"
        assert runtime_fig.layout.xaxis.title.text == "Instance"
        assert list(makespan_fig.layout.xaxis.categoryarray) == ["ft06", "la01"]
        assert list(runtime_fig.layout.xaxis.categoryarray) == ["ft06", "la01"]

        # Missing Backtracking on la01 handled cleanly as None
        rt_by_solver = {t.name: t for t in runtime_fig.data}
        assert list(rt_by_solver["Backtracking"].x) == ["ft06", "la01"]
        assert list(rt_by_solver["Backtracking"].y) == [0.12, None]
        assert rt_by_solver["Backtracking"].marker.color == SOLVER_COLORS["Backtracking"]
        assert rt_by_solver["Genetic Algorithm"].marker.color == SOLVER_COLORS["Genetic Algorithm"]
        assert rt_by_solver["Memetic Algorithm"].marker.color == SOLVER_COLORS["Memetic Algorithm"]

        # Single unique value in an "Instance" column still renders single-instance mode
        single_inst_col_df = multi_df[multi_df["Instance"] == "ft06"]
        single_fig = build_runtime_comparison_figure(single_inst_col_df)
        assert single_fig.layout.xaxis.title.text == "Algorithm"
        assert list(single_fig.layout.xaxis.categoryarray) == [
            "Backtracking",
            "Genetic Algorithm",
            "Memetic Algorithm",
        ]

        # Empty DataFrame edge case
        empty_df = pd.DataFrame(columns=["Algorithm", "Best Makespan", "Execution Time (sec)"])
        empty_mk = build_makespan_comparison_figure(empty_df)
        empty_rt = build_runtime_comparison_figure(empty_df)
        assert len(empty_mk.data) == 0
        assert len(empty_rt.data) == 0
        assert len(empty_mk.layout.annotations) == 1
        assert len(empty_rt.layout.annotations) == 1


class TestStreamlitAppEndToEnd:
    def test_app_runs_all_three_solvers_cleanly(self) -> None:
        before_figs = set(plt.get_fignums())
        app_path = Path(__file__).resolve().parents[2] / "main.py"
        at = AppTest.from_file(app_path, default_timeout=60)
        at.run()
        assert not at.exception

        # 1. Genetic Algorithm
        at.sidebar.selectbox[1].select("Genetic Algorithm").run()
        at.sidebar.number_input[0].set_value(8).run()   # Population Size
        at.sidebar.number_input[1].set_value(6).run()   # Generations
        at.sidebar.button[0].click().run()
        assert not at.exception
        assert len(at.metric) == 3
        assert at.metric[2].value == "Yes"
        assert len(at.dataframe) == 2
        assert len(at.dataframe[0].value) == 36
        assert len(at.dataframe[1].value) == 6

        # 2. Memetic Algorithm
        at.sidebar.selectbox[1].select("Memetic Algorithm").run()
        at.sidebar.number_input[0].set_value(6).run()   # Population Size
        at.sidebar.number_input[1].set_value(4).run()   # Generations
        at.sidebar.number_input[7].set_value(3).run()   # Tabu Iterations
        at.sidebar.number_input[8].set_value(3).run()   # Neighbors per Iter
        at.sidebar.button[0].click().run()
        assert not at.exception
        assert at.metric[2].value == "Yes"
        assert len(at.dataframe) == 2
        assert len(at.dataframe[0].value) == 36
        assert len(at.dataframe[1].value) == 4

        # 3. Backtracking
        at.sidebar.selectbox[1].select("Backtracking").run()
        at.sidebar.text_input[0].set_value("0.15").run()  # Max Seconds
        at.sidebar.button[0].click().run()
        assert not at.exception
        assert at.metric[2].value == "Yes"
        assert len(at.dataframe) == 1
        assert len(at.dataframe[0].value) == 36

        # Ensure zero leaked Matplotlib figures
        assert set(plt.get_fignums()) == before_figs

    def test_benchmark_tab_renders_summary_and_comparison_charts(self) -> None:
        before_figs = set(plt.get_fignums())
        app_path = Path(__file__).resolve().parents[2] / "main.py"
        at = AppTest.from_file(app_path, default_timeout=60)
        at.run()
        assert not at.exception

        # Configure fast benchmark parameters in the Benchmark & Analysis tab
        at.number_input(key="cmp_runs").set_value(2).run()
        at.number_input(key="cmp_bt_sec").set_value(0.15).run()
        at.number_input(key="cmp_ga_pop").set_value(6).run()
        at.number_input(key="cmp_ga_gen").set_value(4).run()
        at.number_input(key="cmp_ma_pop").set_value(6).run()
        at.number_input(key="cmp_ma_gen").set_value(3).run()
        at.number_input(key="cmp_ma_titer").set_value(3).run()
        at.number_input(key="cmp_ma_neigh").set_value(3).run()
        at.button(key="btn_run_cmp").click().run()

        assert not at.exception
        saved = at.session_state["benchmark_comparison"]
        assert list(saved["summary_df"]["Algorithm"]) == [
            "Backtracking",
            "Genetic Algorithm",
            "Memetic Algorithm",
        ]
        assert saved["runs"] == 2
        assert any(df.value.equals(saved["summary_df"]) for df in at.dataframe)

        # Re-run with only 2 solvers (uncheck Backtracking)
        at.checkbox(key="cmp_use_bt").uncheck().run()
        at.button(key="btn_run_cmp").click().run()

        assert not at.exception
        saved_two = at.session_state["benchmark_comparison"]
        assert list(saved_two["summary_df"]["Algorithm"]) == [
            "Genetic Algorithm",
            "Memetic Algorithm",
        ]
        assert set(plt.get_fignums()) == before_figs


class TestMainEntryPoint:
    def test_main_renders_gui_when_streamlit_runtime_exists(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import main as app_entry
        from streamlit import runtime
        from streamlit.web import cli as stcli
        import src.gui.app as gui_app

        gui_calls: list[int] = []
        cli_calls: list[int] = []

        monkeypatch.setattr(runtime, "exists", lambda: True)
        monkeypatch.setattr(gui_app, "main", lambda: gui_calls.append(1))
        monkeypatch.setattr(stcli, "main", lambda: cli_calls.append(1))

        assert app_entry.main() == 0
        assert len(gui_calls) == 1
        assert len(cli_calls) == 0

    def test_main_bootstraps_streamlit_cli_when_run_directly(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import main as app_entry
        from streamlit import runtime
        from streamlit.web import cli as stcli

        recorded: dict[str, object] = {}

        def fake_cli_main() -> int:
            recorded["argv"] = list(sys.argv)
            recorded["cwd"] = Path.cwd()
            return 0

        monkeypatch.setattr(runtime, "exists", lambda: False)
        monkeypatch.setattr(stcli, "main", fake_cli_main)
        monkeypatch.setattr(sys, "argv", ["main.py"])
        monkeypatch.chdir(tmp_path)

        assert app_entry.main(["--server.port", "8599"]) == 0
        assert recorded["argv"] == [
            "streamlit",
            "run",
            str(app_entry.PROJECT_ROOT / "main.py"),
            "--server.port",
            "8599",
        ]
        assert recorded["cwd"] == app_entry.PROJECT_ROOT
