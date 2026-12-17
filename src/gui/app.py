"""Streamlit GUI for the Job Shop Scheduling Problem (JSSP) solver."""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any

# Allow running directly via `streamlit run src/gui/app.py`.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.gui.benchmark import render_benchmark_tab
from src.gui.charts import (
    PLOTLY_CONFIG,
    build_gantt_figure,
    close_figure,
    create_convergence_figure,
)
from src.gui.data import (
    HISTORY_COLUMNS,
    dataframe_to_csv_bytes,
    discover_instances,
    history_to_dataframe,
    load_selected_instance,
    schedule_to_dataframe,
)
from src.models.problem_instance import ProblemInstance
from src.models.result import ScheduleResult
from src.solvers.backtracking import run_backtracking
from src.solvers.genetic import run_genetic_algorithm
from src.solvers.memetic import run_memetic_algorithm

ALGORITHMS = ["Genetic Algorithm", "Memetic Algorithm", "Backtracking"]
LIVE_UPDATE_SEC = 0.20  # Throttle mid-run chart redraws so Streamlit stays responsive.
SELECTION_METHOD_LABELS = {
    "Tournament": "tournament",
    "Roulette Wheel": "roulette_wheel",
    "Rank-Based": "rank_based",
}


@st.cache_data(show_spinner=False)
def _get_instances() -> dict[str, tuple[str, Path]]:
    return discover_instances()


@st.cache_data(show_spinner=False)
def _load_instance(name: str, file_path: str) -> ProblemInstance:
    return load_selected_instance((name, Path(file_path)))


def _parse_optional_int(raw: str, label: str) -> int | None:
    text = raw.strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be an integer or blank.") from exc


def _parse_max_seconds(raw: str) -> float:
    text = raw.strip()
    if not text:
        return float("inf")
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError("Max Seconds must be a positive number or blank.") from exc
    if value <= 0:
        raise ValueError("Max Seconds must be > 0.")
    return value


def _show_metrics(slot: Any, makespan: str, runtime: str, feasible: str) -> None:
    with slot.container():
        col1, col2, col3 = st.columns(3)
        col1.metric("Makespan", makespan)
        col2.metric("Runtime (sec)", runtime)
        col3.metric("Feasible", feasible)


def _show_convergence(
    slot: Any,
    history: list[tuple[int, int, float]],
    algo: str,
) -> None:
    fig = create_convergence_figure(history, algorithm_name=algo)
    try:
        slot.pyplot(fig, clear_figure=True, width="stretch")
    finally:
        close_figure(fig)


def _build_output_slots(is_evolutionary: bool) -> tuple[Any, Any, Any, Any]:
    """Create shared placeholders for live updates and final results."""
    status_slot = st.empty()
    metrics_slot = st.empty()
    conv_slot = None
    if is_evolutionary:
        st.subheader("Convergence")
        conv_slot = st.empty()
    st.subheader("Gantt Chart")
    gantt_slot = st.empty()
    return status_slot, metrics_slot, conv_slot, gantt_slot


def _render_sidebar(
    instances: dict[str, tuple[str, Path]],
) -> tuple[tuple[str, Path] | None, str, dict[str, Any], bool]:
    """Draw sidebar controls and return (instance_ref, algorithm, params, run_clicked)."""
    st.sidebar.title("JSSP Solver")

    labels = list(instances.keys())
    if not labels:
        st.sidebar.error("No benchmark instances found in dataset/.")
        return None, ALGORITHMS[0], {}, False

    default_idx = labels.index("ft06") if "ft06" in labels else 0
    selected_label = st.sidebar.selectbox("Benchmark Instance", labels, index=default_idx)
    selected_ref = instances[selected_label]

    try:
        inst = _load_instance(selected_ref[0], str(selected_ref[1]))
        st.sidebar.caption(
            f"{inst.num_jobs} jobs × {inst.num_machines} machines "
            f"({inst.total_operations} ops) · {selected_ref[1].name}"
        )
    except Exception as exc:
        st.sidebar.error(f"Failed to load instance: {exc}")

    algo = st.sidebar.selectbox("Algorithm", ALGORITHMS, index=0)
    st.sidebar.divider()
    st.sidebar.subheader("Parameters")

    params: dict[str, Any] = {}
    error: str | None = None

    if algo in ("Genetic Algorithm", "Memetic Algorithm"):
        is_ga = algo == "Genetic Algorithm"
        selection_label = st.sidebar.selectbox(
            "Selection Method", list(SELECTION_METHOD_LABELS), index=0
        )
        pop_size = int(st.sidebar.number_input("Population Size", min_value=1, value=50))
        params = {
            "population_size": pop_size,
            "generations": int(st.sidebar.number_input("Generations", min_value=1 if is_ga else 0, value=100)),
            "crossover_rate": float(st.sidebar.number_input("Crossover Rate", 0.0, 1.0, 0.80, step=0.05)),
            "mutation_rate": float(st.sidebar.number_input("Mutation Rate", 0.0, 1.0, 0.10, step=0.05)),
            "selection_method": SELECTION_METHOD_LABELS[selection_label],
            "tournament_size": int(
                st.sidebar.number_input(
                    "Tournament Size",
                    min_value=1,
                    value=3,
                    disabled=selection_label != "Tournament",
                )
            ),
            "elitism_count": int(st.sidebar.number_input("Elitism Count", min_value=1 if is_ga else 0, max_value=pop_size, value=1)),
        }
        if not is_ga:
            params["local_search_rate"] = float(st.sidebar.number_input("Local Search Rate", 0.0, 1.0, 0.30, step=0.05))
            params["tabu_iterations"] = int(st.sidebar.number_input("Tabu Iterations", min_value=1, value=20))
            params["neighbors_per_iter"] = int(st.sidebar.number_input("Neighbors per Iter", min_value=1, value=10))
            params["tabu_tenure"] = int(st.sidebar.number_input("Tabu Tenure", min_value=1, value=7))

        seed_raw = st.sidebar.text_input("Seed (optional)", value="", placeholder="Leave blank for random")
        try:
            params["seed"] = _parse_optional_int(seed_raw, "Seed")
        except ValueError as exc:
            error = str(exc)
    else:
        params["initial_depth"] = int(st.sidebar.number_input("Initial Depth", min_value=1, value=5))
        params["depth_increment"] = int(st.sidebar.number_input("Depth Increment", min_value=1, value=3))
        max_sec_raw = st.sidebar.text_input("Max Seconds (blank = no limit)", value="10")
        try:
            params["max_seconds"] = _parse_max_seconds(max_sec_raw)
        except ValueError as exc:
            error = str(exc)

    st.sidebar.divider()
    run_clicked = st.sidebar.button("Run Solver", type="primary", width="stretch", disabled=error is not None)
    if error:
        st.sidebar.error(error)

    return selected_ref, algo, params, run_clicked and error is None


def _run_solver(
    instance: ProblemInstance,
    algo: str,
    params: dict[str, Any],
    slots: tuple[Any, Any, Any, Any],
) -> tuple[ScheduleResult, list[tuple[int, int, float]]]:
    """Run the solver while streaming throttled live updates into the output slots."""
    status_slot, metrics_slot, conv_slot, gantt_slot = slots
    history: list[tuple[int, int, float]] = []

    status_slot.caption(f"Running {algo} on {instance.name}...")
    _show_metrics(metrics_slot, "—", "0.0000", "Running...")

    if algo == "Backtracking":
        with st.spinner(f"Running {algo} on {instance.name}..."):
            return run_backtracking(instance, **params), history

    total_gens = int(params.get("generations", 0))
    start_time = time.perf_counter()
    last_conv_time = 0.0
    last_gantt_time = 0.0

    def on_generation(gen: int, best: int, avg: float) -> None:
        nonlocal last_conv_time
        history.append((gen, best, avg))
        now = time.perf_counter()
        if gen in (1, total_gens) or (now - last_conv_time) >= LIVE_UPDATE_SEC:
            last_conv_time = now
            status_slot.caption(
                f"Running {algo} on {instance.name} — "
                f"Gen {gen}/{total_gens} | Best: {best} | Avg: {avg:.2f}"
            )
            _show_metrics(metrics_slot, str(best), f"{now - start_time:.4f}", "Running...")
            _show_convergence(conv_slot, history, algo)

    def on_best_schedule(gen: int, live_result: ScheduleResult) -> None:
        nonlocal last_gantt_time
        now = time.perf_counter()
        if last_gantt_time == 0.0 or (now - last_gantt_time) >= LIVE_UPDATE_SEC:
            last_gantt_time = now
            _show_metrics(metrics_slot, str(live_result.makespan), f"{now - start_time:.4f}", "Running...")
            live_fig = build_gantt_figure(live_result, status_tag=f"Live · Gen {gen}")
            gantt_slot.plotly_chart(live_fig, width="stretch", theme=None, config=PLOTLY_CONFIG)

    solver = run_genetic_algorithm if algo == "Genetic Algorithm" else run_memetic_algorithm
    result = solver(
        instance,
        on_generation=on_generation,
        on_best_schedule=on_best_schedule,
        **params,
    )
    return result, history


def _render_results(saved: dict[str, Any], slots: tuple[Any, Any, Any, Any]) -> None:
    """Populate final metrics, charts, CSV exports, and schedule/history tables."""
    status_slot, metrics_slot, conv_slot, gantt_slot = slots
    algo: str = saved["algorithm"]
    is_evolutionary: bool = saved["is_evolutionary"]
    result: ScheduleResult = saved["result"]
    history: list[tuple[int, int, float]] = saved["history"]
    schedule_df: pd.DataFrame = saved["schedule_df"]
    history_df: pd.DataFrame = saved["history_df"]

    status_slot.caption(
        f"Completed {result.algorithm_name} on {result.instance_name} "
        f"(Makespan: {result.makespan}, Runtime: {result.runtime_sec:.4f}s)."
    )
    _show_metrics(
        metrics_slot,
        str(result.makespan),
        f"{result.runtime_sec:.4f}",
        "Yes" if result.is_feasible else "No",
    )

    if is_evolutionary and conv_slot is not None:
        _show_convergence(conv_slot, history, algo)

    gantt_slot.plotly_chart(
        build_gantt_figure(result),
        width="stretch",
        theme=None,
        config=PLOTLY_CONFIG,
        key="gantt_final",
    )

    col_sched, col_hist = st.columns(2)
    col_sched.download_button(
        "Export Schedule CSV",
        data=dataframe_to_csv_bytes(schedule_df),
        file_name=f"{result.instance_name}_schedule.csv",
        mime="text/csv",
        width="stretch",
    )
    col_hist.download_button(
        "Export History CSV",
        data=dataframe_to_csv_bytes(history_df),
        file_name=f"{result.instance_name}_history.csv",
        mime="text/csv",
        disabled=history_df.empty,
        width="stretch",
    )

    st.subheader("Full Schedule")
    st.dataframe(schedule_df, width="stretch", hide_index=True)

    if is_evolutionary:
        st.subheader("Evolution History")
        st.dataframe(history_df, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(page_title="JSSP Solver", layout="wide", initial_sidebar_state="expanded")

    instances = _get_instances()
    selected_ref, algo, params, run_clicked = _render_sidebar(instances)
    selected_instance = (
        _load_instance(selected_ref[0], str(selected_ref[1]))
        if selected_ref is not None
        else None
    )

    tab_single, tab_benchmark = st.tabs(["Single Run", "Benchmark & Analysis"])

    with tab_single:
        if run_clicked and selected_instance is not None:
            is_evolutionary = algo in ("Genetic Algorithm", "Memetic Algorithm")
            slots = _build_output_slots(is_evolutionary)
            try:
                result, history = _run_solver(selected_instance, algo, params, slots)
            except Exception as exc:
                slots[0].error(f"Solver error: {exc}")
            else:
                st.session_state["last_run"] = {
                    "algorithm": algo,
                    "is_evolutionary": is_evolutionary,
                    "result": result,
                    "history": history,
                    "schedule_df": schedule_to_dataframe(result),
                    "history_df": (
                        history_to_dataframe(history)
                        if is_evolutionary
                        else pd.DataFrame(columns=HISTORY_COLUMNS)
                    ),
                }
                _render_results(st.session_state["last_run"], slots)
        elif "last_run" in st.session_state:
            saved = st.session_state["last_run"]
            _render_results(saved, _build_output_slots(saved["is_evolutionary"]))
        else:
            st.caption("Select an instance and click Run Solver.")
            _show_metrics(st.empty(), "—", "—", "—")

    with tab_benchmark:
        render_benchmark_tab(instances, selected_ref)


if __name__ == "__main__":
    main()
