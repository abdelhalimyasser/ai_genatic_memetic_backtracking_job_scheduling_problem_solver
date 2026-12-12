"""Minimal Streamlit GUI for the Job Shop Scheduling Problem solver."""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any

# Ensure project root is importable when executed as `streamlit run src/gui/app.py`.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.gui.charts import (
    PLOTLY_CONFIG,
    build_gantt_figure,
    close_figure,
    create_convergence_figure,
)
from src.gui.data import (
    HISTORY_COLUMNS,
    InstanceRef,
    dataframe_to_csv_bytes,
    discover_instances,
    history_to_dataframe,
    load_selected_instance,
    schedule_to_dataframe,
)
from src.gui.theme import STREAMLIT_DARK_CSS
from src.models.problem_instance import ProblemInstance
from src.models.result import ScheduleResult
from src.solvers.backtracking import run_backtracking
from src.solvers.genetic import run_genetic_algorithm
from src.solvers.memetic import run_memetic_algorithm

ALGORITHMS = [
    "Genetic Algorithm",
    "Memetic Algorithm",
    "Backtracking",
]

LIVE_CONVERGENCE_INTERVAL_SEC = 0.15
LIVE_GANTT_INTERVAL_SEC = 0.20


@st.cache_data(show_spinner=False)
def _cached_instances() -> dict[str, InstanceRef]:
    return discover_instances()


@st.cache_data(show_spinner=False)
def _cached_load_instance(file_path_str: str, instance_name: str) -> ProblemInstance:
    ref = InstanceRef(
        name=instance_name,
        file_path=Path(file_path_str),
        label=instance_name,
    )
    return load_selected_instance(ref)


def _parse_optional_int(raw: str, name: str) -> int | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        return int(stripped)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer or blank.") from exc


def _parse_optional_positive_float(raw: str, name: str) -> float | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        val = float(stripped)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive number or blank.") from exc
    if val <= 0:
        raise ValueError(f"{name} must be > 0.")
    return val


def _render_metrics(
    container: Any,
    makespan: str,
    runtime: str,
    feasible: str,
) -> None:
    with container.container():
        col1, col2, col3 = st.columns(3)
        col1.metric("Makespan", makespan)
        col2.metric("Runtime (sec)", runtime)
        col3.metric("Feasible", feasible)


def _render_sidebar(
    instances: dict[str, InstanceRef],
) -> tuple[InstanceRef | None, str, dict[str, Any], bool, str | None]:
    """Render sidebar inputs only and return (selected_ref, algo, params, run_clicked, error)."""
    st.sidebar.title("JSSP Solver")

    instance_labels = list(instances.keys())
    if not instance_labels:
        st.sidebar.error("No benchmark instances found in dataset/.")
        return None, ALGORITHMS[0], {}, False, "No benchmark instances found."

    default_idx = instance_labels.index("ft06") if "ft06" in instance_labels else 0
    selected_label = st.sidebar.selectbox(
        "Benchmark Instance",
        options=instance_labels,
        index=default_idx,
    )
    selected_ref = instances[selected_label]

    try:
        preview_inst = _cached_load_instance(
            str(selected_ref.file_path), selected_ref.name
        )
        st.sidebar.caption(
            f"{preview_inst.num_jobs} jobs × {preview_inst.num_machines} machines "
            f"({preview_inst.total_operations} ops) · {selected_ref.file_path.name}"
        )
    except Exception as exc:
        st.sidebar.error(f"Failed to load instance: {exc}")

    algo = st.sidebar.selectbox("Algorithm", options=ALGORITHMS, index=0)

    st.sidebar.divider()
    st.sidebar.subheader("Parameters")

    params: dict[str, Any] = {}
    validation_error: str | None = None

    if algo in ("Genetic Algorithm", "Memetic Algorithm"):
        pop_size = int(
            st.sidebar.number_input(
                "Population Size",
                min_value=1,
                value=50,
                step=1,
            )
        )
        generations = int(
            st.sidebar.number_input(
                "Generations",
                min_value=1 if algo == "Genetic Algorithm" else 0,
                value=100,
                step=1,
            )
        )
        crossover_rate = float(
            st.sidebar.number_input(
                "Crossover Rate",
                min_value=0.0,
                max_value=1.0,
                value=0.80,
                step=0.05,
                format="%.2f",
            )
        )
        mutation_rate = float(
            st.sidebar.number_input(
                "Mutation Rate",
                min_value=0.0,
                max_value=1.0,
                value=0.10,
                step=0.05,
                format="%.2f",
            )
        )
        tournament_size = int(
            st.sidebar.number_input(
                "Tournament Size",
                min_value=1,
                value=3,
                step=1,
            )
        )
        elitism_count = int(
            st.sidebar.number_input(
                "Elitism Count",
                min_value=1 if algo == "Genetic Algorithm" else 0,
                max_value=pop_size,
                value=min(1, pop_size),
                step=1,
            )
        )

        params = {
            "population_size": pop_size,
            "generations": generations,
            "crossover_rate": crossover_rate,
            "mutation_rate": mutation_rate,
            "tournament_size": tournament_size,
            "elitism_count": elitism_count,
        }

        if algo == "Memetic Algorithm":
            params["local_search_rate"] = float(
                st.sidebar.number_input(
                    "Local Search Rate",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.30,
                    step=0.05,
                    format="%.2f",
                )
            )
            params["tabu_iterations"] = int(
                st.sidebar.number_input(
                    "Tabu Iterations",
                    min_value=1,
                    value=20,
                    step=1,
                )
            )
            params["neighbors_per_iter"] = int(
                st.sidebar.number_input(
                    "Neighbors per Iter",
                    min_value=1,
                    value=10,
                    step=1,
                )
            )
            params["tabu_tenure"] = int(
                st.sidebar.number_input(
                    "Tabu Tenure",
                    min_value=1,
                    value=7,
                    step=1,
                )
            )

        seed_raw = st.sidebar.text_input(
            "Seed (optional)",
            value="",
            placeholder="Leave blank for random",
        )
        try:
            params["seed"] = _parse_optional_int(seed_raw, "Seed")
        except ValueError as exc:
            validation_error = str(exc)
    else:
        params["initial_depth"] = int(
            st.sidebar.number_input(
                "Initial Depth",
                min_value=1,
                value=5,
                step=1,
            )
        )
        params["depth_increment"] = int(
            st.sidebar.number_input(
                "Depth Increment",
                min_value=1,
                value=3,
                step=1,
            )
        )
        max_seconds_raw = st.sidebar.text_input(
            "Max Seconds (blank = no limit)",
            value="10",
            placeholder="e.g. 10",
        )
        try:
            params["max_seconds"] = _parse_optional_positive_float(
                max_seconds_raw, "Max Seconds"
            )
        except ValueError as exc:
            validation_error = str(exc)

    st.sidebar.divider()
    run_clicked = st.sidebar.button(
        "Run Solver",
        type="primary",
        width="stretch",
        disabled=validation_error is not None,
    )
    if validation_error is not None:
        st.sidebar.error(validation_error)

    return selected_ref, algo, params, run_clicked, validation_error


def _render_exports_and_tables(
    result: ScheduleResult,
    schedule_df: pd.DataFrame,
    history_df: pd.DataFrame,
    is_evolutionary: bool,
) -> None:
    col_sched, col_hist = st.columns(2)
    with col_sched:
        st.download_button(
            label="Export Schedule CSV",
            data=dataframe_to_csv_bytes(schedule_df),
            file_name=f"{result.instance_name}_schedule.csv",
            mime="text/csv",
            on_click="ignore",
            width="stretch",
        )
    with col_hist:
        st.download_button(
            label="Export History CSV",
            data=dataframe_to_csv_bytes(history_df),
            file_name=f"{result.instance_name}_history.csv",
            mime="text/csv",
            disabled=history_df.empty,
            on_click="ignore",
            width="stretch",
        )

    st.subheader("Full Schedule")
    st.dataframe(schedule_df, width="stretch", hide_index=True)

    if is_evolutionary:
        st.subheader("Evolution History")
        st.dataframe(history_df, width="stretch", hide_index=True)


def _execute_solver_live(
    instance: ProblemInstance,
    algo: str,
    params: dict[str, Any],
) -> None:
    """Run the selected solver while streaming live convergence and Gantt chart updates."""
    is_evolutionary = algo in ("Genetic Algorithm", "Memetic Algorithm")
    step_label = "Gen" if is_evolutionary else "Nodes"
    total_generations = int(params.get("generations", 0)) if is_evolutionary else 0

    status_placeholder = st.empty()
    metrics_placeholder = st.empty()

    convergence_placeholder = None
    if is_evolutionary:
        st.subheader("Live Convergence")
        convergence_placeholder = st.empty()

    st.subheader("Interactive Gantt Chart")
    gantt_placeholder = st.empty()

    status_placeholder.caption(f"Running {algo} on {instance.name}...")
    _render_metrics(metrics_placeholder, "—", "0.0000", "Running...")

    history: list[tuple[int, int, float]] = []
    run_start = time.perf_counter()
    last_conv_render = 0.0
    last_gantt_render = 0.0
    gantt_renders = 0

    def _on_generation(gen: int, best: int, avg: float) -> None:
        nonlocal last_conv_render
        history.append((gen, best, avg))
        now = time.perf_counter()
        should_render = (
            gen == 1
            or gen == total_generations
            or (now - last_conv_render) >= LIVE_CONVERGENCE_INTERVAL_SEC
        )
        if should_render and convergence_placeholder is not None:
            last_conv_render = now
            elapsed = now - run_start
            status_placeholder.caption(
                f"Running {algo} on {instance.name} — "
                f"Gen {gen}/{total_generations} | Best: {best} | Avg: {avg:.2f}"
            )
            _render_metrics(
                metrics_placeholder,
                str(best),
                f"{elapsed:.4f}",
                "Running...",
            )
            fig = create_convergence_figure(history, algorithm_name=algo)
            try:
                convergence_placeholder.pyplot(fig, clear_figure=True, width="stretch")
            finally:
                close_figure(fig)

    def _on_best_schedule(step: int, live_result: ScheduleResult) -> None:
        nonlocal last_gantt_render, gantt_renders
        now = time.perf_counter()
        if gantt_renders == 0 or (now - last_gantt_render) >= LIVE_GANTT_INTERVAL_SEC:
            last_gantt_render = now
            gantt_renders += 1
            elapsed = now - run_start
            _render_metrics(
                metrics_placeholder,
                str(live_result.makespan),
                f"{elapsed:.4f}",
                "Running...",
            )
            live_fig = build_gantt_figure(
                live_result,
                status_tag=f"Live · {step_label} {step}",
            )
            gantt_placeholder.plotly_chart(
                live_fig,
                width="stretch",
                theme=None,
                config=PLOTLY_CONFIG,
            )

    try:
        if algo == "Genetic Algorithm":
            result = run_genetic_algorithm(
                instance,
                on_generation=_on_generation,
                on_best_schedule=_on_best_schedule,
                **params,
            )
        elif algo == "Memetic Algorithm":
            result = run_memetic_algorithm(
                instance,
                on_generation=_on_generation,
                on_best_schedule=_on_best_schedule,
                **params,
            )
        else:
            result = run_backtracking(
                instance,
                on_best_schedule=_on_best_schedule,
                **params,
            )
    except Exception as exc:
        status_placeholder.error(f"Solver error: {exc}")
        return

    # Finalize live outputs
    _render_metrics(
        metrics_placeholder,
        str(result.makespan),
        f"{result.runtime_sec:.4f}",
        "Yes" if result.is_feasible else "No",
    )

    if is_evolutionary and convergence_placeholder is not None:
        final_conv_fig = create_convergence_figure(history, algorithm_name=algo)
        try:
            convergence_placeholder.pyplot(
                final_conv_fig, clear_figure=True, width="stretch"
            )
        finally:
            close_figure(final_conv_fig)

    final_gantt_fig = build_gantt_figure(result)
    gantt_placeholder.plotly_chart(
        final_gantt_fig,
        width="stretch",
        theme=None,
        config=PLOTLY_CONFIG,
        key="gantt_final",
    )

    status_placeholder.caption(
        f"Completed {result.algorithm_name} on {result.instance_name} "
        f"(Makespan: {result.makespan}, Runtime: {result.runtime_sec:.4f}s)."
    )

    schedule_df = schedule_to_dataframe(result)
    history_df = (
        history_to_dataframe(history)
        if is_evolutionary
        else pd.DataFrame(columns=HISTORY_COLUMNS)
    )

    st.session_state["last_run"] = {
        "algorithm": algo,
        "is_evolutionary": is_evolutionary,
        "result": result,
        "history": history,
        "schedule_df": schedule_df,
        "history_df": history_df,
    }

    _render_exports_and_tables(result, schedule_df, history_df, is_evolutionary)


def _render_saved_run(saved: dict[str, Any]) -> None:
    """Render the last completed solver run stored in session state."""
    algo: str = saved["algorithm"]
    is_evolutionary: bool = saved["is_evolutionary"]
    result: ScheduleResult = saved["result"]
    history: list[tuple[int, int, float]] = saved["history"]
    schedule_df: pd.DataFrame = saved["schedule_df"]
    history_df: pd.DataFrame = saved["history_df"]

    st.caption(
        f"Completed {result.algorithm_name} on {result.instance_name} "
        f"(Makespan: {result.makespan}, Runtime: {result.runtime_sec:.4f}s)."
    )

    metrics_placeholder = st.empty()
    _render_metrics(
        metrics_placeholder,
        str(result.makespan),
        f"{result.runtime_sec:.4f}",
        "Yes" if result.is_feasible else "No",
    )

    if is_evolutionary:
        st.subheader("Live Convergence")
        fig = create_convergence_figure(history, algorithm_name=algo)
        try:
            st.pyplot(fig, clear_figure=True, width="stretch")
        finally:
            close_figure(fig)

    st.subheader("Interactive Gantt Chart")
    st.plotly_chart(
        build_gantt_figure(result),
        width="stretch",
        theme=None,
        config=PLOTLY_CONFIG,
        key="gantt_final",
    )

    _render_exports_and_tables(result, schedule_df, history_df, is_evolutionary)


def main() -> None:
    st.set_page_config(
        page_title="JSSP Solver",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(STREAMLIT_DARK_CSS, unsafe_allow_html=True)

    instances = _cached_instances()
    selected_ref, algo, params, run_clicked, validation_error = _render_sidebar(
        instances
    )

    if run_clicked and selected_ref is not None and validation_error is None:
        instance = _cached_load_instance(
            str(selected_ref.file_path), selected_ref.name
        )
        _execute_solver_live(instance, algo, params)
    elif "last_run" in st.session_state:
        _render_saved_run(st.session_state["last_run"])
    else:
        st.caption("Select an instance and click Run Solver.")
        metrics_placeholder = st.empty()
        _render_metrics(metrics_placeholder, "—", "—", "—")


if __name__ == "__main__":
    main()
