"""Algorithm Comparison tab: compare Backtracking, GA, and MA on a chosen problem."""

from __future__ import annotations

from pathlib import Path
import statistics
from typing import Any

import pandas as pd
import streamlit as st

from src.gui.charts import (
    PLOTLY_CONFIG,
    build_makespan_comparison_figure,
    build_runtime_comparison_figure,
    close_figure,
    create_convergence_figure,
)
from src.gui.data import dataframe_to_csv_bytes, load_selected_instance
from src.models.problem_instance import ProblemInstance
from src.solvers.backtracking import run_backtracking
from src.solvers.genetic import run_genetic_algorithm
from src.solvers.memetic import run_memetic_algorithm


@st.cache_data(show_spinner=False)
def _load_cached_instance(name: str, file_path: str) -> ProblemInstance:
    return load_selected_instance((name, Path(file_path)))


def _parse_optional_positive_float(raw: str, label: str) -> float | None:
    text = raw.strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be a positive number or blank.") from exc
    if value <= 0:
        raise ValueError(f"{label} must be > 0.")
    return value


def _parse_optional_int(raw: str, label: str) -> int | None:
    text = raw.strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be an integer or blank.") from exc


def _summarize_runs(
    label: str,
    makespans: list[int],
    runtimes: list[float],
    lb: float | None = None,
) -> dict[str, Any]:
    best = min(makespans)
    worst = max(makespans)
    avg = statistics.mean(makespans)
    std = statistics.stdev(makespans) if len(makespans) >= 2 else 0.0
    row: dict[str, Any] = {
        "Algorithm": label,
        "Best Makespan": best,
        "Worst Makespan": worst,
        "Average Makespan": round(avg, 2),
        "STD": round(std, 2),
        "Execution Time (sec)": round(statistics.mean(runtimes), 4),
    }
    if lb is not None:
        row["MRE Best (%)"] = round((best - lb) / lb * 100, 2)
        row["MRE Mean (%)"] = round((avg - lb) / lb * 100, 2)
    return row


def _run_comparison(
    instance: ProblemInstance,
    runs: int,
    base_seed: int | None,
    lb: float | None,
    bt_params: dict[str, Any] | None,
    ga_params: dict[str, Any] | None,
    ma_params: dict[str, Any] | None,
) -> dict[str, Any]:
    """Run all enabled algorithms on the chosen problem and collect metrics + histories."""
    total_steps = (1 if bt_params else 0) + (runs if ga_params else 0) + (runs if ma_params else 0)
    done = 0
    progress = st.progress(0.0, text=f"Starting comparison on {instance.name}...")

    rows: list[dict[str, Any]] = []
    ga_best_history: list[tuple[int, int, float]] = []
    ma_best_history: list[tuple[int, int, float]] = []

    try:
        if bt_params is not None:
            progress.progress(done / total_steps, text="Running Backtracking...")
            res = run_backtracking(instance, **bt_params)
            done += 1
            rows.append(_summarize_runs("Backtracking", [res.makespan], [res.runtime_sec], lb))

        for label, solver_fn, params in (
            ("Genetic Algorithm", run_genetic_algorithm, ga_params),
            ("Memetic Algorithm", run_memetic_algorithm, ma_params),
        ):
            if params is None:
                continue
            makespans: list[int] = []
            runtimes: list[float] = []
            best_makespan: int | None = None
            best_history: list[tuple[int, int, float]] = []

            for run_idx in range(runs):
                progress.progress(done / total_steps, text=f"Running {label} ({run_idx + 1}/{runs})...")
                run_history: list[tuple[int, int, float]] = []
                seed = base_seed + run_idx if base_seed is not None else None
                res = solver_fn(
                    instance,
                    seed=seed,
                    on_generation=lambda g, b, a, h=run_history: h.append((g, b, a)),
                    **params,
                )
                makespans.append(res.makespan)
                runtimes.append(res.runtime_sec)
                if best_makespan is None or res.makespan < best_makespan:
                    best_makespan = res.makespan
                    best_history = run_history
                done += 1

            rows.append(_summarize_runs(label, makespans, runtimes, lb))
            if label == "Genetic Algorithm":
                ga_best_history = best_history
            else:
                ma_best_history = best_history
    finally:
        progress.empty()

    return {
        "instance_name": instance.name,
        "runs": runs,
        "summary_df": pd.DataFrame(rows),
        "ga_best_history": ga_best_history,
        "ma_best_history": ma_best_history,
    }


def render_benchmark_tab(
    instances: dict[str, tuple[str, Path]],
    default_ref: tuple[str, Path] | None = None,
) -> None:
    """Render the Algorithm Comparison tab with problem + per-algorithm parameters."""
    labels = list(instances.keys())
    if not labels:
        st.info("No benchmark instances found in dataset/.")
        return

    default_idx = 0
    if default_ref is not None:
        for idx, label in enumerate(labels):
            if instances[label] == default_ref:
                default_idx = idx
                break
    elif "ft06" in labels:
        default_idx = labels.index("ft06")

    st.subheader("Problem & Comparison Settings")
    c_inst, c_runs, c_lb, c_seed = st.columns(4)
    selected_label = c_inst.selectbox("Benchmark Instance", labels, index=default_idx, key="cmp_instance")
    runs = int(c_runs.number_input("Runs per stochastic solver", min_value=1, max_value=20, value=5, key="cmp_runs"))
    lb_raw = c_lb.text_input("Known Optimum / LB (optional)", value="", placeholder="e.g. 55", key="cmp_lb")
    seed_raw = c_seed.text_input("Base Seed (optional)", value="", placeholder="Random", key="cmp_seed")

    ref = instances[selected_label]
    instance = _load_cached_instance(ref[0], str(ref[1]))
    st.caption(
        f"{instance.num_jobs} jobs × {instance.num_machines} machines "
        f"({instance.total_operations} ops) · {ref[1].name}"
    )

    st.divider()
    st.subheader("Algorithm Parameters")
    col_bt, col_ga, col_ma = st.columns(3)

    with col_bt:
        use_bt = st.checkbox("Backtracking", value=True, key="cmp_use_bt")
        bt_initial_depth = int(st.number_input("Initial Depth", min_value=1, value=5, disabled=not use_bt, key="cmp_bt_depth"))
        bt_depth_inc = int(st.number_input("Depth Increment", min_value=1, value=3, disabled=not use_bt, key="cmp_bt_inc"))
        bt_max_sec = float(st.number_input("Max Seconds", min_value=0.1, value=5.0, step=1.0, disabled=not use_bt, key="cmp_bt_sec"))

    with col_ga:
        use_ga = st.checkbox("Genetic Algorithm", value=True, key="cmp_use_ga")
        ga_pop = int(st.number_input("Population Size", min_value=1, value=50, disabled=not use_ga, key="cmp_ga_pop"))
        ga_gen = int(st.number_input("Generations", min_value=1, value=100, disabled=not use_ga, key="cmp_ga_gen"))
        ga_cx = float(st.number_input("Crossover Rate", 0.0, 1.0, 0.80, step=0.05, disabled=not use_ga, key="cmp_ga_cx"))
        ga_mut = float(st.number_input("Mutation Rate", 0.0, 1.0, 0.10, step=0.05, disabled=not use_ga, key="cmp_ga_mut"))
        ga_tourn = int(st.number_input("Tournament Size", min_value=1, value=3, disabled=not use_ga, key="cmp_ga_tourn"))
        ga_elite = int(st.number_input("Elitism Count", min_value=0, max_value=ga_pop, value=min(1, ga_pop), disabled=not use_ga, key="cmp_ga_elite"))

    with col_ma:
        use_ma = st.checkbox("Memetic Algorithm", value=True, key="cmp_use_ma")
        ma_pop = int(st.number_input("Population Size", min_value=1, value=50, disabled=not use_ma, key="cmp_ma_pop"))
        ma_gen = int(st.number_input("Generations", min_value=0, value=100, disabled=not use_ma, key="cmp_ma_gen"))
        ma_cx = float(st.number_input("Crossover Rate", 0.0, 1.0, 0.80, step=0.05, disabled=not use_ma, key="cmp_ma_cx"))
        ma_mut = float(st.number_input("Mutation Rate", 0.0, 1.0, 0.10, step=0.05, disabled=not use_ma, key="cmp_ma_mut"))
        ma_tourn = int(st.number_input("Tournament Size", min_value=1, value=3, disabled=not use_ma, key="cmp_ma_tourn"))
        ma_elite = int(st.number_input("Elitism Count", min_value=0, max_value=ma_pop, value=min(1, ma_pop), disabled=not use_ma, key="cmp_ma_elite"))
        ma_ls = float(st.number_input("Local Search Rate", 0.0, 1.0, 0.30, step=0.05, disabled=not use_ma, key="cmp_ma_ls"))
        ma_tabu_iter = int(st.number_input("Tabu Iterations", min_value=1, value=20, disabled=not use_ma, key="cmp_ma_titer"))
        ma_neighbors = int(st.number_input("Neighbors per Iter", min_value=1, value=10, disabled=not use_ma, key="cmp_ma_neigh"))
        ma_tenure = int(st.number_input("Tabu Tenure", min_value=1, value=7, disabled=not use_ma, key="cmp_ma_ten"))

    error: str | None = None
    lb: float | None = None
    base_seed: int | None = None
    if not (use_bt or use_ga or use_ma):
        error = "Select at least one algorithm to compare."
    else:
        try:
            lb = _parse_optional_positive_float(lb_raw, "Known Optimum / LB")
            base_seed = _parse_optional_int(seed_raw, "Base Seed")
        except ValueError as exc:
            error = str(exc)

    if error:
        st.error(error)

    if st.button("Run Comparison", type="primary", disabled=error is not None, key="btn_run_cmp"):
        bt_params = (
            {"initial_depth": bt_initial_depth, "depth_increment": bt_depth_inc, "max_seconds": bt_max_sec}
            if use_bt
            else None
        )
        ga_params = (
            {
                "population_size": ga_pop,
                "generations": ga_gen,
                "crossover_rate": ga_cx,
                "mutation_rate": ga_mut,
                "tournament_size": ga_tourn,
                "elitism_count": ga_elite,
            }
            if use_ga
            else None
        )
        ma_params = (
            {
                "population_size": ma_pop,
                "generations": ma_gen,
                "crossover_rate": ma_cx,
                "mutation_rate": ma_mut,
                "tournament_size": ma_tourn,
                "elitism_count": ma_elite,
                "local_search_rate": ma_ls,
                "tabu_iterations": ma_tabu_iter,
                "neighbors_per_iter": ma_neighbors,
                "tabu_tenure": ma_tenure,
            }
            if use_ma
            else None
        )
        st.session_state["benchmark_comparison"] = _run_comparison(
            instance, runs, base_seed, lb, bt_params, ga_params, ma_params
        )

    saved = st.session_state.get("benchmark_comparison")
    if saved is None:
        return

    st.divider()
    st.subheader(f"Comparison Results — {saved['instance_name']}")
    summary_df: pd.DataFrame = saved["summary_df"]
    st.dataframe(summary_df, width="stretch", hide_index=True)
    st.download_button(
        "Export Comparison CSV",
        data=dataframe_to_csv_bytes(summary_df),
        file_name=f"{saved['instance_name']}_comparison.csv",
        mime="text/csv",
        key="dl_cmp_csv",
    )

    if not summary_df.empty:
        st.subheader("Algorithm Performance Comparison")
        has_stochastic = any(
            algo in ("Genetic Algorithm", "Memetic Algorithm")
            for algo in summary_df["Algorithm"].astype(str).tolist()
        )
        runs_val = saved.get("runs")
        show_mean = (runs_val > 1 and has_stochastic) if runs_val is not None else None

        col_makespan, col_runtime = st.columns(2)
        with col_makespan:
            st.plotly_chart(
                build_makespan_comparison_figure(summary_df, show_mean=show_mean),
                width="stretch",
                theme=None,
                config=PLOTLY_CONFIG,
                key="cmp_makespan_bar",
            )
        with col_runtime:
            st.plotly_chart(
                build_runtime_comparison_figure(summary_df),
                width="stretch",
                theme=None,
                config=PLOTLY_CONFIG,
                key="cmp_runtime_bar",
            )

    ga_hist = saved["ga_best_history"]
    ma_hist = saved["ma_best_history"]
    if ga_hist or ma_hist:
        st.subheader("Generation Performance (Best Run)")
        plot_ga, plot_ma = st.columns(2)
        with plot_ga:
            if ga_hist:
                fig = create_convergence_figure(ga_hist, algorithm_name="Genetic Algorithm (Best Run)", figsize=(6.0, 3.4))
                try:
                    st.pyplot(fig, clear_figure=True, width="stretch")
                finally:
                    close_figure(fig)
            else:
                st.info("Genetic Algorithm was not included in this comparison.")
        with plot_ma:
            if ma_hist:
                fig = create_convergence_figure(ma_hist, algorithm_name="Memetic Algorithm (Best Run)", figsize=(6.0, 3.4))
                try:
                    st.pyplot(fig, clear_figure=True, width="stretch")
                finally:
                    close_figure(fig)
            else:
                st.info("Memetic Algorithm was not included in this comparison.")
