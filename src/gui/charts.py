"""Matplotlib convergence plots and interactive Plotly Gantt & benchmark comparison charts."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pandas as pd
import plotly.graph_objects as go

from src.models.result import ScheduleResult

# Chart colors matching Streamlit's dark palette.
BG_MAIN = "#0E1117"
BG_SURFACE = "#262730"
TEXT_PRIMARY = "#FAFAFA"
TEXT_MUTED = "#A3A8B8"
BORDER_SUBTLE = "#31333F"
ACCENT_PRIMARY = "#FF4B4B"
ACCENT_SECONDARY = "#4DA6FF"

SOLVER_COLORS: dict[str, str] = {
    "Backtracking": "#F39C12",
    "Genetic Algorithm": "#4DA6FF",
    "Memetic Algorithm": "#2ECC71",
}

JOB_PALETTE = [
    "#FF4B4B", "#4DA6FF", "#2ECC71", "#F39C12", "#9B59B6",
    "#1ABC9C", "#E67E22", "#E84393", "#00CEC9", "#A29BFE",
    "#55EFC4", "#FFEAA7", "#74B9FF", "#FAB1A0", "#D63031",
]

PLOTLY_CONFIG: dict[str, object] = {
    "displayModeBar": True,
    "scrollZoom": True,
    "responsive": True,
    "displaylogo": False,
}


def draw_convergence_figure(
    fig: Figure,
    history: list[tuple[int, int, float]],
    algorithm_name: str = "",
) -> None:
    """Plot best and average makespan over generations onto a Matplotlib figure."""
    fig.clear()
    fig.patch.set_facecolor(BG_MAIN)

    ax = fig.add_subplot(111)
    ax.set_facecolor(BG_SURFACE)
    ax.set_title(
        f"Convergence — {algorithm_name}" if algorithm_name else "Convergence",
        color=TEXT_PRIMARY,
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Generation", color=TEXT_PRIMARY, fontsize=9)
    ax.set_ylabel("Makespan", color=TEXT_PRIMARY, fontsize=9)
    ax.tick_params(colors=TEXT_PRIMARY, labelsize=8)
    ax.grid(True, color=BORDER_SUBTLE, linestyle="--", linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color(BORDER_SUBTLE)

    if history:
        gens, best_vals, avg_vals = zip(*history)
        ax.plot(gens, best_vals, color=ACCENT_PRIMARY, linewidth=2.0, label=f"Best ({best_vals[-1]})")
        ax.plot(gens, avg_vals, color=ACCENT_SECONDARY, linewidth=1.5, linestyle="--", label=f"Avg ({avg_vals[-1]:.1f})")
        ax.legend(loc="upper right", facecolor=BG_MAIN, edgecolor=BORDER_SUBTLE, labelcolor=TEXT_PRIMARY, fontsize=8)
    else:
        ax.text(0.5, 0.5, "No generation data.", ha="center", va="center", color=TEXT_MUTED, transform=ax.transAxes)

    fig.tight_layout()


def create_convergence_figure(
    history: list[tuple[int, int, float]],
    algorithm_name: str = "",
    figsize: tuple[float, float] = (9.5, 3.4),
) -> Figure:
    """Create a convergence figure (call close_figure when finished)."""
    fig = plt.figure(figsize=figsize)
    draw_convergence_figure(fig, history, algorithm_name=algorithm_name)
    return fig


def close_figure(fig: Figure | None) -> None:
    """Close a Matplotlib figure to avoid memory leaks across Streamlit reruns."""
    if fig is not None:
        plt.close(fig)


def build_gantt_figure(result: ScheduleResult, *, status_tag: str = "") -> go.Figure:
    """Build an interactive Plotly Gantt chart grouped by job."""
    fig = go.Figure()
    machine_labels = [f"M{m}" for m in range(len(result.machine_schedules))]

    # Group operations by job_id so each job shares one color and legend entry.
    ops_by_job: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for machine_id, ops in sorted(result.machine_schedules.items()):
        for sched in ops:
            op = sched.operation
            ops_by_job.setdefault(op.job_id, []).append(
                (op.job_id, op.operation_id, machine_id, sched.start_time, sched.end_time)
            )

    for job_id, job_ops in sorted(ops_by_job.items()):
        color = JOB_PALETTE[job_id % len(JOB_PALETTE)]
        fig.add_trace(
            go.Bar(
                name=f"J{job_id}",
                orientation="h",
                y=[f"M{m_id}" for _, _, m_id, _, _ in job_ops],
                base=[start for _, _, _, start, _ in job_ops],
                x=[end - start for _, _, _, start, end in job_ops],
                text=[f"J{j}-O{o}" for j, o, _, _, _ in job_ops],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color=TEXT_PRIMARY, size=10),
                marker=dict(color=color, line=dict(color=BG_MAIN, width=1)),
                customdata=[[j, o, m, s, e, e - s] for j, o, m, s, e in job_ops],
                hovertemplate=(
                    "<b>Job:</b> J%{customdata[0]}<br>"
                    "<b>Operation:</b> O%{customdata[1]}<br>"
                    "<b>Machine:</b> M%{customdata[2]}<br>"
                    "<b>Start:</b> %{customdata[3]}<br>"
                    "<b>End:</b> %{customdata[4]}<br>"
                    "<b>Duration:</b> %{customdata[5]}<extra></extra>"
                ),
            )
        )

    suffix = f" · {status_tag}" if status_tag else ""
    fig.update_layout(
        title=f"Schedule Gantt Chart — {result.instance_name} ({result.algorithm_name}, Makespan: {result.makespan}{suffix})",
        barmode="overlay",
        hovermode="closest",
        uirevision=result.instance_name,
        height=max(380, len(machine_labels) * 44 + 120),
        margin=dict(l=60, r=20, t=50, b=45),
        paper_bgcolor=BG_MAIN,
        plot_bgcolor=BG_SURFACE,
        font=dict(color=TEXT_PRIMARY, size=11),
        xaxis=dict(title="Time", gridcolor=BORDER_SUBTLE, range=[0, max(result.makespan, 1) * 1.03]),
        yaxis=dict(
            title="Machine",
            categoryorder="array",
            categoryarray=machine_labels,
            autorange="reversed",
            gridcolor=BORDER_SUBTLE,
        ),
        legend=dict(title="Jobs", bgcolor=BG_MAIN, bordercolor=BORDER_SUBTLE, borderwidth=1),
    )
    return fig


def get_solver_color(solver_name: str, fallback_idx: int = 0) -> str:
    """Return a consistent color for a solver across all comparison charts."""
    return SOLVER_COLORS.get(solver_name, JOB_PALETTE[fallback_idx % len(JOB_PALETTE)])


def _resolve_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _extract_unique_ordered(series: pd.Series) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in series.dropna():
        text = str(item)
        if text not in seen:
            seen.add(text)
            ordered.append(text)
    return ordered


def _format_makespan(value: float) -> str:
    rounded = round(float(value), 2)
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.2f}".rstrip("0").rstrip(".")


def _format_runtime(value: float) -> str:
    return f"{float(value):.4f}s"


def _build_empty_comparison_figure(title: str, x_title: str, y_title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text="No benchmark results available.",
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(color=TEXT_MUTED, size=12),
    )
    fig.update_layout(
        title=title,
        height=420,
        margin=dict(l=55, r=20, t=55, b=65),
        paper_bgcolor=BG_MAIN,
        plot_bgcolor=BG_SURFACE,
        font=dict(color=TEXT_PRIMARY, size=11),
        xaxis=dict(title=x_title, gridcolor=BORDER_SUBTLE, showticklabels=False),
        yaxis=dict(title=y_title, gridcolor=BORDER_SUBTLE, showticklabels=False),
    )
    return fig


def _apply_comparison_layout(
    fig: go.Figure,
    *,
    title: str,
    x_title: str,
    y_title: str,
    x_categories: list[str],
    max_y: float,
) -> go.Figure:
    upper_bound = max_y * 1.18 if max_y > 0 else 1.0
    fig.update_layout(
        title=title,
        barmode="group",
        bargap=0.28,
        bargroupgap=0.10,
        hovermode="closest",
        height=420,
        margin=dict(l=55, r=20, t=55, b=100),
        paper_bgcolor=BG_MAIN,
        plot_bgcolor=BG_SURFACE,
        font=dict(color=TEXT_PRIMARY, size=11),
        xaxis=dict(
            title=x_title,
            categoryorder="array",
            categoryarray=x_categories,
            gridcolor=BORDER_SUBTLE,
        ),
        yaxis=dict(
            title=y_title,
            gridcolor=BORDER_SUBTLE,
            range=[0, upper_bound],
            rangemode="tozero",
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.24,
            xanchor="center",
            x=0.5,
            bgcolor=BG_MAIN,
            bordercolor=BORDER_SUBTLE,
            borderwidth=1,
            font=dict(size=10),
        ),
    )
    return fig


def _should_show_mean_makespan(
    summary_df: pd.DataFrame,
    best_col: str,
    mean_col: str | None,
    show_mean: bool | None,
) -> bool:
    if mean_col is None:
        return False
    if show_mean is not None:
        return bool(show_mean)
    diffs = (
        pd.to_numeric(summary_df[mean_col], errors="coerce")
        - pd.to_numeric(summary_df[best_col], errors="coerce")
    ).abs()
    if bool((diffs > 1e-9).any()):
        return True
    if "STD" in summary_df.columns:
        stds = pd.to_numeric(summary_df["STD"], errors="coerce").fillna(0.0)
        if bool((stds > 0).any()):
            return True
    return False


def build_makespan_comparison_figure(
    summary_df: pd.DataFrame,
    *,
    show_mean: bool | None = None,
) -> go.Figure:
    """Build a Makespan comparison bar chart adapting to single or multiple instances."""
    algo_col = _resolve_column(summary_df, ("Algorithm", "Solver"))
    best_col = _resolve_column(summary_df, ("Best Makespan", "Makespan"))
    mean_col = _resolve_column(summary_df, ("Average Makespan", "Mean Makespan"))
    inst_col = _resolve_column(summary_df, ("Instance", "Instance Name"))

    if summary_df.empty or algo_col is None or best_col is None:
        return _build_empty_comparison_figure(
            "Makespan Comparison (Lower is Better)", "Algorithm", "Makespan"
        )

    solvers = _extract_unique_ordered(summary_df[algo_col])
    if not solvers:
        return _build_empty_comparison_figure(
            "Makespan Comparison (Lower is Better)", "Algorithm", "Makespan"
        )

    instances = _extract_unique_ordered(summary_df[inst_col]) if inst_col else []
    is_multi_instance = len(instances) > 1
    include_mean = _should_show_mean_makespan(summary_df, best_col, mean_col, show_mean)

    fig = go.Figure()
    all_values: list[float] = []

    if not is_multi_instance:
        for idx, solver in enumerate(solvers):
            solver_rows = summary_df[summary_df[algo_col].astype(str) == solver]
            best_val = float(pd.to_numeric(solver_rows[best_col], errors="coerce").min())
            color = get_solver_color(solver, idx)
            all_values.append(best_val)

            fig.add_trace(
                go.Bar(
                    name=f"{solver} (Best)" if include_mean else solver,
                    legendgroup=solver,
                    x=[solver],
                    y=[best_val],
                    offsetgroup="best",
                    text=[_format_makespan(best_val)],
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(color=TEXT_PRIMARY, size=11),
                    marker=dict(color=color, line=dict(color=BG_MAIN, width=1)),
                    hovertemplate=(
                        f"<b>{solver}</b><br>Best Makespan: %{{text}}<extra></extra>"
                    ),
                )
            )

            if include_mean and mean_col is not None:
                mean_val = float(pd.to_numeric(solver_rows[mean_col], errors="coerce").mean())
                all_values.append(mean_val)
                fig.add_trace(
                    go.Bar(
                        name=f"{solver} (Mean)",
                        legendgroup=solver,
                        x=[solver],
                        y=[mean_val],
                        offsetgroup="mean",
                        text=[_format_makespan(mean_val)],
                        textposition="outside",
                        cliponaxis=False,
                        textfont=dict(color=TEXT_PRIMARY, size=11),
                        marker=dict(
                            color=color,
                            opacity=0.55,
                            pattern=dict(shape="/", solidity=0.25),
                            line=dict(color=color, width=1.2),
                        ),
                        hovertemplate=(
                            f"<b>{solver}</b><br>Mean Makespan: %{{text}}<extra></extra>"
                        ),
                    )
                )

        return _apply_comparison_layout(
            fig,
            title="Makespan Comparison (Lower is Better)",
            x_title="Algorithm",
            y_title="Makespan",
            x_categories=solvers,
            max_y=max(all_values, default=0.0),
        )

    # Multi-instance grouped bar chart: Instances on X-axis, color-coded bars per solver.
    lookup: dict[tuple[str, str], tuple[float, float | None]] = {}
    for _, row in summary_df.iterrows():
        inst_val = row.get(inst_col)
        algo_val = row.get(algo_col)
        if pd.isna(inst_val) or pd.isna(algo_val):
            continue
        b_val = float(row[best_col])
        m_val = float(row[mean_col]) if (include_mean and mean_col is not None and not pd.isna(row[mean_col])) else None
        lookup[(str(inst_val), str(algo_val))] = (b_val, m_val)

    for idx, solver in enumerate(solvers):
        color = get_solver_color(solver, idx)
        best_vals: list[float | None] = []
        best_texts: list[str] = []
        for inst in instances:
            entry = lookup.get((inst, solver))
            if entry is not None:
                best_vals.append(entry[0])
                best_texts.append(_format_makespan(entry[0]))
                all_values.append(entry[0])
            else:
                best_vals.append(None)
                best_texts.append("")

        fig.add_trace(
            go.Bar(
                name=f"{solver} (Best)" if include_mean else solver,
                legendgroup=solver,
                x=instances,
                y=best_vals,
                text=best_texts,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(color=TEXT_PRIMARY, size=10),
                marker=dict(color=color, line=dict(color=BG_MAIN, width=1)),
                hovertemplate=(
                    f"<b>{solver}</b><br>Instance: %{{x}}<br>"
                    "Best Makespan: %{text}<extra></extra>"
                ),
            )
        )

        if include_mean and mean_col is not None:
            mean_vals: list[float | None] = []
            mean_texts: list[str] = []
            for inst in instances:
                entry = lookup.get((inst, solver))
                if entry is not None and entry[1] is not None:
                    mean_vals.append(entry[1])
                    mean_texts.append(_format_makespan(entry[1]))
                    all_values.append(entry[1])
                else:
                    mean_vals.append(None)
                    mean_texts.append("")

            fig.add_trace(
                go.Bar(
                    name=f"{solver} (Mean)",
                    legendgroup=solver,
                    x=instances,
                    y=mean_vals,
                    text=mean_texts,
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(color=TEXT_PRIMARY, size=10),
                    marker=dict(
                        color=color,
                        opacity=0.55,
                        pattern=dict(shape="/", solidity=0.25),
                        line=dict(color=color, width=1.2),
                    ),
                    hovertemplate=(
                        f"<b>{solver}</b><br>Instance: %{{x}}<br>"
                        "Mean Makespan: %{text}<extra></extra>"
                    ),
                )
            )

    return _apply_comparison_layout(
        fig,
        title="Makespan Comparison Across Instances (Lower is Better)",
        x_title="Instance",
        y_title="Makespan",
        x_categories=instances,
        max_y=max(all_values, default=0.0),
    )


def build_runtime_comparison_figure(summary_df: pd.DataFrame) -> go.Figure:
    """Build an Execution Time comparison bar chart adapting to single or multiple instances."""
    algo_col = _resolve_column(summary_df, ("Algorithm", "Solver"))
    runtime_col = _resolve_column(summary_df, ("Execution Time (sec)", "Runtime (sec)"))
    inst_col = _resolve_column(summary_df, ("Instance", "Instance Name"))

    if summary_df.empty or algo_col is None or runtime_col is None:
        return _build_empty_comparison_figure(
            "Execution Time Comparison", "Algorithm", "Execution Time (sec)"
        )

    solvers = _extract_unique_ordered(summary_df[algo_col])
    if not solvers:
        return _build_empty_comparison_figure(
            "Execution Time Comparison", "Algorithm", "Execution Time (sec)"
        )

    instances = _extract_unique_ordered(summary_df[inst_col]) if inst_col else []
    is_multi_instance = len(instances) > 1

    fig = go.Figure()
    all_values: list[float] = []

    if not is_multi_instance:
        for idx, solver in enumerate(solvers):
            solver_rows = summary_df[summary_df[algo_col].astype(str) == solver]
            rt_val = float(pd.to_numeric(solver_rows[runtime_col], errors="coerce").mean())
            color = get_solver_color(solver, idx)
            all_values.append(rt_val)

            fig.add_trace(
                go.Bar(
                    name=solver,
                    legendgroup=solver,
                    x=[solver],
                    y=[rt_val],
                    offsetgroup="runtime",
                    text=[_format_runtime(rt_val)],
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(color=TEXT_PRIMARY, size=11),
                    marker=dict(color=color, line=dict(color=BG_MAIN, width=1)),
                    hovertemplate=(
                        f"<b>{solver}</b><br>Execution Time: %{{text}}<extra></extra>"
                    ),
                )
            )

        return _apply_comparison_layout(
            fig,
            title="Execution Time Comparison",
            x_title="Algorithm",
            y_title="Execution Time (sec)",
            x_categories=solvers,
            max_y=max(all_values, default=0.0),
        )

    # Multi-instance grouped bar chart: Instances on X-axis, color-coded bars per solver.
    lookup: dict[tuple[str, str], float] = {}
    for _, row in summary_df.iterrows():
        inst_val = row.get(inst_col)
        algo_val = row.get(algo_col)
        if pd.isna(inst_val) or pd.isna(algo_val) or pd.isna(row[runtime_col]):
            continue
        lookup[(str(inst_val), str(algo_val))] = float(row[runtime_col])

    for idx, solver in enumerate(solvers):
        color = get_solver_color(solver, idx)
        rt_vals: list[float | None] = []
        rt_texts: list[str] = []
        for inst in instances:
            val = lookup.get((inst, solver))
            if val is not None:
                rt_vals.append(val)
                rt_texts.append(_format_runtime(val))
                all_values.append(val)
            else:
                rt_vals.append(None)
                rt_texts.append("")

        fig.add_trace(
            go.Bar(
                name=solver,
                legendgroup=solver,
                x=instances,
                y=rt_vals,
                text=rt_texts,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(color=TEXT_PRIMARY, size=10),
                marker=dict(color=color, line=dict(color=BG_MAIN, width=1)),
                hovertemplate=(
                    f"<b>{solver}</b><br>Instance: %{{x}}<br>"
                    "Execution Time: %{text}<extra></extra>"
                ),
            )
        )

    return _apply_comparison_layout(
        fig,
        title="Execution Time Comparison Across Instances",
        x_title="Instance",
        y_title="Execution Time (sec)",
        x_categories=instances,
        max_y=max(all_values, default=0.0),
    )
