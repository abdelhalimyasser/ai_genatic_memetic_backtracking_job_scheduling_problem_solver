"""Matplotlib convergence plot and interactive Plotly Gantt chart."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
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
