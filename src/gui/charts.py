"""Dark-themed Matplotlib convergence plot and interactive Plotly Gantt chart."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import plotly.graph_objects as go

from src.gui.theme import (
    ACCENT_PRIMARY,
    ACCENT_SECONDARY,
    BG_MAIN,
    BG_SURFACE,
    BORDER_SUBTLE,
    TEXT_MUTED,
    TEXT_PRIMARY,
)
from src.models.result import ScheduleResult

# High-contrast job palette tailored for dark backgrounds (#0E1117 / #262730).
JOB_PALETTE = [
    "#FF4B4B",
    "#4DA6FF",
    "#2ECC71",
    "#F39C12",
    "#9B59B6",
    "#1ABC9C",
    "#E67E22",
    "#E84393",
    "#00CEC9",
    "#FD79A8",
    "#A29BFE",
    "#55EFC4",
    "#FFEAA7",
    "#74B9FF",
    "#FAB1A0",
    "#81ECEC",
    "#D63031",
    "#0984E3",
    "#00B894",
    "#6C5CE7",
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
    """Draw the live best/average makespan convergence curves onto a Matplotlib figure."""
    fig.clear()
    fig.patch.set_facecolor(BG_MAIN)

    ax = fig.add_subplot(111)
    ax.set_facecolor(BG_SURFACE)

    title = f"Convergence — {algorithm_name}" if algorithm_name else "Convergence"
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Generation", color=TEXT_PRIMARY, fontsize=9)
    ax.set_ylabel("Makespan", color=TEXT_PRIMARY, fontsize=9)

    ax.tick_params(colors=TEXT_PRIMARY, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(BORDER_SUBTLE)
    ax.grid(True, color=BORDER_SUBTLE, linestyle="--", linewidth=0.6, alpha=0.8)

    if history:
        gens = [row[0] for row in history]
        best_vals = [row[1] for row in history]
        avg_vals = [row[2] for row in history]

        ax.plot(
            gens,
            best_vals,
            color=ACCENT_PRIMARY,
            linewidth=2.0,
            label=f"Best Makespan ({best_vals[-1]})",
        )
        ax.plot(
            gens,
            avg_vals,
            color=ACCENT_SECONDARY,
            linewidth=1.5,
            linestyle="--",
            label=f"Avg Makespan ({avg_vals[-1]:.1f})",
        )
        legend = ax.legend(
            loc="upper right",
            facecolor=BG_MAIN,
            edgecolor=BORDER_SUBTLE,
            fontsize=8,
        )
        for text in legend.get_texts():
            text.set_color(TEXT_PRIMARY)
    else:
        ax.text(
            0.5,
            0.5,
            "Waiting for generation data...",
            ha="center",
            va="center",
            color=TEXT_MUTED,
            fontsize=10,
            transform=ax.transAxes,
        )

    fig.tight_layout()


def create_convergence_figure(
    history: list[tuple[int, int, float]],
    algorithm_name: str = "",
    figsize: tuple[float, float] = (9.5, 3.4),
) -> Figure:
    """Create and draw a convergence figure (caller must close with close_figure)."""
    fig = plt.figure(figsize=figsize)
    draw_convergence_figure(fig, history, algorithm_name=algorithm_name)
    return fig


def close_figure(fig: Figure | None) -> None:
    """Safely close a Matplotlib figure to prevent memory leaks."""
    if fig is not None:
        plt.close(fig)


def build_gantt_figure(
    result: ScheduleResult,
    *,
    status_tag: str = "",
) -> go.Figure:
    """Build a dark-themed interactive Plotly Gantt chart for a ScheduleResult."""
    fig = go.Figure()

    num_machines = len(result.machine_schedules)
    machine_labels = [f"M{m}" for m in range(num_machines)]

    # Group operations by job_id so each job gets a consistent color and legend entry.
    ops_by_job: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for machine_id, ops in sorted(result.machine_schedules.items()):
        for sched in ops:
            op = sched.operation
            ops_by_job.setdefault(op.job_id, []).append(
                (
                    op.job_id,
                    op.operation_id,
                    machine_id,
                    sched.start_time,
                    sched.end_time,
                )
            )

    for job_id in sorted(ops_by_job.keys()):
        job_ops = ops_by_job[job_id]
        color = JOB_PALETTE[job_id % len(JOB_PALETTE)]

        y_vals = [f"M{m_id}" for _, _, m_id, _, _ in job_ops]
        bases = [start for _, _, _, start, _ in job_ops]
        durations = [end - start for _, _, _, start, end in job_ops]
        texts = [f"J{j_id}-O{op_id}" for j_id, op_id, _, _, _ in job_ops]
        customdata = [
            [j_id, op_id, m_id, start, end, end - start]
            for j_id, op_id, m_id, start, end in job_ops
        ]

        fig.add_trace(
            go.Bar(
                name=f"J{job_id}",
                orientation="h",
                y=y_vals,
                base=bases,
                x=durations,
                text=texts,
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color=TEXT_PRIMARY, size=10),
                marker=dict(
                    color=color,
                    line=dict(color=BG_MAIN, width=1),
                ),
                customdata=customdata,
                hovertemplate=(
                    "<b>Job:</b> J%{customdata[0]}<br>"
                    "<b>Operation:</b> O%{customdata[1]}<br>"
                    "<b>Machine:</b> M%{customdata[2]}<br>"
                    "<b>Start:</b> %{customdata[3]}<br>"
                    "<b>End:</b> %{customdata[4]}<br>"
                    "<b>Duration:</b> %{customdata[5]}"
                    "<extra></extra>"
                ),
            )
        )

    suffix = f" · {status_tag}" if status_tag else ""
    chart_height = max(380, num_machines * 44 + 120)
    fig.update_layout(
        title=dict(
            text=(
                f"Schedule Gantt Chart — {result.instance_name} "
                f"({result.algorithm_name}, Makespan: {result.makespan}{suffix})"
            ),
            font=dict(color=TEXT_PRIMARY, size=14),
            x=0.01,
        ),
        barmode="overlay",
        hovermode="closest",
        uirevision=result.instance_name,
        height=chart_height,
        margin=dict(l=60, r=20, t=50, b=45),
        paper_bgcolor=BG_MAIN,
        plot_bgcolor=BG_SURFACE,
        font=dict(color=TEXT_PRIMARY, size=11),
        xaxis=dict(
            title="Time",
            gridcolor=BORDER_SUBTLE,
            zerolinecolor=BORDER_SUBTLE,
            color=TEXT_PRIMARY,
            range=[0, max(result.makespan, 1) * 1.03],
        ),
        yaxis=dict(
            title="Machine",
            categoryorder="array",
            categoryarray=machine_labels,
            autorange="reversed",
            gridcolor=BORDER_SUBTLE,
            color=TEXT_PRIMARY,
        ),
        legend=dict(
            title="Jobs",
            bgcolor=BG_MAIN,
            bordercolor=BORDER_SUBTLE,
            borderwidth=1,
            font=dict(color=TEXT_PRIMARY, size=10),
            itemclick="toggle",
            itemdoubleclick="toggleothers",
        ),
        hoverlabel=dict(
            bgcolor=BG_SURFACE,
            bordercolor=BORDER_SUBTLE,
            font=dict(color=TEXT_PRIMARY, size=11),
        ),
    )

    return fig
