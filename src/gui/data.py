"""Dataset discovery, schedule/history DataFrame conversion, and CSV export."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.core.parser import ParserError, list_instances, load_instance
from src.models.problem_instance import ProblemInstance
from src.models.result import ScheduleResult

DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset"

SCHEDULE_COLUMNS = ["Machine", "Job", "Operation", "Start", "End", "Duration"]
HISTORY_COLUMNS = ["Generation", "Best_Makespan", "Avg_Makespan"]


def discover_instances(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> dict[str, tuple[str, Path]]:
    """Return {display_label: (instance_name, file_path)} for all valid dataset files."""
    if not dataset_dir.is_dir():
        return {}

    entries: list[tuple[str, Path]] = []
    counts: dict[str, int] = {}

    for file_path in sorted(dataset_dir.glob("*.txt")):
        try:
            names = list_instances(file_path, format_type="auto")
        except ParserError:
            continue
        for name in names:
            entries.append((name, file_path))
            counts[name] = counts.get(name, 0) + 1

    # Disambiguate duplicate instance names by appending the source filename.
    return {
        (f"{name} ({path.name})" if counts[name] > 1 else name): (name, path)
        for name, path in entries
    }


def load_selected_instance(ref: tuple[str, Path]) -> ProblemInstance:
    """Load a single ProblemInstance from a (name, file_path) reference."""
    name, file_path = ref
    return load_instance(file_path, name, format_type="auto")


def schedule_to_dataframe(result: ScheduleResult) -> pd.DataFrame:
    """Convert a ScheduleResult to a DataFrame sorted by machine and start time."""
    ops = [
        (machine_id, sched)
        for machine_id, machine_ops in result.machine_schedules.items()
        for sched in machine_ops
    ]
    ops.sort(key=lambda item: (item[0], item[1].start_time, item[1].end_time))

    rows = [
        {
            "Machine": f"M{machine_id}",
            "Job": f"J{sched.operation.job_id}",
            "Operation": f"O{sched.operation.operation_id}",
            "Start": sched.start_time,
            "End": sched.end_time,
            "Duration": sched.duration,
        }
        for machine_id, sched in ops
    ]
    return pd.DataFrame(rows, columns=SCHEDULE_COLUMNS)


def history_to_dataframe(history: list[tuple[int, int, float]]) -> pd.DataFrame:
    """Convert (generation, best_makespan, avg_makespan) tuples to a DataFrame."""
    rows = [
        {"Generation": gen, "Best_Makespan": best, "Avg_Makespan": round(avg, 2)}
        for gen, best, avg in history
    ]
    return pd.DataFrame(rows, columns=HISTORY_COLUMNS)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Encode a DataFrame as UTF-8 CSV bytes for Streamlit download buttons."""
    return df.to_csv(index=False).encode("utf-8")
