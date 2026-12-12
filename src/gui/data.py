"""Dataset discovery, schedule/history tabular conversion, and CSV export helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.core.parser import ParserError, list_instances, load_instance
from src.models.problem_instance import ProblemInstance
from src.models.result import ScheduleResult

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"

SCHEDULE_COLUMNS = ["Machine", "Job", "Operation", "Start", "End", "Duration"]
HISTORY_COLUMNS = ["Generation", "Best_Makespan", "Avg_Makespan"]


@dataclass(frozen=True)
class InstanceRef:
    """Reference to a benchmark instance inside a dataset file."""

    name: str
    file_path: Path
    label: str


def discover_instances(dataset_dir: Path = DEFAULT_DATASET_DIR) -> dict[str, InstanceRef]:
    """Discover all benchmark instances from dataset files using the project parser."""
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        return {}

    raw_entries: list[tuple[str, Path]] = []
    for file_path in sorted(dataset_dir.glob("*.txt")):
        try:
            names = list_instances(file_path, format_type="auto")
        except ParserError:
            continue
        for name in names:
            raw_entries.append((name, file_path))

    name_counts: dict[str, int] = {}
    for name, _ in raw_entries:
        name_counts[name] = name_counts.get(name, 0) + 1

    refs: dict[str, InstanceRef] = {}
    for name, file_path in raw_entries:
        label = f"{name} ({file_path.name})" if name_counts[name] > 1 else name
        refs[label] = InstanceRef(name=name, file_path=file_path, label=label)
    return refs


def load_selected_instance(ref: InstanceRef) -> ProblemInstance:
    """Load a single ProblemInstance via the project's parser."""
    return load_instance(ref.file_path, ref.name, format_type="auto")


def schedule_to_dataframe(result: ScheduleResult) -> pd.DataFrame:
    """Convert a ScheduleResult into a DataFrame sorted by Machine and Start time."""
    rows: list[tuple[int, int, int, dict[str, object]]] = []
    for machine_id, ops in result.machine_schedules.items():
        for sched in ops:
            op = sched.operation
            rows.append(
                (
                    machine_id,
                    sched.start_time,
                    sched.end_time,
                    {
                        "Machine": f"M{machine_id}",
                        "Job": f"J{op.job_id}",
                        "Operation": f"O{op.operation_id}",
                        "Start": sched.start_time,
                        "End": sched.end_time,
                        "Duration": sched.duration,
                    },
                )
            )
    rows.sort(key=lambda item: (item[0], item[1], item[2]))
    records = [item[3] for item in rows]
    return pd.DataFrame(records, columns=SCHEDULE_COLUMNS)


def history_to_dataframe(history: list[tuple[int, int, float]]) -> pd.DataFrame:
    """Convert (generation, best_makespan, avg_makespan) tuples into a DataFrame."""
    records = [
        {
            "Generation": gen,
            "Best_Makespan": best,
            "Avg_Makespan": round(avg, 2),
        }
        for gen, best, avg in history
    ]
    return pd.DataFrame(records, columns=HISTORY_COLUMNS)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")
