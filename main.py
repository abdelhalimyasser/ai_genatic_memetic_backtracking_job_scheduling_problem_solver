"""Main entry point for the Job Shop Scheduling Problem (JSSP) Solver app.

Supports launching directly via Python or via the Streamlit CLI:
    python main.py [streamlit options...]
    streamlit run main.py [streamlit options...]
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main(argv: list[str] | None = None) -> int:
    """Run the JSSP Solver Streamlit application.

    When already executing inside an active Streamlit runtime (e.g., via
    `streamlit run main.py` or Streamlit's `AppTest`), render the GUI directly.
    Otherwise (e.g., via `python main.py`), bootstrap the Streamlit server
    targeting this entry-point script and forward any CLI arguments.
    """
    from streamlit import runtime

    if runtime.exists():
        from src.gui.app import main as run_gui

        run_gui()
        return 0

    from streamlit.web import cli as stcli

    extra_args = list(sys.argv[1:] if argv is None else argv)
    script_path = str(Path(__file__).resolve())
    os.chdir(PROJECT_ROOT)
    sys.argv = ["streamlit", "run", script_path, *extra_args]
    result = stcli.main()
    return int(result) if isinstance(result, int) else 0


if __name__ == "__main__":
    main()
