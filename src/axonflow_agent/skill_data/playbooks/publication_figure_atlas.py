"""Zero-Fork shim for Playbook 5 (`axonflow_agent.playbooks.publication_figure_atlas`)."""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_src_on_path() -> None:
    try:
        import axonflow_agent  # noqa: F401
    except ImportError:
        src_dir = Path(__file__).resolve().parents[1] / "src"
        if src_dir.is_dir():
            text = str(src_dir)
            if text not in sys.path:
                sys.path.insert(0, text)


_ensure_src_on_path()

from axonflow_agent.playbooks.publication_figure_atlas import (
    main,
    run_publication_figure_atlas,
)

__all__ = ["main", "run_publication_figure_atlas"]

if __name__ == "__main__":
    raise SystemExit(main())
