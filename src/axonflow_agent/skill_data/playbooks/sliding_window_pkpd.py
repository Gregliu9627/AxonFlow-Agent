"""Zero-Fork shim for Playbook 2 (`axonflow_agent.playbooks.sliding_window_pkpd`)."""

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

from axonflow_agent.playbooks.sliding_window_pkpd import (
    _fit_mono_exponential_tau,
    _is_drug_window,
    _is_washout_window,
    _render_pkpd_figure,
    _summarize_entity_kinetics,
    main,
    run_sliding_window_pkpd,
)

__all__ = [
    "_fit_mono_exponential_tau",
    "_is_drug_window",
    "_is_washout_window",
    "_render_pkpd_figure",
    "_summarize_entity_kinetics",
    "main",
    "run_sliding_window_pkpd",
]

if __name__ == "__main__":
    raise SystemExit(main())
