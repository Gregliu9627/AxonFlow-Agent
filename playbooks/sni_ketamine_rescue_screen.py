"""Zero-Fork shim for Playbook 1 (`axonflow_agent.playbooks.sni_ketamine_rescue_screen`)."""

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

from axonflow_agent.playbooks.sni_ketamine_rescue_screen import (
    _canonical_stage_label,
    _compute_recording_network_metrics,
    _parse_weights,
    _render_rescue_figure,
    main,
    run_sni_ketamine_rescue_screen,
)

__all__ = [
    "_canonical_stage_label",
    "_compute_recording_network_metrics",
    "_parse_weights",
    "_render_rescue_figure",
    "main",
    "run_sni_ketamine_rescue_screen",
]

if __name__ == "__main__":
    raise SystemExit(main())
