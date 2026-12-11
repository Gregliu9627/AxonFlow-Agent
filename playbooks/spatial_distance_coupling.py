"""Zero-Fork shim for Playbook 3 (`axonflow_agent.playbooks.spatial_distance_coupling`)."""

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

from axonflow_agent.playbooks.spatial_distance_coupling import (
    _estimate_exponential_decay_lambda_um,
    _estimate_spatial_decay_slope_per_mm,
    _render_spatial_coupling_figure,
    _resolve_unit_coordinates_um,
    main,
    run_spatial_distance_coupling,
)

__all__ = [
    "_estimate_exponential_decay_lambda_um",
    "_estimate_spatial_decay_slope_per_mm",
    "_render_spatial_coupling_figure",
    "_resolve_unit_coordinates_um",
    "main",
    "run_spatial_distance_coupling",
]

if __name__ == "__main__":
    raise SystemExit(main())
