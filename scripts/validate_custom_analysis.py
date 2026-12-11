"""Zero-Fork CLI & API shim around `axonflow_agent.validator` (`maxone_mea.downstream.validator`)."""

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

try:
    from axonflow_agent.validator import (
        _classify_semantic_stage,
        classify_semantic_stage,
        main,
        validate_custom_analysis_dir,
    )
except ModuleNotFoundError:
    from maxone_mea.downstream.validator import (
        _classify_semantic_stage,
        classify_semantic_stage,
        main,
        validate_custom_analysis_dir,
    )

__all__ = [
    "_classify_semantic_stage",
    "classify_semantic_stage",
    "main",
    "validate_custom_analysis_dir",
]

if __name__ == "__main__":
    raise SystemExit(main())
