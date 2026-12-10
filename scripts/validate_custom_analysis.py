#!/usr/bin/env python3
"""Zero-Fork CLI & API wrapper around `maxone_mea.downstream.validator`.

All exit-contract verification logic lives in the locked shared scientific core
(`axonflow` / `maxone_mea.downstream.validator`) so `mea report` and
`AxonFlow-Agent` enforce the exact same scientific contracts with zero fork.
"""

from __future__ import annotations

from maxone_mea.downstream.validator import (
    _classify_semantic_stage,
    main,
    validate_custom_analysis_dir,
)

__all__ = [
    "_classify_semantic_stage",
    "main",
    "validate_custom_analysis_dir",
]

if __name__ == "__main__":
    raise SystemExit(main())
