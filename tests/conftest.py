"""Test path wiring for `AxonFlow-Agent` against sibling `AxonFlow`."""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

SKILL_ROOT = Path(__file__).resolve().parents[1]
AGENT_SRC = SKILL_ROOT / "src"
FLOW_SRC = SKILL_ROOT.parent / "AxonFlow" / "src"

candidates = (
    (SKILL_ROOT,)
    if os.environ.get("AXONFLOW_TEST_INSTALLED_WHEEL") == "1"
    else (AGENT_SRC, SKILL_ROOT, FLOW_SRC)
)
for candidate in candidates:
    text = str(candidate)
    if candidate.is_dir() and text not in sys.path:
        sys.path.insert(0, text)
