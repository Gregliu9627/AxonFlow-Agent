"""Test path wiring for `AxonFlow-Agent` against sibling `AxonFlow`."""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

SKILL_ROOT = Path(__file__).resolve().parents[1]
FLOW_SRC = SKILL_ROOT.parent / "AxonFlow" / "src"

for candidate in (SKILL_ROOT, FLOW_SRC):
    text = str(candidate)
    if text not in sys.path:
        sys.path.insert(0, text)
