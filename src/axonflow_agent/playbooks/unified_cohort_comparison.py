"""Personalized Playbook 4: Unified Multi-Group / Multi-Arm Cohort Comparison.

Enforces ONE locked methodology contract (`comparison_methodology_lock.json`)
across every group, treatment arm, phase, endpoint, table, and multi-panel figure
by delegating directly to `maxone_mea.downstream.run_unified_cohort_comparison`.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from maxone_mea.downstream import ComparisonSpec, run_unified_cohort_comparison


def run_unified_comparison(
    bundle_or_derivatives: str | Path,
    output_dir: str | Path,
    *,
    entity_reducer: str = "median",
    baseline_transform: str = "log2fc",
    detrend_method: str = "none",
    arm_column: str = "treatment_arm",
    vehicle_arm: str = "Vehicle",
    between_group_policy: str = "uniform_auto",
    quality_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient"),
    exclude_duplicate_candidates: bool = True,
    minimum_n_for_test: int = 6,
) -> dict[str, Any]:
    """Run the unified methodology-locked cohort comparison against a frozen bundle."""
    spec = ComparisonSpec(
        quality_tiers=quality_tiers,
        exclude_duplicate_candidates=exclude_duplicate_candidates,
        entity_reducer=entity_reducer,
        baseline_transform=baseline_transform,
        detrend_method=detrend_method,
        arm_column=arm_column,
        vehicle_arm=vehicle_arm,
        between_group_policy=between_group_policy,
        minimum_n_for_test=minimum_n_for_test,
    )
    return run_unified_cohort_comparison(bundle_or_derivatives, output_dir, spec=spec)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run unified methodology-locked multi-group / multi-arm cohort comparison on a Canonical MEA Bundle."
    )
    parser.add_argument("--derivatives", required=True, help="Path to locked project derivatives/ directory")
    parser.add_argument("--output-dir", required=True, help="Output directory for unified comparison tables & figures")
    parser.add_argument("--reducer", choices=("median", "mean"), default="median")
    parser.add_argument("--baseline-transform", choices=("log2fc", "delta", "raw"), default="log2fc")
    parser.add_argument(
        "--detrend-method",
        choices=("none", "baseline_washout_linear", "vehicle_cohort_curve"),
        default="none",
    )
    parser.add_argument("--arm-column", default="treatment_arm")
    parser.add_argument("--vehicle-arm", default="Vehicle")
    parser.add_argument(
        "--between-group-policy",
        choices=("uniform_auto", "independent_mannwhitney", "paired_wilcoxon"),
        default="uniform_auto",
    )
    parser.add_argument("--quality-tiers", default="SUA_strict,SUA_lenient")
    parser.add_argument("--minimum-n-for-test", type=int, default=6)
    args = parser.parse_args(argv)

    tiers = tuple(t.strip() for t in str(args.quality_tiers).split(",") if t.strip())
    res = run_unified_comparison(
        args.derivatives,
        args.output_dir,
        entity_reducer=args.reducer,
        baseline_transform=args.baseline_transform,
        detrend_method=args.detrend_method,
        arm_column=args.arm_column,
        vehicle_arm=args.vehicle_arm,
        between_group_policy=args.between_group_policy,
        quality_tiers=tiers,
        minimum_n_for_test=args.minimum_n_for_test,
    )
    print(
        f"Unified comparison complete ({res['n_inference_units']} {res['inference_unit_type']}s, "
        f"between_test={res['between_group_test_family']}) -> {res['output_dir']}"
    )
    return 0


__all__ = ["main", "run_unified_comparison"]

if __name__ == "__main__":
    raise SystemExit(main())
