"""CLI entrypoint (`axonflow-agent`) for skill installation, validation, and playbooks."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from . import (
    SKILL_TARGET_SUBPATHS,
    __version__,
    bundled_skill_dir,
    install_skill,
    resolve_skill_destination,
)
from .playbooks import (
    publication_figure_atlas,
    sliding_window_pkpd,
    sni_ketamine_rescue_screen,
    spatial_distance_coupling,
    unified_cohort_comparison,
)
from .validator import validate_custom_analysis_dir

app = typer.Typer(
    name="axonflow-agent",
    help=(
        "Companion AI Research Agent CLI for AxonFlow HD-MEA analysis: "
        "install Agent Skill files, run guardrailed downstream playbooks, "
        "and audit custom outputs."
    ),
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"axonflow-agent {__version__}")
        raise typer.Exit()


@app.callback()
def main_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show axonflow-agent version and exit.",
        ),
    ] = False,
) -> None:
    """AxonFlow-Agent command group."""


@app.command("install-skill")
def install_skill_command(
    target: Annotated[
        str,
        typer.Option(
            "--target",
            help=(
                "AI client target directory preset "
                f"({', '.join(sorted(SKILL_TARGET_SUBPATHS))})."
            ),
        ),
    ] = "antigravity",
    dest: Annotated[
        Path | None,
        typer.Option(
            "--dest",
            help="Explicit destination folder (overrides --target).",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force/--no-force",
            help="Overwrite existing skill files in the destination directory.",
        ),
    ] = True,
) -> None:
    """Install the bundled AxonFlow-Agent skill files for an AI coding/research client."""
    try:
        installed_path = install_skill(target=target, dest=dest, force=force)
    except (FileExistsError, FileNotFoundError, ValueError, OSError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        json.dumps(
            {
                "version": __version__,
                "target": target if dest is None else "custom",
                "installed_dir": str(installed_path),
                "skill_md": str(installed_path / "SKILL.md"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


_PLAYBOOK_CATALOG: list[dict[str, Any]] = [
    {
        "cli_command": "axonflow-agent rescue-screen",
        "script": "playbooks/sni_ketamine_rescue_screen.py",
        "title": "Playbook 1: Multi-Dimensional Disease Phenotype & Drug-Rescue Screening",
        "primary_outputs": [
            "compound_rescue_ranking.parquet",
            "disease_rescue_model_audit.json",
            "vehicle_did_contrasts.parquet",
            "report.md",
        ],
    },
    {
        "cli_command": "axonflow-agent sliding-pkpd",
        "script": "playbooks/sliding_window_pkpd.py",
        "title": "Playbook 2: Multi-Scale Sliding-Window PK/PD Kinetics & Rundown Detrending",
        "primary_outputs": [
            "unit_sliding_pkpd_timecourse.parquet",
            "subject_pkpd_kinetics.parquet",
            "subject_pkpd_contrasts.parquet",
            "report.md",
        ],
    },
    {
        "cli_command": "axonflow-agent spatial-coupling",
        "script": "playbooks/spatial_distance_coupling.py",
        "title": "Playbook 3: Translation/Rotation-Invariant Spatial Distance Coupling C(d)",
        "primary_outputs": [
            "pairwise_distance_sttc_edges.parquet",
            "recording_spatial_coupling_summary.parquet",
            "subject_spatial_coupling_contrasts.parquet",
            "report.md",
        ],
    },
    {
        "cli_command": "axonflow-agent compare",
        "script": "playbooks/unified_cohort_comparison.py",
        "title": "Playbook 4: Unified Methodology-Locked Multi-Group / Multi-Arm Comparison",
        "primary_outputs": [
            "unified_subject_summary.parquet",
            "within_group_phase_contrasts.parquet",
            "between_group_contrasts.parquet",
            "comparison_methodology_lock.json",
            "report.md",
        ],
    },
    {
        "cli_command": "axonflow-agent plot-atlas",
        "script": "playbooks/publication_figure_atlas.py",
        "title": "Playbook 5: 4-Figure Publication Electrophysiology Atlas (300 DPI PNG + SVG)",
        "primary_outputs": [
            "atlas_unit_event_features.parquet",
            "atlas_subject_phase_summary.parquet",
            "figures/fig1_cohort_raster_and_psth.png",
            "figures/fig3_unified_group_comparison.png",
            "report.md",
        ],
    },
]


@app.command("doctor")
def doctor_command(
    as_json: Annotated[
        bool,
        typer.Option(
            "--json/--no-json",
            help="Emit diagnostic output as JSON.",
        ),
    ] = False,
) -> None:
    """Inspect AxonFlow-Agent installation, core axonflow-mea version alignment, and skill bundle."""
    core_version: str | None = None
    core_error: str | None = None
    try:
        import maxone_mea

        core_version = str(getattr(maxone_mea, "__version__", ""))
    except (ImportError, OSError, AttributeError) as exc:
        core_error = str(exc)

    skill_dir: str | None = None
    skill_error: str | None = None
    try:
        skill_dir = str(bundled_skill_dir())
    except (FileNotFoundError, OSError, ValueError) as exc:
        skill_error = str(exc)

    versions_aligned = core_version == __version__
    targets_status = {}
    for target_name in sorted(SKILL_TARGET_SUBPATHS):
        tpath = resolve_skill_destination(target=target_name)
        targets_status[target_name] = {
            "path": str(tpath),
            "installed": (tpath / "SKILL.md").is_file(),
        }

    healthy = bool(versions_aligned and skill_dir is not None and core_error is None)
    payload: dict[str, Any] = {
        "healthy": healthy,
        "axonflow_agent_version": __version__,
        "axonflow_mea_version": core_version,
        "versions_aligned": versions_aligned,
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "bundled_skill_dir": skill_dir,
        "targets": targets_status,
    }
    if core_error is not None:
        payload["core_error"] = core_error
    if skill_error is not None:
        payload["skill_error"] = skill_error

    if as_json:
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        status = "OK" if healthy else "ISSUES DETECTED"
        typer.echo(f"axonflow-agent doctor: {status}")
        typer.echo(f"  axonflow-agent: {__version__}")
        typer.echo(f"  axonflow-mea:   {core_version or 'MISSING'} (aligned={versions_aligned})")
        typer.echo(f"  python:         {platform.python_version()} ({sys.executable})")
        typer.echo(f"  skill_data:     {skill_dir or f'MISSING ({skill_error})'}")
        for target_name, info in targets_status.items():
            mark = "installed" if info["installed"] else "not installed"
            typer.echo(f"  target[{target_name}]: {mark} ({info['path']})")
    raise typer.Exit(code=0 if healthy else 1)


@app.command("list-playbooks")
def list_playbooks_command(
    as_json: Annotated[
        bool,
        typer.Option(
            "--json/--no-json",
            help="Emit playbook catalog as JSON.",
        ),
    ] = False,
) -> None:
    """List bundled guardrailed downstream playbooks and their CLI commands."""
    if as_json:
        typer.echo(json.dumps({"version": __version__, "playbooks": _PLAYBOOK_CATALOG}, indent=2, ensure_ascii=False))
        return
    typer.echo(f"AxonFlow-Agent {__version__} Bundled Playbooks:")
    for item in _PLAYBOOK_CATALOG:
        typer.echo(f"  - {item['title']}")
        typer.echo(f"    CLI:    {item['cli_command']}")
        typer.echo(f"    Script: {item['script']}")
        typer.echo(f"    Tables: {', '.join(item['primary_outputs'])}")


@app.command("validate")
def validate_command(
    output_dir: Annotated[
        Path,
        typer.Argument(help="Custom analysis output directory to validate."),
    ],
    bundle: Annotated[
        Path,
        typer.Option(
            "--bundle",
            help="Project derivatives/ directory containing bundle_lock.json.",
        ),
    ],
    quality_tiers: Annotated[
        str | None,
        typer.Option(
            "--quality-tiers",
            help="Optional comma-separated quality tiers overriding manifest config.",
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json/--no-json",
            help="Print validation result as JSON (default: True).",
        ),
    ] = True,
) -> None:
    """Validate custom downstream outputs against AxonFlow scientific contracts."""
    cli_tiers = (
        tuple(t.strip() for t in str(quality_tiers).split(",") if t.strip())
        if quality_tiers is not None and str(quality_tiers).strip()
        else None
    )
    try:
        ok, issues = validate_custom_analysis_dir(output_dir, bundle, quality_tiers=cli_tiers)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    payload = {
        "valid": ok,
        "n_issues": len(issues),
        "output_dir": str(output_dir.expanduser().resolve()),
        "bundle_derivatives": str(bundle.expanduser().resolve()),
        "issues": issues,
    }
    if as_json:
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        status = "PASS" if ok else f"FAIL ({len(issues)} issue(s))"
        typer.echo(f"{status}: {payload['output_dir']}")
        for issue in issues:
            typer.echo(f"  - [{issue['code']}] {issue['message']} ({issue['path']})")
    raise typer.Exit(code=0 if ok else 1)


@app.command("rescue-screen")
def rescue_screen_command(
    derivatives: Annotated[
        Path,
        typer.Option("--derivatives", help="Path to locked project derivatives/ directory."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for rescue tables and figures."),
    ],
    healthy_group: Annotated[str, typer.Option("--healthy-group")] = "Sham",
    disease_group: Annotated[str, typer.Option("--disease-group")] = "SNI",
    arm_column: Annotated[str, typer.Option("--arm-column")] = "treatment_arm",
    vehicle_arm: Annotated[str, typer.Option("--vehicle-arm")] = "Vehicle",
    reference_rescue_arm: Annotated[str, typer.Option("--reference-rescue-arm")] = "auto",
    baseline_phase: Annotated[str | None, typer.Option("--baseline-phase")] = None,
    post_phase: Annotated[str | None, typer.Option("--post-phase")] = None,
    quality_tiers: Annotated[str, typer.Option("--quality-tiers")] = "SUA_strict,SUA_lenient",
    minimum_n_for_test: Annotated[int, typer.Option("--minimum-n-for-test")] = 6,
    silence_floor: Annotated[float, typer.Option("--silence-floor")] = 0.15,
    hypersynchrony_z_max: Annotated[float, typer.Option("--hypersynchrony-z-max")] = 4.0,
    weights: Annotated[str, typer.Option("--weights")] = "0.35,0.35,0.30,0.85",
) -> None:
    """Run Playbook 1: Multi-dimensional Disease Phenotype & Drug-Rescue Screening."""
    argv = [
        "--derivatives",
        str(derivatives),
        "--output-dir",
        str(output_dir),
        "--healthy-group",
        healthy_group,
        "--disease-group",
        disease_group,
        "--arm-column",
        arm_column,
        "--vehicle-arm",
        vehicle_arm,
        "--reference-rescue-arm",
        reference_rescue_arm,
        "--quality-tiers",
        quality_tiers,
        "--minimum-n-for-test",
        str(minimum_n_for_test),
        "--silence-floor",
        str(silence_floor),
        "--hypersynchrony-z-max",
        str(hypersynchrony_z_max),
        "--weights",
        weights,
    ]
    if baseline_phase is not None:
        argv.extend(["--baseline-phase", baseline_phase])
    if post_phase is not None:
        argv.extend(["--post-phase", post_phase])
    try:
        rc = sni_ketamine_rescue_screen.main(argv)
    except (FileNotFoundError, ValueError, RuntimeError, OSError, KeyError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    raise typer.Exit(code=rc)


@app.command("sliding-pkpd")
def sliding_pkpd_command(
    derivatives: Annotated[
        Path,
        typer.Option("--derivatives", help="Path to locked project derivatives/ directory."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for PK/PD tables and figures."),
    ],
    window_s: Annotated[float, typer.Option("--window-s")] = 30.0,
    step_s: Annotated[float | None, typer.Option("--step-s")] = None,
    min_valid_fraction: Annotated[float, typer.Option("--min-valid-fraction")] = 0.5,
    detrend_method: Annotated[str, typer.Option("--detrend-method")] = "none",
    vehicle_arm: Annotated[str, typer.Option("--vehicle-arm")] = "Vehicle",
    drug_phase: Annotated[str | None, typer.Option("--drug-phase")] = None,
    quality_tiers: Annotated[str, typer.Option("--quality-tiers")] = "SUA_strict,SUA_lenient",
    minimum_n_for_test: Annotated[int, typer.Option("--minimum-n-for-test")] = 6,
) -> None:
    """Run Playbook 2: Multi-scale Sliding-Window PK/PD Kinetics & Detrending."""
    argv = [
        "--derivatives",
        str(derivatives),
        "--output-dir",
        str(output_dir),
        "--window-s",
        str(window_s),
        "--min-valid-fraction",
        str(min_valid_fraction),
        "--detrend-method",
        detrend_method,
        "--vehicle-arm",
        vehicle_arm,
        "--quality-tiers",
        quality_tiers,
        "--minimum-n-for-test",
        str(minimum_n_for_test),
    ]
    if step_s is not None:
        argv.extend(["--step-s", str(step_s)])
    if drug_phase is not None:
        argv.extend(["--drug-phase", drug_phase])
    try:
        rc = sliding_window_pkpd.main(argv)
    except (FileNotFoundError, ValueError, RuntimeError, OSError, KeyError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    raise typer.Exit(code=rc)


@app.command("spatial-coupling")
def spatial_coupling_command(
    derivatives: Annotated[
        Path,
        typer.Option("--derivatives", help="Path to locked project derivatives/ directory."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for spatial coupling outputs."),
    ],
    min_pair_distance_um: Annotated[float, typer.Option("--min-pair-distance-um")] = 15.0,
    short_max_um: Annotated[float, typer.Option("--short-max-um")] = 150.0,
    medium_max_um: Annotated[float, typer.Option("--medium-max-um")] = 500.0,
    sttc_dt_s: Annotated[float, typer.Option("--sttc-dt-s")] = 0.02,
    sttc_min_spikes: Annotated[int, typer.Option("--sttc-min-spikes")] = 5,
    quality_tiers: Annotated[str, typer.Option("--quality-tiers")] = "SUA_strict,SUA_lenient",
    minimum_n_for_test: Annotated[int, typer.Option("--minimum-n-for-test")] = 6,
) -> None:
    """Run Playbook 3: Translation/Rotation-Invariant Spatial Distance Coupling C(d)."""
    argv = [
        "--derivatives",
        str(derivatives),
        "--output-dir",
        str(output_dir),
        "--min-pair-distance-um",
        str(min_pair_distance_um),
        "--short-max-um",
        str(short_max_um),
        "--medium-max-um",
        str(medium_max_um),
        "--sttc-dt-s",
        str(sttc_dt_s),
        "--sttc-min-spikes",
        str(sttc_min_spikes),
        "--quality-tiers",
        quality_tiers,
        "--minimum-n-for-test",
        str(minimum_n_for_test),
    ]
    try:
        rc = spatial_distance_coupling.main(argv)
    except (FileNotFoundError, ValueError, RuntimeError, OSError, KeyError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    raise typer.Exit(code=rc)


@app.command("review-qc")
def review_qc_command(
    review_dir: Annotated[
        Path, typer.Option("--review-dir", exists=True, file_okay=False, readable=True,
                          help="Directory containing the exported HTML, index, units and manifest."),
    ],
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable diagnostic evidence.")] = False,
) -> None:
    """Verify a review export and summarize QC before manual curation, without changing decisions."""
    from .review_qc import format_report, inspect_review

    try:
        report = inspect_review(review_dir)
        typer.echo(json.dumps(report, indent=2, ensure_ascii=False) if as_json else format_report(report))
    except (ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
        typer.secho(f"Cannot verify waveform review: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command("inspect")
def inspect_command(
    derivatives: Annotated[
        Path,
        typer.Option("--derivatives", help="Path to project derivatives/ directory."),
    ],
    quality_tiers: Annotated[str, typer.Option("--quality-tiers")] = "SUA_strict,SUA_lenient",
    as_json: Annotated[
        bool,
        typer.Option("--json/--no-json", help="Emit preflight feasibility report as JSON."),
    ] = False,
) -> None:
    """Inspect a bundle's groups, replicate counts N, phases, SUA/LFP readiness, and pre-filled commands."""
    from maxone_mea.downstream import (
        format_bundle_inspection_markdown,
        inspect_bundle_capabilities,
    )

    tiers = tuple(t.strip() for t in str(quality_tiers).split(",") if t.strip())
    try:
        report = inspect_bundle_capabilities(derivatives, quality_tiers=tiers)
    except (FileNotFoundError, ValueError, RuntimeError, OSError, KeyError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    if as_json:
        typer.echo(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        typer.echo(format_bundle_inspection_markdown(report))


@app.command("compare")
def compare_command(
    derivatives: Annotated[
        Path,
        typer.Option("--derivatives", help="Path to locked project derivatives/ directory."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for unified comparison tables and figures."),
    ],
    reducer: Annotated[str, typer.Option("--reducer", help="Unit-to-subject reducer: median | mean.")] = "median",
    baseline_transform: Annotated[
        str, typer.Option("--baseline-transform", help="Primary baseline transform: log2fc | delta | raw.")
    ] = "log2fc",
    detrend_method: Annotated[
        str,
        typer.Option("--detrend-method", help="Rundown detrending: none | baseline_washout_linear | vehicle_cohort_curve."),
    ] = "none",
    arm_column: Annotated[str, typer.Option("--arm-column")] = "treatment_arm",
    vehicle_arm: Annotated[str, typer.Option("--vehicle-arm")] = "Vehicle",
    between_group_policy: Annotated[
        str,
        typer.Option(
            "--between-group-policy",
            help="Uniform between-group test policy: uniform_auto | independent_mannwhitney | paired_wilcoxon.",
        ),
    ] = "uniform_auto",
    quality_tiers: Annotated[str, typer.Option("--quality-tiers")] = "SUA_strict,SUA_lenient",
    minimum_n_for_test: Annotated[int, typer.Option("--minimum-n-for-test")] = 6,
) -> None:
    """Run Playbook 4: Unified Methodology-Locked Multi-Group / Multi-Arm Comparison."""
    argv = [
        "--derivatives",
        str(derivatives),
        "--output-dir",
        str(output_dir),
        "--reducer",
        reducer,
        "--baseline-transform",
        baseline_transform,
        "--detrend-method",
        detrend_method,
        "--arm-column",
        arm_column,
        "--vehicle-arm",
        vehicle_arm,
        "--between-group-policy",
        between_group_policy,
        "--quality-tiers",
        quality_tiers,
        "--minimum-n-for-test",
        str(minimum_n_for_test),
    ]
    try:
        rc = unified_cohort_comparison.main(argv)
    except (FileNotFoundError, ValueError, RuntimeError, OSError, KeyError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    raise typer.Exit(code=rc)


@app.command("plot-atlas")
def plot_atlas_command(
    derivatives: Annotated[
        Path,
        typer.Option("--derivatives", help="Path to locked project derivatives/ directory."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Output directory for 4-figure publication atlas."),
    ],
    comparison_dir: Annotated[
        Path | None, typer.Option("--comparison-dir", help="Use the verified comparison tables and locked settings.")
    ] = None,
    recording_id: Annotated[
        str | None,
        typer.Option("--recording-id", help="Optional representative recording for Raster+PSTH panel."),
    ] = None,
    psth_bin_s: Annotated[float, typer.Option("--psth-bin-s")] = 10.0,
    quality_tiers: Annotated[str, typer.Option("--quality-tiers")] = "SUA_strict,SUA_lenient",
    minimum_n_for_test: Annotated[int, typer.Option("--minimum-n-for-test")] = 6,
) -> None:
    """Run Playbook 5: 4-Figure 300-DPI Publication Electrophysiology Atlas."""
    argv = [
        "--derivatives",
        str(derivatives),
        "--output-dir",
        str(output_dir),
        "--psth-bin-s",
        str(psth_bin_s),
        "--quality-tiers",
        quality_tiers,
        "--minimum-n-for-test",
        str(minimum_n_for_test),
    ]
    if recording_id is not None:
        argv.extend(["--recording-id", recording_id])
    if comparison_dir is not None:
        argv.extend(["--comparison-dir", str(comparison_dir)])
    try:
        rc = publication_figure_atlas.main(argv)
    except (FileNotFoundError, ValueError, RuntimeError, OSError, KeyError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    raise typer.Exit(code=rc)


if __name__ == "__main__":
    app()
