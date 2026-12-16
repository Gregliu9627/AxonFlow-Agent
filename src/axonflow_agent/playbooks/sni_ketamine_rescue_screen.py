"""Personalized Playbook 1: Multi-Dimensional Disease Phenotype & Ketamine Drug-Rescue Screen.

Designed for multi-arm pharmacological rescue studies (e.g. Sham vs SNI neuropathic
pain cortical slices treated with Vehicle, Ketamine positive control, and candidate
compounds). Uses ONLY `maxone_mea.downstream` and `maxone_mea.network` on a frozen
`CanonicalMEABundle` — zero raw-H5 access and zero algorithm fork.

Key Scientific Guardrails Enforced:
1. Mask- and stimulus-blank-exact `valid_duration_s` denominators + complete 0-Hz unit grids (`ExposureClock`).
2. Strictly baseline-isolated normalization and pre-drug stationarity audit (`BaselineAnchor`).
3. Subject/animal-level aggregation (`SubjectInferenceEngine`) — zero neuron/electrode pseudoreplication.
4. Zero intervention leakage into the Sham-vs-SNI disease axis (`intervention_rows_in_disease_axis_fit == 0`),
   with fold-local class-balanced label-blind midpoint baseline imputation.
5. Time-matched Vehicle Difference-in-Differences (`Delta_Arm - Delta_Vehicle`) plus explicit
   neurotoxicity/silencing & hypersynchrony penalty (`P_abnormal`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from maxone_mea.downstream import (
    BaselineAnchor,
    CanonicalMEABundle,
    ExposureClock,
    SubjectInferenceEngine,
    bh_adjust,
    bundle_lock_path,
    load_canonical_bundle,
    verify_terminal_viability,
)
from maxone_mea.network import (
    compute_sttc_edges,
    detect_network_bursts,
    summarize_network,
)
from maxone_mea.provenance import write_run_manifest
from scipy import stats


def _write_pair(out_dir: Path, stem: str, df: pd.DataFrame) -> None:
    df.to_parquet(out_dir / f"{stem}.parquet", index=False)
    df.to_csv(out_dir / f"{stem}.csv", index=False)


def _validate_safe_output_dir(raw_out: str | Path, derivatives_dir: Path) -> Path:
    """Reject symlinks, filesystem roots, home/cwd ancestors, or canonical derivatives trees."""
    raw_path = Path(raw_out).expanduser()
    tmp_root = Path(tempfile.gettempdir())
    home_root = Path.home()
    cwd_root = Path.cwd()
    os_base_ancestors = {
        Path("/"),
        Path("/tmp"),
        Path("/var"),
        tmp_root,
        *tmp_root.parents,
        home_root,
        *home_root.parents,
        cwd_root,
        *cwd_root.parents,
    }
    for component in (raw_path, *raw_path.parents):
        if component in os_base_ancestors:
            continue
        if component.is_symlink():
            raise ValueError(f"Refusing to write playbook outputs through symlink path: {component}")
    out = raw_path.resolve()
    deriv = Path(derivatives_dir).expanduser().resolve()
    home_resolved = home_root.resolve()
    cwd_resolved = cwd_root.resolve()
    tmp_resolved = tmp_root.resolve()
    if out.exists() and not out.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {out}")
    if (
        out == out.parent
        or home_resolved.is_relative_to(out)
        or cwd_resolved.is_relative_to(out)
        or tmp_resolved.is_relative_to(out)
        or deriv.is_relative_to(out)
        or out == deriv
        or any(out.is_relative_to(deriv / sub) for sub in ("metadata", "recordings", "group"))
    ):
        raise ValueError(f"Refusing to write playbook outputs to unsafe directory: {out}")
    return out


def _safe_concat(parts: list[pd.DataFrame]) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame()
    non_empty = [df for df in parts if not df.empty]
    if non_empty:
        return pd.concat(non_empty, ignore_index=True)
    return parts[0].iloc[0:0].copy()


def _clean_text(val: Any) -> str:
    if val is None or pd.isna(val):
        return ""
    return str(val).strip()


def _commit_staged_directory(stage_dir: Path, out: Path) -> None:
    """Atomically replace `out` with completed `stage_dir`, preserving `out` on any failure."""
    if not out.exists():
        shutil.move(str(stage_dir), str(out))
        return
    backup_dir = out.parent / f".{out.name}.backup_{uuid.uuid4().hex[:10]}"
    shutil.move(str(out), str(backup_dir))
    try:
        shutil.move(str(stage_dir), str(out))
    except BaseException:
        if out.exists() and backup_dir.exists():
            shutil.rmtree(out, ignore_errors=True)
        if backup_dir.exists():
            try:
                os.rename(backup_dir, out)
            except OSError:
                shutil.move(str(backup_dir), str(out))
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)


def _bh_adjust_tiered(df: pd.DataFrame, *, group_cols: Sequence[str] = ()) -> pd.DataFrame:
    out = df.copy()
    if out.empty or "p_value" not in out.columns:
        return out
    sec_suffixes = ("_log2fc_vs_baseline", "_delta_vs_baseline", "_ratio_vs_baseline", "_within_entity_scaled")
    out["endpoint_tier"] = [
        "secondary_transform" if str(ep).endswith(sec_suffixes) else "primary"
        for ep in out["endpoint"].astype(str)
    ]
    out["fdr_q_value"] = np.nan
    by_cols = [c for c in group_cols if c in out.columns] + ["endpoint_tier"]
    by_key: str | list[str] = by_cols[0] if len(by_cols) == 1 else by_cols
    for idx in out.groupby(by_key, sort=False, observed=True).groups.values():
        out.loc[idx, "fdr_q_value"] = bh_adjust(pd.to_numeric(out.loc[idx, "p_value"], errors="coerce"))
    return out


def _parse_weights(raw: str) -> tuple[float, float, float, float]:
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError(
            f"--weights must contain exactly 4 comma-separated floats (w_disease,w_distance,w_ket,w_abnormal); got {raw!r}"
        )
    vals = tuple(float(p) for p in parts)
    if not all(np.isfinite(v) and v >= 0.0 for v in vals):
        raise ValueError(f"--weights values must be finite and >= 0; got {vals}")
    return (vals[0], vals[1], vals[2], vals[3])


def _canonical_stage_label(
    row: pd.Series,
    baseline_event_ids: set[tuple[str, str]],
    explicit_baseline_label: str | None,
    explicit_post_label: str | None,
) -> str:
    rec_id = _clean_text(row["recording_id"])
    ev_id = _clean_text(row["event_id"])
    phase = _clean_text(row.get("phase")) or _clean_text(row.get("condition"))
    cond = _clean_text(row.get("condition")) or phase
    role = _clean_text(row.get("role")).lower()

    # 1) Baseline resolution, then exact explicit_post_label phase override, then washout/viability
    low_phase = phase.lower()
    low_cond = cond.lower()
    if explicit_baseline_label is not None:
        if phase == explicit_baseline_label or cond == explicit_baseline_label:
            return "baseline"
    elif (rec_id, ev_id) in baseline_event_ids:
        return "baseline"

    explicit_post_set: set[str] | None = (
        {p.strip() for p in str(explicit_post_label).split(",") if p.strip()}
        if explicit_post_label is not None
        else None
    )
    if explicit_post_set is not None and phase in explicit_post_set:
        return "post_treatment"

    if role in {"washout", "recovery"} or low_phase.startswith(("washout", "recovery")):
        return "washout"
    if (
        role in {"viability_positive_control", "challenge_depolarizing"}
        or low_phase.startswith(("viability", "high_k", "highk", "kcl"))
        or low_cond.startswith(("viability", "high_k", "highk", "kcl"))
    ):
        return "viability"

    # 2) Post-treatment resolution: if explicit_post_label is specified (supports comma-separated
    # per-arm phase names), NEVER merge unselected drug doses!
    if explicit_post_set is not None:
        if cond in explicit_post_set:
            return "post_treatment"
        return f"unselected_phase:{phase}"

    if role in {"drug", "treatment", "intervention"}:
        return "post_treatment"
    if low_phase.startswith(("drug", "treatment", "ket", "cmpd", "post", "veh", "saline", "acsf")) or low_cond.startswith(
        ("drug", "treatment", "ket", "cmpd", "post")
    ):
        return "post_treatment"
    return phase


def _compute_recording_network_metrics(
    rec_id: str,
    trains: dict[str, np.ndarray],
    rec_events: pd.DataFrame,
    bad_intervals: pd.DataFrame | None,
    *,
    duration_s: float | None = None,
    pulses: pd.DataFrame | None = None,
    baseline_phases: Sequence[str] | None = None,
    unit_channels: dict[str, str] | None = None,
    sttc_dt_s: float = 0.02,
    sttc_min_spikes: int = 5,
    descriptive_threshold: float = 0.2,
) -> pd.DataFrame:
    keep_cols = [
        "recording_id",
        "event_id",
        "mean_sttc",
        "median_sttc",
        "sttc_q95",
        "network_bursts_per_min",
    ]
    all_ev_keys = rec_events[["recording_id", "event_id"]].copy()
    all_ev_keys["recording_id"] = all_ev_keys["recording_id"].astype(str)
    all_ev_keys["event_id"] = all_ev_keys["event_id"].astype(str)
    all_ev_keys = all_ev_keys.drop_duplicates(["recording_id", "event_id"]).reset_index(drop=True)

    valid_ev = rec_events.copy()
    if duration_s is not None:
        valid_ev["start_s"] = pd.to_numeric(valid_ev["start_s"], errors="coerce").clip(
            lower=0.0, upper=float(duration_s)
        )
        valid_ev["stop_s"] = pd.to_numeric(valid_ev["stop_s"], errors="coerce").clip(
            lower=0.0, upper=float(duration_s)
        )
    valid_ev = valid_ev.loc[valid_ev["stop_s"] > valid_ev["start_s"]].copy()

    if valid_ev.empty:
        out_empty = all_ev_keys.copy()
        for col in keep_cols[2:]:
            out_empty[col] = np.nan
        return out_empty[keep_cols]

    spike_rows: list[pd.DataFrame] = []
    for uid, times in trains.items():
        if len(times):
            spike_rows.append(
                pd.DataFrame(
                    {
                        "recording_id": str(rec_id),
                        "unit_id": str(uid),
                        "time_s": np.asarray(times, dtype=float),
                    }
                )
            )
    spikes_df = (
        pd.concat(spike_rows, ignore_index=True)
        if spike_rows
        else pd.DataFrame(columns=["recording_id", "unit_id", "time_s"])
    )
    ref_phases = sorted({str(p) for p in (baseline_phases or ()) if str(p)})
    dynamic_max_pairs = max(200_000, len(trains) * max(0, len(trains) - 1) // 2 + 1)
    net_cfg = {
        "sttc_dt_s": float(sttc_dt_s),
        "sttc_min_spikes": int(sttc_min_spikes),
        "sttc_min_spikes_per_event": int(sttc_min_spikes),
        "sttc_min_spikes_total": int(sttc_min_spikes),
        "sttc_node_scope": "recording",
        "max_pairs": dynamic_max_pairs,
        "bin_s": 0.05,
        "burst_threshold_mad": 3.5,
        "burst_min_duration_s": 0.10,
        "burst_merge_gap_s": 0.15,
        "burst_min_participants": max(2, min(3, len(trains))),
        "burst_threshold_scope": "recording",
        "burst_reference_phases": ref_phases,
    }
    edges = compute_sttc_edges(
        spikes_df,
        valid_ev,
        net_cfg,
        node_column="unit_id",
        bad_intervals=bad_intervals,
        pulses=pulses,
        unit_channels=unit_channels,
    )
    bursts = detect_network_bursts(
        spikes_df,
        valid_ev,
        net_cfg,
        node_column="unit_id",
        bad_intervals=bad_intervals,
        pulses=pulses,
    )
    summary_df, _ = summarize_network(
        edges,
        bursts,
        descriptive_threshold=float(descriptive_threshold),
        events=valid_ev,
        bad_intervals=bad_intervals,
        pulses=pulses,
    )
    for col in keep_cols:
        if col not in summary_df.columns:
            summary_df[col] = np.nan
    summary_df["recording_id"] = summary_df["recording_id"].astype(str)
    summary_df["event_id"] = summary_df["event_id"].astype(str)
    if len(trains) < int(net_cfg["burst_min_participants"]):
        # A recording with <2 curated single units cannot form a >=2-participant network burst;
        # emit NaN rather than 0.0 so 0/1-SUA slices never dilute multi-slice subject averages.
        summary_df["network_bursts_per_min"] = np.nan
    merged = all_ev_keys.merge(summary_df[keep_cols], on=["recording_id", "event_id"], how="left")
    return merged[keep_cols].copy()


def _render_rescue_figure(
    out_dir: Path,
    scores_df: pd.DataFrame,
    *,
    arm_column: str,
) -> list[str]:
    from maxone_mea.downstream.plotting import (
        _draw_box_strip,
        build_cohort_palette,
        despine_axes,
        publication_style_context,
        save_publication_figure,
    )

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = "rescue_screening_summary"
    if scores_df.empty:
        return []

    try:
        with publication_style_context():
            import matplotlib.pyplot as plt

            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.4))
            scores_plot = scores_df.copy()
            scores_plot["cohort_arm"] = (
                scores_plot["group"].astype(str) + " · " + scores_plot[arm_column].astype(str)
            )
            cohorts = sorted(dict.fromkeys(scores_plot["cohort_arm"]))
            palette = build_cohort_palette(cohorts)

            # Panel A: Pre -> Post Disease Phenotype Probability by Group · Arm
            for label in cohorts:
                color = palette[label]
                sub = scores_plot.loc[scores_plot["cohort_arm"] == label]
                for _, row in sub.iterrows():
                    ax1.plot(
                        [0, 1],
                        [float(row["disease_score_pre"]), float(row["disease_score_post"])],
                        color=color,
                        alpha=0.28,
                        linewidth=1.0,
                        marker="o",
                        markersize=3.2,
                    )
                ax1.plot(
                    [0, 1],
                    [
                        float(sub["disease_score_pre"].median()),
                        float(sub["disease_score_post"].median()),
                    ],
                    color=color,
                    linewidth=2.3,
                    marker="s",
                    markersize=5.0,
                    label=f"{label} (n={len(sub)})",
                    zorder=4,
                )
            ax1.set_xticks([0, 1])
            ax1.set_xticklabels(["Baseline", "Post-Treatment"])
            ax1.set_ylim(-0.05, 1.06)
            ax1.set_ylabel("P(Disease Phenotype)")
            ax1.set_title("A. Disease-Axis Trajectory", pad=8)
            despine_axes(ax1, grid_axis="y")

            # Panel B: Compound Rescue Score Box + Individual Replicate Strip
            groups_data = [
                (
                    label,
                    pd.to_numeric(
                        scores_plot.loc[scores_plot["cohort_arm"] == label, "rescue_score_raw"],
                        errors="coerce",
                    ).to_numpy(float),
                    palette[label],
                )
                for label in cohorts
            ]
            _draw_box_strip(
                ax2,
                groups_data,
                ylabel="Composite Rescue Score (Raw)",
                title="B. Arm Rescue Distribution",
                zero_line=True,
            )

            # Panel C: Raw Rescue Score vs Neurotoxicity/Silencing Penalty Quadrant
            for label in cohorts:
                color = palette[label]
                sub = scores_plot.loc[scores_plot["cohort_arm"] == label]
                ax3.scatter(
                    pd.to_numeric(sub["P_abnormal"], errors="coerce").to_numpy(float),
                    pd.to_numeric(sub["rescue_score_raw"], errors="coerce").to_numpy(float),
                    color=color,
                    edgecolors="white",
                    linewidths=0.65,
                    s=48,
                    alpha=0.88,
                    label=f"{label} (n={len(sub)})",
                )
            ax3.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.0)
            ax3.axvline(0.0, color="#64748B", linestyle=":", linewidth=1.0)
            ax3.set_xlabel("Abnormal / Silencing Penalty (P_abnormal)")
            ax3.set_ylabel("Composite Rescue Score (Raw)")
            ax3.set_title("C. Efficacy vs Toxicity Penalty", pad=8)
            despine_axes(ax3, grid_axis="both")

            handles_leg, labels_leg = ax1.get_legend_handles_labels()
            if handles_leg:
                fig.legend(
                    handles_leg,
                    labels_leg,
                    loc="upper center",
                    bbox_to_anchor=(0.5, 1.04),
                    ncol=min(4, len(handles_leg)),
                    frameon=False,
                    fontsize=8.6,
                )

            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92), w_pad=2.2)
            return save_publication_figure(fig, fig_dir, stem, dpi=300)
    except (ImportError, OSError, RuntimeError, ValueError):
        svg_path = fig_dir / f"{stem}.svg"
        svg_path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="140">'
            '<rect width="100%" height="100%" fill="#f8fafc"/>'
            '<text x="20" y="60" font-family="sans-serif" font-size="14" fill="#0f172a">'
            "SNI-Ketamine Multi-Dimensional Rescue Screen</text>"
            '<text x="20" y="92" font-family="sans-serif" font-size="12" fill="#475569">'
            f"Subjects scored: {len(scores_df)}</text></svg>\n",
            encoding="utf-8",
        )
        return [str(svg_path)]


def _measure_recording_rescue_inputs(
    bundle: CanonicalMEABundle,
    anchor: BaselineAnchor,
    base_keys: set[tuple[str, str]],
    *,
    baseline_phase: str | None,
    post_phase: str | None,
    quality_tiers: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, set[tuple[str, str]]]:
    """Measure per-recording unit features, network metrics, stationarity, and viability."""
    unit_parts: list[pd.DataFrame] = []
    net_parts: list[pd.DataFrame] = []
    stationarity_rows: list[dict[str, Any]] = []
    viability_rows: list[dict[str, Any]] = []
    dup_excl_keys: set[tuple[str, str]] = set()

    for rec_id in bundle.recording_ids:
        dur_s = bundle.recording_duration_s(rec_id)
        bad = bundle.bad_intervals(rec_id)
        pulses = bundle.pulses(rec_id)
        qc = bundle.channel_qc(rec_id)
        good_ch = tuple(qc.loc[qc["is_good"], "channel_id"].astype(str))
        clock = ExposureClock(
            rec_id, dur_s, bad_intervals=bad, pulses=pulses, retained_channel_ids=good_ch
        )
        trains = bundle.unit_spike_trains(rec_id, quality_tiers=quality_tiers, clean_only=True)
        units_meta = bundle.curated_units(rec_id, quality_tiers=quality_tiers)
        dup_excl_ids = (
            set(
                units_meta.loc[
                    units_meta["duplicate_candidate_exclude"].fillna(False).astype(bool), "unit_id"
                ].astype(str)
            )
            if not units_meta.empty and "duplicate_candidate_exclude" in units_meta.columns
            else set()
        )
        for d_uid in dup_excl_ids:
            dup_excl_keys.add((str(rec_id), str(d_uid)))
        net_trains = {uid: sp for uid, sp in trains.items() if str(uid) not in dup_excl_ids}
        if not net_trains and trains:
            net_trains = dict(trains)
        rec_ev = bundle.events.loc[bundle.events["recording_id"].astype(str) == str(rec_id)].copy()
        rec_ev["recording_id"] = rec_ev["recording_id"].astype(str)
        rec_ev["event_id"] = rec_ev["event_id"].astype(str)
        if "phase" not in rec_ev.columns:
            rec_ev["phase"] = rec_ev["condition"].map(_clean_text)
        else:
            rec_ev["phase"] = [
                _clean_text(p) or _clean_text(c)
                for p, c in zip(rec_ev["phase"], rec_ev["condition"], strict=True)
            ]

        unit_ch_map = bundle.unit_channel_map(rec_id) or None
        stationarity_rows.append(
            anchor.audit_stationarity(clock, trains, entity_channels=unit_ch_map)
        )
        measured = clock.measure_spike_trains(
            trains,
            rec_ev,
            entity_column="unit_id",
            window_id_column="event_id",
            entity_channels=unit_ch_map,
        )
        if measured.empty:
            measured["stage_label"] = pd.Series(dtype="object")
        else:
            measured["stage_label"] = measured.apply(
                _canonical_stage_label,
                axis=1,
                args=(base_keys, baseline_phase, post_phase),
            )
        unit_parts.append(measured)
        viability_rows.append(
            verify_terminal_viability(
                measured,
                bundle.events,
                recording_id=rec_id,
                clock=clock,
                entity_spikes=trains,
                entity_channels=unit_ch_map,
            )
        )
        rec_base_ev_ids = {ev_id for r_k, ev_id in base_keys if r_k == str(rec_id)}
        rec_base_phases = sorted(
            {
                _clean_text(p)
                for p in rec_ev.loc[rec_ev["event_id"].isin(rec_base_ev_ids), "phase"]
                if _clean_text(p)
            }
        )
        net_parts.append(
            _compute_recording_network_metrics(
                rec_id,
                net_trains,
                rec_ev,
                bad,
                duration_s=float(dur_s),
                pulses=pulses,
                baseline_phases=rec_base_phases,
                unit_channels=unit_ch_map,
            )
        )

    return (
        _safe_concat(unit_parts),
        _safe_concat(net_parts),
        pd.DataFrame(stationarity_rows),
        pd.DataFrame(viability_rows),
        dup_excl_keys,
    )


def _audit_post_treatment_events(
    bundle: CanonicalMEABundle,
    base_keys: set[tuple[str, str]],
    *,
    baseline_phase: str | None,
    post_phase: str | None,
) -> pd.DataFrame:
    """Verify every recording matches exactly one post_treatment event and return stage lookup."""
    ev_all = bundle.events.copy()
    if "phase" not in ev_all.columns:
        ev_all["phase"] = ev_all["condition"]
    if "role" not in ev_all.columns:
        ev_all["role"] = ""
    if ev_all.empty:
        ev_all["stage_label"] = pd.Series(dtype="object")
    else:
        ev_all["stage_label"] = ev_all.apply(
            _canonical_stage_label,
            axis=1,
            args=(base_keys, baseline_phase, post_phase),
        )
    ev_stage_audit = (
        ev_all[["recording_id", "event_id", "phase", "stage_label"]]
        .drop_duplicates()
        .sort_values(["recording_id", "event_id"])
    )
    missing_post_recs: list[str] = []
    multi_post_recs: dict[str, list[str]] = {}
    for rid in bundle.recording_ids:
        sub_post = ev_stage_audit.loc[
            (ev_stage_audit["recording_id"].astype(str) == str(rid))
            & (ev_stage_audit["stage_label"] == "post_treatment")
        ]
        if sub_post.empty:
            missing_post_recs.append(str(rid))
        elif len(sub_post) > 1:
            multi_post_recs[str(rid)] = sub_post["phase"].astype(str).tolist()
    if missing_post_recs or multi_post_recs:
        detail_parts = []
        if missing_post_recs:
            detail_parts.append(f"0 matching post_treatment events in recordings {missing_post_recs}")
        if multi_post_recs:
            detail_parts.append(
                f"multiple post_treatment events per recording (would conflate doses; pass --post-phase <phase> or --post-phase all): "
                f"{multi_post_recs}"
            )
        raise ValueError(
            "Post-treatment phase selection failed per-recording audit: " + "; ".join(detail_parts)
        )
    return ev_stage_audit


def _build_subject_stage_and_vehicle_did(
    bundle: CanonicalMEABundle,
    unit_norm: pd.DataFrame,
    net_df: pd.DataFrame,
    ev_stage_audit: pd.DataFrame,
    *,
    disease_group: str,
    arm_column: str,
    vehicle_arm: str,
    minimum_n_for_test: int,
    dup_excl_keys: set[tuple[str, str]] | None = None,
) -> tuple[SubjectInferenceEngine, pd.DataFrame, pd.DataFrame]:
    """Aggregate SUA + network metrics to subjects and run multi-arm Vehicle DiD contrasts."""
    rec_meta = bundle.recordings.copy()
    if arm_column not in rec_meta.columns:
        rec_meta[arm_column] = vehicle_arm

    engine = SubjectInferenceEngine(
        rec_meta, inference_unit="auto", minimum_n_for_test=minimum_n_for_test
    )
    unit_for_rollup = unit_norm
    if dup_excl_keys and not unit_norm.empty:
        keep_parts: list[pd.DataFrame] = []
        for rec_k, r_grp in unit_norm.groupby("recording_id", sort=False, observed=True):
            r_str = str(rec_k)
            r_mask = [
                (r_str, str(u)) not in dup_excl_keys for u in r_grp["unit_id"].astype(str)
            ]
            r_filt = r_grp.loc[r_mask]
            keep_parts.append(r_filt if not r_filt.empty else r_grp)
        unit_for_rollup = _safe_concat(keep_parts)
    subject_sua = engine.aggregate_to_inference_units(
        unit_for_rollup, label_column="stage_label", passthrough_recording_cols=(arm_column,)
    )
    stage_lookup = ev_stage_audit[["recording_id", "event_id", "stage_label"]].drop_duplicates()
    subject_net = engine.aggregate_to_inference_units(
        net_df.merge(stage_lookup, on=["recording_id", "event_id"], how="left"),
        label_column="stage_label",
        passthrough_recording_cols=(arm_column,),
    )
    net_cols = [
        c
        for c in ("mean_sttc", "median_sttc", "sttc_q95", "network_bursts_per_min")
        if c in subject_net.columns
    ]
    merge_keys = ["inference_unit_id", "analysis_label"]
    if "group" in subject_sua.columns and "group" in subject_net.columns:
        merge_keys.append("group")
    if arm_column in subject_sua.columns and arm_column in subject_net.columns:
        merge_keys.append(arm_column)
    subject_df = subject_sua.merge(subject_net[[*merge_keys, *net_cols]], on=merge_keys, how="left")

    did_parts: list[pd.DataFrame] = []
    if arm_column in subject_df.columns:
        did_endpoints = [
            c
            for c in (
                "firing_rate_hz",
                "firing_rate_hz_log2fc_vs_baseline",
                "burst_rate_per_min",
                "active_entity_fraction",
                "network_bursts_per_min",
            )
            if c in subject_df.columns
        ]
        for grp_name, grp_sub in subject_df.groupby("group", sort=True, observed=True):
            arms_in_grp = sorted(
                {
                    a
                    for a in grp_sub[arm_column].dropna().astype(str).str.strip()
                    if a
                }
            )
            if str(vehicle_arm) not in arms_in_grp:
                continue
            arms_present = [a for a in arms_in_grp if a != str(vehicle_arm)]
            for cand_arm in arms_present:
                part_did = engine.difference_in_differences(
                    grp_sub,
                    pre_label="baseline",
                    post_label="post_treatment",
                    arm_column=arm_column,
                    vehicle_arm=vehicle_arm,
                    treatment_arm=cand_arm,
                    endpoints=did_endpoints,
                )
                part_did.insert(0, "group", str(grp_name))
                did_parts.append(part_did)
    did_df = _safe_concat(did_parts)
    if not did_df.empty and "p_value" in did_df.columns:
        did_df = _bh_adjust_tiered(did_df, group_cols=("group",))
    return engine, subject_df, did_df


def _select_baseline_features_and_rank_compounds(
    engine: SubjectInferenceEngine,
    subject_df: pd.DataFrame,
    *,
    healthy_group: str,
    disease_group: str,
    arm_column: str,
    vehicle_arm: str,
    reference_rescue_arm: str | None,
    silence_floor_fraction_of_healthy: float,
    hypersynchrony_z_max: float,
    weights: tuple[float, float, float, float],
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Select leakage-free baseline trajectory features, fit rescue scores, and rank arms."""
    base_train_raw = subject_df.loc[
        (subject_df["analysis_label"] == "baseline")
        & subject_df["group"].astype(str).isin([str(healthy_group), str(disease_group)])
    ]
    if base_train_raw.empty:
        base_train_raw = subject_df.loc[subject_df["analysis_label"] == "baseline"]
    screen_cols = [
        c
        for c in (
            "firing_rate_hz",
            "burst_rate_per_min",
            "active_entity_fraction",
            "network_bursts_per_min",
            "mean_sttc",
        )
        if c in subject_df.columns
    ]
    if not base_train_raw.empty and screen_cols:
        # Collapse multi-arm baseline trajectories to one row per biological subject
        # before feature coverage screening (mirrors score_drug_rescue_trajectories).
        base_train_rows = (
            base_train_raw.groupby(["inference_unit_id", "group"], as_index=False, observed=True)[
                screen_cols
            ]
            .mean(numeric_only=True)
        )
    else:
        base_train_rows = base_train_raw
    candidate_features: list[str] = []
    for c in screen_cols:
        if base_train_rows.empty:
            continue
        if float(base_train_rows[c].notna().mean()) < 0.70:
            continue
        h_ok = int(
            base_train_rows.loc[base_train_rows["group"].astype(str) == str(healthy_group), c]
            .notna()
            .sum()
        )
        d_ok = int(
            base_train_rows.loc[base_train_rows["group"].astype(str) == str(disease_group), c]
            .notna()
            .sum()
        )
        has_both_groups = (
            (base_train_rows["group"].astype(str) == str(healthy_group)).any()
            and (base_train_rows["group"].astype(str) == str(disease_group)).any()
        )
        if (has_both_groups and (h_ok < 2 or d_ok < 2)) or int(base_train_rows[c].notna().sum()) < 2:
            continue
        candidate_features.append(c)

    sync_col = "mean_sttc" if "mean_sttc" in subject_df.columns else None
    scores_df, model_info = engine.score_drug_rescue_trajectories(
        subject_df,
        feature_columns=candidate_features,
        healthy_group=healthy_group,
        disease_group=disease_group,
        baseline_label="baseline",
        post_label="post_treatment",
        arm_column=arm_column,
        vehicle_arm=vehicle_arm,
        reference_rescue_arm=reference_rescue_arm,
        activity_floor_column="firing_rate_hz",
        silence_floor_fraction_of_healthy=silence_floor_fraction_of_healthy,
        synchrony_column=sync_col,
        hypersynchrony_z_max=hypersynchrony_z_max,
        weights=weights,
    )
    model_info["baseline_median_imputed_cells"] = dict(
        model_info.get("baseline_imputed_cells_by_feature", {})
    )

    boot_rng = np.random.default_rng(20260715)
    eff_min_n = max(4, int(engine.minimum_n_for_test))
    ranking_rows: list[dict[str, Any]] = []
    for (grp_name, arm_name), grp_sub in scores_df.groupby(
        ["group", arm_column], sort=True, observed=True
    ):
        silenced_n = int(
            grp_sub["abnormal_flags"].astype(str).str.contains("severe_activity_silencing").sum()
        )
        hypersync_n = int(
            grp_sub["abnormal_flags"].astype(str).str.contains("pathological_hypersynchrony").sum()
        )
        raw_vals = pd.to_numeric(grp_sub["rescue_score_raw"], errors="coerce").dropna().to_numpy(float)
        if len(raw_vals) >= eff_min_n:
            boot_idx = boot_rng.integers(0, len(raw_vals), size=(2000, len(raw_vals)))
            boot_meds = np.median(raw_vals[boot_idx], axis=1)
            ci95_low, ci95_high = float(np.percentile(boot_meds, 2.5)), float(
                np.percentile(boot_meds, 97.5)
            )
        else:
            ci95_low, ci95_high = float("nan"), float("nan")
        veh_centered_med = (
            float(pd.to_numeric(grp_sub["rescue_score_vehicle_centered"], errors="coerce").median())
            if "rescue_score_vehicle_centered" in grp_sub.columns
            and grp_sub["rescue_score_vehicle_centered"].notna().any()
            else float("nan")
        )
        veh_sub = scores_df.loc[
            (scores_df["group"].astype(str) == str(grp_name))
            & (scores_df[arm_column].astype(str) == str(vehicle_arm))
        ]
        grp_clean = grp_sub.assign(
            _raw_num=pd.to_numeric(grp_sub["rescue_score_raw"], errors="coerce")
        ).dropna(subset=["_raw_num"])
        veh_clean = veh_sub.assign(
            _raw_num=pd.to_numeric(veh_sub["rescue_score_raw"], errors="coerce")
        ).dropna(subset=["_raw_num"])
        grp_by_subj = grp_clean.groupby("inference_unit_id", observed=True)["_raw_num"].mean()
        veh_by_subj = veh_clean.groupby("inference_unit_id", observed=True)["_raw_num"].mean()
        paired_ids = sorted(set(grp_by_subj.index.astype(str)) & set(veh_by_subj.index.astype(str)))
        grp_idx_map = {str(k): float(v) for k, v in grp_by_subj.items()}
        veh_idx_map = {str(k): float(v) for k, v in veh_by_subj.items()}
        n_paired_subj = len(paired_ids)
        n_veh_subj = len(veh_idx_map)
        n_arm_subj = len(grp_idx_map)
        if str(arm_name) == str(vehicle_arm):
            p_vs_veh = float("nan")
            vs_veh_status = "vehicle_reference_arm"
        elif n_paired_subj > 0 and n_paired_subj == n_arm_subj and n_paired_subj == n_veh_subj:
            if n_paired_subj >= eff_min_n:
                from maxone_mea.downstream.inference import _wilcoxon_two_sided_exact_ties

                trt_p = np.asarray([grp_idx_map[s] for s in paired_ids], dtype=float)
                veh_p = np.asarray([veh_idx_map[s] for s in paired_ids], dtype=float)
                diffs = trt_p - veh_p
                scale_d = max(float(np.max(np.abs(trt_p))), float(np.max(np.abs(veh_p))), 1e-30)
                tol_d = 1e-12 * scale_d
                n_nz = int(np.count_nonzero(np.abs(diffs) > tol_d))
                if n_nz >= eff_min_n:
                    p_vs_veh = _wilcoxon_two_sided_exact_ties(diffs, zero_tol=tol_d)
                    vs_veh_status = "tested_paired_wilcoxon_vs_vehicle"
                else:
                    p_vs_veh = float("nan")
                    vs_veh_status = f"descriptive_underpowered_nonzero_n<{eff_min_n}"
            else:
                p_vs_veh = float("nan")
                vs_veh_status = f"descriptive_underpowered_n<{eff_min_n}"
        elif n_paired_subj > 0:
            from maxone_mea.downstream.inference import (
                _stratified_partially_paired_permutation_p,
                _wilcoxon_two_sided_exact_ties,
            )

            trt_p = np.asarray([grp_idx_map[s] for s in paired_ids], dtype=float)
            veh_p = np.asarray([veh_idx_map[s] for s in paired_ids], dtype=float)
            unp_trt = np.asarray(
                [v for k, v in grp_idx_map.items() if k not in paired_ids], dtype=float
            )
            unp_veh = np.asarray(
                [v for k, v in veh_idx_map.items() if k not in paired_ids], dtype=float
            )
            if len(unp_trt) > 0 and len(unp_veh) > 0:
                if n_arm_subj >= eff_min_n and n_veh_subj >= eff_min_n:
                    p_vs_veh = _stratified_partially_paired_permutation_p(
                        veh_p,
                        trt_p,
                        unp_veh,
                        unp_trt,
                        n_perm=2000,
                        seed=int(boot_rng.integers(0, 2**31 - 1)),
                    )
                    vs_veh_status = "tested_partially_paired_permutation_vs_vehicle"
                else:
                    p_vs_veh = float("nan")
                    vs_veh_status = f"descriptive_underpowered_n<{eff_min_n}"
            elif n_paired_subj >= eff_min_n:
                diffs_p = trt_p - veh_p
                scale_p = max(float(np.max(np.abs(trt_p))), float(np.max(np.abs(veh_p))), 1e-30)
                tol_p = 1e-12 * scale_p
                n_nz_p = int(np.count_nonzero(np.abs(diffs_p) > tol_p))
                if n_nz_p >= eff_min_n:
                    p_vs_veh = _wilcoxon_two_sided_exact_ties(diffs_p, zero_tol=tol_p)
                    vs_veh_status = "tested_paired_wilcoxon_unpaired_excluded_vs_vehicle"
                else:
                    p_vs_veh = float("nan")
                    vs_veh_status = f"descriptive_underpowered_nonzero_n<{eff_min_n}"
            else:
                p_vs_veh = float("nan")
                vs_veh_status = f"descriptive_underpowered_n<{eff_min_n}"
        elif n_arm_subj >= eff_min_n and n_veh_subj >= eff_min_n:
            p_vs_veh = float(
                stats.mannwhitneyu(
                    np.asarray(list(grp_idx_map.values()), dtype=float),
                    np.asarray(list(veh_idx_map.values()), dtype=float),
                    alternative="two-sided",
                ).pvalue
            )
            vs_veh_status = "tested_mannwhitney_vs_vehicle"
        else:
            p_vs_veh = float("nan")
            vs_veh_status = f"descriptive_underpowered_n<{eff_min_n}"
        ranking_rows.append(
            {
                "group": str(grp_name),
                arm_column: str(arm_name),
                "inference_unit_type": engine.inference_unit_type,
                "n_subjects": n_arm_subj,
                "n_vehicle_subjects": n_veh_subj,
                "n_paired_subjects": n_paired_subj,
                "median_rescue_score_raw": float(grp_sub["rescue_score_raw"].median()),
                "median_rescue_score_vehicle_centered": veh_centered_med,
                "ci95_low_rescue_score_raw": ci95_low,
                "ci95_high_rescue_score_raw": ci95_high,
                "iqr_rescue_score_raw": (
                    float(np.percentile(raw_vals, 75) - np.percentile(raw_vals, 25))
                    if len(raw_vals) >= 1
                    else float("nan")
                ),
                "median_rescue_score_assay_normalized": (
                    float(grp_sub["rescue_score_assay_normalized"].median())
                    if grp_sub["rescue_score_assay_normalized"].notna().any()
                    else float("nan")
                ),
                "p_value_vs_vehicle": p_vs_veh,
                "vs_vehicle_test_status": vs_veh_status,
                "median_R_disease": float(grp_sub["R_disease"].median()),
                "median_R_distance": float(grp_sub["R_distance"].median()),
                "median_R_ket_cosine": float(grp_sub["R_ket_cosine"].median()),
                "median_P_abnormal": float(grp_sub["P_abnormal"].median()),
                "n_silenced_subjects": silenced_n,
                "n_hypersynchronous_subjects": hypersync_n,
                "claim_boundary": "exploratory_assay_ranking;requires_external_validation_and_viability",
            }
        )
    ranking_df = pd.DataFrame(ranking_rows)
    if not ranking_df.empty:
        ranking_df["fdr_q_value_vs_vehicle"] = np.nan
        for g_idx in ranking_df.groupby("group", sort=False, observed=True).groups.values():
            ranking_df.loc[g_idx, "fdr_q_value_vs_vehicle"] = bh_adjust(
                pd.to_numeric(ranking_df.loc[g_idx, "p_value_vs_vehicle"], errors="coerce")
            )
        norm_key = pd.to_numeric(ranking_df["median_rescue_score_assay_normalized"], errors="coerce")
        raw_key = pd.to_numeric(ranking_df["median_rescue_score_raw"], errors="coerce")
        ranking_df["_rank_sort_key"] = np.where(np.isfinite(norm_key), norm_key, raw_key)
        ranking_df = (
            ranking_df.sort_values(
                ["group", "_rank_sort_key", "median_rescue_score_raw"],
                ascending=[True, False, False],
            )
            .drop(columns=["_rank_sort_key"])
            .reset_index(drop=True)
        )
    return scores_df, model_info, ranking_df


def run_sni_ketamine_rescue_screen(
    bundle_or_derivatives: CanonicalMEABundle | str | Path,
    output_dir: str | Path,
    *,
    healthy_group: str = "Sham",
    disease_group: str = "SNI",
    arm_column: str = "treatment_arm",
    vehicle_arm: str = "Vehicle",
    reference_rescue_arm: str = "auto",
    baseline_phase: str | None = None,
    post_phase: str | None = None,
    quality_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient"),
    minimum_n_for_test: int = 6,
    silence_floor_fraction_of_healthy: float = 0.15,
    hypersynchrony_z_max: float = 4.0,
    weights: tuple[float, float, float, float] = (0.35, 0.35, 0.30, 0.85),
) -> dict[str, Any]:
    """Execute the full Sham/SNI + Ketamine/Candidate rescue & Vehicle-DiD workflow."""
    if not np.isfinite(float(hypersynchrony_z_max)) or float(hypersynchrony_z_max) <= 0.0:
        raise ValueError(f"hypersynchrony_z_max must be finite and > 0; got {hypersynchrony_z_max!r}")
    if not np.isfinite(float(silence_floor_fraction_of_healthy)) or float(silence_floor_fraction_of_healthy) < 0.0:
        raise ValueError(
            f"silence_floor_fraction_of_healthy must be finite and >= 0; got {silence_floor_fraction_of_healthy!r}"
        )
    w_arr = tuple(float(w) for w in weights)
    if len(w_arr) != 4 or any((not np.isfinite(w)) or w < 0.0 for w in w_arr) or sum(w_arr[:3]) <= 0.0:
        raise ValueError(
            f"weights must be 4 finite non-negative numbers with positive rescue weight sum; got {weights!r}"
        )
    weights = w_arr
    baseline_phase = (
        str(baseline_phase).strip() if baseline_phase is not None and str(baseline_phase).strip() else None
    )
    post_phase = str(post_phase).strip() if post_phase is not None and str(post_phase).strip() else None
    bundle = (
        bundle_or_derivatives
        if isinstance(bundle_or_derivatives, CanonicalMEABundle)
        else load_canonical_bundle(bundle_or_derivatives, verify_hashes=True)
    )

    # Flexible cohort resolution: auto-detect healthy/disease/vehicle/reference names when
    # defaults ("Sham"/"SNI"/"Vehicle"/"Ketamine") or "auto"/"none" are used on non-SNI cohorts.
    from maxone_mea.downstream.preflight import (
        _detect_healthy_and_disease_groups,
        _detect_vehicle_and_reference_arms,
    )

    avail_groups = sorted({str(g).strip() for g in bundle.recordings["group"].dropna() if str(g).strip()})
    avail_arms = (
        sorted({str(a).strip() for a in bundle.recordings[arm_column].dropna() if str(a).strip()})
        if arm_column in bundle.recordings.columns
        else []
    )
    auto_h, auto_d = _detect_healthy_and_disease_groups(avail_groups)
    auto_v, auto_ref = _detect_vehicle_and_reference_arms(avail_arms)

    if str(healthy_group).strip().lower() == "auto" or (
        healthy_group == "Sham" and "Sham" not in avail_groups and auto_h is not None
    ):
        healthy_group = auto_h
    if str(disease_group).strip().lower() == "auto" or (
        disease_group == "SNI" and "SNI" not in avail_groups and auto_d is not None
    ):
        disease_group = auto_d
    if str(vehicle_arm).strip().lower() == "auto" or (
        vehicle_arm == "Vehicle" and avail_arms and "Vehicle" not in avail_arms and auto_v is not None
    ):
        vehicle_arm = auto_v

    if healthy_group not in avail_groups or disease_group not in avail_groups or healthy_group == disease_group:
        raise ValueError("Specify distinct, verified --healthy-group and --disease-group values from the bundle.")
    if vehicle_arm not in avail_arms:
        raise ValueError("Rescue screening requires an explicit, available --vehicle-arm.")
    ref_raw = str(reference_rescue_arm or "").strip()
    ref_resolved: str | None
    if ref_raw.lower() in {"", "none", "null"}:
        ref_resolved = None
    elif ref_raw.lower() == "auto":
        ref_resolved = auto_ref
    else:
        ref_resolved = ref_raw

    if ref_resolved is not None and (ref_resolved not in avail_arms or ref_resolved == vehicle_arm):
        raise ValueError("Select a reference rescue arm present in the cohort and distinct from vehicle.")
    if ref_resolved is None and weights[2] > 0.0:
        w12 = weights[0] + weights[1]
        if w12 > 0.0:
            scale_12 = (w12 + weights[2]) / w12
            weights = (weights[0] * scale_12, weights[1] * scale_12, 0.0, weights[3])
        else:
            weights = (0.5, 0.5, 0.0, weights[3])

    # Multi-dose convenience mode: `--post-phase all` runs every distinct drug phase cleanly
    if post_phase is not None and post_phase.lower() == "all":
        anchor_all = BaselineAnchor.from_events(
            bundle.events,
            explicit_baseline_phases=[baseline_phase] if baseline_phase else None,
        )
        b_keys_all = set(
            zip(
                anchor_all.baseline_events["recording_id"].astype(str),
                anchor_all.baseline_events["event_id"].astype(str),
            )
        )
        ev_scan = bundle.events.copy()
        if "phase" not in ev_scan.columns:
            ev_scan["phase"] = ev_scan["condition"]
        cand_phases: list[str] = []
        for _, er in ev_scan.sort_values("start_s").iterrows():
            st_lbl = _canonical_stage_label(er, b_keys_all, baseline_phase, None)
            if st_lbl == "post_treatment":
                ph_v = _clean_text(er.get("phase")) or _clean_text(er.get("condition"))
                if ph_v and ph_v not in cand_phases:
                    cand_phases.append(ph_v)
        if not cand_phases:
            raise ValueError("No post_treatment phases discovered for `--post-phase all`.")
        for ph in cand_phases:
            matching = ev_scan["phase"].fillna(ev_scan["condition"]).astype(str).eq(ph)
            missing = set(bundle.recording_ids) - set(ev_scan.loc[matching, "recording_id"].astype(str))
            if missing:
                raise ValueError(f"Rescue requires a shared post-treatment phase. {ph!r} missing in {sorted(missing)}.")
        if len(cand_phases) == 1:
            post_phase = cand_phases[0]
        else:
            target = _validate_safe_output_dir(output_dir, bundle.derivatives)
            target.parent.mkdir(parents=True, exist_ok=True)
            out_root = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging_", dir=target.parent))
            children: dict[str, str] = {}
            try:
                phase_results: dict[str, Any] = {}
                rank_parts: list[pd.DataFrame] = []
                for ph_item in cand_phases:
                    safe_ph = "".join(ch if ch.isalnum() or ch in "._-+" else "_" for ch in ph_item)
                    sub_out = out_root / f"phase_{safe_ph}"
                    if sub_out.exists():
                        raise ValueError("Drug phase names collide after conversion to safe directory names.")
                    res_p = run_sni_ketamine_rescue_screen(
                        bundle,
                        sub_out,
                        healthy_group=healthy_group,
                        disease_group=disease_group,
                        arm_column=arm_column,
                        vehicle_arm=vehicle_arm,
                        reference_rescue_arm=ref_resolved or "none",
                        baseline_phase=baseline_phase,
                        post_phase=ph_item,
                        quality_tiers=quality_tiers,
                        minimum_n_for_test=minimum_n_for_test,
                        silence_floor_fraction_of_healthy=silence_floor_fraction_of_healthy,
                        hypersynchrony_z_max=hypersynchrony_z_max,
                        weights=weights,
                    )
                    phase_results[ph_item] = res_p
                    children[ph_item] = sub_out.name
                    rk_p = pd.read_parquet(sub_out / "compound_rescue_ranking.parquet")
                    rk_p.insert(0, "post_phase_tested", ph_item)
                    rank_parts.append(rk_p)
                combined_rank = _safe_concat(rank_parts)
                _write_pair(out_root, "multi_phase_rescue_ranking", combined_rank)
                (out_root / "report.md").write_text(
                    "# Multi-Phase Disease Rescue Screen (`--post-phase all`)\n\n"
                    + f"- Phases analyzed separately: `{cand_phases}`\n"
                    + f"- Healthy group: `{healthy_group}` | Disease group: `{disease_group}` | Reference arm: `{ref_resolved}`\n\n"
                    + "```text\n"
                    + combined_rank.to_string(index=False)
                    + "\n```\n",
                    encoding="utf-8",
                )
                for result in phase_results.values():
                    result["output_dir"] = str(result["output_dir"]).replace(str(out_root), str(target))
                    if "figures" in result:
                        result["figures"] = [str(p).replace(str(out_root), str(target)) for p in result["figures"]]
                for child in children.values():
                    child_path = out_root / child / "run_manifest.json"
                    child_doc = json.loads(child_path.read_text(encoding="utf-8"))
                    extra = child_doc.get("extra", {})
                    if "figures" in extra:
                        extra["figures"] = [str(p).replace(str(out_root), str(target)) for p in extra["figures"]]
                        child_path.write_text(json.dumps(child_doc, indent=2) + "\n", encoding="utf-8")
                from maxone_mea.provenance import full_sha256
                write_run_manifest(
                    out_root / "run_manifest.json", command="playbook:multi-phase-rescue",
                    inputs=[bundle_lock_path(bundle.derivatives)],
                    config={"quality_tiers": list(quality_tiers), "minimum_n_for_test": minimum_n_for_test,
                            "phases": cand_phases},
                    extra={"phase_runs": children,
                           "child_manifest_sha256": {p: full_sha256(out_root / d / "run_manifest.json")
                                                     for p, d in children.items()}},
                )
                _commit_staged_directory(out_root, target)
            finally:
                if out_root.exists():
                    shutil.rmtree(out_root, ignore_errors=True)
            return {
                "playbook": "sni_ketamine_rescue_screen",
                "mode": "multi_phase_all",
                "output_dir": str(target),
                "phases_analyzed": cand_phases,
                "per_phase_results": phase_results,
            }

    out = _validate_safe_output_dir(output_dir, bundle.derivatives)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging_", dir=str(out.parent)))
    try:
        anchor = BaselineAnchor.from_events(
            bundle.events,
            explicit_baseline_phases=[baseline_phase] if baseline_phase else None,
        )
        base_keys = set(
            zip(
                anchor.baseline_events["recording_id"].astype(str),
                anchor.baseline_events["event_id"].astype(str),
            )
        )

        unit_df, net_df, stationarity_df, viability_df, dup_excl_keys = _measure_recording_rescue_inputs(
            bundle,
            anchor,
            base_keys,
            baseline_phase=baseline_phase,
            post_phase=post_phase,
            quality_tiers=quality_tiers,
        )
        ev_stage_audit = _audit_post_treatment_events(
            bundle, base_keys, baseline_phase=baseline_phase, post_phase=post_phase
        )
        if unit_df.empty:
            raise ValueError(
                "No curated units found across any recording in the bundle for the requested quality_tiers."
            )

        unit_norm = anchor.normalize_features(
            unit_df,
            value_columns=("firing_rate_hz", "burst_rate_per_min"),
            entity_column="unit_id",
            window_id_column="event_id",
        )
        _write_pair(stage_dir, "unit_event_features", unit_norm)
        _write_pair(stage_dir, "recording_network_metrics", net_df)
        _write_pair(stage_dir, "baseline_stationarity_audit", stationarity_df)
        _write_pair(stage_dir, "terminal_viability_audit", viability_df)

        engine, subject_df, did_df = _build_subject_stage_and_vehicle_did(
            bundle,
            unit_norm,
            net_df,
            ev_stage_audit,
            disease_group=disease_group,
            arm_column=arm_column,
            vehicle_arm=vehicle_arm,
            minimum_n_for_test=minimum_n_for_test,
            dup_excl_keys=dup_excl_keys,
        )
        _write_pair(stage_dir, "subject_stage_features", subject_df)
        if not did_df.empty:
            _write_pair(stage_dir, "vehicle_did_contrasts", did_df)

        scores_df, model_info, ranking_df = _select_baseline_features_and_rank_compounds(
            engine,
            subject_df,
            healthy_group=healthy_group,
            disease_group=disease_group,
            arm_column=arm_column,
            vehicle_arm=vehicle_arm,
            reference_rescue_arm=ref_resolved,
            silence_floor_fraction_of_healthy=silence_floor_fraction_of_healthy,
            hypersynchrony_z_max=hypersynchrony_z_max,
            weights=weights,
        )
        model_info["healthy_group_resolved"] = healthy_group
        model_info["disease_group_resolved"] = disease_group
        model_info["vehicle_arm_resolved"] = vehicle_arm
        model_info["reference_rescue_arm_resolved"] = ref_resolved
        _write_pair(stage_dir, "subject_rescue_scores", scores_df)
        _write_pair(stage_dir, "compound_rescue_ranking", ranking_df)
        (stage_dir / "disease_rescue_model_audit.json").write_text(
            json.dumps(model_info, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        raw_figures = _render_rescue_figure(stage_dir, scores_df, arm_column=arm_column)
        figures = [str(p).replace(str(stage_dir), str(out)) for p in raw_figures]
        expected_subject_stage_pairs = {
            str(subj): sorted(set(s_grp["analysis_label"].astype(str)))
            for subj, s_grp in subject_df.groupby("inference_unit_id", sort=True, observed=True)
        }
        n_scored_subjects = (
            int(scores_df["inference_unit_id"].nunique())
            if not scores_df.empty and "inference_unit_id" in scores_df.columns
            else 0
        )
        n_scored_trajectories = len(scores_df)
        report_lines = [
            "# SNI-Ketamine Multi-Dimensional Disease & Rescue Screen",
            "",
            f"- Inference unit: `{engine.inference_unit_type}` (N recordings = {len(bundle.recording_ids)}, N scored subjects = {n_scored_subjects}, N scored trajectories = {n_scored_trajectories})",
            f"- Baseline disease axis ({healthy_group} vs {disease_group}) OOF ROC-AUC: `{model_info['baseline_oof_roc_auc']:.4f}`"
            if np.isfinite(float(model_info["baseline_oof_roc_auc"]))
            else f"- Baseline disease axis ({healthy_group} vs {disease_group}) OOF ROC-AUC: `NaN`",
            f"- Imputation scope: `{model_info['baseline_imputation_scope']}` (intervention rows in fit = `{model_info['intervention_rows_in_disease_axis_fit']}`)",
            "- Claim boundary: exploratory assay ranking; external cohort replication and terminal viability confirmation required.",
            "",
            "## Compound Rescue Ranking",
            "",
            *(
                ["```text", ranking_df.to_string(index=False, max_cols=None, max_colwidth=None), "```"]
                if not ranking_df.empty
                else ["(no ranked arms)"]
            ),
            "",
        ]
        (stage_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

        write_run_manifest(
            stage_dir / "run_manifest.json",
            command="playbook:sni-ketamine-rescue-screen",
            inputs=[bundle_lock_path(bundle.derivatives)],
            config={
                "playbook": "sni_ketamine_rescue_screen",
                "healthy_group": healthy_group,
                "disease_group": disease_group,
                "arm_column": arm_column,
                "vehicle_arm": vehicle_arm,
                "reference_rescue_arm": reference_rescue_arm,
                "baseline_phase": baseline_phase,
                "post_phase": post_phase,
                "quality_tiers": list(quality_tiers),
                "minimum_n_for_test": minimum_n_for_test,
                "silence_floor_fraction_of_healthy": silence_floor_fraction_of_healthy,
                "hypersynchrony_z_max": hypersynchrony_z_max,
                "weights": list(weights),
            },
            extra={
                "inference_unit_type": engine.inference_unit_type,
                "n_recordings": len(bundle.recording_ids),
                "n_scored_subjects": n_scored_subjects,
                "n_scored_trajectories": n_scored_trajectories,
                "baseline_oof_roc_auc": model_info["baseline_oof_roc_auc"],
                "intervention_rows_in_disease_axis_fit": model_info["intervention_rows_in_disease_axis_fit"],
                "expected_analysis_labels": sorted(set(subject_df["analysis_label"].astype(str))),
                "expected_subject_stage_pairs": expected_subject_stage_pairs,
                "figures": figures,
            },
        )
        _commit_staged_directory(stage_dir, out)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
    return {
        "playbook": "sni_ketamine_rescue_screen",
        "output_dir": str(out),
        "inference_unit_type": engine.inference_unit_type,
        "n_scored_subjects": n_scored_subjects,
        "n_scored_trajectories": n_scored_trajectories,
        "baseline_oof_roc_auc": model_info["baseline_oof_roc_auc"],
        "figures": figures,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run multi-dimensional Sham/SNI Disease Phenotype & Ketamine Rescue Screening on a locked Canonical MEA Bundle."
    )
    parser.add_argument("--derivatives", required=True, help="Path to locked project derivatives/ directory")
    parser.add_argument("--output-dir", required=True, help="Output directory for custom rescue tables and figures")
    parser.add_argument("--healthy-group", default="Sham")
    parser.add_argument("--disease-group", default="SNI")
    parser.add_argument("--arm-column", default="treatment_arm")
    parser.add_argument("--vehicle-arm", default="Vehicle")
    parser.add_argument("--reference-rescue-arm", default="auto")
    parser.add_argument("--baseline-phase", default=None)
    parser.add_argument("--post-phase", default=None, help="Explicit post-treatment phase name (or comma-separated per-arm phase names)")
    parser.add_argument("--quality-tiers", default="SUA_strict,SUA_lenient")
    parser.add_argument("--minimum-n-for-test", type=int, default=6)
    parser.add_argument("--silence-floor", type=float, default=0.15)
    parser.add_argument("--hypersynchrony-z-max", type=float, default=4.0)
    parser.add_argument("--weights", default="0.35,0.35,0.30,0.85")
    args = parser.parse_args(argv)
    tiers = tuple(t.strip() for t in str(args.quality_tiers).split(",") if t.strip()) or (
        "SUA_strict",
        "SUA_lenient",
    )
    parsed_weights = _parse_weights(args.weights)

    summary = run_sni_ketamine_rescue_screen(
        args.derivatives,
        args.output_dir,
        healthy_group=args.healthy_group,
        disease_group=args.disease_group,
        arm_column=args.arm_column,
        vehicle_arm=args.vehicle_arm,
        reference_rescue_arm=args.reference_rescue_arm,
        baseline_phase=args.baseline_phase,
        post_phase=args.post_phase,
        quality_tiers=tiers,
        minimum_n_for_test=args.minimum_n_for_test,
        silence_floor_fraction_of_healthy=args.silence_floor,
        hypersynchrony_z_max=args.hypersynchrony_z_max,
        weights=parsed_weights,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
