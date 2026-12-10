#!/usr/bin/env python3
"""Personalized Playbook 1: Multi-Dimensional Disease Phenotype & Ketamine Drug-Rescue Screen.

Designed for multi-arm pharmacological rescue studies (e.g. Sham vs SNI neuropathic
pain cortical slices treated with Vehicle, Ketamine positive control, and candidate
compounds). Uses ONLY `maxone_mea.downstream` and `maxone_mea.network` on a frozen
`CanonicalMEABundle` — zero raw-H5 access and zero algorithm fork.

Key Scientific Guardrails Enforced:
1. Mask- and stimulus-blank-exact `valid_duration_s` denominators + complete 0-Hz unit grids (`ExposureClock`).
2. Strictly baseline-isolated normalization and pre-drug stationarity audit (`BaselineAnchor`).
3. Subject/animal-level aggregation (`SubjectInferenceEngine`) — zero neuron/electrode pseudoreplication.
4. Zero intervention leakage into the Sham-vs-SNI disease axis (`intervention_rows_in_disease_axis_fit == 0`).
5. Time-matched Vehicle Difference-in-Differences (`Delta_Arm - Delta_Vehicle`) plus explicit
   neurotoxicity/silencing & hypersynchrony penalty (`P_abnormal`).
"""

from __future__ import annotations

import argparse
import json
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


def _write_pair(out_dir: Path, stem: str, df: pd.DataFrame) -> None:
    df.to_parquet(out_dir / f"{stem}.parquet", index=False)
    df.to_csv(out_dir / f"{stem}.csv", index=False)


def _canonical_stage_label(
    row: pd.Series,
    baseline_event_ids: set[tuple[str, str]],
    explicit_baseline_label: str | None,
    explicit_post_label: str | None,
) -> str:
    rec_id = str(row["recording_id"])
    ev_id = str(row["event_id"])
    phase = str(row.get("phase") or row.get("condition") or "")
    cond = str(row.get("condition") or phase)
    role = str(row.get("role") or "").strip().lower()

    # 1) Baseline resolution (strict when explicit_baseline_label is requested)
    if explicit_baseline_label is not None:
        if phase == explicit_baseline_label or cond == explicit_baseline_label:
            return "baseline"
    elif (rec_id, ev_id) in baseline_event_ids or role == "baseline":
        return "baseline"

    # 2) Post-treatment resolution: if explicit_post_label is specified (supports comma-separated
    # per-arm phase names), NEVER merge unselected drug doses!
    if explicit_post_label is not None:
        explicit_post_set = {p.strip() for p in str(explicit_post_label).split(",") if p.strip()}
        if phase in explicit_post_set or cond in explicit_post_set:
            return "post_treatment"
        return f"unselected_phase:{phase}"

    if role in {"drug", "treatment", "intervention"}:
        return "post_treatment"
    low_phase = phase.lower()
    low_cond = cond.lower()
    if low_phase.startswith(("drug", "treatment", "ket", "cmpd", "post")) or low_cond.startswith(
        ("drug", "treatment", "ket", "cmpd", "post")
    ):
        return "post_treatment"
    if role in {"washout", "recovery"} or low_phase.startswith(("washout", "recovery")):
        return "washout"
    if role == "viability_positive_control" or low_phase.startswith("viability"):
        return "viability"
    return phase


def _compute_recording_network_metrics(
    rec_id: str,
    trains: dict[str, np.ndarray],
    rec_events: pd.DataFrame,
    excluded_intervals: pd.DataFrame,
    *,
    baseline_phases: Sequence[str] | None = None,
    sttc_dt_s: float = 0.02,
    sttc_min_spikes: int = 5,
    descriptive_threshold: float = 0.2,
) -> pd.DataFrame:
    spike_rows: list[pd.DataFrame] = []
    for uid, times in trains.items():
        if len(times):
            spike_rows.append(
                pd.DataFrame(
                    {
                        "recording_id": rec_id,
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
    net_cfg = {
        "sttc_dt_s": float(sttc_dt_s),
        "sttc_min_spikes": int(sttc_min_spikes),
        "sttc_min_spikes_per_event": int(sttc_min_spikes),
        "sttc_min_spikes_total": int(sttc_min_spikes),
        "sttc_node_scope": "recording",
        "max_pairs": 200_000,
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
        rec_events,
        net_cfg,
        node_column="unit_id",
        bad_intervals=excluded_intervals,
    )
    bursts = detect_network_bursts(
        spikes_df,
        rec_events,
        net_cfg,
        node_column="unit_id",
        bad_intervals=excluded_intervals,
    )
    summary_df, _ = summarize_network(
        edges,
        bursts,
        descriptive_threshold=float(descriptive_threshold),
        events=rec_events,
        bad_intervals=excluded_intervals,
    )
    keep_cols = [
        "recording_id",
        "event_id",
        "mean_sttc",
        "median_sttc",
        "sttc_q95",
        "network_bursts_per_min",
    ]
    for col in keep_cols:
        if col not in summary_df.columns:
            summary_df[col] = np.nan
    if len(trains) < int(net_cfg["burst_min_participants"]):
        # A recording with <2 curated single units cannot form a >=2-participant network burst;
        # emit NaN rather than 0.0 so 0/1-SUA slices never dilute multi-slice subject averages.
        summary_df["network_bursts_per_min"] = np.nan
    return summary_df[keep_cols].copy()


def _render_rescue_figure(
    out_dir: Path,
    scores_df: pd.DataFrame,
    *,
    arm_column: str,
) -> list[str]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    stem = "rescue_screening_summary"
    if scores_df.empty:
        return saved

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=200)
        palette = ["#1d4ed8", "#059669", "#dc2626", "#d97706", "#7c3aed", "#0f766e"]

        # Panel A: Pre -> Post Disease Phenotype Probability by Group:Arm
        scores_plot = scores_df.copy()
        scores_plot["cohort_arm"] = (
            scores_plot["group"].astype(str) + ":" + scores_plot[arm_column].astype(str)
        )
        cohorts = list(dict.fromkeys(scores_plot["cohort_arm"]))
        for idx, label in enumerate(cohorts):
            color = palette[idx % len(palette)]
            sub = scores_plot.loc[scores_plot["cohort_arm"] == label]
            for _, row in sub.iterrows():
                ax1.plot(
                    [0, 1],
                    [float(row["disease_score_pre"]), float(row["disease_score_post"])],
                    color=color,
                    alpha=0.28,
                    linewidth=1.1,
                    marker="o",
                    markersize=3.5,
                )
            ax1.plot(
                [0, 1],
                [
                    float(sub["disease_score_pre"].median()),
                    float(sub["disease_score_post"].median()),
                ],
                color=color,
                linewidth=2.5,
                marker="s",
                label=f"{label} (n={len(sub)})",
            )
        ax1.set_xticks([0, 1])
        ax1.set_xticklabels(["Baseline", "Post-Treatment"])
        ax1.set_ylim(-0.05, 1.05)
        ax1.set_ylabel("P(Disease Phenotype)")
        ax1.set_title("A. Disease-Axis Trajectory (No Post Leakage)", fontsize=10.5, fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.legend(frameon=False, fontsize=8)

        # Panel B: Raw Rescue Score vs Neurotoxicity/Silencing Penalty
        for idx, label in enumerate(cohorts):
            color = palette[idx % len(palette)]
            sub = scores_plot.loc[scores_plot["cohort_arm"] == label]
            ax2.scatter(
                sub["P_abnormal"].to_numpy(float),
                sub["rescue_score_raw"].to_numpy(float),
                color=color,
                s=46,
                alpha=0.82,
                label=label,
            )
        ax2.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.1)
        ax2.axvline(0.0, color="#64748b", linestyle=":", linewidth=1.1)
        ax2.set_xlabel("Abnormal / Silencing Penalty (P_abnormal)")
        ax2.set_ylabel("Composite Rescue Score (Raw)")
        ax2.set_title("B. Rescue Score vs Toxicity Penalty", fontsize=10.5, fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.35)

        fig.tight_layout()
        for ext in ("svg", "png"):
            p = fig_dir / f"{stem}.{ext}"
            fig.savefig(p)
            saved.append(str(p))
        plt.close(fig)
        return saved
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


def run_sni_ketamine_rescue_screen(
    bundle_or_derivatives: CanonicalMEABundle | str | Path,
    output_dir: str | Path,
    *,
    healthy_group: str = "Sham",
    disease_group: str = "SNI",
    arm_column: str = "treatment_arm",
    vehicle_arm: str = "Vehicle",
    reference_rescue_arm: str = "Ketamine",
    baseline_phase: str | None = None,
    post_phase: str | None = None,
    quality_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient"),
    minimum_n_for_test: int = 6,
    silence_floor_fraction_of_healthy: float = 0.15,
    hypersynchrony_z_max: float = 4.0,
    weights: tuple[float, float, float, float] = (0.35, 0.35, 0.30, 0.85),
) -> dict[str, Any]:
    """Execute the full Sham/SNI + Ketamine/Candidate rescue & Vehicle-DiD workflow."""
    bundle = (
        bundle_or_derivatives
        if isinstance(bundle_or_derivatives, CanonicalMEABundle)
        else load_canonical_bundle(bundle_or_derivatives, verify_hashes=True)
    )
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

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

    unit_parts: list[pd.DataFrame] = []
    net_parts: list[pd.DataFrame] = []
    stationarity_rows: list[dict[str, Any]] = []
    viability_rows: list[dict[str, Any]] = []

    for rec_id in bundle.recording_ids:
        dur_s = bundle.recording_duration_s(rec_id)
        bad = bundle.bad_intervals(rec_id)
        pulses = bundle.pulses(rec_id)
        qc = bundle.channel_qc(rec_id)
        good_ch = tuple(qc.loc[qc["is_good"], "channel_id"].astype(str))
        clock = ExposureClock(
            rec_id,
            dur_s,
            bad_intervals=bad,
            pulses=pulses,
            retained_channel_ids=good_ch,
        )
        trains = bundle.unit_spike_trains(rec_id, quality_tiers=quality_tiers)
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
        net_trains = {uid: sp for uid, sp in trains.items() if str(uid) not in dup_excl_ids}
        rec_ev = bundle.events.loc[bundle.events["recording_id"].astype(str) == str(rec_id)].copy()
        if "phase" not in rec_ev.columns:
            rec_ev["phase"] = rec_ev["condition"]

        unit_ch_map = bundle.unit_channel_map(rec_id) or None
        stationarity_rows.append(anchor.audit_stationarity(clock, trains))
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
            )
        )

        rec_base_phases = sorted(
            set(
                anchor.baseline_events.loc[
                    anchor.baseline_events["recording_id"].astype(str) == str(rec_id), "phase"
                ].astype(str)
            )
        )
        net_summary = _compute_recording_network_metrics(
            rec_id,
            net_trains,
            rec_ev,
            clock.excluded_intervals,
            baseline_phases=rec_base_phases,
        )
        net_parts.append(net_summary)

    unit_df = pd.concat(unit_parts, ignore_index=True)

    # Audit per-recording post_treatment event matching directly from bundle.events so
    # reviewed 0-SUA slices still pass stage auditing and missing/multi-dose hits never merge silently.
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
                f"multiple post_treatment events per recording (would conflate doses; pass --post-phase): {multi_post_recs}"
            )
        raise ValueError("Post-treatment phase selection failed per-recording audit: " + "; ".join(detail_parts))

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
    net_df = pd.concat(net_parts, ignore_index=True)
    stationarity_df = pd.DataFrame(stationarity_rows)
    viability_df = pd.DataFrame(viability_rows)

    _write_pair(out, "unit_event_features", unit_norm)
    _write_pair(out, "recording_network_metrics", net_df)
    _write_pair(out, "baseline_stationarity_audit", stationarity_df)
    _write_pair(out, "terminal_viability_audit", viability_df)

    rec_meta = bundle.recordings.copy()
    if arm_column not in rec_meta.columns:
        rec_meta[arm_column] = vehicle_arm

    engine = SubjectInferenceEngine(
        rec_meta,
        inference_unit="auto",
        minimum_n_for_test=minimum_n_for_test,
    )
    subject_sua = engine.aggregate_to_inference_units(
        unit_norm,
        label_column="stage_label",
        passthrough_recording_cols=(arm_column,),
    )

    # Aggregate recording-level network synchrony onto the exact same stage_label & inference_unit_id
    stage_Lookup = ev_stage_audit[["recording_id", "event_id", "stage_label"]].drop_duplicates()
    net_staged = net_df.merge(stage_Lookup, on=["recording_id", "event_id"], how="left")
    subject_net = engine.aggregate_to_inference_units(
        net_staged,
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
    subject_df = subject_sua.merge(
        subject_net[[*merge_keys, *net_cols]],
        on=merge_keys,
        how="left",
    )
    _write_pair(out, "subject_stage_features", subject_df)

    # 1. Time-matched Vehicle Difference-in-Differences within disease_group across all candidate/reference arms
    disease_subjects = subject_df.loc[subject_df["group"].astype(str) == str(disease_group)].copy()
    did_parts: list[pd.DataFrame] = []
    if not disease_subjects.empty and arm_column in disease_subjects.columns:
        arms_present = sorted(set(disease_subjects[arm_column].astype(str)) - {str(vehicle_arm)})
        did_endpoints = [
            c
            for c in (
                "firing_rate_hz",
                "firing_rate_hz_log2fc_vs_baseline",
                "burst_rate_per_min",
                "active_entity_fraction",
                "network_bursts_per_min",
            )
            if c in disease_subjects.columns
        ]
        for cand_arm in arms_present:
            did_res = engine.difference_in_differences(
                disease_subjects,
                pre_label="baseline",
                post_label="post_treatment",
                arm_column=arm_column,
                vehicle_arm=vehicle_arm,
                treatment_arm=cand_arm,
                endpoints=did_endpoints,
            )
            did_parts.append(did_res)
    did_df = pd.concat(did_parts, ignore_index=True) if did_parts else pd.DataFrame()
    if not did_df.empty:
        # Re-apply BH-FDR across the full concatenated multi-arm screening family
        if "p_value" in did_df.columns:
            did_df["fdr_q_value"] = bh_adjust(pd.to_numeric(did_df["p_value"], errors="coerce"))
        _write_pair(out, "vehicle_did_contrasts", did_df)

    # 2. Multi-dimensional Sham/SNI Disease Axis + Ketamine Rescue + Toxicity Penalty
    # Select trajectory features strictly from baseline rows of the healthy/disease training groups
    # (zero post-treatment leakage; allow >=70% baseline coverage with baseline-only median imputation
    # so a single sparse 1-SUA slice with NaN network_bursts/STTC does not drop network features).
    base_train_rows = subject_df.loc[
        (subject_df["analysis_label"] == "baseline")
        & subject_df["group"].astype(str).isin([str(healthy_group), str(disease_group)])
    ]
    if base_train_rows.empty:
        base_train_rows = subject_df.loc[subject_df["analysis_label"] == "baseline"]
    candidate_features: list[str] = []
    for c in (
        "firing_rate_hz",
        "burst_rate_per_min",
        "active_entity_fraction",
        "network_bursts_per_min",
        "mean_sttc",
    ):
        if c not in subject_df.columns or base_train_rows.empty:
            continue
        cov = float(base_train_rows[c].notna().mean())
        if cov < 0.70:
            continue
        h_ok = int(base_train_rows.loc[base_train_rows["group"].astype(str) == str(healthy_group), c].notna().sum())
        d_ok = int(base_train_rows.loc[base_train_rows["group"].astype(str) == str(disease_group), c].notna().sum())
        has_both_groups = (
            (base_train_rows["group"].astype(str) == str(healthy_group)).any()
            and (base_train_rows["group"].astype(str) == str(disease_group)).any()
        )
        if has_both_groups and (h_ok < 2 or d_ok < 2):
            continue
        if int(base_train_rows[c].notna().sum()) < 2:
            continue
        candidate_features.append(c)

    subject_df_for_rescue = subject_df.copy()
    imputed_feature_counts: dict[str, int] = {}
    base_row_mask = subject_df_for_rescue["analysis_label"].astype(str) == "baseline"
    for c in candidate_features:
        # Impute sparse NaNs strictly on baseline rows (zero post-treatment leakage AND
        # preserves post-treatment missingness so score_drug_rescue_trajectories records
        # n_post_features_missing on silenced/toxic arms).
        missing_base = base_row_mask & subject_df_for_rescue[c].isna()
        if missing_base.any():
            base_med = float(pd.to_numeric(base_train_rows[c], errors="coerce").median())
            if np.isfinite(base_med):
                subject_df_for_rescue.loc[missing_base, c] = base_med
                imputed_feature_counts[c] = int(missing_base.sum())

    sync_col = "mean_sttc" if "mean_sttc" in subject_df.columns else None
    scores_df, model_info = engine.score_drug_rescue_trajectories(
        subject_df_for_rescue,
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
    model_info["baseline_median_imputed_cells"] = imputed_feature_counts
    _write_pair(out, "subject_rescue_scores", scores_df)

    # 3. Compound/Arm-level ranking summary with deterministic 2,000-draw subject-bootstrap 95% CIs
    boot_rng = np.random.default_rng(20260715)
    ranking_rows: list[dict[str, Any]] = []
    for (grp_name, arm_name), grp_sub in scores_df.groupby(["group", arm_column], sort=True, observed=True):
        silenced_n = int(grp_sub["abnormal_flags"].astype(str).str.contains("severe_activity_silencing").sum())
        hypersync_n = int(grp_sub["abnormal_flags"].astype(str).str.contains("pathological_hypersynchrony").sum())
        raw_vals = pd.to_numeric(grp_sub["rescue_score_raw"], errors="coerce").dropna().to_numpy(float)
        if len(raw_vals) >= 2:
            boot_idx = boot_rng.integers(0, len(raw_vals), size=(2000, len(raw_vals)))
            boot_meds = np.median(raw_vals[boot_idx], axis=1)
            ci95_low = float(np.percentile(boot_meds, 2.5))
            ci95_high = float(np.percentile(boot_meds, 97.5))
        else:
            ci95_low = float("nan")
            ci95_high = float("nan")
        ranking_rows.append(
            {
                "group": str(grp_name),
                arm_column: str(arm_name),
                "inference_unit_type": engine.inference_unit_type,
                "n_subjects": len(grp_sub),
                "median_rescue_score_raw": float(grp_sub["rescue_score_raw"].median()),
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
                "median_R_disease": float(grp_sub["R_disease"].median()),
                "median_R_distance": float(grp_sub["R_distance"].median()),
                "median_R_ket_cosine": float(grp_sub["R_ket_cosine"].median()),
                "median_P_abnormal": float(grp_sub["P_abnormal"].median()),
                "n_silenced_subjects": silenced_n,
                "n_hypersynchronous_subjects": hypersync_n,
                "claim_boundary": "exploratory_assay_ranking;requires_external_validation_and_viability",
            }
        )
    ranking_df = (
        pd.DataFrame(ranking_rows)
        .sort_values(["group", "median_rescue_score_raw"], ascending=[True, False])
        .reset_index(drop=True)
    )
    _write_pair(out, "compound_rescue_ranking", ranking_df)

    (out / "disease_rescue_model_audit.json").write_text(
        json.dumps(model_info, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    figures = _render_rescue_figure(out, scores_df, arm_column=arm_column)

    config_snapshot = {
        "playbook": "sni_ketamine_rescue_screen",
        "healthy_group": healthy_group,
        "disease_group": disease_group,
        "arm_column": arm_column,
        "vehicle_arm": vehicle_arm,
        "reference_rescue_arm": reference_rescue_arm,
        "quality_tiers": list(quality_tiers),
        "minimum_n_for_test": minimum_n_for_test,
        "silence_floor_fraction_of_healthy": silence_floor_fraction_of_healthy,
        "hypersynchrony_z_max": hypersynchrony_z_max,
        "weights": list(weights),
    }
    write_run_manifest(
        out / "run_manifest.json",
        command="playbook:sni-ketamine-rescue-screen",
        inputs=[bundle_lock_path(bundle.derivatives)],
        config=config_snapshot,
        extra={
            "inference_unit_type": engine.inference_unit_type,
            "n_recordings": len(bundle.recording_ids),
            "n_scored_subjects": len(scores_df),
            "baseline_oof_roc_auc": model_info["baseline_oof_roc_auc"],
            "intervention_rows_in_disease_axis_fit": model_info["intervention_rows_in_disease_axis_fit"],
            "expected_analysis_labels": sorted(set(subject_df["analysis_label"].astype(str))),
            "figures": figures,
        },
    )
    return {
        "playbook": "sni_ketamine_rescue_screen",
        "output_dir": str(out),
        "inference_unit_type": engine.inference_unit_type,
        "n_scored_subjects": len(scores_df),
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
    parser.add_argument("--reference-rescue-arm", default="Ketamine")
    parser.add_argument("--baseline-phase", default=None)
    parser.add_argument("--post-phase", default=None, help="Explicit post-treatment phase name (or comma-separated per-arm phase names)")
    parser.add_argument("--quality-tiers", default="SUA_strict,SUA_lenient")
    parser.add_argument("--minimum-n-for-test", type=int, default=6)
    args = parser.parse_args(argv)
    tiers = tuple(t.strip() for t in str(args.quality_tiers).split(",") if t.strip()) or (
        "SUA_strict",
        "SUA_lenient",
    )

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
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
