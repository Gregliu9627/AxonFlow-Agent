#!/usr/bin/env python3
"""Personalized Playbook 2: Multi-Scale Sliding-Window PK/PD Kinetics & Rundown Detrending.

Tiles declared recording phases into mask-audited sliding windows via
`ExposureClock.build_sliding_windows`, optionally removes slow ex-vivo slice
rundown via `detrend_rundown`, fits wash-in onset time constants (`t50_onset_s`,
mono-exponential `tau_exp_onset_s`), steady-state plateau stability, and washout
recovery per unit and per biological replicate (`SubjectInferenceEngine`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from maxone_mea.downstream import (
    BaselineAnchor,
    CanonicalMEABundle,
    ExposureClock,
    SubjectInferenceEngine,
    bundle_lock_path,
    detrend_rundown,
    load_canonical_bundle,
)
from maxone_mea.provenance import write_run_manifest


def _write_pair(out_dir: Path, stem: str, df: pd.DataFrame) -> None:
    df.to_parquet(out_dir / f"{stem}.parquet", index=False)
    df.to_csv(out_dir / f"{stem}.csv", index=False)


def _is_drug_window(row: pd.Series) -> bool:
    role = str(row.get("role") or "").strip().lower()
    phase = str(row.get("phase") or "").strip().lower()
    if role in {"drug", "treatment", "intervention", "pretreatment_blocker", "blocker"}:
        return True
    return phase.startswith(("drug", "treatment", "ket", "cmpd", "blocker", "dose"))


def _is_washout_window(row: pd.Series) -> bool:
    role = str(row.get("role") or "").strip().lower()
    phase = str(row.get("phase") or "").strip().lower()
    return role in {"washout", "recovery"} or phase.startswith(("washout", "recovery"))


def _fit_mono_exponential_tau(t_rel_s: np.ndarray, y: np.ndarray) -> float:
    """Fit `y(t) = y0 + delta * (1 - exp(-t / tau))` on estimable wash-in points."""
    valid = np.isfinite(t_rel_s) & np.isfinite(y) & (t_rel_s >= 0.0)
    t_v = t_rel_s[valid]
    y_v = y[valid]
    if len(t_v) < 4:
        return float("nan")
    span = float(np.max(t_v) - np.min(t_v))
    if span <= 0:
        return float("nan")

    y0_init = float(y_v[0])
    y_ss_init = float(np.mean(y_v[max(1, (2 * len(y_v)) // 3) :]))
    delta_init = y_ss_init - y0_init
    if abs(delta_init) < 0.05:
        return float("nan")

    def _model(t: np.ndarray, y0: float, delta: float, tau: float) -> np.ndarray:
        return y0 + delta * (1.0 - np.exp(-np.clip(t, 0.0, None) / np.maximum(tau, 1e-3)))

    try:
        popt, _ = curve_fit(
            _model,
            t_v,
            y_v,
            p0=[y0_init, delta_init, max(5.0, 0.25 * span)],
            bounds=(
                [-20.0, -20.0, 1.0],
                [20.0, 20.0, max(30.0, 3.0 * span)],
            ),
            maxfev=2500,
        )
        return float(popt[2])
    except Exception:
        return float("nan")


def _summarize_entity_kinetics(
    grp: pd.DataFrame,
    *,
    effect_col: str,
) -> dict[str, Any]:
    ordered = grp.sort_values("center_s")
    is_base = ordered["pkpd_epoch"] == "baseline"
    is_drug = ordered["pkpd_epoch"] == "drug"
    is_wash = ordered["pkpd_epoch"] == "washout"

    base_sub = ordered.loc[is_base]
    drug_sub = ordered.loc[is_drug]
    wash_sub = ordered.loc[is_wash]

    base_rate = float(base_sub["firing_rate_hz"].mean()) if not base_sub.empty else float("nan")
    if drug_sub.empty:
        return {
            "baseline_mean_rate_hz": base_rate,
            "drug_steady_state_rate_hz": float("nan"),
            "steady_state_effect_log2fc": float("nan"),
            "peak_signed_effect_log2fc": float("nan"),
            "t50_onset_s": float("nan"),
            "tau_exp_onset_s": float("nan"),
            "plateau_iqr_log2fc": float("nan"),
            "washout_recovery_fraction": float("nan"),
        }

    t_onset = float(drug_sub["start_s"].min())
    t_rel = drug_sub["center_s"].to_numpy(float) - t_onset
    eff = pd.to_numeric(drug_sub[effect_col], errors="coerce").to_numpy(float)
    rates_drug = pd.to_numeric(drug_sub["firing_rate_hz"], errors="coerce").to_numpy(float)

    n_drug = len(drug_sub)
    tail_start = max(0, (2 * n_drug) // 3)
    half_start = max(0, n_drug // 2)
    ss_eff = float(np.nanmean(eff[tail_start:])) if np.isfinite(eff[tail_start:]).any() else float("nan")
    ss_rate = (
        float(np.nanmean(rates_drug[tail_start:]))
        if np.isfinite(rates_drug[tail_start:]).any()
        else float("nan")
    )

    finite_idx = np.flatnonzero(np.isfinite(eff))
    if len(finite_idx):
        peak_pos = finite_idx[int(np.argmax(np.abs(eff[finite_idx])))]
        peak_signed = float(eff[peak_pos])
    else:
        peak_signed = float("nan")

    # T50 onset latency: first window reaching >= 50% of steady-state shift in the direction of steady-state
    t50 = float("nan")
    target_shift = ss_eff if np.isfinite(ss_eff) and abs(ss_eff) >= 0.10 else peak_signed
    if np.isfinite(target_shift) and abs(target_shift) >= 0.10:
        half_target = 0.5 * target_shift
        if target_shift > 0:
            crossed = np.flatnonzero(np.isfinite(eff) & (eff >= half_target))
        else:
            crossed = np.flatnonzero(np.isfinite(eff) & (eff <= half_target))
        if len(crossed):
            t50 = float(max(0.0, t_rel[int(crossed[0])]))

    tau_exp = _fit_mono_exponential_tau(t_rel, eff)

    half_vals = eff[half_start:]
    half_vals = half_vals[np.isfinite(half_vals)]
    plateau_iqr = (
        float(np.percentile(half_vals, 75) - np.percentile(half_vals, 25))
        if len(half_vals) >= 2
        else 0.0
    )

    recovery_frac = float("nan")
    if not wash_sub.empty:
        # Always measure washout recovery from an estimand that NEVER used the unit's own
        # late-washout window as a detrending anchor (which would force late washout ~0
        # and manufacture ~100% fake recovery on persistent inhibition!).
        if "firing_rate_hz_vehicle_adjusted_log2fc" in ordered.columns:
            d_veh_adj = pd.to_numeric(
                drug_sub["firing_rate_hz_vehicle_adjusted_log2fc"], errors="coerce"
            ).to_numpy(float)
            w_veh_adj = pd.to_numeric(
                wash_sub["firing_rate_hz_vehicle_adjusted_log2fc"], errors="coerce"
            ).dropna().to_numpy(float)
            ss_veh_adj = (
                float(np.nanmean(d_veh_adj[tail_start:]))
                if np.isfinite(d_veh_adj[tail_start:]).any()
                else float("nan")
            )
            if len(w_veh_adj) and np.isfinite(ss_veh_adj) and abs(ss_veh_adj) >= 0.10:
                late_w = float(np.mean(w_veh_adj[len(w_veh_adj) // 2 :]))
                recovery_frac = float(np.clip(1.0 - (late_w / ss_veh_adj), -1.0, 2.0))
        else:
            w_rates = pd.to_numeric(wash_sub["firing_rate_hz"], errors="coerce").dropna().to_numpy(float)
            if (
                len(w_rates)
                and np.isfinite(base_rate)
                and np.isfinite(ss_rate)
                and abs(base_rate - ss_rate) >= max(0.10, 0.05 * abs(base_rate))
            ):
                late_wash_rate = float(np.mean(w_rates[len(w_rates) // 2 :]))
                recovery_frac = float(
                    np.clip((late_wash_rate - ss_rate) / (base_rate - ss_rate), -1.0, 2.0)
                )

    return {
        "baseline_mean_rate_hz": base_rate,
        "drug_steady_state_rate_hz": ss_rate,
        "steady_state_effect_log2fc": ss_eff,
        "peak_signed_effect_log2fc": peak_signed,
        "t50_onset_s": t50,
        "tau_exp_onset_s": tau_exp,
        "plateau_iqr_log2fc": plateau_iqr,
        "washout_recovery_fraction": recovery_frac,
    }


def _render_pkpd_figure(
    out_dir: Path,
    subject_timecourse: pd.DataFrame,
    *,
    effect_col: str,
) -> list[str]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    stem = "pkpd_sliding_timecourse"
    if subject_timecourse.empty or effect_col not in subject_timecourse.columns:
        return saved

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=200)
        palette = ["#1d4ed8", "#dc2626", "#059669", "#d97706", "#7c3aed"]
        groups = list(dict.fromkeys(subject_timecourse["group"].astype(str)))

        for g_idx, g_name in enumerate(groups):
            color = palette[g_idx % len(palette)]
            sub = subject_timecourse.loc[subject_timecourse["group"].astype(str) == g_name].sort_values(
                "time_from_drug_onset_min"
            )
            for _, u_grp in sub.groupby("inference_unit_id", sort=False):
                ax.plot(
                    u_grp["time_from_drug_onset_min"].to_numpy(float),
                    u_grp[effect_col].to_numpy(float),
                    color=color,
                    alpha=0.24,
                    linewidth=1.0,
                )
            def _safe_q(s: pd.Series, q: float) -> float:
                vals = pd.to_numeric(s, errors="coerce").dropna().to_numpy(float)
                return float(np.percentile(vals, q)) if len(vals) else float("nan")

            grouped = (
                sub.groupby("bin_rank", observed=True)
                .agg(
                    t_min=("time_from_drug_onset_min", "median"),
                    med=(effect_col, lambda s: _safe_q(s, 50)),
                    q25=(effect_col, lambda s: _safe_q(s, 25)),
                    q75=(effect_col, lambda s: _safe_q(s, 75)),
                )
                .dropna()
                .sort_values("t_min")
            )
            if not grouped.empty:
                ax.plot(
                    grouped["t_min"].to_numpy(float),
                    grouped["med"].to_numpy(float),
                    color=color,
                    linewidth=2.4,
                    label=f"{g_name} (median ± IQR)",
                )
                ax.fill_between(
                    grouped["t_min"].to_numpy(float),
                    grouped["q25"].to_numpy(float),
                    grouped["q75"].to_numpy(float),
                    color=color,
                    alpha=0.14,
                )
        ax.axvline(0.0, color="#0f172a", linestyle="--", linewidth=1.2, label="Drug Onset")
        ax.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
        ax.set_xlabel("Time from Drug Onset (min)")
        ax.set_ylabel("Firing Rate Shift (log2FC vs Baseline)")
        ax.set_title("Multi-Scale Sliding PK/PD Trajectory", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        for ext in ("svg", "png"):
            p = fig_dir / f"{stem}.{ext}"
            fig.savefig(p)
            saved.append(str(p))
        plt.close(fig)
        return saved
    except Exception:
        svg_path = fig_dir / f"{stem}.svg"
        svg_path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="140">'
            '<rect width="100%" height="100%" fill="#f8fafc"/>'
            '<text x="20" y="60" font-family="sans-serif" font-size="14" fill="#0f172a">'
            "Sliding-Window PK/PD Timecourse</text></svg>\n",
            encoding="utf-8",
        )
        return [str(svg_path)]


def run_sliding_window_pkpd(
    bundle_or_derivatives: CanonicalMEABundle | str | Path,
    output_dir: str | Path,
    *,
    window_s: float = 30.0,
    step_s: float | None = None,
    min_valid_fraction: float = 0.5,
    detrend_method: str = "none",
    vehicle_arm: str = "Vehicle",
    quality_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient"),
    minimum_n_for_test: int = 6,
) -> dict[str, Any]:
    """Run mask-exact sliding-window PK/PD kinetics and subject-level inference."""
    bundle = (
        bundle_or_derivatives
        if isinstance(bundle_or_derivatives, CanonicalMEABundle)
        else load_canonical_bundle(bundle_or_derivatives, verify_hashes=True)
    )
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    eff_step_s = float(window_s if step_s is None else step_s)

    event_anchor = BaselineAnchor.from_events(bundle.events)
    base_parent_keys = set(
        zip(
            event_anchor.baseline_events["recording_id"].astype(str),
            event_anchor.baseline_events["event_id"].astype(str),
        )
    )

    sliding_parts: list[pd.DataFrame] = []
    sliding_base_rows: list[pd.DataFrame] = []
    declared_windows_by_recording: dict[str, list[str]] = {}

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
        rec_ev = (
            bundle.events.loc[bundle.events["recording_id"].astype(str) == str(rec_id)]
            .sort_values("start_s")
            .copy()
        )
        if "phase" not in rec_ev.columns:
            rec_ev["phase"] = rec_ev["condition"]
        if "role" not in rec_ev.columns:
            rec_ev["role"] = ""

        win_tables: list[pd.DataFrame] = []
        drug_onset_s: float | None = None
        epoch_anchor_s: dict[str, float] = {}
        for ev_row in rec_ev.itertuples(index=False):
            ev_id = str(ev_row.event_id)
            phase_str = str(ev_row.phase)
            role_str = str(ev_row.role)
            cond_str = str(ev_row.condition)
            if (rec_id, ev_id) in base_parent_keys:
                ep_label = "baseline"
            elif _is_washout_window(pd.Series({"role": role_str, "phase": phase_str})):
                ep_label = "washout"
            elif _is_drug_window(pd.Series({"role": role_str, "phase": phase_str})):
                ep_label = "drug"
                if drug_onset_s is None:
                    drug_onset_s = float(ev_row.start_s)
            else:
                ep_label = "other"
            # Anchor each epoch on its declared protocol start_s BEFORE bad-interval window filtering,
            # so a recording gap at the start or middle of a phase never shifts later window indices.
            epoch_anchor_s.setdefault(ep_label, float(ev_row.start_s))

            sub_wins = clock.build_sliding_windows(
                float(ev_row.start_s),
                float(ev_row.stop_s),
                float(window_s),
                step_s=eff_step_s,
                min_valid_fraction=min_valid_fraction,
                phase=phase_str,
                role=role_str or ("baseline" if ep_label == "baseline" else "custom"),
                prefix=f"{ev_id}_w",
                # Tile baseline BACKWARD from drug onset so unequal baseline lengths (90/100/105/120s)
                # share identical full windows [-90,-60), [-60,-30), [-30,0) with any partial remainder
                # isolated at the leading edge instead of colliding via rounding.
                anchor="end" if ep_label == "baseline" else "start",
            )
            if sub_wins.empty:
                continue
            sub_wins["event_id"] = sub_wins["window_id"]
            sub_wins["parent_event_id"] = ev_id
            sub_wins["condition"] = cond_str
            sub_wins["pkpd_epoch"] = ep_label
            if ep_label == "baseline":
                sliding_base_rows.append(sub_wins.copy())
            win_tables.append(sub_wins)

        all_wins = pd.concat(win_tables, ignore_index=True)
        all_wins = all_wins.sort_values("start_s").reset_index(drop=True)
        if drug_onset_s is None:
            _, b_stop = event_anchor.bounds_for(rec_id)
            drug_onset_s = float(b_stop)
        all_wins["drug_onset_s"] = float(drug_onset_s)
        all_wins["recording_bin_index"] = np.arange(1, len(all_wins) + 1, dtype=int)

        # Stage-anchored, zero-rounding alignment coordinates:
        # - baseline windows are tiled backward from `drug_onset_s`: full on-grid windows get exact
        #   negative integer indices (-1, -2, -3, ...); any partial remainder `< window_s` or off-grid
        #   span gets a strictly unique span-encoded bin_rank and `epoch_bin_index = NaN` so distinct
        #   windows can NEVER collide or merge during aggregation or Vehicle detrending.
        # - drug / washout / other windows are tiled forward from each epoch's declared start (0, +1, +2, ...),
        #   likewise isolating any trailing partial remainder with a unique span-encoded bin_rank.
        ep_indices: list[float] = []
        ep_offsets: list[float] = []
        ep_rel_starts: list[float] = []
        ep_rel_stops: list[float] = []
        aligned_bins: list[str] = []
        for w_row in all_wins.itertuples(index=False):
            ep = str(w_row.pkpd_epoch)
            decl_dur = float(w_row.declared_duration_s)
            is_partial = bool(getattr(w_row, "is_partial_window", decl_dur < float(window_s) - 1e-6))
            if ep == "baseline":
                anchor_t = float(drug_onset_s)
                rel_start = float(w_row.start_s) - anchor_t
                rel_stop = float(w_row.stop_s) - anchor_t
                offset_s = float(w_row.center_s) - anchor_t
                grid_pos = rel_stop / float(eff_step_s)
                grid_int = int(round(grid_pos))
                on_grid = (not is_partial) and abs(grid_pos - grid_int) <= 1e-6
                if on_grid:
                    idx = grid_int - 1
                    ep_indices.append(float(idx))
                    aligned_bins.append(f"{ep}:{idx:+04d}")
                else:
                    ep_indices.append(float("nan"))
                    tag = "partial" if is_partial else "span"
                    aligned_bins.append(f"{ep}:{tag}[{rel_start:+.2f},{rel_stop:+.2f}]s")
            else:
                anchor_t = float(epoch_anchor_s.get(ep, float(drug_onset_s)))
                rel_start = float(w_row.start_s) - anchor_t
                rel_stop = float(w_row.stop_s) - anchor_t
                offset_s = float(w_row.center_s) - anchor_t
                grid_pos = rel_start / float(eff_step_s)
                grid_int = int(round(grid_pos))
                on_grid = (not is_partial) and abs(grid_pos - grid_int) <= 1e-6
                if on_grid:
                    idx = grid_int
                    ep_indices.append(float(idx))
                    aligned_bins.append(f"{ep}:{idx:+04d}")
                else:
                    ep_indices.append(float("nan"))
                    tag = "partial" if is_partial else "span"
                    aligned_bins.append(f"{ep}:{tag}[{rel_start:+.2f},{rel_stop:+.2f}]s")
            ep_offsets.append(offset_s)
            ep_rel_starts.append(rel_start)
            ep_rel_stops.append(rel_stop)
        all_wins["epoch_bin_index"] = ep_indices
        all_wins["epoch_time_offset_s"] = ep_offsets
        all_wins["epoch_rel_start_s"] = ep_rel_starts
        all_wins["epoch_rel_stop_s"] = ep_rel_stops
        all_wins["bin_rank"] = aligned_bins
        if all_wins["bin_rank"].duplicated().any():
            dups = sorted(all_wins.loc[all_wins["bin_rank"].duplicated(), "bin_rank"].unique().tolist())
            raise ValueError(f"Duplicate stage-aligned bin_rank(s) generated for recording {rec_id!r}: {dups}")
        declared_windows_by_recording[str(rec_id)] = all_wins["event_id"].astype(str).tolist()

        measured = clock.measure_spike_trains(
            trains,
            all_wins,
            entity_column="unit_id",
            window_id_column="event_id",
        )
        win_meta = all_wins[
            [
                "event_id",
                "parent_event_id",
                "pkpd_epoch",
                "bin_rank",
                "recording_bin_index",
                "epoch_bin_index",
                "epoch_time_offset_s",
                "epoch_rel_start_s",
                "epoch_rel_stop_s",
                "is_partial_window",
                "center_s",
                "drug_onset_s",
            ]
        ]
        measured = measured.merge(win_meta, on="event_id", how="left")
        measured["time_from_drug_onset_s"] = measured["center_s"] - measured["drug_onset_s"]
        measured["time_from_drug_onset_min"] = measured["time_from_drug_onset_s"] / 60.0
        sliding_parts.append(measured)

    sliding_df = pd.concat(sliding_parts, ignore_index=True)
    sliding_anchor = BaselineAnchor(baseline_events=pd.concat(sliding_base_rows, ignore_index=True))
    sliding_norm = sliding_anchor.normalize_features(
        sliding_df,
        value_columns=("firing_rate_hz", "burst_rate_per_min"),
        entity_column="unit_id",
        window_id_column="event_id",
    )

    has_washout = bool((sliding_norm["pkpd_epoch"] == "washout").any())
    has_vehicle_cohort = bool(
        "treatment_arm" in bundle.recordings.columns
        and (bundle.recordings["treatment_arm"].astype(str) == str(vehicle_arm)).any()
        and (bundle.recordings["treatment_arm"].astype(str) != str(vehicle_arm)).any()
    )
    applied_detrend = "none"
    if detrend_method == "auto":
        # Never auto-enable baseline_washout_* self-anchoring without an independent Vehicle cohort
        applied_detrend = "vehicle_cohort_curve" if has_vehicle_cohort else "none"
    elif detrend_method in {"baseline_washout_linear", "baseline_washout_loglinear", "vehicle_cohort_curve"}:
        applied_detrend = detrend_method
    elif detrend_method != "none":
        raise ValueError(f"Unsupported detrend_method={detrend_method!r}")

    if applied_detrend in {"baseline_washout_linear", "baseline_washout_loglinear"}:
        if not has_washout:
            raise ValueError(f"detrend_method={applied_detrend!r} requires washout/recovery windows")
        wash_ids = sliding_norm.loc[sliding_norm["pkpd_epoch"] == "washout", "event_id"].unique().tolist()
        sliding_norm = detrend_rundown(
            sliding_norm,
            sliding_anchor,
            value_column="firing_rate_hz",
            entity_columns=("recording_id", "unit_id"),
            method=applied_detrend,
            washout_event_ids=wash_ids,
        )
        effect_col = "firing_rate_hz_detrended_log2fc"
    elif applied_detrend == "vehicle_cohort_curve":
        veh_recs = set(
            bundle.recordings.loc[
                bundle.recordings["treatment_arm"].astype(str) == str(vehicle_arm), "recording_id"
            ].astype(str)
        )
        if not veh_recs:
            raise ValueError(f"No recordings found in treatment_arm={vehicle_arm!r} for vehicle_cohort_curve detrending")
        veh_ref = sliding_norm.loc[sliding_norm["recording_id"].astype(str).isin(veh_recs)].copy()
        sliding_norm = detrend_rundown(
            sliding_norm,
            sliding_anchor,
            value_column="firing_rate_hz",
            entity_columns=("recording_id", "unit_id"),
            method="vehicle_cohort_curve",
            vehicle_reference_table=veh_ref,
            stage_column="pkpd_epoch",
            time_key_column="bin_rank",
        )
        effect_col = "firing_rate_hz_vehicle_adjusted_log2fc"
    else:
        effect_col = "firing_rate_hz_log2fc_vs_baseline"

    vehicle_alignment_audit: dict[str, Any] = {
        "vehicle_alignment_basis": (
            "pkpd_epoch+bin_rank+verified_relative_span (baseline backward-tiled from drug_onset_s; "
            "drug/washout forward-tiled from epoch_start_s; partial remainders isolated)"
            if applied_detrend == "vehicle_cohort_curve"
            else "not_applicable"
        ),
        "n_vehicle_matched_rows": 0,
        "n_vehicle_unmatched_rows": 0,
        "unmatched_aligned_bins": [],
    }
    if "vehicle_match_status" in sliding_norm.columns:
        st_s = sliding_norm["vehicle_match_status"].astype(str)
        vehicle_alignment_audit["n_vehicle_matched_rows"] = int((st_s == "matched").sum())
        unmatched_mask = st_s.isin({"unmatched_no_vehicle_window_in_stage", "unmatched_window_span_mismatch"})
        vehicle_alignment_audit["n_vehicle_unmatched_rows"] = int(unmatched_mask.sum())
        vehicle_alignment_audit["unmatched_aligned_bins"] = sorted(
            sliding_norm.loc[unmatched_mask, "bin_rank"].astype(str).unique().tolist()
        )

    _write_pair(out, "unit_sliding_pkpd_timecourse", sliding_norm)

    # Summarize per-unit PK/PD kinetic parameters (descriptive table, zero p-values!)
    unit_kin_rows: list[dict[str, Any]] = []
    for (rec_id, uid), grp in sliding_norm.groupby(["recording_id", "unit_id"], sort=False, observed=True):
        kin = _summarize_entity_kinetics(grp, effect_col=effect_col)
        if "vehicle_match_status" in grp.columns:
            kin["n_unmatched_vehicle_windows"] = int(
                (grp["vehicle_match_status"].astype(str) == "unmatched_no_vehicle_window_in_stage").sum()
            )
        unit_kin_rows.append({"recording_id": str(rec_id), "unit_id": str(uid), **kin})
    unit_kin_df = pd.DataFrame(unit_kin_rows)
    _write_pair(out, "unit_pkpd_kinetics", unit_kin_df)

    # Aggregate sliding timecourse & epoch summaries to biological replicate (`inference_unit_id`)
    engine = SubjectInferenceEngine(
        bundle.recordings,
        inference_unit="auto",
        minimum_n_for_test=minimum_n_for_test,
    )
    subject_timecourse = engine.aggregate_to_inference_units(
        sliding_norm,
        label_column="bin_rank",
    )
    subject_timecourse = subject_timecourse.rename(columns={"analysis_label": "bin_rank"})
    # Attach explicit stage label and per-bin vehicle match status onto subject timecourse
    bin_epoch_map = (
        sliding_norm.drop_duplicates("bin_rank").set_index("bin_rank")["pkpd_epoch"].to_dict()
    )
    subject_timecourse["pkpd_epoch"] = subject_timecourse["bin_rank"].map(bin_epoch_map)
    if "vehicle_match_status" in sliding_norm.columns:
        rec_to_unit = dict(
            zip(
                bundle.recordings["recording_id"].astype(str),
                bundle.recordings[engine.unit_source_column].astype(str).str.strip(),
            )
        )
        status_work = sliding_norm[["recording_id", "bin_rank", "vehicle_match_status"]].copy()
        status_work["inference_unit_id"] = status_work["recording_id"].astype(str).map(rec_to_unit)

        def _summarize_bin_status(vals: pd.Series) -> str:
            uniq = set(vals.astype(str))
            if uniq == {"matched"}:
                return "matched"
            if "unmatched_window_span_mismatch" in uniq and "matched" not in uniq:
                return "unmatched_window_span_mismatch"
            if "unmatched_no_vehicle_window_in_stage" in uniq and "matched" not in uniq:
                return "unmatched_no_vehicle_window_in_stage"
            if "matched" in uniq:
                return "partial_match"
            return sorted(uniq)[0] if uniq else "unknown"

        subj_status = (
            status_work.groupby(["inference_unit_id", "bin_rank"], observed=True)["vehicle_match_status"]
            .agg(_summarize_bin_status)
            .reset_index()
        )
        subject_timecourse = subject_timecourse.merge(
            subj_status, on=["inference_unit_id", "bin_rank"], how="left"
        )
    subject_timecourse = subject_timecourse.sort_values(
        ["group", "inference_unit_id", "time_from_drug_onset_min"]
    )
    _write_pair(out, "subject_sliding_pkpd_timecourse", subject_timecourse)

    unit_kin_labeled = unit_kin_df.assign(kinetics_scope="washin_pkpd")
    subject_kinetics = engine.aggregate_to_inference_units(
        unit_kin_labeled,
        label_column="kinetics_scope",
    )
    _write_pair(out, "subject_pkpd_kinetics", subject_kinetics)

    # Subject-level epoch contrasts: baseline vs steady-state drug (late half of drug windows) & late washout
    epoch_work = sliding_norm.copy()
    epoch_labels: list[str] = []
    for _, grp in epoch_work.groupby(["recording_id", "unit_id"], sort=False, observed=True):
        pass
    # Assign steady-state label to the second half of drug windows in each recording
    epoch_work["contrast_epoch"] = epoch_work["pkpd_epoch"]
    for rec_id, r_grp in epoch_work.groupby("recording_id", sort=False, observed=True):
        d_sub = r_grp.loc[r_grp["pkpd_epoch"] == "drug"]
        if not d_sub.empty:
            mid_t = 0.5 * (float(d_sub["center_s"].min()) + float(d_sub["center_s"].max()))
            late_mask = (epoch_work["recording_id"] == rec_id) & (epoch_work["pkpd_epoch"] == "drug") & (
                epoch_work["center_s"] >= mid_t - 1e-9
            )
            early_mask = (epoch_work["recording_id"] == rec_id) & (epoch_work["pkpd_epoch"] == "drug") & (
                epoch_work["center_s"] < mid_t - 1e-9
            )
            epoch_work.loc[late_mask, "contrast_epoch"] = "drug_steady_state"
            epoch_work.loc[early_mask, "contrast_epoch"] = "drug_onset"

    subject_epochs = engine.aggregate_to_inference_units(
        epoch_work,
        label_column="contrast_epoch",
    )
    _write_pair(out, "subject_epoch_summary", subject_epochs)

    contrasts: list[tuple[str, str]] = []
    present_epochs = set(subject_epochs["analysis_label"].astype(str))
    if {"baseline", "drug_steady_state"} <= present_epochs:
        contrasts.append(("baseline", "drug_steady_state"))
    if {"baseline", "washout"} <= present_epochs:
        contrasts.append(("baseline", "washout"))
    contrast_df = (
        engine.paired_contrasts(
            subject_epochs,
            contrasts=contrasts,
            endpoints=[
                c
                for c in ("firing_rate_hz", effect_col, "burst_rate_per_min", "active_entity_fraction")
                if c in subject_epochs.columns
            ],
        )
        if contrasts
        else pd.DataFrame()
    )
    if not contrast_df.empty:
        _write_pair(out, "subject_pkpd_contrasts", contrast_df)

    figures = _render_pkpd_figure(out, subject_timecourse, effect_col=effect_col)
    config_snapshot = {
        "playbook": "sliding_window_pkpd",
        "window_s": float(window_s),
        "step_s": eff_step_s,
        "min_valid_fraction": float(min_valid_fraction),
        "detrend_method_requested": detrend_method,
        "detrend_method_applied": applied_detrend,
        "quality_tiers": list(quality_tiers),
        "minimum_n_for_test": minimum_n_for_test,
    }
    write_run_manifest(
        out / "run_manifest.json",
        command="playbook:sliding-window-pkpd",
        inputs=[bundle_lock_path(bundle.derivatives)],
        config=config_snapshot,
        extra={
            "inference_unit_type": engine.inference_unit_type,
            "n_recordings": len(bundle.recording_ids),
            "detrend_method_applied": applied_detrend,
            "effect_column": effect_col,
            "declared_windows_by_recording": declared_windows_by_recording,
            "expected_analysis_labels": sorted(set(subject_epochs["analysis_label"].astype(str))),
            **vehicle_alignment_audit,
            "figures": figures,
        },
    )
    return {
        "playbook": "sliding_window_pkpd",
        "output_dir": str(out),
        "inference_unit_type": engine.inference_unit_type,
        "detrend_method_applied": applied_detrend,
        "n_sliding_rows": int(len(sliding_norm)),
        **vehicle_alignment_audit,
        "figures": figures,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run multi-scale sliding-window PK/PD kinetics and rundown detrending on a locked Canonical MEA Bundle."
    )
    parser.add_argument("--derivatives", required=True, help="Path to locked project derivatives/ directory")
    parser.add_argument("--output-dir", required=True, help="Output directory for PK/PD tables and figures")
    parser.add_argument("--window-s", type=float, default=30.0)
    parser.add_argument("--step-s", type=float, default=None)
    parser.add_argument("--min-valid-fraction", type=float, default=0.5)
    parser.add_argument(
        "--detrend-method",
        default="none",
        choices=("none", "auto", "vehicle_cohort_curve", "baseline_washout_linear", "baseline_washout_loglinear"),
    )
    parser.add_argument("--minimum-n-for-test", type=int, default=6)
    args = parser.parse_args(argv)

    summary = run_sliding_window_pkpd(
        args.derivatives,
        args.output_dir,
        window_s=args.window_s,
        step_s=args.step_s,
        min_valid_fraction=args.min_valid_fraction,
        detrend_method=args.detrend_method,
        minimum_n_for_test=args.minimum_n_for_test,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
