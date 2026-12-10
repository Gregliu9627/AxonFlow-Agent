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
    bundle_lock_path,
    detrend_rundown,
    load_canonical_bundle,
)
from maxone_mea.provenance import write_run_manifest
from scipy.optimize import curve_fit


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
    """Fit anchored wash-in `y(t) = A * (1 - exp(-t / tau))` with R^2, sign, and boundary checks."""
    valid = np.isfinite(t_rel_s) & np.isfinite(y) & (t_rel_s >= 0.0)
    t_v = t_rel_s[valid]
    y_v = y[valid]
    if len(t_v) < 4:
        return float("nan")
    span = float(np.max(t_v) - np.min(t_v))
    if span <= 0:
        return float("nan")

    y_ss_init = float(np.mean(y_v[max(1, (2 * len(y_v)) // 3) :]))
    if abs(y_ss_init) < 0.05:
        return float("nan")

    tau_min = 1.0
    tau_max = max(30.0, 3.0 * span)

    def _model(t: np.ndarray, amplitude: float, tau: float) -> np.ndarray:
        return amplitude * (1.0 - np.exp(-np.clip(t, 0.0, None) / np.maximum(tau, 1e-3)))

    try:
        popt, _ = curve_fit(
            _model,
            t_v,
            y_v,
            p0=[y_ss_init, max(5.0, 0.25 * span)],
            bounds=([-20.0, tau_min], [20.0, tau_max]),
            maxfev=2500,
        )
        amp_hat, tau_hat = float(popt[0]), float(popt[1])
        if not (np.isfinite(amp_hat) and np.isfinite(tau_hat)):
            return float("nan")
        if abs(amp_hat) < 0.05 or np.sign(amp_hat) != np.sign(y_ss_init):
            return float("nan")
        if tau_hat <= tau_min * 1.05 or tau_hat >= tau_max * 0.95:
            return float("nan")
        y_pred = _model(t_v, amp_hat, tau_hat)
        ss_tot = float(np.sum((y_v - float(np.mean(y_v))) ** 2))
        ss_res = float(np.sum((y_v - y_pred) ** 2))
        if ss_tot <= 1e-12:
            return float("nan")
        r2 = 1.0 - (ss_res / ss_tot)
        if r2 < 0.50:
            return float("nan")
        return tau_hat
    except (RuntimeError, ValueError, TypeError, FloatingPointError):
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

    if "firing_rate_hz_baseline" in ordered.columns and ordered["firing_rate_hz_baseline"].notna().any():
        base_rate = float(pd.to_numeric(ordered["firing_rate_hz_baseline"], errors="coerce").dropna().iloc[0])
    elif not base_sub.empty:
        b_rates = pd.to_numeric(base_sub["firing_rate_hz"], errors="coerce")
        if "valid_duration_s" in base_sub.columns:
            b_w = pd.to_numeric(base_sub["valid_duration_s"], errors="coerce").fillna(0.0).clip(lower=0.0)
            valid_b = b_rates.notna() & (b_w > 0.0)
            base_rate = (
                float(np.average(b_rates.loc[valid_b].to_numpy(float), weights=b_w.loc[valid_b].to_numpy(float)))
                if valid_b.any()
                else float("nan")
            )
        else:
            base_rate = float(b_rates.mean()) if b_rates.notna().any() else float("nan")
    else:
        base_rate = float("nan")
    if drug_sub.empty:
        return {
            "baseline_mean_rate_hz": base_rate,
            "drug_steady_state_rate_hz": float("nan"),
            "steady_state_effect_log2fc": float("nan"),
            "peak_signed_effect_log2fc": float("nan"),
            "t50_onset_s": float("nan"),
            "tau_exp_onset_s": float("nan"),
            "tau_exp_estimable": False,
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

    # T50 onset latency: requires >=2 estimable drug windows so a single noisy bin cannot fabricate onset kinetics
    t50 = float("nan")
    target_shift = ss_eff if np.isfinite(ss_eff) and abs(ss_eff) >= 0.10 else peak_signed
    if len(finite_idx) >= 2 and np.isfinite(target_shift) and abs(target_shift) >= 0.10:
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
        else float("nan")
    )

    recovery_frac = float("nan")
    if not wash_sub.empty:
        # Slice the temporal second half of washout BEFORE dropping NaN/masked windows so
        # masked late-washout bins never pull early-washout kinetics into steady-state recovery.
        late_wash_df = wash_sub.iloc[len(wash_sub) // 2 :]
        # Always measure washout recovery from an estimand that NEVER used the unit's own
        # late-washout window as a detrending anchor (which would force late washout ~0
        # and manufacture ~100% fake recovery on persistent inhibition!).
        use_veh_adj = False
        if "firing_rate_hz_vehicle_adjusted_log2fc" in ordered.columns:
            unmatched_group = (
                "vehicle_match_status" in ordered.columns
                and ordered["vehicle_match_status"].astype(str).eq("unmatched_no_vehicle_group").all()
            )
            if not unmatched_group:
                d_veh_adj = pd.to_numeric(
                    drug_sub["firing_rate_hz_vehicle_adjusted_log2fc"], errors="coerce"
                ).to_numpy(float)
                late_w_arr = pd.to_numeric(
                    late_wash_df["firing_rate_hz_vehicle_adjusted_log2fc"], errors="coerce"
                ).dropna().to_numpy(float)
                ss_veh_adj = (
                    float(np.nanmean(d_veh_adj[tail_start:]))
                    if np.isfinite(d_veh_adj[tail_start:]).any()
                    else float("nan")
                )
                use_veh_adj = True
                if len(late_w_arr) and np.isfinite(ss_veh_adj):
                    late_w = float(np.mean(late_w_arr))
                    # Evaluate recovery in linear fold-change space (2**log2fc) so 50% firing-rate
                    # recovery yields 0.500 consistently under both raw and flat-Vehicle detrending.
                    ss_fc = float(2.0 ** ss_veh_adj)
                    late_fc = float(2.0 ** late_w)
                    if abs(1.0 - ss_fc) >= 0.07:
                        recovery_frac = float(np.clip((late_fc - ss_fc) / (1.0 - ss_fc), -1.0, 2.0))
        if not use_veh_adj:
            w_rates = pd.to_numeric(late_wash_df["firing_rate_hz"], errors="coerce").dropna().to_numpy(float)
            if (
                len(w_rates)
                and np.isfinite(base_rate)
                and np.isfinite(ss_rate)
                and abs(base_rate - ss_rate) >= max(0.10, 0.05 * abs(base_rate))
            ):
                late_wash_rate = float(np.mean(w_rates))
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
        "tau_exp_estimable": bool(np.isfinite(tau_exp)),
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
        palette = ["#1d4ed8", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0f766e"]
        plot_df = subject_timecourse.copy()
        if (
            "treatment_arm" in plot_df.columns
            and plot_df["treatment_arm"].astype(str).nunique() > 1
            and not (plot_df["treatment_arm"].astype(str) == plot_df["group"].astype(str)).all()
        ):
            plot_df["_plot_stratum"] = (
                plot_df["group"].astype(str) + ":" + plot_df["treatment_arm"].astype(str)
            )
        else:
            plot_df["_plot_stratum"] = plot_df["group"].astype(str)
        groups = list(dict.fromkeys(plot_df["_plot_stratum"].astype(str)))

        for g_idx, g_name in enumerate(groups):
            color = palette[g_idx % len(palette)]
            sub = plot_df.loc[plot_df["_plot_stratum"].astype(str) == g_name].sort_values(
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
    except (ImportError, OSError, RuntimeError, ValueError):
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
    drug_phase: str | None = None,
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
    proto_base_parts: list[pd.DataFrame] = []
    proto_wash_parts: list[pd.DataFrame] = []
    overlapping_windows = eff_step_s < float(window_s) - 1e-9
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
        matched_drug_phases: list[str] = []
        drug_phase_set = (
            {p.strip() for p in str(drug_phase).split(",") if p.strip()}
            if drug_phase is not None
            else None
        )
        for ev_row in rec_ev.itertuples(index=False):
            ev_id = str(ev_row.event_id)
            phase_str = str(ev_row.phase)
            role_str = str(ev_row.role)
            cond_str = str(ev_row.condition)
            if (rec_id, ev_id) in base_parent_keys:
                ep_label = "baseline"
            elif _is_washout_window(pd.Series({"role": role_str, "phase": phase_str})):
                ep_label = "washout"
            elif drug_phase_set is not None:
                if phase_str in drug_phase_set or cond_str in drug_phase_set:
                    ep_label = "drug"
                    matched_drug_phases.append(phase_str)
                    if drug_onset_s is None:
                        drug_onset_s = float(ev_row.start_s)
                else:
                    ep_label = "other"
            elif _is_drug_window(pd.Series({"role": role_str, "phase": phase_str})):
                ep_label = "drug"
                matched_drug_phases.append(phase_str)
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

        distinct_drug_phases = list(dict.fromkeys(matched_drug_phases))
        if drug_phase is not None and not distinct_drug_phases:
            raise ValueError(
                f"Recording {rec_id!r} has 0 events matching requested --drug-phase={drug_phase!r}."
            )
        if len(distinct_drug_phases) > 1:
            raise ValueError(
                f"Recording {rec_id!r} has multiple distinct drug phases {distinct_drug_phases} "
                "(would conflate multi-dose PK/PD kinetics); pass --drug-phase to isolate one dose per recording."
            )

        if not win_tables:
            continue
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
                grid_int = round(grid_pos)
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
                grid_int = round(grid_pos)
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

        unit_ch_map = bundle.unit_channel_map(rec_id) or None
        measured = clock.measure_spike_trains(
            trains,
            all_wins,
            entity_column="unit_id",
            window_id_column="event_id",
            entity_channels=unit_ch_map,
        )
        if overlapping_windows:
            rec_base_ev = event_anchor.baseline_events.loc[
                event_anchor.baseline_events["recording_id"].astype(str) == str(rec_id)
            ]
            if not rec_base_ev.empty:
                proto_base_parts.append(
                    clock.measure_spike_trains(
                        trains,
                        rec_base_ev,
                        entity_column="unit_id",
                        window_id_column="event_id",
                        entity_channels=unit_ch_map,
                    )
                )
            wash_anchor_rows: list[dict[str, Any]] = []
            for ev_w in rec_ev.itertuples(index=False):
                if _is_washout_window(pd.Series({"role": str(ev_w.role), "phase": str(ev_w.phase)})):
                    w_start = float(ev_w.start_s)
                    w_stop = float(ev_w.stop_s)
                    w_mid = 0.5 * (w_start + w_stop)
                    if w_stop > w_mid:
                        wash_anchor_rows.append(
                            {
                                "recording_id": str(rec_id),
                                "event_id": f"__proto_wash_late_{ev_w.event_id}",
                                "start_s": w_mid,
                                "stop_s": w_stop,
                                "phase": str(ev_w.phase),
                                "condition": str(ev_w.condition),
                                "role": str(ev_w.role),
                            }
                        )
            if wash_anchor_rows:
                proto_wash_parts.append(
                    clock.measure_spike_trains(
                        trains,
                        pd.DataFrame(wash_anchor_rows),
                        entity_column="unit_id",
                        window_id_column="event_id",
                        entity_channels=unit_ch_map,
                    )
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

    if not sliding_parts or not sliding_base_rows:
        raise ValueError("No estimable sliding windows could be constructed across the cohort.")
    sliding_df = pd.concat(sliding_parts, ignore_index=True)
    if sliding_df.empty:
        raise ValueError(
            "No curated units found across any recording in the bundle for sliding-window PK/PD analysis."
        )
    sliding_anchor = BaselineAnchor(baseline_events=pd.concat(sliding_base_rows, ignore_index=True))
    if overlapping_windows and proto_base_parts:
        # For overlapping sliding windows (step_s < window_s), normalize strictly against
        # the non-overlapping protocol baseline events so interior baseline spikes are not
        # multi-counted relative to boundary spikes.
        proto_base_df = pd.concat(proto_base_parts, ignore_index=True)
        combined_norm = event_anchor.normalize_features(
            pd.concat(
                [
                    proto_base_df.assign(_is_proto_anchor=True),
                    sliding_df.assign(_is_proto_anchor=False),
                ],
                ignore_index=True,
            ),
            value_columns=("firing_rate_hz", "burst_rate_per_min"),
            entity_column="unit_id",
            window_id_column="event_id",
        )
        sliding_norm = (
            combined_norm.loc[~combined_norm["_is_proto_anchor"]]
            .drop(columns=["_is_proto_anchor"])
            .reset_index(drop=True)
        )
    else:
        sliding_norm = sliding_anchor.normalize_features(
            sliding_df,
            value_columns=("firing_rate_hz", "burst_rate_per_min"),
            entity_column="unit_id",
            window_id_column="event_id",
        )

    has_washout = bool((sliding_norm["pkpd_epoch"] == "washout").any())
    rec_meta_all = bundle.recordings.copy()
    is_factorial = bool(
        "group" in rec_meta_all.columns
        and "treatment_arm" in rec_meta_all.columns
        and rec_meta_all["group"].astype(str).nunique() >= 2
        and not (rec_meta_all["group"].astype(str) == rec_meta_all["treatment_arm"].astype(str)).all()
    )
    has_vehicle_any = bool(
        "treatment_arm" in rec_meta_all.columns
        and (rec_meta_all["treatment_arm"].astype(str) == str(vehicle_arm)).any()
        and (rec_meta_all["treatment_arm"].astype(str) != str(vehicle_arm)).any()
    )
    if has_vehicle_any and is_factorial:
        # Require a matched Vehicle cohort in EVERY biological group before auto-enabling Vehicle detrending
        has_vehicle_cohort = all(
            (g_df["treatment_arm"].astype(str) == str(vehicle_arm)).any()
            for _, g_df in rec_meta_all.groupby("group", observed=True)
        )
    else:
        has_vehicle_cohort = has_vehicle_any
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
        if overlapping_windows and proto_base_parts and proto_wash_parts:
            # Anchor rundown strictly on non-overlapping protocol baseline and late-washout spans
            # so overlapping sliding windows (step_s < window_s) do not multi-count interior spikes.
            proto_b_df = pd.concat(proto_base_parts, ignore_index=True)
            proto_w_df = pd.concat(proto_wash_parts, ignore_index=True)
            for p_df in (proto_b_df, proto_w_df):
                p_df["center_s"] = 0.5 * (
                    pd.to_numeric(p_df["start_s"], errors="coerce")
                    + pd.to_numeric(p_df["stop_s"], errors="coerce")
                )
            saved_parent_col = (
                sliding_norm["parent_event_id"].to_numpy(copy=True)
                if "parent_event_id" in sliding_norm.columns
                else None
            )
            det_in = pd.concat(
                [
                    proto_b_df.assign(_is_proto_anchor=True),
                    proto_w_df.assign(_is_proto_anchor=True),
                    sliding_norm.drop(columns=["parent_event_id"], errors="ignore").assign(
                        _is_proto_anchor=False
                    ),
                ],
                ignore_index=True,
            )
            det_out = detrend_rundown(
                det_in,
                event_anchor,
                value_column="firing_rate_hz",
                entity_columns=("recording_id", "unit_id"),
                method=applied_detrend,
                washout_event_ids=proto_w_df["event_id"].astype(str).unique().tolist(),
            )
            sliding_norm = (
                det_out.loc[~det_out["_is_proto_anchor"]]
                .drop(columns=["_is_proto_anchor"])
                .reset_index(drop=True)
            )
            if saved_parent_col is not None:
                sliding_norm["parent_event_id"] = saved_parent_col
        else:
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
        rec_meta = bundle.recordings.copy()
        veh_meta = rec_meta.loc[rec_meta["treatment_arm"].astype(str) == str(vehicle_arm)]
        if veh_meta.empty:
            raise ValueError(f"No recordings found in treatment_arm={vehicle_arm!r} for vehicle_cohort_curve detrending")
        veh_groups = set(veh_meta["group"].astype(str)) if "group" in veh_meta.columns else set()
        if len(veh_groups) >= 2 or is_factorial:
            # Multi-model/genotype factorial design: scope Vehicle detrending strictly within each `group`
            detrended_parts: list[pd.DataFrame] = []
            for _, grp_meta in rec_meta.groupby("group", sort=False, observed=True):
                grp_recs = set(grp_meta["recording_id"].astype(str))
                grp_sliding = sliding_norm.loc[sliding_norm["recording_id"].astype(str).isin(grp_recs)].copy()
                if grp_sliding.empty:
                    continue
                grp_veh_recs = set(
                    grp_meta.loc[
                        grp_meta["treatment_arm"].astype(str) == str(vehicle_arm), "recording_id"
                    ].astype(str)
                )
                grp_veh_ref = grp_sliding.loc[
                    grp_sliding["recording_id"].astype(str).isin(grp_veh_recs)
                ].copy()
                if grp_veh_recs and not grp_veh_ref.empty:
                    detrended_parts.append(
                        detrend_rundown(
                            grp_sliding,
                            sliding_anchor,
                            value_column="firing_rate_hz",
                            entity_columns=("recording_id", "unit_id"),
                            method="vehicle_cohort_curve",
                            vehicle_reference_table=grp_veh_ref,
                            stage_column="pkpd_epoch",
                            time_key_column="bin_rank",
                            recordings_metadata=grp_meta,
                        )
                    )
                else:
                    grp_sliding["firing_rate_hz_vehicle_baseline_log2fc"] = np.nan
                    grp_sliding["firing_rate_hz_vehicle_adjusted_log2fc"] = np.nan
                    grp_sliding["vehicle_match_status"] = "unmatched_no_vehicle_group"
                    detrended_parts.append(grp_sliding)
            sliding_norm = pd.concat(detrended_parts, ignore_index=True)
        else:
            veh_recs = set(veh_meta["recording_id"].astype(str))
            veh_ref = sliding_norm.loc[sliding_norm["recording_id"].astype(str).isin(veh_recs)].copy()
            if veh_ref.empty:
                raise ValueError(
                    f"No curated-unit sliding rows found in treatment_arm={vehicle_arm!r} for vehicle_cohort_curve detrending"
                )
            sliding_norm = detrend_rundown(
                sliding_norm,
                sliding_anchor,
                value_column="firing_rate_hz",
                entity_columns=("recording_id", "unit_id"),
                method="vehicle_cohort_curve",
                vehicle_reference_table=veh_ref,
                stage_column="pkpd_epoch",
                time_key_column="bin_rank",
                recordings_metadata=rec_meta,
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
        unmatched_mask = st_s.str.startswith("unmatched_")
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
                grp["vehicle_match_status"].astype(str).str.startswith("unmatched_").sum()
            )
        unit_kin_rows.append({"recording_id": str(rec_id), "unit_id": str(uid), **kin})
    unit_kin_cols = [
        "recording_id",
        "unit_id",
        "baseline_mean_rate_hz",
        "drug_steady_state_rate_hz",
        "steady_state_effect_log2fc",
        "peak_signed_effect_log2fc",
        "t50_onset_s",
        "tau_exp_onset_s",
        "tau_exp_estimable",
        "plateau_iqr_log2fc",
        "washout_recovery_fraction",
    ]
    unit_kin_df = pd.DataFrame(unit_kin_rows) if unit_kin_rows else pd.DataFrame(columns=unit_kin_cols)
    _write_pair(out, "unit_pkpd_kinetics", unit_kin_df)

    # Aggregate sliding timecourse & epoch summaries to biological replicate (`inference_unit_id`)
    engine = SubjectInferenceEngine(
        bundle.recordings,
        inference_unit="auto",
        minimum_n_for_test=minimum_n_for_test,
    )
    passthrough_cols = ("treatment_arm",) if "treatment_arm" in bundle.recordings.columns else ()
    subject_timecourse = engine.aggregate_to_inference_units(
        sliding_norm,
        label_column="bin_rank",
        passthrough_recording_cols=passthrough_cols,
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
            return min(uniq) if uniq else "unknown"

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
        passthrough_recording_cols=passthrough_cols,
    )
    if "tau_exp_estimable" in subject_kinetics.columns:
        subject_kinetics = subject_kinetics.rename(
            columns={"tau_exp_estimable": "estimable_tau_unit_fraction"}
        )
    _write_pair(out, "subject_pkpd_kinetics", subject_kinetics)

    # Subject-level epoch contrasts: baseline vs steady-state drug (late half of drug windows) & late washout
    epoch_work = sliding_norm.copy()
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

    # Collapse sliding windows within each (recording_id, unit_id, contrast_epoch) BEFORE
    # taking the across-unit recording median, weighting rate/effect columns by valid_duration_s
    # so shorter partial remainder windows do not receive equal weight to full windows.
    num_epoch_cols = [
        c
        for c in epoch_work.columns
        if c not in {"recording_id", "unit_id", "contrast_epoch", "event_id", "window_id", "parent_event_id", "pkpd_epoch", "bin_rank"}
        and pd.api.types.is_numeric_dtype(epoch_work[c])
        and not pd.api.types.is_bool_dtype(epoch_work[c])
    ]
    unit_epoch_rows: list[dict[str, Any]] = []
    has_vd = "valid_duration_s" in epoch_work.columns
    for (r_k, u_k, ep_k), e_grp in epoch_work.groupby(
        ["recording_id", "unit_id", "contrast_epoch"], sort=False, observed=True
    ):
        row_out: dict[str, Any] = {
            "recording_id": str(r_k),
            "unit_id": str(u_k),
            "contrast_epoch": str(ep_k),
        }
        w_arr = (
            pd.to_numeric(e_grp["valid_duration_s"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(float)
            if has_vd
            else np.ones(len(e_grp), dtype=float)
        )
        for col in num_epoch_cols:
            if col == "firing_rate_hz_baseline":
                vals_b = pd.to_numeric(e_grp[col], errors="coerce").dropna()
                row_out[col] = float(vals_b.iloc[0]) if not vals_b.empty else float("nan")
                continue
            v_arr = pd.to_numeric(e_grp[col], errors="coerce").to_numpy(float)
            fin = np.isfinite(v_arr)
            if not np.any(fin):
                row_out[col] = float("nan")
            elif col in {"n_spikes", "valid_duration_s", "declared_duration_s"}:
                row_out[col] = float(np.sum(v_arr[fin]))
            else:
                w_sub = w_arr[fin]
                if np.sum(w_sub) > 0.0:
                    row_out[col] = float(np.average(v_arr[fin], weights=w_sub))
                else:
                    row_out[col] = float(np.mean(v_arr[fin]))
        unit_epoch_rows.append(row_out)
    unit_epoch_df = pd.DataFrame(unit_epoch_rows)
    subject_epochs = engine.aggregate_to_inference_units(
        unit_epoch_df,
        label_column="contrast_epoch",
        passthrough_recording_cols=passthrough_cols,
    )
    _write_pair(out, "subject_epoch_summary", subject_epochs)

    contrasts: list[tuple[str, str]] = []
    present_epochs = set(subject_epochs["analysis_label"].astype(str))
    if {"baseline", "drug_steady_state"} <= present_epochs:
        contrasts.append(("baseline", "drug_steady_state"))
    if {"baseline", "washout"} <= present_epochs:
        contrasts.append(("baseline", "washout"))
    strat_cols = tuple(
        c
        for c in ("group", "treatment_arm")
        if c in subject_epochs.columns and subject_epochs[c].astype(str).nunique(dropna=True) > 1
    )
    contrast_df = (
        engine.paired_contrasts(
            subject_epochs,
            contrasts=contrasts,
            endpoints=[
                c
                for c in ("firing_rate_hz", effect_col, "burst_rate_per_min", "active_entity_fraction")
                if c in subject_epochs.columns
            ],
            stratify_by=strat_cols or None,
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
        "drug_phase": drug_phase,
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
        "n_sliding_rows": len(sliding_norm),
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
    parser.add_argument("--vehicle-arm", default="Vehicle", help="Reference control arm name for Vehicle detrending (default: Vehicle)")
    parser.add_argument("--drug-phase", default=None, help="Isolate a drug phase (or comma-separated per-arm phase names) in multi-dose protocols")
    parser.add_argument("--quality-tiers", default="SUA_strict,SUA_lenient")
    parser.add_argument("--minimum-n-for-test", type=int, default=6)
    args = parser.parse_args(argv)
    tiers = tuple(t.strip() for t in str(args.quality_tiers).split(",") if t.strip()) or (
        "SUA_strict",
        "SUA_lenient",
    )

    summary = run_sliding_window_pkpd(
        args.derivatives,
        args.output_dir,
        window_s=args.window_s,
        step_s=args.step_s,
        min_valid_fraction=args.min_valid_fraction,
        detrend_method=args.detrend_method,
        vehicle_arm=args.vehicle_arm,
        drug_phase=args.drug_phase,
        quality_tiers=tiers,
        minimum_n_for_test=args.minimum_n_for_test,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
