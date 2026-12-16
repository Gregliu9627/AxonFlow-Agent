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
    detrend_rundown,
    load_canonical_bundle,
)
from maxone_mea.downstream.preflight import drug_phase_coverage
from maxone_mea.downstream.preflight import is_drug_window as _is_drug_window
from maxone_mea.provenance import write_run_manifest
from scipy.optimize import curve_fit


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


def _restore_sliding_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for bool_col in ("estimable", "is_partial_window"):
        if bool_col in out.columns:
            out[bool_col] = out[bool_col].fillna(False).astype(bool)
    if "recording_bin_index" in out.columns and not out.empty:
        num_idx = pd.to_numeric(out["recording_bin_index"], errors="coerce")
        if num_idx.notna().all():
            out["recording_bin_index"] = num_idx.astype("int64")
    return out


def _filter_duplicates_per_recording(
    df: pd.DataFrame, dup_excl_keys: set[tuple[str, str]]
) -> pd.DataFrame:
    if df.empty or not dup_excl_keys or "recording_id" not in df.columns or "unit_id" not in df.columns:
        return df
    keep_parts: list[pd.DataFrame] = []
    for rec_k, r_grp in df.groupby("recording_id", sort=False, observed=True):
        r_str = str(rec_k)
        r_mask = [(r_str, str(u)) not in dup_excl_keys for u in r_grp["unit_id"].astype(str)]
        r_filt = r_grp.loc[r_mask]
        keep_parts.append(r_filt if not r_filt.empty else r_grp)
    return _safe_concat(keep_parts)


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


def _bh_adjust_tiered(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if out.empty or "p_value" not in out.columns:
        return out
    sec_suffixes = (
        "_log2fc_vs_baseline",
        "_delta_vs_baseline",
        "_detrended_log2fc",
        "_vehicle_adjusted_log2fc",
        "_within_entity_scaled",
    )
    out["endpoint_tier"] = [
        "secondary_transform" if str(ep).endswith(sec_suffixes) else "primary"
        for ep in out["endpoint"].astype(str)
    ]
    out["fdr_q_value"] = np.nan
    strat_cols = [c for c in ("group", "treatment_arm") if c in out.columns]
    by_cols = [*strat_cols, "endpoint_tier"]
    by_key: str | list[str] = by_cols[0] if len(by_cols) == 1 else by_cols
    for idx in out.groupby(by_key, sort=False, observed=True).groups.values():
        out.loc[idx, "fdr_q_value"] = bh_adjust(pd.to_numeric(out.loc[idx, "p_value"], errors="coerce"))
    return out


def _clean_text(val: object) -> str:
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    return str(val).strip()


def _is_washout_window(row: pd.Series) -> bool:
    role = _clean_text(row.get("role")).lower()
    phase = _clean_text(row.get("phase")).lower()
    return role in {"washout", "recovery"} or phase.startswith(("washout", "recovery"))


def _fit_mono_exponential_tau(
    t_rel_s: np.ndarray,
    y: np.ndarray,
    *,
    y_pre: float = 0.0,
    first_window_start_rel_s: float = 0.0,
) -> float:
    """Fit anchored wash-in `y(t) = y_pre + A * (1 - exp(-t / tau))` with left-censoring and plateau guards."""
    valid = np.isfinite(t_rel_s) & np.isfinite(y) & (t_rel_s >= 0.0)
    t_v = np.asarray(t_rel_s[valid], dtype=float)
    y_v = np.asarray(y[valid], dtype=float)
    if len(t_v) < 3:
        return float("nan")
    order = np.argsort(t_v)
    t_v = t_v[order]
    y_v = y_v[order]
    prepend_origin = bool(float(t_v[0]) > 1e-6)
    if not prepend_origin and len(t_v) < 4:
        return float("nan")

    y0 = float(y_pre) if np.isfinite(y_pre) else 0.0
    y_ss_init = float(np.mean(y_v[max(1, (2 * len(y_v)) // 3) :]))
    delta_ss = y_ss_init - y0
    if abs(delta_ss) < 0.05:
        return float("nan")
    # Flat post-transition plateau: observed drug bins show no dynamic trajectory to identify tau
    if float(np.ptp(y_v)) < 0.02 * abs(delta_ss):
        return float("nan")
    # Left-censored transition: a masked gap preceded the first observable window AND >=90% of
    # steady-state shift already occurred during the unobservable gap -> tau is unidentifiable.
    if float(first_window_start_rel_s) > 1e-6 and abs(float(y_v[0]) - y0) >= 0.90 * abs(delta_ss):
        return float("nan")

    if prepend_origin:
        t_fit = np.concatenate(([0.0], t_v))
        y_fit = np.concatenate(([y0], y_v))
    else:
        t_fit = t_v
        y_fit = y_v

    span = float(np.max(t_fit) - np.min(t_fit))
    if span <= 0:
        return float("nan")

    tau_min = 0.25
    tau_max = max(30.0, 3.0 * span)
    tau_init = float(np.clip(min(0.25 * span, float(t_v[0]) if float(t_v[0]) > 0.0 else 5.0), 1.0, tau_max * 0.5))

    def _model(t: np.ndarray, amplitude: float, tau: float) -> np.ndarray:
        return y0 + amplitude * (1.0 - np.exp(-np.clip(t, 0.0, None) / np.maximum(tau, 1e-3)))

    try:
        popt, _ = curve_fit(
            _model,
            t_fit,
            y_fit,
            p0=[delta_ss, tau_init],
            bounds=([-20.0, tau_min], [20.0, tau_max]),
            maxfev=3000,
        )
        amp_hat, tau_hat = float(popt[0]), float(popt[1])
        if not (np.isfinite(amp_hat) and np.isfinite(tau_hat)):
            return float("nan")
        if abs(amp_hat) < 0.05 or np.sign(amp_hat) != np.sign(delta_ss):
            return float("nan")
        if tau_hat <= tau_min * 1.05 or tau_hat >= tau_max * 0.95:
            return float("nan")
        y_pred = _model(t_fit, amp_hat, tau_hat)
        ss_tot = float(np.sum((y_fit - float(np.mean(y_fit))) ** 2))
        ss_res = float(np.sum((y_fit - y_pred) ** 2))
        if ss_tot <= 1e-12:
            return float("nan")
        r2 = 1.0 - (ss_res / ss_tot)
        if r2 < 0.50:
            return float("nan")
        # Require the exponential trajectory to genuinely explain observed post-onset
        # variation (not just the synthetic step from y0 at t=0 onto a noisy flat plateau).
        y_pred_obs = _model(t_v, amp_hat, tau_hat)
        ss_tot_obs = float(np.sum((y_v - float(np.mean(y_v))) ** 2))
        ss_res_obs = float(np.sum((y_v - y_pred_obs) ** 2))
        if ss_tot_obs <= 1e-12 or (1.0 - ss_res_obs / ss_tot_obs) < 0.25:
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

    if "drug_onset_s" in drug_sub.columns and pd.to_numeric(drug_sub["drug_onset_s"], errors="coerce").notna().any():
        t_onset = float(pd.to_numeric(drug_sub["drug_onset_s"], errors="coerce").dropna().iloc[0])
    else:
        t_onset = float(drug_sub["start_s"].min())
    t_rel = drug_sub["center_s"].to_numpy(float) - t_onset
    eff = pd.to_numeric(drug_sub[effect_col], errors="coerce").to_numpy(float)
    rates_drug = pd.to_numeric(drug_sub["firing_rate_hz"], errors="coerce").to_numpy(float)
    base_eff_vals = (
        pd.to_numeric(base_sub[effect_col], errors="coerce").dropna().to_numpy(float)
        if (not base_sub.empty and effect_col in base_sub.columns)
        else np.empty(0, dtype=float)
    )
    y_pre = float(np.median(base_eff_vals)) if len(base_eff_vals) else 0.0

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
        peak_pos = finite_idx[int(np.argmax(np.abs(eff[finite_idx] - y_pre)))]
        peak_signed = float(eff[peak_pos])
        first_fin_start_rel_s = max(
            0.0, float(drug_sub["start_s"].to_numpy(float)[int(finite_idx[0])]) - t_onset
        )
    else:
        peak_signed = float("nan")
        first_fin_start_rel_s = 0.0

    # T50 onset latency: requires >=2 estimable drug windows, anchors on pre-drug y_pre, and
    # left-censors (NaN) if crossing occurred inside a masked transition gap before bin 0.
    t50 = float("nan")
    target_val = ss_eff if np.isfinite(ss_eff) and abs(ss_eff - y_pre) >= 0.10 else peak_signed
    delta_target = target_val - y_pre if np.isfinite(target_val) else float("nan")
    if len(finite_idx) >= 2 and np.isfinite(delta_target) and abs(delta_target) >= 0.10:
        half_target = y_pre + 0.5 * delta_target
        if delta_target > 0:
            crossed = np.flatnonzero(np.isfinite(eff) & (eff >= half_target))
        else:
            crossed = np.flatnonzero(np.isfinite(eff) & (eff <= half_target))
        if len(crossed):
            k = int(crossed[0])
            prev_candidates = [int(i) for i in finite_idx if int(i) < k]
            if prev_candidates:
                p_i = prev_candidates[-1]
                t_prev, y_prev = float(t_rel[p_i]), float(eff[p_i])
                t_cur, y_cur = float(t_rel[k]), float(eff[k])
                dy = y_cur - y_prev
                if abs(dy) > 1e-12 and t_cur >= t_prev:
                    frac = float(np.clip((half_target - y_prev) / dy, 0.0, 1.0))
                    t50 = float(max(0.0, t_prev + frac * (t_cur - t_prev)))
                else:
                    t50 = float(max(0.0, t_cur))
            elif first_fin_start_rel_s <= 1e-6:
                t_prev, y_prev = 0.0, y_pre
                t_cur, y_cur = float(t_rel[k]), float(eff[k])
                dy = y_cur - y_prev
                if abs(dy) > 1e-12 and t_cur >= t_prev:
                    frac = float(np.clip((half_target - y_prev) / dy, 0.0, 1.0))
                    t50 = float(max(0.0, t_prev + frac * (t_cur - t_prev)))
                else:
                    t50 = float(max(0.0, t_cur))

    tau_exp = _fit_mono_exponential_tau(
        t_rel,
        eff,
        y_pre=y_pre,
        first_window_start_rel_s=first_fin_start_rel_s,
    )

    # Always-interpretable non-parametric PK/PD summaries alongside mono-exponential tau
    early_onset_eff = float(eff[finite_idx[0]]) if len(finite_idx) >= 1 else float("nan")
    drug_durs_min = (
        pd.to_numeric(drug_sub["valid_duration_s"], errors="coerce").fillna(0.0).to_numpy(float) / 60.0
        if "valid_duration_s" in drug_sub.columns
        else np.full(len(eff), 0.5, dtype=float)
    )
    valid_auc_m = np.isfinite(eff) & np.isfinite(drug_durs_min) & (drug_durs_min > 0.0)
    auc_eff_min = (
        float(np.sum((eff[valid_auc_m] - y_pre) * drug_durs_min[valid_auc_m]))
        if np.any(valid_auc_m)
        else float("nan")
    )
    if np.isfinite(tau_exp):
        kinetics_fit_status = "fitted_exponential"
    elif len(finite_idx) < 3:
        kinetics_fit_status = "insufficient_drug_bins"
    elif not np.isfinite(ss_eff) or abs(ss_eff - y_pre) < 0.05:
        kinetics_fit_status = "flat_or_small_shift"
    elif float(first_fin_start_rel_s) > 1e-6 and abs(early_onset_eff - y_pre) >= 0.90 * abs(ss_eff - y_pre):
        kinetics_fit_status = "left_censored_masked_gap"
    elif abs(early_onset_eff - y_pre) >= 0.80 * abs(ss_eff - y_pre):
        kinetics_fit_status = "rapid_step_within_first_bin"
    else:
        kinetics_fit_status = "non_exponential_or_noisy_trajectory"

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
        "early_onset_effect_log2fc": early_onset_eff,
        "steady_state_effect_log2fc": ss_eff,
        "peak_signed_effect_log2fc": peak_signed,
        "auc_effect_log2fc_min": auc_eff_min,
        "t50_onset_s": t50,
        "tau_exp_onset_s": tau_exp,
        "tau_exp_estimable": bool(np.isfinite(tau_exp)),
        "kinetics_fit_status": kinetics_fit_status,
        "plateau_iqr_log2fc": plateau_iqr,
        "washout_recovery_fraction": recovery_frac,
    }


def _render_pkpd_figure(
    out_dir: Path,
    subject_timecourse: pd.DataFrame,
    *,
    effect_col: str,
    subject_kinetics: pd.DataFrame | None = None,
) -> list[str]:
    from maxone_mea.downstream.plotting import (
        _draw_box_strip,
        build_cohort_palette,
        despine_axes,
        place_smart_legend,
        publication_style_context,
        resolve_stratum_column,
        save_publication_figure,
    )

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = "pkpd_sliding_timecourse"
    if subject_timecourse.empty or effect_col not in subject_timecourse.columns:
        return []

    try:
        with publication_style_context():
            import matplotlib.pyplot as plt

            plot_df, stratum_col, strata = resolve_stratum_column(subject_timecourse)
            palette = build_cohort_palette(strata)

            fig, (ax_tc, ax_ss) = plt.subplots(
                1,
                2,
                figsize=(12.0, 4.5),
                gridspec_kw={"width_ratios": [1.45, 1.0]},
            )

            # Subtle Drug / Washout epoch background shading on Panel A
            if "pkpd_epoch" in plot_df.columns:
                drug_t = pd.to_numeric(
                    plot_df.loc[plot_df["pkpd_epoch"] == "drug", "time_from_drug_onset_min"],
                    errors="coerce",
                ).dropna()
                wash_t = pd.to_numeric(
                    plot_df.loc[plot_df["pkpd_epoch"] == "washout", "time_from_drug_onset_min"],
                    errors="coerce",
                ).dropna()
                if not drug_t.empty:
                    ax_tc.axvspan(float(drug_t.min()), float(drug_t.max()), color="#DBEAFE", alpha=0.35, zorder=0)
                if not wash_t.empty:
                    ax_tc.axvspan(float(wash_t.min()), float(wash_t.max()), color="#DCFCE7", alpha=0.35, zorder=0)
                    ax_tc.axvline(float(wash_t.min()), color="#059669", linestyle=":", linewidth=1.1, zorder=2)

            for g_name in strata:
                color = palette[g_name]
                sub = plot_df.loc[plot_df[stratum_col].astype(str) == g_name].sort_values(
                    "time_from_drug_onset_min"
                )
                n_subj = int(sub["inference_unit_id"].nunique())
                for _, u_grp in sub.groupby("inference_unit_id", sort=False):
                    ax_tc.plot(
                        u_grp["time_from_drug_onset_min"].to_numpy(float),
                        u_grp[effect_col].to_numpy(float),
                        color=color,
                        alpha=0.22,
                        linewidth=0.95,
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
                    ax_tc.plot(
                        grouped["t_min"].to_numpy(float),
                        grouped["med"].to_numpy(float),
                        color=color,
                        linewidth=2.3,
                        label=f"{g_name} (n={n_subj})",
                        zorder=4,
                    )
                    ax_tc.fill_between(
                        grouped["t_min"].to_numpy(float),
                        grouped["q25"].to_numpy(float),
                        grouped["q75"].to_numpy(float),
                        color=color,
                        alpha=0.14,
                        zorder=2,
                    )
            ax_tc.axvline(0.0, color="#0F172A", linestyle="--", linewidth=1.15, label="Drug Onset")
            ax_tc.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.0)
            ax_tc.set_xlabel("Time from Drug Onset (min)")
            ax_tc.set_ylabel("Firing Rate Shift (log2FC vs Baseline)")
            ax_tc.set_title("A. Multi-Scale Sliding PK/PD Trajectory", pad=8)
            despine_axes(ax_tc, grid_axis="y")
            place_smart_legend(ax_tc, outside_threshold=5, fontsize=8.0)

            # Panel B: Subject-level Steady-State Effect distribution (from kinetics or late drug bins)
            groups_data_b: list[tuple[str, np.ndarray, str]] = []
            if (
                subject_kinetics is not None
                and not subject_kinetics.empty
                and "steady_state_effect_log2fc" in subject_kinetics.columns
            ):
                kin_plot, kin_stratum_col, _ = resolve_stratum_column(subject_kinetics)
                for g_name in strata:
                    vals = pd.to_numeric(
                        kin_plot.loc[
                            kin_plot[kin_stratum_col].astype(str) == g_name,
                            "steady_state_effect_log2fc",
                        ],
                        errors="coerce",
                    ).to_numpy(float)
                    groups_data_b.append((g_name, vals, palette[g_name]))
            else:
                drug_sub = plot_df.loc[plot_df.get("pkpd_epoch", "") == "drug"]
                if drug_sub.empty:
                    drug_sub = plot_df
                per_subj = (
                    drug_sub.groupby([stratum_col, "inference_unit_id"], observed=True)[effect_col]
                    .median()
                    .reset_index()
                )
                for g_name in strata:
                    vals = pd.to_numeric(
                        per_subj.loc[per_subj[stratum_col].astype(str) == g_name, effect_col],
                        errors="coerce",
                    ).to_numpy(float)
                    groups_data_b.append((g_name, vals, palette[g_name]))

            _draw_box_strip(
                ax_ss,
                groups_data_b,
                ylabel="Steady-State Shift (log2FC)",
                title="B. Steady-State Drug Effect (Replicates)",
                zero_line=True,
            )
            fig.tight_layout(w_pad=2.2)
            return save_publication_figure(fig, fig_dir, stem, dpi=300)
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


def _assign_stage_aligned_bins(
    all_wins: pd.DataFrame,
    *,
    rec_id: str,
    window_s: float,
    eff_step_s: float,
    drug_onset_s: float,
    epoch_anchor_s: dict[str, float],
    baseline_end_s: float | None = None,
) -> pd.DataFrame:
    """Attach stage-anchored, zero-rounding alignment coordinates and verify unique bin ranks."""
    all_wins = all_wins.sort_values("start_s").reset_index(drop=True)
    all_wins["drug_onset_s"] = float(drug_onset_s)
    all_wins["recording_bin_index"] = np.arange(1, len(all_wins) + 1, dtype=int)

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
            anchor_t = float(baseline_end_s if baseline_end_s is not None else drug_onset_s)
            rel_start = float(w_row.start_s) - anchor_t
            rel_stop = float(w_row.stop_s) - anchor_t
            offset_s = float(w_row.center_s) - anchor_t
            grid_pos = rel_stop / float(eff_step_s)
            grid_int = round(grid_pos)
            on_grid = (not is_partial) and abs(grid_pos - grid_int) <= 1e-6
            idx_val = float(grid_int - 1) if on_grid else float("nan")
            bin_lbl = (
                f"{ep}:{grid_int - 1:+04d}"
                if on_grid
                else f"{ep}:{'partial' if is_partial else 'span'}[{rel_start:+.2f},{rel_stop:+.2f}]s"
            )
        else:
            anchor_t = float(epoch_anchor_s.get(ep, float(drug_onset_s)))
            rel_start = float(w_row.start_s) - anchor_t
            rel_stop = float(w_row.stop_s) - anchor_t
            offset_s = float(w_row.center_s) - anchor_t
            grid_pos = rel_start / float(eff_step_s)
            grid_int = round(grid_pos)
            on_grid = (not is_partial) and abs(grid_pos - grid_int) <= 1e-6
            idx_val = float(grid_int) if on_grid else float("nan")
            bin_lbl = (
                f"{ep}:{grid_int:+04d}"
                if on_grid
                else f"{ep}:{'partial' if is_partial else 'span'}[{rel_start:+.2f},{rel_stop:+.2f}]s"
            )
        ep_indices.append(idx_val)
        aligned_bins.append(bin_lbl)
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
        raise ValueError(
            f"Duplicate stage-aligned bin_rank(s) generated for recording {rec_id!r}: {dups}"
        )
    return all_wins


def _measure_recording_sliding_windows(
    bundle: CanonicalMEABundle,
    rec_id: str,
    event_anchor: BaselineAnchor,
    base_parent_keys: set[tuple[str, str]],
    *,
    window_s: float,
    eff_step_s: float,
    min_valid_fraction: float,
    drug_phase: str | None,
    quality_tiers: tuple[str, ...],
    overlapping_windows: bool,
) -> tuple[
    pd.DataFrame | None,
    list[pd.DataFrame],
    pd.DataFrame | None,
    pd.DataFrame | None,
    list[str],
    set[tuple[str, str]],
]:
    """Tile phase-bounded sliding windows and measure mask-exact unit rates for one recording."""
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
    rec_dup_keys: set[tuple[str, str]] = (
        {
            (str(rec_id), str(uid))
            for uid in units_meta.loc[
                units_meta["duplicate_candidate_exclude"].fillna(False).astype(bool), "unit_id"
            ].astype(str)
        }
        if not units_meta.empty and "duplicate_candidate_exclude" in units_meta.columns
        else set()
    )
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
    rec_base_rows: list[pd.DataFrame] = []
    drug_onset_s: float | None = None
    baseline_end_s: float | None = None
    epoch_anchor_s: dict[str, float] = {}
    matched_drug_phases: list[str] = []
    selected_washout_ids: set[str] = set()
    in_selected_drug_washout_scope = False
    drug_phase_set = (
        {p.strip() for p in str(drug_phase).split(",") if p.strip()}
        if drug_phase is not None
        else None
    )
    for ev_row in rec_ev.itertuples(index=False):
        ev_id = _clean_text(ev_row.event_id)
        cond_str = _clean_text(ev_row.condition)
        phase_str = _clean_text(ev_row.phase) or cond_str
        role_str = _clean_text(ev_row.role)
        ev_meta_series = pd.Series({"role": role_str, "phase": phase_str})
        if (rec_id, ev_id) in base_parent_keys:
            ep_label = "baseline"
            ev_stop_f = float(ev_row.stop_s)
            baseline_end_s = ev_stop_f if baseline_end_s is None else max(baseline_end_s, ev_stop_f)
        elif _is_washout_window(ev_meta_series):
            if drug_phase_set is None or in_selected_drug_washout_scope:
                ep_label = "washout"
                selected_washout_ids.add(ev_id)
            else:
                ep_label = "other"
        elif drug_phase_set is not None:
            if phase_str in drug_phase_set or cond_str in drug_phase_set:
                ep_label = "drug"
                in_selected_drug_washout_scope = True
                matched_drug_phases.append(phase_str)
                if drug_onset_s is None:
                    drug_onset_s = float(ev_row.start_s)
            else:
                if _is_drug_window(ev_meta_series):
                    in_selected_drug_washout_scope = False
                ep_label = "other"
        elif _is_drug_window(ev_meta_series):
            ep_label = "drug"
            in_selected_drug_washout_scope = True
            matched_drug_phases.append(phase_str)
            if drug_onset_s is None:
                drug_onset_s = float(ev_row.start_s)
        else:
            ep_label = "other"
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
            anchor="end" if ep_label == "baseline" else "start",
        )
        if sub_wins.empty:
            ev_s0, ev_s1 = float(ev_row.start_s), float(ev_row.stop_s)
            if not (np.isfinite(ev_s0) and np.isfinite(ev_s1)) or ev_s1 <= ev_s0:
                continue
            sub_wins = pd.DataFrame(
                [
                    {
                        "recording_id": str(rec_id),
                        "window_id": f"{ev_id}_w000",
                        "phase": phase_str,
                        "role": role_str or ("baseline" if ep_label == "baseline" else "custom"),
                        "start_s": ev_s0,
                        "stop_s": ev_s1,
                        "center_s": 0.5 * (ev_s0 + ev_s1),
                        "declared_duration_s": max(0.0, ev_s1 - ev_s0),
                        "is_partial_window": True,
                        "valid_duration_s": 0.0,
                        "valid_fraction": 0.0,
                        "min_valid_fraction": float(min_valid_fraction),
                        "min_valid_duration_s": float(min_valid_fraction) * float(window_s),
                        "estimable": False,
                    }
                ]
            )
        sub_wins["event_id"] = sub_wins["window_id"]
        sub_wins["parent_event_id"] = ev_id
        sub_wins["condition"] = cond_str or phase_str
        sub_wins["pkpd_epoch"] = ep_label
        if ep_label == "baseline":
            rec_base_rows.append(sub_wins.copy())
        win_tables.append(sub_wins)

    distinct_drug_phases = list(dict.fromkeys(matched_drug_phases))
    if drug_phase is not None and not distinct_drug_phases:
        raise ValueError(
            f"Recording {rec_id!r} has 0 events matching requested --drug-phase={drug_phase!r}."
        )
    if len(distinct_drug_phases) > 1:
        raise ValueError(
            f"Recording {rec_id!r} has multiple distinct drug phases {distinct_drug_phases} "
            "(would conflate multi-dose PK/PD kinetics); pass --drug-phase <phase> to isolate one dose "
            "or --drug-phase all to analyze every dose phase separately."
        )
    if not win_tables:
        return None, rec_base_rows, None, None, [], rec_dup_keys

    if drug_onset_s is None:
        _, b_stop = event_anchor.bounds_for(rec_id)
        drug_onset_s = float(b_stop)
    all_wins = _assign_stage_aligned_bins(
        _safe_concat(win_tables),
        rec_id=rec_id,
        window_s=window_s,
        eff_step_s=eff_step_s,
        drug_onset_s=drug_onset_s,
        epoch_anchor_s=epoch_anchor_s,
        baseline_end_s=baseline_end_s,
    )
    declared_ids = all_wins["event_id"].astype(str).tolist()
    unit_ch_map = bundle.unit_channel_map(rec_id) or None
    min_val_dur = float(min_valid_fraction) * float(window_s)
    measured = clock.measure_spike_trains(
        trains,
        all_wins,
        entity_column="unit_id",
        window_id_column="event_id",
        entity_channels=unit_ch_map,
    )

    proto_base_df: pd.DataFrame | None = None
    proto_wash_df: pd.DataFrame | None = None
    if overlapping_windows:
        rec_base_ev = event_anchor.baseline_events.loc[
            event_anchor.baseline_events["recording_id"].astype(str) == str(rec_id)
        ]
        if not rec_base_ev.empty:
            proto_base_df = clock.measure_spike_trains(
                trains,
                rec_base_ev,
                entity_column="unit_id",
                window_id_column="event_id",
                entity_channels=unit_ch_map,
            )
        wash_anchor_rows: list[dict[str, Any]] = []
        for ev_w in rec_ev.itertuples(index=False):
            w_ev_id = _clean_text(ev_w.event_id)
            if w_ev_id not in selected_washout_ids:
                continue
            w_role = _clean_text(ev_w.role)
            w_cond = _clean_text(ev_w.condition)
            w_phase = _clean_text(ev_w.phase) or w_cond
            if _is_washout_window(pd.Series({"role": w_role, "phase": w_phase})):
                w_start = max(0.0, min(float(dur_s), float(ev_w.start_s)))
                w_stop = max(w_start, min(float(dur_s), float(ev_w.stop_s)))
                w_mid = 0.5 * (w_start + w_stop)
                if w_stop > w_mid:
                    wash_anchor_rows.append(
                        {
                            "recording_id": str(rec_id),
                            "event_id": f"__proto_wash_late_{_clean_text(ev_w.event_id)}",
                            "start_s": w_mid,
                            "stop_s": w_stop,
                            "phase": w_phase,
                            "condition": w_cond or w_phase,
                            "role": w_role,
                        }
                    )
        if wash_anchor_rows:
            proto_wash_df = clock.measure_spike_trains(
                trains,
                pd.DataFrame(wash_anchor_rows),
                entity_column="unit_id",
                window_id_column="event_id",
                entity_channels=unit_ch_map,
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
    in_rec_dur = pd.to_numeric(measured["in_recording_duration_s"], errors="coerce").fillna(0.0)
    unit_val_dur = pd.to_numeric(measured["valid_duration_s"], errors="coerce").fillna(0.0)
    measured["estimable"] = (in_rec_dur > 0.0) & (unit_val_dur > 0.0) & (unit_val_dur >= min_val_dur - 1e-9)
    non_est = ~measured["estimable"]
    for rate_c in ("firing_rate_hz", "burst_rate_per_min", "isi_cv", "cv2", "burst_isi_fraction"):
        if rate_c in measured.columns:
            measured.loc[non_est, rate_c] = np.nan
    measured["time_from_drug_onset_s"] = measured["center_s"] - measured["drug_onset_s"]
    measured["time_from_drug_onset_min"] = measured["time_from_drug_onset_s"] / 60.0
    return measured, rec_base_rows, proto_base_df, proto_wash_df, declared_ids, rec_dup_keys


def _normalize_sliding_baseline_windows(
    sliding_df: pd.DataFrame,
    sliding_anchor: BaselineAnchor,
    event_anchor: BaselineAnchor,
    proto_base_parts: list[pd.DataFrame],
    *,
    overlapping_windows: bool,
) -> pd.DataFrame:
    """Normalize sliding-window firing and burst rates against baseline without overlap bias."""
    if overlapping_windows and proto_base_parts:
        proto_base_df = _safe_concat(proto_base_parts)
        saved_parents = (
            sliding_df["parent_event_id"].to_numpy(copy=True)
            if "parent_event_id" in sliding_df.columns
            else None
        )
        sliding_no_parent = sliding_df.drop(columns=["parent_event_id"], errors="ignore")
        combined_norm = event_anchor.normalize_features(
            _safe_concat(
                [
                    proto_base_df.assign(_is_proto_anchor=True),
                    sliding_no_parent.assign(_is_proto_anchor=False),
                ]
            ),
            value_columns=("firing_rate_hz", "burst_rate_per_min"),
            entity_column="unit_id",
            window_id_column="event_id",
        )
        out_norm = (
            combined_norm.loc[~combined_norm["_is_proto_anchor"]]
            .drop(columns=["_is_proto_anchor"])
            .reset_index(drop=True)
        )
        if saved_parents is not None and len(saved_parents) == len(out_norm):
            out_norm["parent_event_id"] = saved_parents
        return _restore_sliding_dtypes(out_norm)
    return _restore_sliding_dtypes(
        sliding_anchor.normalize_features(
            sliding_df,
            value_columns=("firing_rate_hz", "burst_rate_per_min"),
            entity_column="unit_id",
            window_id_column="event_id",
        )
    )


def _detrend_sliding_pkpd_windows(
    sliding_norm: pd.DataFrame,
    bundle: CanonicalMEABundle,
    sliding_anchor: BaselineAnchor,
    event_anchor: BaselineAnchor,
    proto_base_parts: list[pd.DataFrame],
    proto_wash_parts: list[pd.DataFrame],
    *,
    detrend_method: str,
    vehicle_arm: str,
    overlapping_windows: bool,
    dup_excl_keys: set[tuple[str, str]] | None = None,
) -> tuple[pd.DataFrame, str, str, dict[str, Any]]:
    """Apply optional vehicle-cohort or baseline-washout rundown detrending and audit matching."""
    has_washout = bool(
        (
            (sliding_norm["pkpd_epoch"] == "washout")
            & (
                sliding_norm["estimable"].fillna(False).astype(bool)
                if "estimable" in sliding_norm.columns
                else True
            )
        ).any()
    )
    rec_meta_all = bundle.recordings.copy()
    active_recs = set(sliding_norm["recording_id"].astype(str))
    rec_meta_active = rec_meta_all.loc[rec_meta_all["recording_id"].astype(str).isin(active_recs)].copy()
    is_factorial = bool(
        "group" in rec_meta_active.columns
        and "treatment_arm" in rec_meta_active.columns
        and rec_meta_active["group"].dropna().astype(str).nunique() >= 2
        and not (rec_meta_active["group"].astype(str) == rec_meta_active["treatment_arm"].astype(str)).all()
    )
    has_vehicle_any = bool(
        "treatment_arm" in rec_meta_active.columns
        and (rec_meta_active["treatment_arm"].astype(str) == str(vehicle_arm)).any()
        and (rec_meta_active["treatment_arm"].astype(str) != str(vehicle_arm)).any()
    )
    has_vehicle_cohort = (
        all(
            (g_df["treatment_arm"].astype(str) == str(vehicle_arm)).any()
            for _, g_df in rec_meta_active.groupby("group", observed=True)
        )
        if (has_vehicle_any and is_factorial)
        else has_vehicle_any
    )
    applied_detrend = "none"
    if detrend_method == "auto":
        applied_detrend = "vehicle_cohort_curve" if has_vehicle_cohort else "none"
    elif detrend_method in {"baseline_washout_linear", "baseline_washout_loglinear", "vehicle_cohort_curve"}:
        applied_detrend = detrend_method
    elif detrend_method != "none":
        raise ValueError(f"Unsupported detrend_method={detrend_method!r}")

    if applied_detrend in {"baseline_washout_linear", "baseline_washout_loglinear"}:
        if not has_washout:
            raise ValueError(f"detrend_method={applied_detrend!r} requires washout/recovery windows")
        if overlapping_windows and proto_base_parts and proto_wash_parts:
            proto_b_df = _safe_concat(proto_base_parts)
            proto_w_df = _safe_concat(proto_wash_parts)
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
            det_in = _safe_concat(
                [
                    proto_b_df.assign(_is_proto_anchor=True),
                    proto_w_df.assign(_is_proto_anchor=True),
                    sliding_norm.drop(columns=["parent_event_id"], errors="ignore").assign(
                        _is_proto_anchor=False
                    ),
                ]
            )
            det_out = detrend_rundown(
                det_in,
                event_anchor,
                value_column="firing_rate_hz",
                entity_columns=("recording_id", "unit_id"),
                method=applied_detrend,
                washout_event_ids=proto_w_df["event_id"].astype(str).unique().tolist(),
            )
            sliding_norm = _restore_sliding_dtypes(
                det_out.loc[~det_out["_is_proto_anchor"]]
                .drop(columns=["_is_proto_anchor"])
                .reset_index(drop=True)
            )
            if saved_parent_col is not None:
                sliding_norm["parent_event_id"] = saved_parent_col
        else:
            wash_ids = (
                sliding_norm.loc[sliding_norm["pkpd_epoch"] == "washout", "event_id"].unique().tolist()
            )
            sliding_norm = _restore_sliding_dtypes(
                detrend_rundown(
                    sliding_norm,
                    sliding_anchor,
                    value_column="firing_rate_hz",
                    entity_columns=("recording_id", "unit_id"),
                    method=applied_detrend,
                    washout_event_ids=wash_ids,
                )
            )
        effect_col = "firing_rate_hz_detrended_log2fc"
    elif applied_detrend == "vehicle_cohort_curve":
        if "treatment_arm" not in rec_meta_all.columns:
            raise ValueError(
                "recordings metadata must include a 'treatment_arm' column for vehicle_cohort_curve detrending"
            )
        veh_meta = rec_meta_all.loc[rec_meta_all["treatment_arm"].astype(str) == str(vehicle_arm)]
        if veh_meta.empty:
            raise ValueError(
                f"No recordings found in treatment_arm={vehicle_arm!r} for vehicle_cohort_curve detrending"
            )
        sliding_ref_source = _filter_duplicates_per_recording(sliding_norm, dup_excl_keys or set())
        veh_groups = set(veh_meta["group"].astype(str)) if "group" in veh_meta.columns else set()
        if len(veh_groups) >= 2 or is_factorial:
            detrended_parts: list[pd.DataFrame] = []
            for _, grp_meta in rec_meta_all.groupby("group", sort=False, observed=True):
                grp_recs = set(grp_meta["recording_id"].astype(str))
                grp_sliding = sliding_norm.loc[sliding_norm["recording_id"].astype(str).isin(grp_recs)].copy()
                if grp_sliding.empty:
                    continue
                grp_veh_recs = set(
                    grp_meta.loc[
                        grp_meta["treatment_arm"].astype(str) == str(vehicle_arm), "recording_id"
                    ].astype(str)
                )
                grp_veh_ref = sliding_ref_source.loc[
                    sliding_ref_source["recording_id"].astype(str).isin(grp_veh_recs)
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
                    grp_sliding["firing_rate_hz_vehicle_adjusted_log2fc"] = np.nan
                    grp_sliding["vehicle_match_n_obs"] = 0
                    grp_sliding["vehicle_match_status"] = "unmatched_no_vehicle_group"
                    grp_sliding["rundown_detrend_method"] = "vehicle_cohort_curve"
                    detrended_parts.append(grp_sliding)
            sliding_norm = _restore_sliding_dtypes(_safe_concat(detrended_parts))
        else:
            veh_recs = set(veh_meta["recording_id"].astype(str))
            veh_ref = sliding_ref_source.loc[
                sliding_ref_source["recording_id"].astype(str).isin(veh_recs)
            ].copy()
            if veh_ref.empty:
                raise ValueError(
                    f"No curated-unit sliding rows found in treatment_arm={vehicle_arm!r} "
                    "for vehicle_cohort_curve detrending"
                )
            sliding_norm = _restore_sliding_dtypes(
                detrend_rundown(
                    sliding_norm,
                    sliding_anchor,
                    value_column="firing_rate_hz",
                    entity_columns=("recording_id", "unit_id"),
                    method="vehicle_cohort_curve",
                    vehicle_reference_table=veh_ref,
                    stage_column="pkpd_epoch",
                    time_key_column="bin_rank",
                    recordings_metadata=rec_meta_all,
                )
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
    return sliding_norm, applied_detrend, effect_col, vehicle_alignment_audit


def _aggregate_subject_pkpd_and_kinetics(
    sliding_norm: pd.DataFrame,
    bundle: CanonicalMEABundle,
    engine: SubjectInferenceEngine,
    *,
    effect_col: str,
    passthrough_cols: tuple[str, ...],
    dup_excl_keys: set[tuple[str, str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute unit/subject PK/PD kinetics and subject-level aligned sliding timecourses."""
    unit_kin_rows: list[dict[str, Any]] = []
    for (rec_id, uid), grp in sliding_norm.groupby(
        ["recording_id", "unit_id"], sort=False, observed=True
    ):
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

    sliding_for_rollup = _filter_duplicates_per_recording(sliding_norm, dup_excl_keys or set())
    unit_kin_for_rollup = _filter_duplicates_per_recording(unit_kin_df, dup_excl_keys or set())

    subject_timecourse = engine.aggregate_to_inference_units(
        sliding_for_rollup,
        label_column="bin_rank",
        passthrough_recording_cols=passthrough_cols,
    ).rename(columns={"analysis_label": "bin_rank"})
    bin_epoch_map = (
        sliding_for_rollup.drop_duplicates("bin_rank").set_index("bin_rank")["pkpd_epoch"].to_dict()
    )
    subject_timecourse["pkpd_epoch"] = subject_timecourse["bin_rank"].map(bin_epoch_map)
    if "vehicle_match_status" in sliding_for_rollup.columns:
        rec_meta_cols = [
            c
            for c in ("recording_id", engine.unit_source_column, "group", *passthrough_cols)
            if c in engine.recordings.columns
        ]
        rec_lookup = engine.recordings[rec_meta_cols].drop_duplicates("recording_id").copy()
        rec_lookup["recording_id"] = rec_lookup["recording_id"].astype(str)
        rec_lookup["inference_unit_id"] = rec_lookup[engine.unit_source_column].astype(str).str.strip()
        status_work = sliding_for_rollup[["recording_id", "bin_rank", "vehicle_match_status"]].copy()
        status_work["recording_id"] = status_work["recording_id"].astype(str)
        status_join_cols = [
            c
            for c in ("inference_unit_id", "group", *passthrough_cols)
            if c in rec_lookup.columns and c in subject_timecourse.columns
        ]
        status_work = status_work.merge(
            rec_lookup[["recording_id", *status_join_cols]],
            on="recording_id",
            how="left",
        )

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

        status_keys = [*status_join_cols, "bin_rank"]
        subj_status = (
            status_work.groupby(status_keys, observed=True, dropna=False)["vehicle_match_status"]
            .agg(_summarize_bin_status)
            .reset_index()
        )
        subject_timecourse = subject_timecourse.merge(
            subj_status, on=status_keys, how="left"
        )
    subject_timecourse = subject_timecourse.sort_values(
        ["group", "inference_unit_id", "time_from_drug_onset_min"]
    )

    subject_kinetics = engine.aggregate_to_inference_units(
        unit_kin_for_rollup.assign(kinetics_scope="washin_pkpd"),
        label_column="kinetics_scope",
        passthrough_recording_cols=passthrough_cols,
    )
    if "tau_exp_estimable" in subject_kinetics.columns:
        subject_kinetics = subject_kinetics.rename(
            columns={"tau_exp_estimable": "estimable_tau_unit_fraction"}
        )
    return unit_kin_df, subject_timecourse, subject_kinetics


def _summarize_nonoverlapping_unit_epochs(
    sliding_norm: pd.DataFrame,
    engine: SubjectInferenceEngine,
    *,
    effect_col: str,
    overlapping_windows: bool,
    passthrough_cols: tuple[str, ...],
    applied_detrend: str = "none",
    dup_excl_keys: set[tuple[str, str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collapse non-overlapping windows into subject epoch summaries and paired contrasts."""
    epoch_work = _filter_duplicates_per_recording(sliding_norm, dup_excl_keys or set()).copy()
    epoch_work["contrast_epoch"] = epoch_work["pkpd_epoch"]
    for rec_id, r_grp in epoch_work.groupby("recording_id", sort=False, observed=True):
        d_sub = r_grp.loc[r_grp["pkpd_epoch"] == "drug"]
        if not d_sub.empty:
            mid_t = 0.5 * (float(d_sub["center_s"].min()) + float(d_sub["center_s"].max()))
            late_mask = (
                (epoch_work["recording_id"] == rec_id)
                & (epoch_work["pkpd_epoch"] == "drug")
                & (epoch_work["center_s"] >= mid_t - 1e-9)
            )
            early_mask = (
                (epoch_work["recording_id"] == rec_id)
                & (epoch_work["pkpd_epoch"] == "drug")
                & (epoch_work["center_s"] < mid_t - 1e-9)
            )
            epoch_work.loc[late_mask, "contrast_epoch"] = "drug_steady_state"
            epoch_work.loc[early_mask, "contrast_epoch"] = "drug_onset"

    skip_cols = {
        "recording_id",
        "unit_id",
        "contrast_epoch",
        "event_id",
        "window_id",
        "parent_event_id",
        "pkpd_epoch",
        "bin_rank",
    }
    num_epoch_cols = [
        c
        for c in epoch_work.columns
        if c not in skip_cols
        and pd.api.types.is_numeric_dtype(epoch_work[c])
        and not pd.api.types.is_bool_dtype(epoch_work[c])
    ]
    unit_epoch_rows: list[dict[str, Any]] = []
    has_vd = "valid_duration_s" in epoch_work.columns
    for (r_k, u_k, ep_k), e_grp in epoch_work.groupby(
        ["recording_id", "unit_id", "contrast_epoch"], sort=False, observed=True
    ):
        e_use = e_grp
        if "estimable" in e_use.columns:
            e_est = e_use.loc[e_use["estimable"].fillna(False).astype(bool)]
            e_use = e_est
        if overlapping_windows and {"start_s", "stop_s"} <= set(e_use.columns) and len(e_use) > 1:
            e_sorted = e_use.sort_values(["start_s", "stop_s"])
            starts_a = pd.to_numeric(e_sorted["start_s"], errors="coerce").to_numpy(float)
            stops_a = pd.to_numeric(e_sorted["stop_s"], errors="coerce").to_numpy(float)
            keep_pos: list[int] = []
            last_stop = -np.inf
            for pos_i in range(len(e_sorted)):
                if (
                    np.isfinite(starts_a[pos_i])
                    and np.isfinite(stops_a[pos_i])
                    and starts_a[pos_i] >= last_stop - 1e-9
                ):
                    keep_pos.append(pos_i)
                    last_stop = float(stops_a[pos_i])
            if keep_pos:
                e_use = e_sorted.iloc[keep_pos]

        row_out: dict[str, Any] = {
            "recording_id": str(r_k),
            "unit_id": str(u_k),
            "contrast_epoch": str(ep_k),
        }
        if e_use.empty:
            for col in num_epoch_cols:
                row_out[col] = float("nan")
            unit_epoch_rows.append(row_out)
            continue
        w_arr = (
            pd.to_numeric(e_use["valid_duration_s"], errors="coerce")
            .fillna(0.0)
            .clip(lower=0.0)
            .to_numpy(float)
            if has_vd
            else np.ones(len(e_use), dtype=float)
        )
        for col in num_epoch_cols:
            if col == "firing_rate_hz_baseline":
                vals_b = pd.to_numeric(e_use[col], errors="coerce").dropna()
                row_out[col] = float(vals_b.iloc[0]) if not vals_b.empty else float("nan")
                continue
            v_arr = pd.to_numeric(e_use[col], errors="coerce").to_numpy(float)
            fin = np.isfinite(v_arr)
            if not np.any(fin):
                row_out[col] = float("nan")
            elif col in {"n_spikes", "valid_duration_s", "declared_duration_s"}:
                row_out[col] = float(np.sum(v_arr[fin]))
            else:
                w_sub = w_arr[fin]
                row_out[col] = (
                    float(np.average(v_arr[fin], weights=w_sub))
                    if np.sum(w_sub) > 0.0
                    else float(np.mean(v_arr[fin]))
                )
        if (
            "n_spikes" in row_out
            and "valid_duration_s" in row_out
            and np.isfinite(row_out["n_spikes"])
            and np.isfinite(row_out["valid_duration_s"])
            and row_out["valid_duration_s"] > 0.0
        ):
            row_out["firing_rate_hz"] = float(row_out["n_spikes"]) / float(row_out["valid_duration_s"])
        unit_epoch_rows.append(row_out)

    subject_epochs = engine.aggregate_to_inference_units(
        pd.DataFrame(unit_epoch_rows),
        label_column="contrast_epoch",
        passthrough_recording_cols=passthrough_cols,
    )
    present_epochs = set(subject_epochs["analysis_label"].astype(str))
    contrasts = [
        pair
        for pair in (("baseline", "drug_steady_state"), ("baseline", "washout"))
        if set(pair) <= present_epochs
    ]
    strat_cols = tuple(
        c
        for c in ("group", "treatment_arm")
        if c in subject_epochs.columns
        and subject_epochs[c].dropna().astype(str).str.strip().replace("", np.nan).dropna().nunique() > 1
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
    if (
        not contrast_df.empty
        and applied_detrend in {"baseline_washout_linear", "baseline_washout_loglinear"}
        and {"endpoint", "reference", "comparison"} <= set(contrast_df.columns)
    ):
        taut_mask = (
            contrast_df["endpoint"].astype(str).eq("firing_rate_hz_detrended_log2fc")
            & (
                (
                    contrast_df["reference"].astype(str).eq("baseline")
                    & contrast_df["comparison"].astype(str).eq("washout")
                )
                | (
                    contrast_df["reference"].astype(str).eq("washout")
                    & contrast_df["comparison"].astype(str).eq("baseline")
                )
            )
        )
        if taut_mask.any():
            contrast_df.loc[taut_mask, "p_value"] = np.nan
            if "test_status" in contrast_df.columns:
                contrast_df.loc[taut_mask, "test_status"] = "withheld_washout_anchor_tautology"
    if not contrast_df.empty and "p_value" in contrast_df.columns:
        contrast_df = _bh_adjust_tiered(contrast_df)
    return subject_epochs, contrast_df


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
    _phase_recordings: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run mask-exact sliding-window PK/PD kinetics and subject-level inference."""
    drug_phase = str(drug_phase).strip() if drug_phase is not None and str(drug_phase).strip() else None
    bundle = (
        bundle_or_derivatives
        if isinstance(bundle_or_derivatives, CanonicalMEABundle)
        else load_canonical_bundle(bundle_or_derivatives, verify_hashes=True)
    )
    # Multi-dose convenience mode: `--drug-phase all` analyzes every distinct drug phase cleanly
    if drug_phase is not None and drug_phase.lower() == "all":
        coverage = drug_phase_coverage(bundle.events)
        drug_phases_found = list(coverage)
        for label, ids in coverage.items():
            if len(set(ids)) != len(ids):
                raise ValueError(f"Repeated dose label {label!r}. Assign distinct phase names per recording.")
        if not drug_phases_found:
            raise ValueError("No drug phases discovered for `--drug-phase all`.")
        if len(drug_phases_found) == 1:
            drug_phase = drug_phases_found[0]
            _phase_recordings = tuple(coverage[drug_phase])
        else:
            target = _validate_safe_output_dir(output_dir, bundle.derivatives)
            target.parent.mkdir(parents=True, exist_ok=True)
            out_root = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging_", dir=target.parent))
            children: dict[str, str] = {}
            try:
                per_phase_res: dict[str, Any] = {}
                kin_parts: list[pd.DataFrame] = []
                for d_ph in drug_phases_found:
                    safe_ph = "".join(ch if ch.isalnum() or ch in "._-+" else "_" for ch in d_ph)
                    sub_out = out_root / f"phase_{safe_ph}"
                    if sub_out.exists():
                        raise ValueError("Drug phase names collide after conversion to safe directory names.")
                    r_p = run_sliding_window_pkpd(
                        bundle,
                        sub_out,
                        window_s=window_s,
                        step_s=step_s,
                        min_valid_fraction=min_valid_fraction,
                        detrend_method=detrend_method,
                        vehicle_arm=vehicle_arm,
                        drug_phase=d_ph,
                        _phase_recordings=tuple(coverage[d_ph]),
                        quality_tiers=quality_tiers,
                        minimum_n_for_test=minimum_n_for_test,
                    )
                    per_phase_res[d_ph] = r_p
                    children[d_ph] = sub_out.name
                    sk_p = pd.read_parquet(sub_out / "subject_pkpd_kinetics.parquet")
                    sk_p.insert(0, "drug_phase_tested", d_ph)
                    kin_parts.append(sk_p)
                combined_kin = _safe_concat(kin_parts)
                _write_pair(out_root, "multi_phase_subject_pkpd_kinetics", combined_kin)
                (out_root / "report.md").write_text(
                    "# Multi-Phase Sliding-Window PK/PD Summary (`--drug-phase all`)\n\n"
                    + f"- Drug phases analyzed separately: `{drug_phases_found}`\n\n"
                    + "```text\n"
                    + combined_kin.to_string(index=False)
                    + "\n```\n",
                    encoding="utf-8",
                )
                for result in per_phase_res.values():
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
                    out_root / "run_manifest.json", command="playbook:multi-phase-pkpd",
                    inputs=[bundle_lock_path(bundle.derivatives)],
                    config={"quality_tiers": list(quality_tiers), "minimum_n_for_test": minimum_n_for_test,
                            "phases": drug_phases_found},
                    extra={"phase_runs": children,
                           "child_manifest_sha256": {p: full_sha256(out_root / d / "run_manifest.json")
                                                     for p, d in children.items()}},
                )
                _commit_staged_directory(out_root, target)
            finally:
                if out_root.exists():
                    shutil.rmtree(out_root, ignore_errors=True)
            return {
                "playbook": "sliding_window_pkpd",
                "mode": "multi_phase_all",
                "output_dir": str(target),
                "drug_phases_analyzed": drug_phases_found,
                "per_phase_results": per_phase_res,
            }

    out = _validate_safe_output_dir(output_dir, bundle.derivatives)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging_", dir=str(out.parent)))
    try:
        eff_step_s = float(window_s if step_s is None else step_s)
        overlapping_windows = eff_step_s < float(window_s) - 1e-9

        selected = tuple(bundle.recording_ids) if _phase_recordings is None else _phase_recordings
        selected_events = bundle.events.loc[bundle.events["recording_id"].astype(str).isin(selected)]
        event_anchor = BaselineAnchor.from_events(selected_events)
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
        declared_windows_by_recording: dict[str, list[str]] = {}
        dup_excl_keys: set[tuple[str, str]] = set()

        for rec_id in selected:
            measured, rec_base, proto_base, proto_wash, declared_ids, rec_dups = (
                _measure_recording_sliding_windows(
                    bundle,
                    rec_id,
                    event_anchor,
                    base_parent_keys,
                    window_s=window_s,
                    eff_step_s=eff_step_s,
                    min_valid_fraction=min_valid_fraction,
                    drug_phase=drug_phase,
                    quality_tiers=quality_tiers,
                    overlapping_windows=overlapping_windows,
                )
            )
            dup_excl_keys.update(rec_dups)
            sliding_base_rows.extend(rec_base)
            if proto_base is not None:
                proto_base_parts.append(proto_base)
            if proto_wash is not None:
                proto_wash_parts.append(proto_wash)
            if measured is not None:
                declared_windows_by_recording[str(rec_id)] = declared_ids
                sliding_parts.append(measured)

        if not sliding_parts or not sliding_base_rows:
            raise ValueError("No estimable sliding windows could be constructed across the cohort.")
        sliding_df = _safe_concat(sliding_parts)
        if sliding_df.empty:
            raise ValueError(
                "No curated units found across any recording in the bundle for sliding-window PK/PD analysis."
            )

        sliding_anchor = BaselineAnchor(baseline_events=_safe_concat(sliding_base_rows))
        sliding_norm = _normalize_sliding_baseline_windows(
            sliding_df,
            sliding_anchor,
            event_anchor,
            proto_base_parts,
            overlapping_windows=overlapping_windows,
        )
        sliding_norm, applied_detrend, effect_col, vehicle_alignment_audit = (
            _detrend_sliding_pkpd_windows(
                sliding_norm,
                bundle,
                sliding_anchor,
                event_anchor,
                proto_base_parts,
                proto_wash_parts,
                detrend_method=detrend_method,
                vehicle_arm=vehicle_arm,
                overlapping_windows=overlapping_windows,
                dup_excl_keys=dup_excl_keys,
            )
        )
        _write_pair(stage_dir, "unit_sliding_pkpd_timecourse", sliding_norm)

        engine = SubjectInferenceEngine(
            bundle.recordings, inference_unit="auto", minimum_n_for_test=minimum_n_for_test
        )
        passthrough_cols = ("treatment_arm",) if "treatment_arm" in bundle.recordings.columns else ()
        unit_kin_df, subject_timecourse, subject_kinetics = _aggregate_subject_pkpd_and_kinetics(
            sliding_norm,
            bundle,
            engine,
            effect_col=effect_col,
            passthrough_cols=passthrough_cols,
            dup_excl_keys=dup_excl_keys,
        )
        _write_pair(stage_dir, "unit_pkpd_kinetics", unit_kin_df)
        _write_pair(stage_dir, "subject_sliding_pkpd_timecourse", subject_timecourse)
        _write_pair(stage_dir, "subject_pkpd_kinetics", subject_kinetics)

        subject_epochs, contrast_df = _summarize_nonoverlapping_unit_epochs(
            sliding_norm,
            engine,
            effect_col=effect_col,
            overlapping_windows=overlapping_windows,
            passthrough_cols=passthrough_cols,
            applied_detrend=applied_detrend,
            dup_excl_keys=dup_excl_keys,
        )
        _write_pair(stage_dir, "subject_epoch_summary", subject_epochs)
        if not contrast_df.empty:
            _write_pair(stage_dir, "subject_pkpd_contrasts", contrast_df)

        raw_figures = _render_pkpd_figure(
            stage_dir, subject_timecourse, effect_col=effect_col, subject_kinetics=subject_kinetics
        )
        figures = [str(p).replace(str(stage_dir), str(out)) for p in raw_figures]
        expected_subject_stage_pairs = {
            str(subj): sorted(set(s_grp["analysis_label"].astype(str)))
            for subj, s_grp in subject_epochs.groupby("inference_unit_id", sort=True, observed=True)
        }
        report_lines = [
            "# Multi-Scale Sliding-Window PK/PD Kinetics",
            "",
            f"- Inference unit: `{engine.inference_unit_type}` (N recordings = {len(selected)}, sliding window = {float(window_s):g}s, step = {eff_step_s:g}s)",
            f"- Rundown detrending applied: `{applied_detrend}` (`effect_column={effect_col}`)",
            "- Non-estimable windows (`valid_fraction < min_valid_fraction`) are preserved as NaN and excluded from epoch/kinetics aggregation.",
            "",
            f"- Included recordings: {', '.join(sorted(selected))}",
            f"- Omitted without this phase: {', '.join(sorted(set(bundle.recording_ids) - set(selected))) or 'none'}",
            "## Subject PK/PD Kinetics Summary",
            "",
            *(
                ["```text", subject_kinetics.to_string(index=False, max_cols=None, max_colwidth=None), "```"]
                if not subject_kinetics.empty
                else ["(empty)"]
            ),
            "",
        ]
        (stage_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

        write_run_manifest(
            stage_dir / "run_manifest.json",
            command="playbook:sliding-window-pkpd",
            inputs=[bundle_lock_path(bundle.derivatives)],
            config={
                "playbook": "sliding_window_pkpd",
                "window_s": float(window_s),
                "step_s": eff_step_s,
                "min_valid_fraction": float(min_valid_fraction),
                "detrend_method_requested": detrend_method,
                "detrend_method_applied": applied_detrend,
                "vehicle_arm": vehicle_arm,
                "drug_phase": drug_phase,
                "quality_tiers": list(quality_tiers),
                "minimum_n_for_test": minimum_n_for_test,
            },
            extra={
                "inference_unit_type": engine.inference_unit_type,
                "n_recordings": len(selected),
                "declared_subset_scope": {
                    "recordings": sorted(selected),
                    "rationale": f"Use only recordings with the requested drug phase {drug_phase!r}."
                },
                "detrend_method_applied": applied_detrend,
                "effect_column": effect_col,
                "declared_windows_by_recording": declared_windows_by_recording,
                "expected_analysis_labels": sorted(set(subject_epochs["analysis_label"].astype(str))),
                "expected_subject_stage_pairs": expected_subject_stage_pairs,
                **vehicle_alignment_audit,
                "figures": figures,
            },
        )
        _commit_staged_directory(stage_dir, out)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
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
