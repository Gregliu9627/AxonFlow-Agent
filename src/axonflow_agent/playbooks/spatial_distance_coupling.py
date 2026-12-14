"""Personalized Playbook 3: Translation/Rotation-Invariant Spatial Distance Coupling C(d).

Replaces fragile rigid cortical layer assignments (which fail when acute slices are
mounted at varying XY offsets, angles, or tissue deformations on a MaxOne chip)
with strictly translation- and rotation-invariant spatial network metrics:

1. Pairwise Euclidean distance `distance_um` paired with mask-exact `STTC` (`compute_sttc_edges`).
2. Distance-binned coupling profile `C(d)`:
   - `short_local_mean_sttc` (`< 150 µm`),
   - `medium_mesoscale_mean_sttc` (`150–500 µm`),
   - `long_range_mean_sttc` (`> 500 µm`),
   - `local_minus_long_sttc`, equal-width annulus-hardened `lambda_decay_um`,
   - survivorship-free longitudinal `common_pair_*_mean_sttc` across pairs estimable in every phase.
3. Firing-rate-weighted active spatial radius of gyration `active_radius_gyration_um`
   and normalized `active_to_array_rg_ratio` relative to `routed_array_radius_gyration_um`.
4. Subject-level aggregation & paired contrasts via `SubjectInferenceEngine`.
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
from maxone_mea.contracts import read_table
from maxone_mea.downstream import (
    BaselineAnchor,
    CanonicalMEABundle,
    ExposureClock,
    SubjectInferenceEngine,
    bh_adjust,
    bundle_lock_path,
    load_canonical_bundle,
)
from maxone_mea.intervals import normalize_id_series
from maxone_mea.network import compute_sttc_edges
from maxone_mea.provenance import write_run_manifest
from scipy.optimize import curve_fit
from scipy.stats import theilslopes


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


def _bh_adjust_spatial_tiered(
    df: pd.DataFrame, *, viability_labels: set[str] | None = None
) -> pd.DataFrame:
    out = df.copy()
    if out.empty or "p_value" not in out.columns:
        return out
    derived_eps = {
        "local_minus_long_sttc",
        "common_pair_local_minus_long_sttc",
        "active_to_array_rg_ratio",
    }
    out["endpoint_tier"] = [
        "secondary_derived" if str(ep) in derived_eps else "primary"
        for ep in out["endpoint"].astype(str)
    ]
    v_set = viability_labels or set()
    is_viab = (
        out["reference"].astype(str).isin(v_set) | out["comparison"].astype(str).isin(v_set)
        if {"reference", "comparison"} <= set(out.columns)
        else pd.Series(False, index=out.index)
    )
    out["_is_viab"] = is_viab.astype(bool)
    out["fdr_q_value"] = np.nan
    strat_cols = [c for c in ("group", "treatment_arm") if c in out.columns]
    by_cols = [*strat_cols, "_is_viab", "endpoint_tier"]
    by_key: str | list[str] = by_cols[0] if len(by_cols) == 1 else by_cols
    for idx in out.groupby(by_key, sort=False, observed=True).groups.values():
        out.loc[idx, "fdr_q_value"] = bh_adjust(pd.to_numeric(out.loc[idx, "p_value"], errors="coerce"))
    return out.drop(columns=["_is_viab"])


def _resolve_unit_coordinates_um(
    bundle: CanonicalMEABundle,
    rec_id: str,
    units_df: pd.DataFrame,
) -> pd.DataFrame:
    """Resolve `(unit_id, x_um, y_um)` sequentially across metrics, waveform features, and channel_qc."""
    resolved = pd.DataFrame({"unit_id": units_df["unit_id"].astype(str).drop_duplicates().to_numpy()})
    resolved["x_um"] = np.nan
    resolved["y_um"] = np.nan
    coord_pairs = (
        ("x_um", "y_um"),
        ("unit_x_um", "unit_y_um"),
        ("main_channel_x_um", "main_channel_y_um"),
        ("x", "y"),
    )

    def _fill_from_frame(src: pd.DataFrame) -> None:
        if src is None or src.empty or "unit_id" not in src.columns:
            return
        for x_col, y_col in coord_pairs:
            if resolved[["x_um", "y_um"]].notna().all().all():
                return
            if x_col not in src.columns or y_col not in src.columns:
                continue
            cand = pd.DataFrame(
                {
                    "unit_id": src["unit_id"].astype(str),
                    "_cx": pd.to_numeric(src[x_col], errors="coerce"),
                    "_cy": pd.to_numeric(src[y_col], errors="coerce"),
                }
            ).dropna(subset=["_cx", "_cy"]).drop_duplicates("unit_id")
            if cand.empty:
                continue
            merged = resolved.merge(cand, on="unit_id", how="left")
            missing = resolved["x_um"].isna() | resolved["y_um"].isna()
            can_fill = missing & merged["_cx"].notna() & merged["_cy"].notna()
            if can_fill.any():
                resolved.loc[can_fill, "x_um"] = merged.loc[can_fill, "_cx"].to_numpy(float)
                resolved.loc[can_fill, "y_um"] = merged.loc[can_fill, "_cy"].to_numpy(float)

    _fill_from_frame(units_df)

    wf_df: pd.DataFrame | None = None
    if not resolved[["x_um", "y_um"]].notna().all().all():
        if hasattr(bundle, "waveform_features"):
            wf_df = bundle.waveform_features(rec_id)
        else:
            wf_info = bundle.entry(rec_id).get("artifacts", {}).get("waveform_features")
            if wf_info:
                wf_path = bundle._resolve_confined(
                    str(wf_info["relpath"]),
                    f"{rec_id}:waveform_features",
                )
                if wf_path.is_file():
                    wf_df = read_table(wf_path)
        if wf_df is not None and not wf_df.empty:
            wf_df = wf_df.copy()
            wf_df["unit_id"] = wf_df["unit_id"].astype(str)
            _fill_from_frame(wf_df)

    if not resolved[["x_um", "y_um"]].notna().all().all():
        qc = bundle.channel_qc(rec_id).copy()
        if {"channel_id", "x_um", "y_um"} <= set(qc.columns):
            qc["channel_id"] = normalize_id_series(qc["channel_id"])
            qc_xy = (
                qc[["channel_id", "x_um", "y_um"]]
                .assign(
                    _cx=lambda d: pd.to_numeric(d["x_um"], errors="coerce"),
                    _cy=lambda d: pd.to_numeric(d["y_um"], errors="coerce"),
                )[["channel_id", "_cx", "_cy"]]
                .dropna(subset=["_cx", "_cy"])
                .drop_duplicates("channel_id")
            )
            for source_df in (units_df, wf_df):
                if source_df is None or resolved[["x_um", "y_um"]].notna().all().all():
                    continue
                for ch_col in ("extremum_channel_id", "main_channel_id", "channel_id"):
                    if ch_col not in source_df.columns or resolved[["x_um", "y_um"]].notna().all().all():
                        continue
                    u_ch = (
                        pd.DataFrame(
                            {
                                "unit_id": source_df["unit_id"].astype(str),
                                "channel_id": normalize_id_series(source_df[ch_col]),
                            }
                        )
                        .drop_duplicates("unit_id")
                        .merge(qc_xy, on="channel_id", how="left")
                        .dropna(subset=["_cx", "_cy"])
                    )
                    if u_ch.empty:
                        continue
                    merged = resolved.merge(u_ch[["unit_id", "_cx", "_cy"]], on="unit_id", how="left")
                    missing = resolved["x_um"].isna() | resolved["y_um"].isna()
                    can_fill = missing & merged["_cx"].notna() & merged["_cy"].notna()
                    if can_fill.any():
                        resolved.loc[can_fill, "x_um"] = merged.loc[can_fill, "_cx"].to_numpy(float)
                        resolved.loc[can_fill, "y_um"] = merged.loc[can_fill, "_cy"].to_numpy(float)

    return resolved


def _estimate_spatial_decay_slope_per_mm(
    dist_um: np.ndarray,
    sttc_vals: np.ndarray,
    *,
    min_pair_distance_um: float = 15.0,
    max_pairs_for_theilslopes: int = 4000,
) -> float:
    """Robust Theil-Sen slope of STTC per +1 mm spatial separation (`d(STTC) / d(mm)`)."""
    valid = np.isfinite(dist_um) & np.isfinite(sttc_vals) & (dist_um >= float(min_pair_distance_um))
    d = dist_um[valid] / 1000.0
    v = sttc_vals[valid]
    if len(d) < 3 or float(np.std(d)) < 1e-6:
        return float("nan")
    # Cap pair count deterministically before O(M^2) Theil-Sen pairwise slope allocation
    cap = max(100, int(max_pairs_for_theilslopes))
    if len(d) > cap:
        order = np.lexsort((v, d))
        idx = order[np.linspace(0, len(order) - 1, cap, dtype=int)]
        d = d[idx]
        v = v[idx]
    res = theilslopes(v, d)
    return float(res.slope)


def _estimate_exponential_decay_lambda_um(
    dist_um: np.ndarray,
    sttc_vals: np.ndarray,
    *,
    min_pair_distance_um: float = 15.0,
) -> float:
    """Untrimmed nonlinear exponential spatial decay constant `C(d) = c_inf + C0 * exp(-d / lambda)`.

    Fits across ALL finite pairs with `d >= min_pair_distance_um` (including near-zero
    and negative STTC values) to avoid upward selection bias from `sttc > 0.01` truncation.
    Requires R^2 >= 0.25 (or equal-width annulus binned median R^2 >= 0.50) and an interior
    `lambda` away from the [1, 10_000] um bounds.
    """
    valid = np.isfinite(dist_um) & np.isfinite(sttc_vals) & (dist_um >= float(min_pair_distance_um))
    d = dist_um[valid].astype(float)
    v = sttc_vals[valid].astype(float)
    if len(d) < 4 or float(np.std(d)) < 10.0:
        return float("nan")

    min_lam = 1.0
    max_lam = 10_000.0
    short_mask = d <= float(np.percentile(d, 25))
    long_mask = d >= float(np.percentile(d, 75))
    c_inf_init = float(np.clip(np.nanmedian(v[long_mask]) if np.any(long_mask) else 0.0, -0.20, 0.90))
    short_med = float(np.nanmedian(v[short_mask])) if np.any(short_mask) else float(np.nanmax(v))
    c0_init = float(np.clip(short_med - c_inf_init, 0.02, 1.5))
    lam_init = float(np.clip(np.nanmedian(d), 25.0, 2000.0))

    def _exp_2p(dist: np.ndarray, c0: float, lam: float) -> np.ndarray:
        return c0 * np.exp(-dist / np.maximum(lam, 1e-3))

    def _exp_3p(dist: np.ndarray, c0: float, lam: float, c_inf: float) -> np.ndarray:
        return c_inf + c0 * np.exp(-dist / np.maximum(lam, 1e-3))

    def _fit_curve(
        x_arr: np.ndarray,
        y_arr: np.ndarray,
        *,
        min_r2: float,
        min_c0: float,
    ) -> float:
        try:
            if len(x_arr) >= 6:
                popt, _ = curve_fit(
                    _exp_3p,
                    x_arr,
                    y_arr,
                    p0=[c0_init, lam_init, c_inf_init],
                    bounds=([1e-4, min_lam, -0.25], [2.0, max_lam, 0.95]),
                    maxfev=5000,
                )
                c0_hat, lam_hat, c_inf_hat = float(popt[0]), float(popt[1]), float(popt[2])
                pred = _exp_3p(x_arr, c0_hat, lam_hat, c_inf_hat)
            else:
                popt, _ = curve_fit(
                    _exp_2p,
                    x_arr,
                    y_arr,
                    p0=[max(0.02, short_med), lam_init],
                    bounds=([1e-4, min_lam], [2.0, max_lam]),
                    maxfev=4000,
                )
                c0_hat, lam_hat = float(popt[0]), float(popt[1])
                pred = _exp_2p(x_arr, c0_hat, lam_hat)
            if not (np.isfinite(c0_hat) and np.isfinite(lam_hat)):
                return float("nan")
            if c0_hat < min_c0 or not (min_lam * 1.05 < lam_hat < max_lam * 0.95):
                return float("nan")
            ss_tot = float(np.sum((y_arr - float(np.mean(y_arr))) ** 2))
            ss_res = float(np.sum((y_arr - pred) ** 2))
            if ss_tot <= 1e-12 or (1.0 - ss_res / ss_tot) < min_r2:
                return float("nan")
            return lam_hat
        except (RuntimeError, ValueError, TypeError, FloatingPointError):
            return float("nan")

    # Equal-width distance-annulus binned medians are primary when >=15 pairs populate >=5 annuli
    # (prevents quadratic 2D pair-density growth at large distances from overwhelming short-range decay);
    # falls back to raw pair fit for sparse recordings (<15 pairs or <5 populated annuli).
    if len(d) >= 15:
        n_qbins = min(10, max(6, len(d) // 5))

        def _bin_medians(edge_arr: np.ndarray) -> tuple[list[float], list[float]]:
            if len(edge_arr) < 6:
                return [], []
            b_idx = np.clip(np.digitize(d, edge_arr[1:-1], right=True), 0, len(edge_arr) - 2)
            db: list[float] = []
            vb: list[float] = []
            for b in range(len(edge_arr) - 1):
                m = b_idx == b
                if int(np.count_nonzero(m)) >= 2:
                    db.append(float(np.median(d[m])))
                    vb.append(float(np.median(v[m])))
            return db, vb

        edges_eq = np.linspace(float(np.min(d)), float(np.max(d)), n_qbins + 1)
        d_bins, v_bins = _bin_medians(edges_eq)
        if len(d_bins) < 5 or float(np.std(d_bins)) < 10.0:
            edges_q = np.unique(np.quantile(d, np.linspace(0.0, 1.0, n_qbins + 1)))
            d_bins, v_bins = _bin_medians(edges_q)
        if len(d_bins) >= 5 and float(np.std(d_bins)) >= 10.0:
            ann_lam = _fit_curve(
                np.asarray(d_bins, dtype=float),
                np.asarray(v_bins, dtype=float),
                min_r2=0.50,
                min_c0=0.02,
            )
            if np.isfinite(ann_lam):
                return ann_lam
            # Fall back to raw pair fit only if strong raw R^2 is present
            return _fit_curve(d, v, min_r2=0.40, min_c0=0.02)

    return _fit_curve(d, v, min_r2=0.25, min_c0=0.01)


def _render_spatial_coupling_figure(
    out_dir: Path,
    subject_bins: pd.DataFrame,
    *,
    min_pair_distance_um: float = 15.0,
    short_max_um: float = 150.0,
    medium_max_um: float = 500.0,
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
    stem = "spatial_distance_coupling_profile"
    if subject_bins.empty:
        return []

    try:
        with publication_style_context():
            import matplotlib.pyplot as plt

            bin_labels = [
                f"Short\n({min_pair_distance_um:g}–{short_max_um:g} µm)",
                f"Medium\n({short_max_um:g}–{medium_max_um:g} µm)",
                f"Long\n(>{medium_max_um:g} µm)",
            ]
            plot_df, stratum_col, strata = resolve_stratum_column(subject_bins)
            palette = build_cohort_palette(strata)
            phases = list(dict.fromkeys(plot_df["analysis_label"].astype(str)))
            linestyles = ("-", "--", ":", "-.")
            markers = ("o", "s", "^", "D")

            fig, (ax_cd, ax_cp) = plt.subplots(
                1,
                2,
                figsize=(12.2, 4.5),
                gridspec_kw={"width_ratios": [1.3, 1.0]},
            )

            # Panel A: Distance-binned C(d) encoded cleanly by stratum=color and phase=linestyle/marker
            plotted_any = False
            for s_name in strata:
                color = palette[s_name]
                for p_idx, ph_name in enumerate(phases):
                    sub = plot_df.loc[
                        (plot_df[stratum_col].astype(str) == s_name)
                        & (plot_df["analysis_label"].astype(str) == ph_name)
                    ]
                    if sub.empty:
                        continue
                    n_subj = int(sub["inference_unit_id"].nunique())
                    xs, meds, q25s, q75s = [], [], [], []
                    for b_idx, col in enumerate(
                        ("short_local_mean_sttc", "medium_mesoscale_mean_sttc", "long_range_mean_sttc")
                    ):
                        if col not in sub.columns:
                            continue
                        vals = pd.to_numeric(sub[col], errors="coerce").dropna().to_numpy(float)
                        if len(vals):
                            xs.append(b_idx)
                            meds.append(float(np.median(vals)))
                            q25s.append(float(np.percentile(vals, 25)))
                            q75s.append(float(np.percentile(vals, 75)))
                    if xs:
                        lbl = f"{s_name} · {ph_name} (n={n_subj})" if len(strata) > 1 else f"{ph_name} (n={n_subj})"
                        ax_cd.plot(
                            xs,
                            meds,
                            marker=markers[p_idx % len(markers)],
                            linestyle=linestyles[p_idx % len(linestyles)],
                            linewidth=2.1,
                            color=color,
                            label=lbl,
                        )
                        if len(strata) * len(phases) <= 4:
                            ax_cd.fill_between(xs, q25s, q75s, color=color, alpha=0.11)
                        plotted_any = True

            ax_cd.set_xticks([0, 1, 2])
            ax_cd.set_xticklabels(bin_labels)
            ax_cd.set_ylabel("Pairwise STTC")
            ax_cd.set_title("A. Invariant Distance Coupling C(d)", pad=8)
            despine_axes(ax_cd, grid_axis="y")
            if plotted_any:
                place_smart_legend(ax_cd, outside_threshold=4, fontsize=7.8)

            # Panel B: Survivorship-free common-pair short-range STTC (or active Rg ratio) box+strip
            metric_b = (
                "common_pair_short_local_mean_sttc"
                if "common_pair_short_local_mean_sttc" in plot_df.columns
                and pd.to_numeric(plot_df["common_pair_short_local_mean_sttc"], errors="coerce").notna().any()
                else (
                    "short_local_mean_sttc"
                    if "short_local_mean_sttc" in plot_df.columns
                    and pd.to_numeric(plot_df["short_local_mean_sttc"], errors="coerce").notna().any()
                    else "active_to_array_rg_ratio"
                )
            )
            ylabel_b = (
                "Common-Pair Local STTC (<150 µm)"
                if metric_b == "common_pair_short_local_mean_sttc"
                else (
                    "Local STTC (<150 µm)"
                    if metric_b == "short_local_mean_sttc"
                    else "Active / Routed Array Radius Ratio"
                )
            )
            groups_data_b: list[tuple[str, np.ndarray, str]] = []
            phase_pal = build_cohort_palette(phases)
            if len(strata) == 1:
                for ph_name in phases[:6]:
                    vals = pd.to_numeric(
                        plot_df.loc[plot_df["analysis_label"].astype(str) == ph_name, metric_b],
                        errors="coerce",
                    ).to_numpy(float)
                    groups_data_b.append((ph_name, vals, phase_pal[ph_name]))
            else:
                focus_ph = next(
                    (p for p in phases if not p.strip().lower().startswith(("baseline", "settle"))),
                    phases[0],
                )
                for s_name in strata:
                    vals = pd.to_numeric(
                        plot_df.loc[
                            (plot_df[stratum_col].astype(str) == s_name)
                            & (plot_df["analysis_label"].astype(str) == focus_ph),
                            metric_b,
                        ],
                        errors="coerce",
                    ).to_numpy(float)
                    groups_data_b.append((s_name, vals, palette[s_name]))
            _draw_box_strip(
                ax_cp,
                groups_data_b,
                ylabel=ylabel_b,
                title="B. Replicate Local Coupling Distribution",
                zero_line=False,
            )

            fig.tight_layout(w_pad=2.4)
            return save_publication_figure(fig, fig_dir, stem, dpi=300)
    except (ImportError, OSError, RuntimeError, ValueError):
        svg_path = fig_dir / f"{stem}.svg"
        svg_path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="140">'
            '<rect width="100%" height="100%" fill="#f8fafc"/>'
            '<text x="20" y="60" font-family="sans-serif" font-size="14" fill="#0f172a">'
            "Spatial Distance Coupling Profile C(d)</text></svg>\n",
            encoding="utf-8",
        )
        return [str(svg_path)]


def _clean_text(val: object) -> str:
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    return str(val).strip()


def _summarize_recording_event_spatial_rows(
    rec_id: str,
    rec_ev: pd.DataFrame,
    clock: ExposureClock,
    measured: pd.DataFrame,
    edges_with_key: pd.DataFrame,
    common_pair_keys: set[tuple[str, str]],
    *,
    array_rg_um: float,
    min_pair_distance_um: float,
    dup_excl_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Summarize translation/rotation-invariant spatial coupling metrics per event for one recording."""
    rows: list[dict[str, Any]] = []
    for ev_row in rec_ev.itertuples(index=False):
        ev_id = str(ev_row.event_id)
        ev_edges = (
            edges_with_key.loc[
                (edges_with_key["event_id"].astype(str) == ev_id)
                & edges_with_key["estimable"].fillna(False).astype(bool)
                & ~edges_with_key["distance_bin"].isin(
                    {"excluded_near_zero_distance", "unknown_geometry"}
                )
            ]
            if not edges_with_key.empty
            else pd.DataFrame()
        )

        def _bin_mean(frame: pd.DataFrame, bin_name: str) -> float:
            if frame.empty:
                return float("nan")
            vals = frame.loc[frame["distance_bin"] == bin_name, "value"].to_numpy(float)
            return float(np.nanmean(vals)) if len(vals) else float("nan")

        long_df = (
            ev_edges.loc[ev_edges["distance_bin"] == "long_range"]
            if not ev_edges.empty
            else pd.DataFrame()
        )
        long_mean_dist = (
            float(np.nanmean(long_df["distance_um"].to_numpy(float)))
            if not long_df.empty
            else float("nan")
        )
        short_mean = _bin_mean(ev_edges, "short_local")
        med_mean = _bin_mean(ev_edges, "medium_mesoscale")
        long_mean = _bin_mean(ev_edges, "long_range")

        common_ev = (
            ev_edges.loc[ev_edges["_pair_key"].isin(common_pair_keys)]
            if (not ev_edges.empty and common_pair_keys)
            else pd.DataFrame()
        )
        c_short_mean = _bin_mean(common_ev, "short_local")
        c_med_mean = _bin_mean(common_ev, "medium_mesoscale")
        c_long_mean = _bin_mean(common_ev, "long_range")

        slope_mm = (
            _estimate_spatial_decay_slope_per_mm(
                ev_edges["distance_um"].to_numpy(float),
                ev_edges["value"].to_numpy(float),
                min_pair_distance_um=min_pair_distance_um,
            )
            if not ev_edges.empty
            else float("nan")
        )
        lambda_um = (
            _estimate_exponential_decay_lambda_um(
                ev_edges["distance_um"].to_numpy(float),
                ev_edges["value"].to_numpy(float),
                min_pair_distance_um=min_pair_distance_um,
            )
            if not ev_edges.empty
            else float("nan")
        )

        u_ev = measured.loc[measured["event_id"].astype(str) == ev_id]
        if dup_excl_ids and not u_ev.empty and "unit_id" in u_ev.columns:
            u_ev_filt = u_ev.loc[~u_ev["unit_id"].astype(str).isin(dup_excl_ids)]
            if not u_ev_filt.empty:
                u_ev = u_ev_filt
        valid_xy = u_ev.dropna(subset=["x_um", "y_um", "firing_rate_hz"])
        weights = np.maximum(0.0, valid_xy["firing_rate_hz"].to_numpy(float))
        if len(valid_xy) >= 2 and float(np.sum(weights)) > 0:
            xs = valid_xy["x_um"].to_numpy(float)
            ys = valid_xy["y_um"].to_numpy(float)
            cx = float(np.average(xs, weights=weights))
            cy = float(np.average(ys, weights=weights))
            rg_um = float(np.sqrt(np.average((xs - cx) ** 2 + (ys - cy) ** 2, weights=weights)))
        else:
            rg_um = float("nan")
        rg_ratio = (
            float(rg_um / array_rg_um)
            if (np.isfinite(rg_um) and np.isfinite(array_rg_um) and array_rg_um > 1e-6)
            else float("nan")
        )
        rows.append(
            {
                "recording_id": str(rec_id),
                "event_id": ev_id,
                "phase": _clean_text(ev_row.phase) or _clean_text(ev_row.condition),
                "condition": _clean_text(ev_row.condition) or _clean_text(ev_row.phase),
                "valid_duration_s": float(
                    clock.valid_duration(float(ev_row.start_s), float(ev_row.stop_s))
                ),
                "n_estimable_pairs": len(ev_edges),
                "n_common_estimable_pairs": len(common_ev),
                "short_local_mean_sttc": short_mean,
                "medium_mesoscale_mean_sttc": med_mean,
                "long_range_mean_sttc": long_mean,
                "long_range_mean_distance_um": long_mean_dist,
                "local_minus_long_sttc": (
                    short_mean - long_mean
                    if (np.isfinite(short_mean) and np.isfinite(long_mean))
                    else float("nan")
                ),
                "common_pair_short_local_mean_sttc": c_short_mean,
                "common_pair_medium_mesoscale_mean_sttc": c_med_mean,
                "common_pair_long_range_mean_sttc": c_long_mean,
                "common_pair_local_minus_long_sttc": (
                    c_short_mean - c_long_mean
                    if (np.isfinite(c_short_mean) and np.isfinite(c_long_mean))
                    else float("nan")
                ),
                "sttc_slope_per_mm": slope_mm,
                "lambda_decay_um": lambda_um,
                "active_radius_gyration_um": rg_um,
                "routed_array_radius_gyration_um": array_rg_um,
                "active_to_array_rg_ratio": rg_ratio,
            }
        )
    return rows


def _measure_single_recording_spatial_coupling(
    bundle: CanonicalMEABundle,
    rec_id: str,
    *,
    min_pair_distance_um: float,
    short_max_um: float,
    medium_max_um: float,
    sttc_dt_s: float,
    sttc_min_spikes: int,
    quality_tiers: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame | None, list[dict[str, Any]]]:
    """Compute unit rates, distance-binned STTC edges, and per-event spatial summaries for one recording."""
    dur_s = bundle.recording_duration_s(rec_id)
    bad = bundle.bad_intervals(rec_id)
    pulses = bundle.pulses(rec_id)
    qc = bundle.channel_qc(rec_id)
    good_ch = tuple(qc.loc[qc["is_good"], "channel_id"].astype(str))
    clock = ExposureClock(
        rec_id, dur_s, bad_intervals=bad, pulses=pulses, retained_channel_ids=good_ch
    )

    array_rg_um = float("nan")
    if {"is_good", "x_um", "y_um"} <= set(qc.columns):
        good_xy = (
            qc.loc[qc["is_good"].fillna(False).astype(bool), ["x_um", "y_um"]]
            .apply(pd.to_numeric, errors="coerce")
            .dropna()
        )
        if len(good_xy) >= 2:
            ax_x = good_xy["x_um"].to_numpy(float)
            ax_y = good_xy["y_um"].to_numpy(float)
            array_rg_um = float(
                np.sqrt(np.mean((ax_x - np.mean(ax_x)) ** 2 + (ax_y - np.mean(ax_y)) ** 2))
            )

    units_df = bundle.curated_units(rec_id, quality_tiers=quality_tiers)
    coords_df = _resolve_unit_coordinates_um(bundle, rec_id, units_df)
    coord_map = {
        str(r.unit_id): (float(r.x_um), float(r.y_um))
        for r in coords_df.itertuples(index=False)
        if np.isfinite(r.x_um) and np.isfinite(r.y_um)
    }

    trains = bundle.unit_spike_trains(rec_id, quality_tiers=quality_tiers, clean_only=True)
    rec_ev = bundle.events.loc[bundle.events["recording_id"].astype(str) == str(rec_id)].copy()
    rec_ev["recording_id"] = rec_ev["recording_id"].astype(str)
    rec_ev["event_id"] = rec_ev["event_id"].astype(str)
    if "phase" not in rec_ev.columns:
        rec_ev["phase"] = rec_ev["condition"]

    rec_ev_net = rec_ev.copy()
    rec_ev_net["start_s"] = pd.to_numeric(rec_ev_net["start_s"], errors="coerce").clip(
        lower=0.0, upper=float(dur_s)
    )
    rec_ev_net["stop_s"] = pd.to_numeric(rec_ev_net["stop_s"], errors="coerce").clip(
        lower=0.0, upper=float(dur_s)
    )
    rec_ev_net = rec_ev_net.loc[rec_ev_net["stop_s"] > rec_ev_net["start_s"]].copy()

    unit_ch_map = bundle.unit_channel_map(rec_id) or None
    measured = clock.measure_spike_trains(
        trains,
        rec_ev,
        entity_column="unit_id",
        window_id_column="event_id",
        entity_channels=unit_ch_map,
    ).merge(coords_df, on="unit_id", how="left")

    dup_excl_ids = (
        set(
            units_df.loc[
                units_df["duplicate_candidate_exclude"].fillna(False).astype(bool), "unit_id"
            ].astype(str)
        )
        if not units_df.empty and "duplicate_candidate_exclude" in units_df.columns
        else set()
    )
    sttc_trains = {uid: t for uid, t in trains.items() if str(uid) not in dup_excl_ids}
    if not sttc_trains and trains:
        sttc_trains = dict(trains)
    spike_rows = [
        pd.DataFrame(
            {"recording_id": str(rec_id), "unit_id": str(uid), "time_s": np.asarray(t, dtype=float)}
        )
        for uid, t in sttc_trains.items()
        if len(t)
    ]
    spikes_df = (
        pd.concat(spike_rows, ignore_index=True)
        if spike_rows
        else pd.DataFrame(columns=["recording_id", "unit_id", "time_s"])
    )
    dynamic_max_pairs = max(250_000, len(sttc_trains) * max(0, len(sttc_trains) - 1) // 2 + 1)
    edges = (
        compute_sttc_edges(
            spikes_df,
            rec_ev_net,
            {
                "sttc_dt_s": float(sttc_dt_s),
                "sttc_min_spikes": int(sttc_min_spikes),
                "sttc_min_spikes_per_event": int(sttc_min_spikes),
                "sttc_node_scope": "recording",
                "sttc_min_spikes_total": int(sttc_min_spikes),
                "max_pairs": dynamic_max_pairs,
            },
            node_column="unit_id",
            bad_intervals=bad,
            pulses=pulses,
            unit_channels=unit_ch_map,
        )
        if not rec_ev_net.empty
        else pd.DataFrame()
    )

    common_pair_keys: set[tuple[str, str]] = set()
    edges_out: pd.DataFrame | None = None
    if not edges.empty:
        dists: list[float] = []
        bins: list[str] = []
        pair_keys: list[tuple[str, str]] = []
        for edge_row in edges.itertuples(index=False):
            s_u, t_u = str(edge_row.source), str(edge_row.target)
            pair_keys.append((s_u, t_u) if s_u <= t_u else (t_u, s_u))
            pa, pb = coord_map.get(s_u), coord_map.get(t_u)
            if pa is not None and pb is not None:
                d_um = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
                if d_um < min_pair_distance_um:
                    b_name = "excluded_near_zero_distance"
                elif d_um < short_max_um:
                    b_name = "short_local"
                elif d_um <= medium_max_um:
                    b_name = "medium_mesoscale"
                else:
                    b_name = "long_range"
            else:
                d_um, b_name = float("nan"), "unknown_geometry"
            dists.append(d_um)
            bins.append(b_name)
        edges = edges.copy()
        edges["distance_um"] = dists
        edges["distance_bin"] = bins
        edges_out = edges

        role_ev = (
            rec_ev_net["role"].map(_clean_text).str.lower()
            if "role" in rec_ev_net.columns
            else pd.Series("", index=rec_ev_net.index)
        )
        ph_ev_l = pd.Series(
            [
                (_clean_text(getattr(r, "phase", "")) or _clean_text(getattr(r, "condition", ""))).lower()
                for r in rec_ev_net.itertuples(index=False)
            ],
            index=rec_ev_net.index,
        )
        non_viab_ev_ids = set(
            rec_ev_net.loc[
                ~(
                    role_ev.isin({"viability_positive_control", "challenge_depolarizing"})
                    | ph_ev_l.str.startswith(("viability", "high_k", "highk", "kcl"))
                ),
                "event_id",
            ].astype(str)
        )
        if not non_viab_ev_ids:
            non_viab_ev_ids = set(rec_ev_net["event_id"].astype(str))
        n_rec_events = len(non_viab_ev_ids)
        edges_with_key = edges.assign(_pair_key=pair_keys)
        est_nondup = edges_with_key.loc[
            edges_with_key["estimable"].fillna(False).astype(bool)
            & ~edges_with_key["distance_bin"].isin(
                {"excluded_near_zero_distance", "unknown_geometry"}
            )
            & edges_with_key["event_id"].astype(str).isin(non_viab_ev_ids)
        ]
        if not est_nondup.empty and n_rec_events >= 1:
            pair_ev_counts = est_nondup.groupby("_pair_key")["event_id"].nunique()
            common_pair_keys = set(
                pair_ev_counts.loc[pair_ev_counts == n_rec_events].index.tolist()
            )
    else:
        edges_with_key = pd.DataFrame()

    rec_rows = _summarize_recording_event_spatial_rows(
        rec_id,
        rec_ev,
        clock,
        measured,
        edges_with_key,
        common_pair_keys,
        array_rg_um=array_rg_um,
        min_pair_distance_um=min_pair_distance_um,
        dup_excl_ids=dup_excl_ids,
    )
    return measured, edges_out, rec_rows


def _aggregate_and_contrast_subject_spatial(
    rec_spatial_df: pd.DataFrame,
    bundle: CanonicalMEABundle,
    anchor: BaselineAnchor,
    *,
    minimum_n_for_test: int,
) -> tuple[SubjectInferenceEngine, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Resolve baseline semantic label, aggregate to subjects, and compute paired spatial contrasts."""
    base_phases = sorted(
        {
            _clean_text(getattr(r, "phase", "")) or _clean_text(getattr(r, "condition", ""))
            for r in anchor.baseline_events.itertuples(index=False)
        }
        - {""}
    ) or ["baseline"]
    base_event_keys = set(
        zip(
            anchor.baseline_events["recording_id"].astype(str),
            anchor.baseline_events["event_id"].astype(str),
        )
    )
    rec_spatial_df = rec_spatial_df.copy()
    if len(base_phases) > 1:
        rec_spatial_df["semantic_phase"] = [
            "baseline"
            if (str(r.recording_id), str(r.event_id)) in base_event_keys
            else (_clean_text(r.phase) or _clean_text(getattr(r, "condition", "")))
            for r in rec_spatial_df.itertuples(index=False)
        ]
        agg_label_col, base_label = "semantic_phase", "baseline"
    else:
        agg_label_col, base_label = "phase", base_phases[0]

    engine = SubjectInferenceEngine(
        bundle.recordings, inference_unit="auto", minimum_n_for_test=minimum_n_for_test
    )
    passthrough_cols = ("treatment_arm",) if "treatment_arm" in bundle.recordings.columns else ()
    subject_spatial = engine.aggregate_to_inference_units(
        rec_spatial_df,
        label_column=agg_label_col,
        passthrough_recording_cols=passthrough_cols,
    )
    other_labels = [
        lab
        for lab in dict.fromkeys(subject_spatial["analysis_label"].astype(str))
        if lab != base_label
    ]
    contrasts = [(base_label, lab) for lab in other_labels]
    strat_cols = tuple(
        c
        for c in ("group", "treatment_arm")
        if c in subject_spatial.columns
        and subject_spatial[c].dropna().astype(str).str.strip().replace("", np.nan).dropna().nunique() > 1
    )
    contrast_df = (
        engine.paired_contrasts(
            subject_spatial,
            contrasts=contrasts,
            endpoints=[
                c
                for c in (
                    "short_local_mean_sttc",
                    "medium_mesoscale_mean_sttc",
                    "long_range_mean_sttc",
                    "local_minus_long_sttc",
                    "common_pair_short_local_mean_sttc",
                    "common_pair_long_range_mean_sttc",
                    "common_pair_local_minus_long_sttc",
                    "sttc_slope_per_mm",
                    "lambda_decay_um",
                    "active_radius_gyration_um",
                    "active_to_array_rg_ratio",
                )
                if c in subject_spatial.columns
            ],
            stratify_by=strat_cols or None,
        )
        if contrasts
        else pd.DataFrame()
    )
    if not contrast_df.empty and "p_value" in contrast_df.columns:
        viab_sp_labels = {
            ph
            for r in bundle.events.itertuples(index=False)
            for ph in (_clean_text(getattr(r, "phase", "")) or _clean_text(getattr(r, "condition", "")),)
            if ph
            and (
                _clean_text(getattr(r, "role", "")).lower()
                in {"viability_positive_control", "challenge_depolarizing"}
                or ph.lower().startswith(("viability", "high_k", "highk", "kcl"))
                or _clean_text(getattr(r, "condition", "")).lower().startswith(
                    ("viability", "high_k", "highk", "kcl")
                )
            )
        }
        contrast_df = _bh_adjust_spatial_tiered(contrast_df, viability_labels=viab_sp_labels)
    return engine, rec_spatial_df, subject_spatial, contrast_df


def run_spatial_distance_coupling(
    bundle_or_derivatives: CanonicalMEABundle | str | Path,
    output_dir: str | Path,
    *,
    min_pair_distance_um: float = 15.0,
    short_max_um: float = 150.0,
    medium_max_um: float = 500.0,
    sttc_dt_s: float = 0.02,
    sttc_min_spikes: int = 5,
    quality_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient"),
    minimum_n_for_test: int = 6,
) -> dict[str, Any]:
    """Compute distance-dependent STTC coupling decay and active spatial dispersion."""
    if not (
        all(np.isfinite(v) for v in (min_pair_distance_um, short_max_um, medium_max_um))
        and 0.0 <= min_pair_distance_um < short_max_um < medium_max_um
    ):
        raise ValueError("Require finite 0 <= min_pair_distance_um < short_max_um < medium_max_um")
    if not (np.isfinite(sttc_dt_s) and float(sttc_dt_s) > 0.0):
        raise ValueError(f"sttc_dt_s must be finite and positive, got {sttc_dt_s!r}")
    if int(sttc_min_spikes) < 1:
        raise ValueError(f"sttc_min_spikes must be >= 1, got {sttc_min_spikes!r}")

    bundle = (
        bundle_or_derivatives
        if isinstance(bundle_or_derivatives, CanonicalMEABundle)
        else load_canonical_bundle(bundle_or_derivatives, verify_hashes=True)
    )
    out = _validate_safe_output_dir(output_dir, bundle.derivatives)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging_", dir=str(out.parent)))
    try:
        anchor = BaselineAnchor.from_events(bundle.events)

        unit_rate_parts: list[pd.DataFrame] = []
        pair_edge_parts: list[pd.DataFrame] = []
        rec_spatial_rows: list[dict[str, Any]] = []
        for rec_id in bundle.recording_ids:
            measured, edges_out, rec_rows = _measure_single_recording_spatial_coupling(
                bundle,
                rec_id,
                min_pair_distance_um=min_pair_distance_um,
                short_max_um=short_max_um,
                medium_max_um=medium_max_um,
                sttc_dt_s=sttc_dt_s,
                sttc_min_spikes=sttc_min_spikes,
                quality_tiers=quality_tiers,
            )
            unit_rate_parts.append(measured)
            if edges_out is not None:
                pair_edge_parts.append(edges_out)
            rec_spatial_rows.extend(rec_rows)

        unit_rates_df = _safe_concat(unit_rate_parts)
        if unit_rates_df.empty:
            raise ValueError(
                "No curated units found across any recording in the bundle for spatial distance coupling analysis."
            )
        unit_rates_norm = anchor.normalize_features(
            unit_rates_df,
            value_columns=("firing_rate_hz",),
            entity_column="unit_id",
            window_id_column="event_id",
        )
        _write_pair(stage_dir, "unit_spatial_event_rates", unit_rates_norm)
        if pair_edge_parts:
            _write_pair(stage_dir, "pairwise_distance_sttc_edges", _safe_concat(pair_edge_parts))

        engine, rec_spatial_df, subject_spatial, contrast_df = _aggregate_and_contrast_subject_spatial(
            pd.DataFrame(rec_spatial_rows),
            bundle,
            anchor,
            minimum_n_for_test=minimum_n_for_test,
        )
        _write_pair(stage_dir, "recording_spatial_coupling_summary", rec_spatial_df)
        _write_pair(stage_dir, "subject_spatial_coupling_summary", subject_spatial)
        if not contrast_df.empty:
            _write_pair(stage_dir, "subject_spatial_coupling_contrasts", contrast_df)

        raw_figures = _render_spatial_coupling_figure(
            stage_dir,
            subject_spatial,
            min_pair_distance_um=min_pair_distance_um,
            short_max_um=short_max_um,
            medium_max_um=medium_max_um,
        )
        figures = [str(p).replace(str(stage_dir), str(out)) for p in raw_figures]
        expected_subject_stage_pairs = {
            str(subj): sorted(set(s_grp["analysis_label"].astype(str)))
            for subj, s_grp in subject_spatial.groupby("inference_unit_id", sort=True, observed=True)
        }
        report_lines = [
            "# Translation/Rotation-Invariant Spatial Distance Coupling C(d)",
            "",
            f"- Inference unit: `{engine.inference_unit_type}` (N recordings = {len(bundle.recording_ids)})",
            f"- Distance thresholds: min pair = `{min_pair_distance_um:g} um`, short `< {short_max_um:g} um`, medium `{short_max_um:g}-{medium_max_um:g} um`, long `> {medium_max_um:g} um`",
            "- Equal-width annulus-binned median exponential decay (`lambda_decay_um`) and non-viability common-pair tracking (`common_pair_*`) prevent 2D pair-density bias and survivorship bias.",
            "",
            "## Subject Spatial Coupling Summary",
            "",
            *(
                ["```text", subject_spatial.to_string(index=False, max_cols=None, max_colwidth=None), "```"]
                if not subject_spatial.empty
                else ["(empty)"]
            ),
            "",
        ]
        (stage_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

        write_run_manifest(
            stage_dir / "run_manifest.json",
            command="playbook:spatial-distance-coupling",
            inputs=[bundle_lock_path(bundle.derivatives)],
            config={
                "playbook": "spatial_distance_coupling",
                "min_pair_distance_um": float(min_pair_distance_um),
                "short_max_um": float(short_max_um),
                "medium_max_um": float(medium_max_um),
                "sttc_dt_s": float(sttc_dt_s),
                "sttc_min_spikes": int(sttc_min_spikes),
                "quality_tiers": list(quality_tiers),
                "minimum_n_for_test": minimum_n_for_test,
            },
            extra={
                "inference_unit_type": engine.inference_unit_type,
                "n_recordings": len(bundle.recording_ids),
                "expected_analysis_labels": sorted(set(subject_spatial["analysis_label"].astype(str))),
                "expected_subject_stage_pairs": expected_subject_stage_pairs,
                "figures": figures,
            },
        )
        _commit_staged_directory(stage_dir, out)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
    return {
        "playbook": "spatial_distance_coupling",
        "output_dir": str(out),
        "inference_unit_type": engine.inference_unit_type,
        "n_recordings": len(bundle.recording_ids),
        "figures": figures,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run translation/rotation-invariant spatial distance STTC coupling analysis on a locked Canonical MEA Bundle."
    )
    parser.add_argument("--derivatives", required=True, help="Path to locked project derivatives/ directory")
    parser.add_argument("--output-dir", required=True, help="Output directory for spatial coupling tables and figures")
    parser.add_argument("--min-pair-distance-um", type=float, default=15.0)
    parser.add_argument("--short-max-um", type=float, default=150.0)
    parser.add_argument("--medium-max-um", type=float, default=500.0)
    parser.add_argument("--sttc-dt-s", type=float, default=0.02)
    parser.add_argument("--sttc-min-spikes", type=int, default=5)
    parser.add_argument("--quality-tiers", default="SUA_strict,SUA_lenient")
    parser.add_argument("--minimum-n-for-test", type=int, default=6)
    args = parser.parse_args(argv)
    tiers = tuple(t.strip() for t in str(args.quality_tiers).split(",") if t.strip()) or (
        "SUA_strict",
        "SUA_lenient",
    )

    summary = run_spatial_distance_coupling(
        args.derivatives,
        args.output_dir,
        min_pair_distance_um=args.min_pair_distance_um,
        short_max_um=args.short_max_um,
        medium_max_um=args.medium_max_um,
        sttc_dt_s=args.sttc_dt_s,
        sttc_min_spikes=args.sttc_min_spikes,
        quality_tiers=tiers,
        minimum_n_for_test=args.minimum_n_for_test,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
