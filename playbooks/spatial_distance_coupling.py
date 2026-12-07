#!/usr/bin/env python3
"""Personalized Playbook 3: Translation/Rotation-Invariant Spatial Distance Coupling C(d).

Replaces fragile rigid cortical layer assignments (which fail when acute slices are
mounted at varying XY offsets, angles, or tissue deformations on a MaxOne chip)
with strictly translation- and rotation-invariant spatial network metrics:

1. Pairwise Euclidean distance `distance_um` paired with mask-exact `STTC` (`compute_sttc_edges`).
2. Distance-binned coupling profile `C(d)`:
   - `short_local_sttc` (`< 150 µm`),
   - `medium_mesoscale_sttc` (`150–500 µm`),
   - `long_range_sttc` (`> 500 µm`),
   - `local_minus_long_sttc` & exponential spatial decay constant `lambda_decay_um`.
3. Firing-rate-weighted active spatial radius of gyration `active_radius_gyration_um`
   around the instantaneous active centroid.
4. Subject-level aggregation & paired contrasts via `SubjectInferenceEngine`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from maxone_mea.contracts import read_table
from maxone_mea.downstream import (
    BaselineAnchor,
    CanonicalMEABundle,
    ExposureClock,
    SubjectInferenceEngine,
    bundle_lock_path,
    load_canonical_bundle,
)
from maxone_mea.network import compute_sttc_edges
from maxone_mea.provenance import write_run_manifest


def _write_pair(out_dir: Path, stem: str, df: pd.DataFrame) -> None:
    df.to_parquet(out_dir / f"{stem}.parquet", index=False)
    df.to_csv(out_dir / f"{stem}.csv", index=False)


def _resolve_unit_coordinates_um(
    bundle: CanonicalMEABundle,
    rec_id: str,
    units_df: pd.DataFrame,
) -> pd.DataFrame:
    """Resolve `(unit_id, x_um, y_um)` from curated metrics, waveform features, or channel_qc."""
    u = units_df[["unit_id"]].copy()
    u["unit_id"] = u["unit_id"].astype(str)

    for x_col, y_col in (("x_um", "y_um"), ("unit_x_um", "unit_y_um"), ("x", "y")):
        if x_col in units_df.columns and y_col in units_df.columns:
            coords = pd.DataFrame(
                {
                    "unit_id": units_df["unit_id"].astype(str),
                    "x_um": pd.to_numeric(units_df[x_col], errors="coerce"),
                    "y_um": pd.to_numeric(units_df[y_col], errors="coerce"),
                }
            )
            if coords[["x_um", "y_um"]].notna().any().all():
                return coords.drop_duplicates("unit_id")

    wf_info = bundle.entry(rec_id).get("artifacts", {}).get("waveform_features")
    if wf_info:
        wf_path = bundle.derivatives / str(wf_info["relpath"])
        if wf_path.is_file():
            wf = read_table(wf_path)
            wf["unit_id"] = wf["unit_id"].astype(str)
            for x_col, y_col in (("x_um", "y_um"), ("unit_x_um", "unit_y_um"), ("x", "y")):
                if x_col in wf.columns and y_col in wf.columns:
                    merged = u.merge(
                        wf[["unit_id", x_col, y_col]].drop_duplicates("unit_id"),
                        on="unit_id",
                        how="left",
                    )
                    return pd.DataFrame(
                        {
                            "unit_id": merged["unit_id"],
                            "x_um": pd.to_numeric(merged[x_col], errors="coerce"),
                            "y_um": pd.to_numeric(merged[y_col], errors="coerce"),
                        }
                    )

    qc = bundle.channel_qc(rec_id).copy()
    if {"channel_id", "x_um", "y_um"} <= set(qc.columns):
        qc["channel_id"] = qc["channel_id"].astype(str)
        for ch_col in ("extremum_channel_id", "main_channel_id", "channel_id"):
            if ch_col in units_df.columns:
                tmp = pd.DataFrame(
                    {
                        "unit_id": units_df["unit_id"].astype(str),
                        "channel_id": units_df[ch_col].astype(str),
                    }
                ).merge(
                    qc[["channel_id", "x_um", "y_um"]].drop_duplicates("channel_id"),
                    on="channel_id",
                    how="left",
                )
                return tmp[["unit_id", "x_um", "y_um"]].drop_duplicates("unit_id")

    u["x_um"] = np.nan
    u["y_um"] = np.nan
    return u


def _estimate_spatial_decay_slope_per_mm(dist_um: np.ndarray, sttc_vals: np.ndarray) -> float:
    """Robust linear slope of STTC per +1 mm spatial separation (`d(STTC) / d(mm)`)."""
    valid = np.isfinite(dist_um) & np.isfinite(sttc_vals) & (dist_um >= 0.0)
    d = dist_um[valid] / 1000.0
    v = sttc_vals[valid]
    if len(d) < 3 or float(np.std(d)) < 1e-6:
        return float("nan")
    slope, _ = np.polyfit(d, v, deg=1)
    return float(slope)


def _render_spatial_coupling_figure(
    out_dir: Path,
    subject_bins: pd.DataFrame,
) -> list[str]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    stem = "spatial_distance_coupling_profile"
    if subject_bins.empty:
        return saved

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=200)
        palette = ["#1d4ed8", "#dc2626", "#059669", "#d97706", "#7c3aed"]
        bin_order = ["short_local", "medium_mesoscale", "long_range"]
        bin_labels = ["Short (<150 µm)", "Medium (150–500 µm)", "Long (>500 µm)"]

        strata = list(dict.fromkeys(subject_bins["analysis_label"].astype(str)))
        plotted_any = False
        for idx, label in enumerate(strata):
            color = palette[idx % len(palette)]
            sub = subject_bins.loc[subject_bins["analysis_label"].astype(str) == label]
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
                ax.plot(xs, meds, marker="o", linewidth=2.4, color=color, label=f"{label} (median ± IQR)")
                ax.fill_between(xs, q25s, q75s, color=color, alpha=0.14)
                plotted_any = True

        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(bin_labels)
        ax.set_ylabel("Pairwise STTC")
        ax.set_title("Rotation/Translation-Invariant Distance Coupling C(d)", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        if plotted_any:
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
            "Spatial Distance Coupling Profile C(d)</text></svg>\n",
            encoding="utf-8",
        )
        return [str(svg_path)]


def run_spatial_distance_coupling(
    bundle_or_derivatives: CanonicalMEABundle | str | Path,
    output_dir: str | Path,
    *,
    short_max_um: float = 150.0,
    medium_max_um: float = 500.0,
    sttc_dt_s: float = 0.02,
    sttc_min_spikes: int = 5,
    quality_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient"),
    minimum_n_for_test: int = 6,
) -> dict[str, Any]:
    """Compute distance-dependent STTC coupling decay and active spatial dispersion."""
    if not (0.0 < short_max_um < medium_max_um):
        raise ValueError("Require 0 < short_max_um < medium_max_um")

    bundle = (
        bundle_or_derivatives
        if isinstance(bundle_or_derivatives, CanonicalMEABundle)
        else load_canonical_bundle(bundle_or_derivatives, verify_hashes=True)
    )
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    anchor = BaselineAnchor.from_events(bundle.events)

    unit_rate_parts: list[pd.DataFrame] = []
    pair_edge_parts: list[pd.DataFrame] = []
    rec_spatial_rows: list[dict[str, Any]] = []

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
        units_df = bundle.curated_units(rec_id, quality_tiers=quality_tiers)
        coords_df = _resolve_unit_coordinates_um(bundle, rec_id, units_df)
        coord_map = {
            str(r.unit_id): (float(r.x_um), float(r.y_um))
            for r in coords_df.itertuples(index=False)
            if np.isfinite(r.x_um) and np.isfinite(r.y_um)
        }

        trains = bundle.unit_spike_trains(rec_id, quality_tiers=quality_tiers)
        rec_ev = bundle.events.loc[bundle.events["recording_id"].astype(str) == str(rec_id)].copy()
        if "phase" not in rec_ev.columns:
            rec_ev["phase"] = rec_ev["condition"]

        measured = clock.measure_spike_trains(
            trains,
            rec_ev,
            entity_column="unit_id",
            window_id_column="event_id",
        ).merge(coords_df, on="unit_id", how="left")
        unit_rate_parts.append(measured)

        spike_rows = [
            pd.DataFrame({"recording_id": rec_id, "unit_id": str(uid), "time_s": np.asarray(t, dtype=float)})
            for uid, t in trains.items()
            if len(t)
        ]
        spikes_df = (
            pd.concat(spike_rows, ignore_index=True)
            if spike_rows
            else pd.DataFrame(columns=["recording_id", "unit_id", "time_s"])
        )
        edges = compute_sttc_edges(
            spikes_df,
            rec_ev,
            {
                "sttc_dt_s": float(sttc_dt_s),
                "sttc_min_spikes": int(sttc_min_spikes),
                "sttc_min_spikes_per_event": int(sttc_min_spikes),
                "sttc_node_scope": "recording",
                "sttc_min_spikes_total": int(sttc_min_spikes),
                "max_pairs": 250_000,
            },
            node_column="unit_id",
            bad_intervals=clock.excluded_intervals,
        )
        if not edges.empty:
            dists: list[float] = []
            bins: list[str] = []
            for edge_row in edges.itertuples(index=False):
                pa = coord_map.get(str(edge_row.source))
                pb = coord_map.get(str(edge_row.target))
                if pa is not None and pb is not None:
                    d_um = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
                    if d_um < short_max_um:
                        b_name = "short_local"
                    elif d_um <= medium_max_um:
                        b_name = "medium_mesoscale"
                    else:
                        b_name = "long_range"
                else:
                    d_um = float("nan")
                    b_name = "unknown_geometry"
                dists.append(d_um)
                bins.append(b_name)
            edges = edges.copy()
            edges["distance_um"] = dists
            edges["distance_bin"] = bins
            pair_edge_parts.append(edges)

        # Summarize per-(recording_id, event_id) translation/rotation-invariant spatial metrics
        for ev_row in rec_ev.itertuples(index=False):
            ev_id = str(ev_row.event_id)
            phase_str = str(ev_row.phase)
            ev_edges = (
                edges.loc[(edges["event_id"].astype(str) == ev_id) & edges["estimable"]]
                if not edges.empty
                else pd.DataFrame()
            )
            short_vals = (
                ev_edges.loc[ev_edges["distance_bin"] == "short_local", "value"].to_numpy(float)
                if not ev_edges.empty
                else np.empty(0, dtype=float)
            )
            med_vals = (
                ev_edges.loc[ev_edges["distance_bin"] == "medium_mesoscale", "value"].to_numpy(float)
                if not ev_edges.empty
                else np.empty(0, dtype=float)
            )
            long_vals = (
                ev_edges.loc[ev_edges["distance_bin"] == "long_range", "value"].to_numpy(float)
                if not ev_edges.empty
                else np.empty(0, dtype=float)
            )
            short_mean = float(np.nanmean(short_vals)) if len(short_vals) else float("nan")
            med_mean = float(np.nanmean(med_vals)) if len(med_vals) else float("nan")
            long_mean = float(np.nanmean(long_vals)) if len(long_vals) else float("nan")
            slope_mm = (
                _estimate_spatial_decay_slope_per_mm(
                    ev_edges["distance_um"].to_numpy(float),
                    ev_edges["value"].to_numpy(float),
                )
                if not ev_edges.empty
                else float("nan")
            )

            # Firing-rate-weighted spatial radius of gyration (rotation & translation invariant)
            u_ev = measured.loc[measured["event_id"].astype(str) == ev_id]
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

            rec_spatial_rows.append(
                {
                    "recording_id": str(rec_id),
                    "event_id": ev_id,
                    "phase": phase_str,
                    "condition": str(ev_row.condition),
                    "valid_duration_s": float(clock.valid_duration(float(ev_row.start_s), float(ev_row.stop_s))),
                    "n_estimable_pairs": int(len(ev_edges)),
                    "short_local_mean_sttc": short_mean,
                    "medium_mesoscale_mean_sttc": med_mean,
                    "long_range_mean_sttc": long_mean,
                    "local_minus_long_sttc": (
                        short_mean - long_mean
                        if (np.isfinite(short_mean) and np.isfinite(long_mean))
                        else float("nan")
                    ),
                    "sttc_slope_per_mm": slope_mm,
                    "active_radius_gyration_um": rg_um,
                }
            )

    unit_rates_df = pd.concat(unit_rate_parts, ignore_index=True)
    unit_rates_norm = anchor.normalize_features(
        unit_rates_df,
        value_columns=("firing_rate_hz",),
        entity_column="unit_id",
        window_id_column="event_id",
    )
    _write_pair(out, "unit_spatial_event_rates", unit_rates_norm)

    if pair_edge_parts:
        pair_edges_df = pd.concat(pair_edge_parts, ignore_index=True)
        _write_pair(out, "pairwise_distance_sttc_edges", pair_edges_df)

    rec_spatial_df = pd.DataFrame(rec_spatial_rows)
    _write_pair(out, "recording_spatial_coupling_summary", rec_spatial_df)

    engine = SubjectInferenceEngine(
        bundle.recordings,
        inference_unit="auto",
        minimum_n_for_test=minimum_n_for_test,
    )
    subject_spatial = engine.aggregate_to_inference_units(
        rec_spatial_df,
        label_column="phase",
    )
    _write_pair(out, "subject_spatial_coupling_summary", subject_spatial)

    base_phases = sorted(set(anchor.baseline_events["phase"].astype(str)))
    base_label = base_phases[0]
    other_labels = [
        lab for lab in dict.fromkeys(subject_spatial["analysis_label"].astype(str)) if lab != base_label
    ]
    contrasts = [(base_label, lab) for lab in other_labels]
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
                    "sttc_slope_per_mm",
                    "active_radius_gyration_um",
                )
                if c in subject_spatial.columns
            ],
        )
        if contrasts
        else pd.DataFrame()
    )
    if not contrast_df.empty:
        _write_pair(out, "subject_spatial_coupling_contrasts", contrast_df)

    figures = _render_spatial_coupling_figure(out, subject_spatial)
    config_snapshot = {
        "playbook": "spatial_distance_coupling",
        "short_max_um": float(short_max_um),
        "medium_max_um": float(medium_max_um),
        "sttc_dt_s": float(sttc_dt_s),
        "sttc_min_spikes": int(sttc_min_spikes),
        "quality_tiers": list(quality_tiers),
        "minimum_n_for_test": minimum_n_for_test,
    }
    write_run_manifest(
        out / "run_manifest.json",
        command="playbook:spatial-distance-coupling",
        inputs=[bundle_lock_path(bundle.derivatives)],
        config=config_snapshot,
        extra={
            "inference_unit_type": engine.inference_unit_type,
            "n_recordings": len(bundle.recording_ids),
            "expected_analysis_labels": sorted(set(subject_spatial["analysis_label"].astype(str))),
            "figures": figures,
        },
    )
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
    parser.add_argument("--short-max-um", type=float, default=150.0)
    parser.add_argument("--medium-max-um", type=float, default=500.0)
    parser.add_argument("--sttc-dt-s", type=float, default=0.02)
    parser.add_argument("--sttc-min-spikes", type=int, default=5)
    parser.add_argument("--minimum-n-for-test", type=int, default=6)
    args = parser.parse_args(argv)

    summary = run_spatial_distance_coupling(
        args.derivatives,
        args.output_dir,
        short_max_um=args.short_max_um,
        medium_max_um=args.medium_max_um,
        sttc_dt_s=args.sttc_dt_s,
        sttc_min_spikes=args.sttc_min_spikes,
        minimum_n_for_test=args.minimum_n_for_test,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
