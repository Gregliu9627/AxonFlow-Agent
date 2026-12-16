"""Personalized Playbook 5: 4-Figure Publication Electrophysiology Atlas.

Generates a cohesive, Nature/Neuron-styled 300-DPI PNG + editable SVG figure atlas
directly from any locked `CanonicalMEABundle` inside a validator-enforced
`CustomAnalysisSession`:

1. `fig1_cohort_raster_and_psth.{svg,png}`: Curated SUA spike raster + mask-exact
   raw Hz PSTH + baseline-normalized log2FC PSTH with phase & artifact shading.
2. `fig2_waveform_morphology_and_array_map.{svg,png}`: Normalized extracellular
   templates, trough-to-peak vs half-width morphology space, and HD-MEA array map.
3. `fig3_unified_group_comparison.{svg,png}`: 2x2 uniform multi-group / multi-arm
   comparison dashboard with locked Okabe-Ito palette and replicate counts.
4. `fig4_network_synchrony_and_coupling.{svg,png}`: Network burst rate and
   distance-dependent pairwise STTC coupling profile across phases & strata.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from maxone_mea.contracts import read_table
from maxone_mea.downstream import (
    BaselineAnchor,
    CanonicalMEABundle,
    CustomAnalysisSession,
    ExposureClock,
    SubjectInferenceEngine,
    build_cohort_palette,
    despine_axes,
    load_canonical_bundle,
    place_smart_legend,
    plot_raster_and_dual_psth,
    plot_unified_group_comparison_grid,
    plot_waveform_and_array_atlas,
    publication_style_context,
    resolve_stratum_column,
    save_publication_figure,
)
from maxone_mea.downstream.comparison import (
    comparison_network_config,
    network_method_note,
    network_spike_trains,
    recording_network_summary,
)
from maxone_mea.downstream.validator import validate_custom_analysis_dir
from maxone_mea.provenance import full_sha256


def _events_with_phase(events: pd.DataFrame) -> pd.DataFrame:
    out = events.copy()
    if "phase" not in out.columns:
        out["phase"] = out["condition"].astype(str)
    else:
        miss = out["phase"].isna() | (out["phase"].astype(str).str.strip() == "")
        if miss.any() and "condition" in out.columns:
            out.loc[miss, "phase"] = out.loc[miss, "condition"].astype(str)
    return out


def _unit_coords_frame(bundle: CanonicalMEABundle, rec_id: str, quality_tiers: tuple[str, ...]) -> pd.DataFrame:
    curated = bundle.curated_units(rec_id, quality_tiers=quality_tiers).copy()
    curated["recording_id"] = str(rec_id)
    curated["unit_id"] = curated["unit_id"].astype(str)
    wf = bundle.waveform_features(rec_id)
    if wf is None or wf.empty:
        return curated
    wf = wf.copy()
    if "recording_id" not in wf:
        wf["recording_id"] = str(rec_id)
    keys = ["recording_id", "unit_id"]
    wf[keys] = wf[keys].astype(str)
    return curated[keys].merge(wf, on=keys, how="inner", validate="one_to_one")


def _render_fig4_network_panel(
    out_dir: Path,
    subject_df: pd.DataFrame,
    dist_edges_df: pd.DataFrame,
    *,
    x_order: Sequence[str],
) -> list[str]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = "fig4_network_synchrony_and_coupling"
    if subject_df.empty:
        return []
    try:
        with publication_style_context():
            import matplotlib.pyplot as plt

            plot_df, stratum_col, strata = resolve_stratum_column(subject_df)
            palette = build_cohort_palette(strata)
            obs_labels = list(dict.fromkeys(plot_df["analysis_label"].astype(str)))
            labels = [p for p in x_order if p in obs_labels] + [p for p in obs_labels if p not in x_order]
            x_map = {lab: idx for idx, lab in enumerate(labels)}

            fig, (ax_nb, ax_cd) = plt.subplots(1, 2, figsize=(max(12.0, 8.5 + len(labels) * .85), 5.6))

            # Panel A: Network burst rate (or mean STTC fallback) across phases
            net_col = (
                "network_bursts_per_min"
                if "network_bursts_per_min" in plot_df.columns
                and pd.to_numeric(plot_df["network_bursts_per_min"], errors="coerce").notna().any()
                else ("mean_sttc" if "mean_sttc" in plot_df.columns else None)
            )
            if net_col is not None and pd.to_numeric(plot_df[net_col], errors="coerce").notna().any():
                for s_name in strata:
                    color = palette[s_name]
                    sub = plot_df.loc[plot_df[stratum_col].astype(str) == s_name]
                    n_subj = int(sub["inference_unit_id"].nunique())
                    for _, u_grp in sub.groupby("inference_unit_id", sort=False):
                        xs = np.array([x_map[str(v)] for v in u_grp["analysis_label"]], dtype=int)
                        ys = pd.to_numeric(u_grp[net_col], errors="coerce").to_numpy(float)
                        ord_i = np.argsort(xs, kind="mergesort")
                        ax_nb.plot(xs[ord_i], ys[ord_i], marker="o", markersize=3.0, alpha=0.25, linewidth=1.0, color=color)
                    gx, meds, q25s, q75s = [], [], [], []
                    for lab in labels:
                        vals = pd.to_numeric(sub.loc[sub["analysis_label"].astype(str) == lab, net_col], errors="coerce").dropna().to_numpy(float)
                        if len(vals):
                            gx.append(x_map[lab])
                            meds.append(float(np.median(vals)))
                            q25s.append(float(np.percentile(vals, 25)))
                            q75s.append(float(np.percentile(vals, 75)))
                    if gx:
                        ax_nb.plot(gx, meds, marker="s", markersize=5.0, linewidth=2.2, color=color, label=f"{s_name} (n={n_subj})")
                        ax_nb.fill_between(gx, q25s, q75s, color=color, alpha=0.14)
                ax_nb.set_xticks(range(len(labels)))
                ax_nb.set_xticklabels(labels, rotation=38 if len(labels) > 3 else 0, ha="right" if len(labels) > 3 else "center")
                ax_nb.set_ylabel("Network Burst Rate (bursts/min)" if net_col == "network_bursts_per_min" else "Mean Pairwise STTC")
                ax_nb.set_title("A. Network Synchrony Across Phases", pad=8)
                y0_nb, y1_nb = ax_nb.get_ylim()
                if y1_nb > y0_nb:
                    ax_nb.set_ylim(y0_nb, y0_nb + (y1_nb - y0_nb) * 1.28)
                place_smart_legend(ax_nb, outside_threshold=5, fontsize=8.0)
            else:
                ax_nb.text(0.5, 0.5, "Insufficient multi-unit slices for network bursts", ha="center", va="center", color="#64748B")
                ax_nb.set_title("A. Network Synchrony Across Phases", pad=8)
            despine_axes(ax_nb, grid_axis="y")

            # Panel B: Distance-binned STTC coupling C(d)
            if not dist_edges_df.empty and {"distance_um", "sttc", "phase"} <= set(dist_edges_df.columns):
                de = dist_edges_df.copy()
                de["dist_bin"] = pd.cut(
                    pd.to_numeric(de["distance_um"], errors="coerce"),
                    bins=[0.0, 150.0, 500.0, 1e9],
                    labels=["Short (<150 µm)", "Medium (150–500 µm)", "Long (>500 µm)"],
                )
                bin_order = ["Short (<150 µm)", "Medium (150–500 µm)", "Long (>500 µm)"]
                linestyles = ("-", "--", ":", "-.")
                markers = ("o", "s", "^", "D")
                ph_present = [p for p in labels if p in set(de["phase"].astype(str))]
                for p_idx, ph_name in enumerate(ph_present):
                    sub_p = de.loc[de["phase"].astype(str) == ph_name]
                    xs, meds, q25s, q75s = [], [], [], []
                    for b_i, b_lbl in enumerate(bin_order):
                        vals = pd.to_numeric(sub_p.loc[sub_p["dist_bin"] == b_lbl, "sttc"], errors="coerce").dropna().to_numpy(float)
                        if len(vals):
                            xs.append(b_i)
                            meds.append(float(np.median(vals)))
                            q25s.append(float(np.percentile(vals, 25)))
                            q75s.append(float(np.percentile(vals, 75)))
                    if xs:
                        c = list(palette.values())[p_idx % max(1, len(palette))]
                        ax_cd.plot(
                            xs,
                            meds,
                            color=c,
                            linestyle=linestyles[p_idx % len(linestyles)],
                            marker=markers[p_idx % len(markers)],
                            linewidth=2.1,
                            label=f"{ph_name} (pairs={len(sub_p)})",
                        )
                        ax_cd.fill_between(xs, q25s, q75s, color=c, alpha=0.12)
                ax_cd.set_xticks([0, 1, 2])
                ax_cd.set_xticklabels(bin_order)
                ax_cd.set_ylabel("Pairwise STTC")
                ax_cd.set_title("B. Spatial Distance-Dependent Coupling C(d)", pad=8)
                place_smart_legend(ax_cd, outside_threshold=5, fontsize=8.0)
            else:
                ax_cd.text(0.5, 0.5, "Pairwise spatial STTC edges unavailable\n(requires >=2 localized SUA units)", ha="center", va="center", color="#64748B")
                ax_cd.set_title("B. Spatial Distance-Dependent Coupling C(d)", pad=8)
            despine_axes(ax_cd, grid_axis="y")

            fig.tight_layout(w_pad=2.2)
            return save_publication_figure(fig, fig_dir, stem, dpi=300)
    except (ImportError, OSError, RuntimeError, ValueError):
        return []


def run_publication_figure_atlas(
    bundle_or_derivatives: CanonicalMEABundle | str | Path,
    output_dir: str | Path,
    *,
    representative_recording_id: str | None = None,
    comparison_dir: str | Path | None = None,
    psth_bin_s: float = 10.0,
    quality_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient"),
    minimum_n_for_test: int = 6,
) -> dict[str, Any]:
    """Generate the 4-Figure Publication Electrophysiology Atlas on a locked bundle."""
    bundle = (
        bundle_or_derivatives
        if isinstance(bundle_or_derivatives, CanonicalMEABundle)
        else load_canonical_bundle(bundle_or_derivatives, verify_hashes=True)
    )
    # When supplied, consume the exact comparison tables, including custom
    # reducer, normalization, arm column and duplicate policy. Check the bundle
    # binding and scientific contracts before creating any atlas outputs.
    comparison = Path(comparison_dir).expanduser().resolve() if comparison_dir is not None else None
    reducer, arm, exclude_duplicates = "median", "treatment_arm", True
    primary_shift = "firing_rate_hz_log2fc_vs_baseline"
    source = {}
    if comparison is not None:
        target = Path(output_dir).expanduser().resolve()
        if target == comparison or target in comparison.parents or comparison in target.parents:
            raise ValueError("Atlas and comparison require separate output directories.")
        valid, issues = validate_custom_analysis_dir(comparison, bundle.derivatives)
        if not valid:
            raise ValueError(f"Comparison validation failed: {issues[:2]}")
        manifest = json.loads((comparison / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("command") != "downstream:unified-cohort-comparison":
            raise ValueError("--comparison-dir requires a unified comparison.")
        config = manifest["config"]
        quality_tiers = tuple(config["quality_tiers"])
        minimum_n_for_test = int(config["minimum_n_for_test"])
        reducer, arm = config["entity_reducer"], config["arm_column"]
        exclude_duplicates = config["exclude_duplicate_candidates"]
        method = comparison / "comparison_methodology_lock.json"
        primary_shift = json.loads(method.read_text(encoding="utf-8"))["primary_firing_rate_shift_column"]
        source = {"comparison_methodology_lock_sha256": full_sha256(method),
                  "comparison_manifest_sha256": full_sha256(comparison / "run_manifest.json")}
    ev_all = _events_with_phase(bundle.events)
    if ev_all.duplicated(["recording_id", "phase"]).any():
        raise ValueError("Repeated phase names require distinct phase labels per dose and washout.")
    phases_ordered = list(dict.fromkeys(ev_all.sort_values("start_s")["phase"].astype(str)))

    # 1) Measure complete unit x event features + waveform + network metrics across all recordings
    unit_parts: list[pd.DataFrame] = []
    wf_parts: list[pd.DataFrame] = []
    tpl_parts: list[pd.DataFrame] = []
    network_ids: dict[str, list[str]] = {}
    net_parts: list[pd.DataFrame] = []
    edge_parts: list[pd.DataFrame] = []
    sua_counts: dict[str, int] = {}

    for rid in bundle.recording_ids:
        rec_ev = ev_all.loc[ev_all["recording_id"].astype(str) == str(rid)].copy()
        trains = bundle.unit_spike_trains(rid, quality_tiers=quality_tiers, clean_only=True)
        sua_counts[str(rid)] = len(trains)
        qc = bundle.channel_qc(rid)
        good_ch = (
            tuple(qc.loc[qc["is_good"].astype(bool), "channel_id"].astype(str))
            if qc is not None and not qc.empty and {"channel_id", "is_good"} <= set(qc.columns)
            else None
        )
        ch_map = bundle.unit_channel_map(rid) or None
        clock = ExposureClock(
            rid,
            bundle.recording_duration_s(rid),
            bad_intervals=bundle.bad_intervals(rid),
            pulses=bundle.pulses(rid),
            retained_channel_ids=good_ch,
        )
        measured = clock.measure_spike_trains(
            trains,
            rec_ev,
            entity_column="unit_id",
            window_id_column="event_id",
            entity_channels=ch_map,
        )
        if not measured.empty:
            unit_parts.append(measured)

        wf_r = _unit_coords_frame(bundle, rid, quality_tiers)
        wf_r = wf_r.loc[wf_r["unit_id"].isin({str(u) for u in trains})]
        if not wf_r.empty:
            wf_parts.append(wf_r)
        tpl_path = bundle._artifact_path(rid, "template_waveforms")
        if tpl_path is not None and tpl_path.is_file():
            try:
                tpl_df = read_table(tpl_path)
            except (OSError, ValueError, KeyError):
                tpl_df = pd.DataFrame()
            if not tpl_df.empty:
                if "recording_id" not in tpl_df.columns:
                    tpl_df["recording_id"] = str(rid)
                keys = ["recording_id", "unit_id"]
                tpl_df[keys] = tpl_df[keys].astype(str)
                tpl_parts.append(tpl_df.merge(wf_r[keys], on=keys, how="inner", validate="many_to_one"))

        # Network & pairwise distance STTC for Figure 4
        net_trains = network_spike_trains(
            bundle, rid, trains, quality_tiers, exclude_duplicates=exclude_duplicates
        )
        network_ids[str(rid)] = sorted(map(str, net_trains))
        edge_tables: list[pd.DataFrame] = []
        net_parts.append(recording_network_summary(
            rid, net_trains, rec_ev, bundle.bad_intervals(rid), bundle.pulses(rid),
            bundle.recording_duration_s(rid), ch_map, edge_tables=edge_tables,
        ))
        for edges in edge_tables:
            if not edges.empty and not wf_r.empty:
                x_c = "unit_x_um" if "unit_x_um" in wf_r.columns else ("x_um" if "x_um" in wf_r.columns else None)
                y_c = "unit_y_um" if "unit_y_um" in wf_r.columns else ("y_um" if "y_um" in wf_r.columns else None)
                if x_c and y_c:
                    coord_map = {
                        str(r.unit_id): (float(getattr(r, x_c)), float(getattr(r, y_c)))
                        for r in wf_r.itertuples(index=False)
                        if pd.notna(getattr(r, x_c)) and pd.notna(getattr(r, y_c))
                    }
                    ev_ph_map = dict(zip(rec_ev["event_id"].astype(str), rec_ev["phase"].astype(str)))
                    e_work = edges.copy()
                    dists = []
                    for er in e_work.itertuples(index=False):
                        c1 = coord_map.get(str(er.source))
                        c2 = coord_map.get(str(er.target))
                        dists.append(float(np.hypot(c1[0] - c2[0], c1[1] - c2[1])) if (c1 and c2) else float("nan"))
                    e_work["distance_um"] = dists
                    e_work["phase"] = e_work["event_id"].astype(str).map(ev_ph_map)
                    sttc_src = "sttc" if "sttc" in e_work.columns else ("value" if "value" in e_work.columns else None)
                    if sttc_src is not None:
                        e_work["sttc"] = pd.to_numeric(e_work[sttc_src], errors="coerce")
                        edge_parts.append(e_work.dropna(subset=["distance_um", "sttc"]))

    if not unit_parts:
        raise ValueError("No curated units found across any recording to render the publication figure atlas.")

    unit_df = pd.concat(unit_parts, ignore_index=True)
    try:
        anchor = BaselineAnchor.from_events(ev_all)
        unit_norm = anchor.normalize_features(
            unit_df,
            value_columns=("firing_rate_hz", "burst_rate_per_min"),
            entity_column="unit_id",
            window_id_column="event_id",
        )
    except ValueError:
        unit_norm = unit_df

    passthrough = ("treatment_arm",) if "treatment_arm" in bundle.recordings.columns else ()
    engine = SubjectInferenceEngine(bundle.recordings, inference_unit="auto", minimum_n_for_test=minimum_n_for_test)
    subj_df = engine.aggregate_to_inference_units(unit_norm, label_column="phase", passthrough_recording_cols=passthrough)
    if net_parts:
        net_df = pd.concat(net_parts, ignore_index=True).merge(
            ev_all[["recording_id", "event_id", "phase"]].drop_duplicates(),
            on=["recording_id", "event_id"],
            how="left",
        )
        net_subj = engine.aggregate_to_inference_units(net_df, label_column="phase", passthrough_recording_cols=passthrough)
        j_keys = [
            c for c in ("inference_unit_id", "inference_unit_type", "group", "analysis_label", *passthrough)
            if c in subj_df.columns and c in net_subj.columns
        ]
        n_cols = [c for c in ("mean_sttc", "network_bursts_per_min") if c in net_subj.columns]
        if n_cols:
            subj_df = subj_df.merge(net_subj[[*j_keys, *n_cols]], on=j_keys, how="left")

    if comparison is not None:
        if network_ids != manifest["extra"]["network_unit_ids"]:
            raise ValueError("Network eligibility differs from the selected comparison.")
        locked = pd.read_parquet(comparison / "unified_subject_summary.parquet")
        unit_norm = pd.read_parquet(comparison / "unified_unit_features.parquet")
        # Check recomputed network values by the same inference-unit reducer.
        network_summary = engine.aggregate_to_inference_units(
            net_df, label_column="phase", reducer=reducer,
            passthrough_recording_cols=(arm,) if arm in bundle.recordings else (),
        )
        keys = ["inference_unit_id", "inference_unit_type", "group", "analysis_label"]
        if arm in locked:
            keys.append(arm)
        metrics = ["mean_sttc", "network_bursts_per_min"]
        try:
            pd.testing.assert_frame_equal(
                network_summary.set_index(keys)[metrics].sort_index(),
                locked.set_index(keys)[metrics].sort_index(), check_dtype=False, atol=1e-10, rtol=1e-9,
            )
        except AssertionError as exc:
            raise ValueError("Recomputed network differs from the selected comparison.") from exc
        subj_df = locked

    # Select representative recording (explicit or highest curated SUA count)
    if representative_recording_id is not None:
        if str(representative_recording_id) not in set(bundle.recording_ids):
            raise ValueError(
                f"Requested recording_id={representative_recording_id!r} not in bundle ({bundle.recording_ids})"
            )
        rep_rid = str(representative_recording_id)
    else:
        rep_rid = max(bundle.recording_ids, key=lambda r: (sua_counts.get(str(r), 0), str(r)))

    all_figures: list[str] = []
    with CustomAnalysisSession(
        bundle,
        output_dir,
        command="playbook:publication-figure-atlas",
        quality_tiers=quality_tiers,
        minimum_n_for_test=minimum_n_for_test,
        arm_column=arm,
        config={"representative_recording_id": rep_rid, "psth_bin_s": float(psth_bin_s),
                "exclude_duplicate_candidates": exclude_duplicates, "entity_reducer": reducer},
    ) as session:
        session.write_table("atlas_unit_event_features", unit_norm)
        session.write_table("atlas_subject_phase_summary", subj_df)

        # Figure 1: Raster + Dual PSTH (representative recording)
        fig1_paths, psth_df = plot_raster_and_dual_psth(
            session.output_dir,
            "fig1_cohort_raster_and_psth",
            recording_id=rep_rid,
            trains=bundle.unit_spike_trains(rep_rid, quality_tiers=quality_tiers, clean_only=True),
            events_df=ev_all,
            bad_intervals=bundle.bad_intervals(rep_rid),
            pulses=bundle.pulses(rep_rid),
            duration_s=bundle.recording_duration_s(rep_rid),
            bin_s=float(psth_bin_s),
            entity_channels=bundle.unit_channel_map(rep_rid) or None,
        )
        if not psth_df.empty:
            session.write_table("atlas_psth_summary", psth_df, write_parquet=False, write_csv=True)
        all_figures.extend(fig1_paths)

        # Figure 2: Waveform Morphology & Spatial Array Atlas
        wf_all = pd.concat(wf_parts, ignore_index=True) if wf_parts else pd.DataFrame()
        tpl_all = pd.concat(tpl_parts, ignore_index=True) if tpl_parts else None
        # Keep one spatial coordinate system per figure. Use the same
        # representative recording as Figure 1 for the unsuffixed output.
        keys = ["recording_id", "unit_id"]
        if not wf_all.empty:
            session.write_table("atlas_waveform_units", wf_all[keys])
        session.set_extra(
            network_unit_ids=network_ids,
            network_config_by_recording={rid: comparison_network_config(len(ids)) for rid, ids in network_ids.items()},
            **source,
        )
        for i, rid in enumerate(bundle.recording_ids):
            if wf_all.empty:
                break
            wf_sub = wf_all.loc[wf_all["recording_id"] == str(rid)]
            if wf_sub.empty:
                continue
            tpl_sub = None if tpl_all is None else tpl_all.loc[tpl_all["recording_id"] == str(rid)]
            suffix = "" if rid == rep_rid else f"_recording_{i + 1}"
            fig2_paths, _ = plot_waveform_and_array_atlas(
                session.output_dir, "fig2_waveform_morphology_and_array_map" + suffix,
                waveform_features_df=wf_sub, template_waveforms_df=tpl_sub,
                channel_qc_df=bundle.channel_qc(rid),
                unit_rates_df=unit_norm.loc[unit_norm["recording_id"].astype(str) == str(rid)],
            )
            all_figures.extend(fig2_paths)

        # Figure 3: 2x2 Unified Multi-Group / Multi-Arm Dashboard
        fig3_paths = plot_unified_group_comparison_grid(
            session.output_dir,
            "fig3_unified_group_comparison",
            subj_df,
            x_order=phases_ordered,
            arm_col=arm, primary_shift=primary_shift,
            methodology_summary=f"Reducer={reducer} | {engine.inference_unit_type}-level aggregation | N={subj_df['inference_unit_id'].nunique()}",
        )
        all_figures.extend(fig3_paths)

        # Figure 4: Network Synchrony & Spatial Distance Coupling C(d)
        dist_edges_df = pd.concat(edge_parts, ignore_index=True) if edge_parts else pd.DataFrame()
        fig4_paths = _render_fig4_network_panel(
            session.output_dir,
            subj_df,
            dist_edges_df,
            x_order=phases_ordered,
        )
        all_figures.extend(fig4_paths)

        session.register_figures(all_figures)
        report_lines = [
            "# AxonFlow 4-Figure Publication Electrophysiology Atlas",
            "",
            f"- **Representative Raster/PSTH Recording**: `{rep_rid}` (`{sua_counts.get(rep_rid, 0)}` curated SUA units, bin = `{float(psth_bin_s):g} s`)",
            f"- **Cohort Size**: `{subj_df['inference_unit_id'].nunique()}` `{engine.inference_unit_type}`(s) across `{len(bundle.recording_ids)}` recording(s)",
            "- **Visual Inspection Checklist**: Open every `.png` under `figures/` to verify zero overlapping legends, crisp tick labels, consistent Okabe-Ito group colors, and explicit `n=` sample sizes.",
            "",
            f"Figure 2 separates recordings. Network duplicate exclusion is {exclude_duplicates}.",
            network_method_note(),
            f"Comparison method SHA-256 {source.get('comparison_methodology_lock_sha256', 'standalone atlas')}",
            "## Generated Figures (300 DPI PNG + SVG with rasterized dense spike marks)",
            "",
            *[f"- `{Path(p).name}`" for p in all_figures],
            "",
        ]
        session.write_markdown("report.md", "\n".join(report_lines))
        session.set_extra(output_sha256={
            p.name: full_sha256(p) for p in session.output_dir.iterdir() if p.suffix in {".csv", ".parquet"}
        })
        session.finalize(validate=True, strict=True)

    return {
        "playbook": "publication_figure_atlas",
        "output_dir": str(Path(output_dir).expanduser().resolve()),
        "representative_recording_id": rep_rid,
        "n_inference_units": int(subj_df["inference_unit_id"].nunique()),
        "figures": all_figures,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a 4-Figure 300-DPI Publication Electrophysiology Atlas from a locked Canonical MEA Bundle."
    )
    parser.add_argument("--derivatives", required=True, help="Path to locked project derivatives/ directory")
    parser.add_argument("--output-dir", required=True, help="Output directory for publication figures and source tables")
    parser.add_argument("--comparison-dir", help="Reuse a verified comparison and its locked analysis settings")
    parser.add_argument("--recording-id", default=None, help="Optional representative recording for Raster+PSTH panel")
    parser.add_argument("--psth-bin-s", type=float, default=10.0)
    parser.add_argument("--quality-tiers", default="SUA_strict,SUA_lenient")
    parser.add_argument("--minimum-n-for-test", type=int, default=6)
    args = parser.parse_args(argv)

    tiers = tuple(t.strip() for t in str(args.quality_tiers).split(",") if t.strip())
    res = run_publication_figure_atlas(
        args.derivatives,
        args.output_dir,
        representative_recording_id=args.recording_id,
        comparison_dir=args.comparison_dir,
        psth_bin_s=args.psth_bin_s,
        quality_tiers=tiers,
        minimum_n_for_test=args.minimum_n_for_test,
    )
    print(f"Publication Figure Atlas complete ({len(res['figures'])} figure files) -> {res['output_dir']}")
    return 0


__all__ = ["main", "run_publication_figure_atlas"]

if __name__ == "__main__":
    raise SystemExit(main())
