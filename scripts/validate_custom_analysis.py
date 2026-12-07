#!/usr/bin/env python3
"""Exit-Contract Validator for AI-Authored & Personalized Downstream MEA Analyses.

Every custom analysis directory produced under `AxonFlow-Agent` must pass this
validator before results are reported to the researcher:

1. Upstream `CanonicalMEABundle` (`bundle_lock.json`) exists and passes SHA-256 verification.
2. `run_manifest.json` exists in `<output_dir>` and binds the current SHA-256 of `bundle_lock.json`.
3. Zero pseudoreplication: any table carrying inferential `p_value` / `fdr_q_value` columns
   must NOT contain neuron/electrode/pair columns (`unit_id`, `channel_id`, `electrode_id`, etc.).
4. Protocol-complete recordings & windows + mask-exact exposure & complete rectangular grids:
   - Every recording in `bundle.recording_ids` must be present in per-recording / entity rate tables.
   - Event-level tables must cover every protocol `event_id` in `bundle.events` (and custom sliding-window
     tables must match `declared_windows_by_recording` in `run_manifest.json` while covering every
     protocol `parent_event_id` / `phase` from `bundle.events`), catching whole-phase deletions.
   - Subject-level stage tables must cover all expected biological replicates and declared `expected_analysis_labels`.
   - Paired `.parquet` and `.csv` tables sharing a stem must have identical row counts and columns.
   - Rate tables (`firing_rate_hz` / `burst_rate_per_min`) must carry `valid_duration_s`, emit `NaN`
     when `valid_duration_s <= 0`, and retain all curated units (including `0.0 Hz` silent rows).
5. Non-empty figure files (`figures/*.svg`, `*.png`) paired with non-empty `.csv` source data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from maxone_mea.contracts import read_table
from maxone_mea.downstream import BaselineAnchor, SubjectInferenceEngine, bundle_lock_path, load_canonical_bundle
from maxone_mea.provenance import full_sha256, read_run_manifest, stale_manifest_inputs

_INFERENTIAL_COLUMNS = frozenset(
    {
        "p_value",
        "fdr_q_value",
        "q_value",
        "p_adj",
        "wilcoxon_p",
        "mannwhitney_p",
    }
)
_PSEUDOREPLICATION_ENTITY_COLUMNS = frozenset(
    {
        "unit_id",
        "unit_key",
        "channel_id",
        "electrode_id",
        "spike_index",
        "source",
        "target",
    }
)
_SPARSE_OBSERVATION_COLUMNS = frozenset({"burst_id", "source", "target", "pulse_id"})
_RATE_COLUMNS = ("firing_rate_hz", "burst_rate_per_min")
_GRID_ENTITY_COLUMNS = ("unit_id", "channel_id", "electrode_id")
_GRID_WINDOW_COLUMNS = ("event_id", "window_id")


def _issue(code: str, path: Path, message: str) -> dict[str, str]:
    return {"code": code, "path": str(path), "message": message}


def _discover_unique_tables(out_dir: Path) -> tuple[list[Path], list[tuple[Path, Path]]]:
    """Return top-level tables plus `(parquet_path, csv_path)` pairs sharing a stem."""
    parquet_map = {p.stem: p for p in sorted(out_dir.glob("*.parquet"))}
    csv_map = {p.stem: p for p in sorted(out_dir.glob("*.csv"))}
    stems = sorted(set(parquet_map) | set(csv_map))
    unique = [parquet_map.get(s, csv_map.get(s)) for s in stems]  # type: ignore[misc]
    pairs = [(parquet_map[s], csv_map[s]) for s in stems if s in parquet_map and s in csv_map]
    return unique, pairs


def validate_custom_analysis_dir(
    output_dir: str | Path,
    derivatives_dir: str | Path,
    *,
    quality_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient"),
) -> tuple[bool, list[dict[str, str]]]:
    """Validate all scientific exit contracts on `output_dir` against `derivatives_dir`."""
    out = Path(output_dir).expanduser().resolve()
    deriv = Path(derivatives_dir).expanduser().resolve()
    issues: list[dict[str, str]] = []

    if not out.is_dir():
        return False, [_issue("MISSING_OUTPUT_DIR", out, f"Analysis output directory does not exist: {out}")]

    # 1. Verify Canonical MEA Bundle integrity
    lock_file = bundle_lock_path(deriv)
    try:
        bundle = load_canonical_bundle(deriv, verify_hashes=True)
    except Exception as exc:
        issues.append(_issue("INVALID_CANONICAL_BUNDLE", lock_file, f"Canonical bundle check failed: {exc}"))
        return False, issues

    # 2. Verify run_manifest.json binds current bundle_lock.json SHA-256
    manifest_path = out / "run_manifest.json"
    manifest = read_run_manifest(manifest_path)
    manifest_extra: dict[str, Any] = {}
    if manifest is None:
        issues.append(
            _issue("MISSING_RUN_MANIFEST", manifest_path, "Custom analysis is missing run_manifest.json")
        )
    else:
        manifest_extra = dict(manifest.get("extra") or {})
        fingerprints = manifest.get("input_fingerprints")
        lock_key = str(lock_file.resolve())
        if not isinstance(fingerprints, dict) or lock_key not in fingerprints:
            issues.append(
                _issue(
                    "UNBOUND_BUNDLE_LOCK",
                    manifest_path,
                    f"run_manifest.json does not bind bundle_lock.json ({lock_key}) in input_fingerprints",
                )
            )
        else:
            recorded_fp = fingerprints[lock_key]
            actual_sha = full_sha256(lock_file)
            if not isinstance(recorded_fp, dict) or recorded_fp.get("sha256") != actual_sha:
                issues.append(
                    _issue(
                        "STALE_BUNDLE_LOCK_HASH",
                        manifest_path,
                        "bundle_lock.json SHA-256 on disk differs from what run_manifest.json consumed",
                    )
                )
        for prob in stale_manifest_inputs(manifest_path):
            issues.append(
                _issue(
                    "STALE_MANIFEST_INPUT",
                    Path(prob["path"]),
                    prob["reason"],
                )
            )

    # 3. Protocol expectations derived directly from the locked CanonicalMEABundle
    expected_recordings = set(bundle.recording_ids)
    expected_units_by_rec = {
        rec_id: set(bundle.unit_spike_trains(rec_id, quality_tiers=quality_tiers).keys())
        for rec_id in bundle.recording_ids
    }
    protocol_events_by_rec: dict[str, set[str]] = {}
    protocol_phases_by_rec: dict[str, set[str]] = {}
    ev_table = bundle.events.copy()
    if "phase" not in ev_table.columns:
        ev_table["phase"] = ev_table["condition"]
    for rec_id in bundle.recording_ids:
        sub_ev = ev_table.loc[ev_table["recording_id"].astype(str) == str(rec_id)]
        protocol_events_by_rec[rec_id] = set(sub_ev["event_id"].astype(str))
        protocol_phases_by_rec[rec_id] = set(sub_ev["phase"].astype(str))

    declared_sliding_by_rec: dict[str, set[str]] | None = None
    raw_decl = manifest_extra.get("declared_windows_by_recording")
    if isinstance(raw_decl, dict):
        declared_sliding_by_rec = {
            str(k): {str(w) for w in v}
            for k, v in raw_decl.items()
            if isinstance(v, (list, tuple, set))
        }
    expected_analysis_labels: set[str] | None = None
    raw_labels = manifest_extra.get("expected_analysis_labels")
    if isinstance(raw_labels, (list, tuple, set)):
        expected_analysis_labels = {str(x) for x in raw_labels}

    engine_ref = SubjectInferenceEngine(bundle.recordings, inference_unit="auto")
    expected_subjects = set(bundle.recordings[engine_ref.unit_source_column].astype(str).str.strip())
    rec_to_subject = dict(
        zip(
            bundle.recordings["recording_id"].astype(str),
            bundle.recordings[engine_ref.unit_source_column].astype(str).str.strip(),
        )
    )
    protocol_phases_by_subject: dict[str, set[str]] = {s: set() for s in expected_subjects}
    for rec_id, phases in protocol_phases_by_rec.items():
        subj = rec_to_subject.get(rec_id)
        if subj is not None:
            protocol_phases_by_subject.setdefault(subj, set()).update(phases)
    all_proto_phases = set().union(*protocol_phases_by_rec.values()) if protocol_phases_by_rec else set()

    # Classify each subject's semantic stage coverage directly from bundle.events so
    # semantic-stage tables (e.g. baseline / post_treatment / drug_steady_state / washout)
    # are also verified per biological replicate.
    anchor_ref = BaselineAnchor.from_events(ev_table) if not ev_table.empty else None
    baseline_ev_keys = (
        set(
            zip(
                anchor_ref.baseline_events["recording_id"].astype(str),
                anchor_ref.baseline_events["event_id"].astype(str),
            )
        )
        if anchor_ref is not None
        else set()
    )
    subject_semantic_caps: dict[str, set[str]] = {s: set() for s in expected_subjects}
    for row in ev_table.itertuples(index=False):
        rec_id = str(row.recording_id)
        subj = rec_to_subject.get(rec_id)
        if subj is None:
            continue
        ev_id = str(row.event_id)
        ph_low = str(getattr(row, "phase", "")).lower()
        cond_low = str(getattr(row, "condition", "")).lower()
        txt = f"{ph_low} {cond_low}"
        if (rec_id, ev_id) in baseline_ev_keys:
            subject_semantic_caps[subj].add("baseline")
        elif any(k in txt for k in ("washout", "wash", "recovery")):
            subject_semantic_caps[subj].add("washout")
        elif any(k in txt for k in ("kcl", "viability", "high_k")):
            subject_semantic_caps[subj].add("viability")
        else:
            subject_semantic_caps[subj].add("treatment")

    # 4. Inspect all output tables for pair consistency, pseudoreplication, protocol completeness, and grids
    tables, stem_pairs = _discover_unique_tables(out)
    csv_files = sorted(out.glob("*.csv"))
    if not tables:
        issues.append(
            _issue("NO_OUTPUT_TABLES", out, "No .parquet or .csv result tables found in output directory")
        )

    for pq_path, csv_path in stem_pairs:
        try:
            df_pq = read_table(pq_path)
            df_csv = read_table(csv_path)
            if len(df_pq) != len(df_csv) or list(df_pq.columns) != list(df_csv.columns):
                issues.append(
                    _issue(
                        "PARQUET_CSV_MISMATCH",
                        csv_path,
                        f"{pq_path.name} ({len(df_pq)} rows) and {csv_path.name} ({len(df_csv)} rows) are out of sync.",
                    )
                )
        except Exception as exc:
            issues.append(_issue("UNREADABLE_TABLE_PAIR", csv_path, f"Failed comparing Parquet/CSV pair: {exc}"))

    for tbl_path in tables:
        try:
            df = read_table(tbl_path)
        except Exception as exc:
            issues.append(_issue("UNREADABLE_TABLE", tbl_path, f"Failed to read table: {exc}"))
            continue

        cols = set(df.columns)
        is_sparse_obs = bool(_SPARSE_OBSERVATION_COLUMNS & cols)

        # 4a. Pseudoreplication check on any table with p_value / fdr_q_value
        inf_present = sorted(_INFERENTIAL_COLUMNS & cols)
        if inf_present:
            leaked_entities = sorted(_PSEUDOREPLICATION_ENTITY_COLUMNS & cols)
            if leaked_entities:
                issues.append(
                    _issue(
                        "PSEUDOREPLICATION_VIOLATION",
                        tbl_path,
                        f"Table contains hypothesis-test column(s) {inf_present} alongside sub-subject "
                        f"entity column(s) {leaked_entities}. Aggregate to subject_id / inference_unit_id first.",
                    )
                )

        # 4b. Subject-level table checks: no duplicate rows + complete subjects & expected stages
        if {"inference_unit_id", "analysis_label"} <= cols and not (_PSEUDOREPLICATION_ENTITY_COLUMNS & cols) and not inf_present:
            extra_keys = [c for c in ("group", "treatment_arm") if c in cols]
            key_cols = ["inference_unit_id", "analysis_label", *extra_keys]
            if df.duplicated(key_cols).any():
                issues.append(
                    _issue(
                        "DUPLICATE_INFERENCE_ROWS",
                        tbl_path,
                        f"Table has duplicate rows for biological replicate keys {key_cols} (unrolled slices).",
                    )
                )
            obs_subjects = set(df["inference_unit_id"].astype(str))
            missing_subj = sorted(expected_subjects - obs_subjects)
            if missing_subj:
                issues.append(
                    _issue(
                        "MISSING_PROTOCOL_SUBJECTS",
                        tbl_path,
                        f"Subject table dropped biological replicate(s) {missing_subj} declared in recordings.csv.",
                    )
                )
            obs_labels = set(df["analysis_label"].astype(str))
            obs_pairs = set(
                zip(
                    df["inference_unit_id"].astype(str).str.strip(),
                    df["analysis_label"].astype(str).str.strip(),
                )
            )
            # Single-scope kinetic summary tables (e.g. `kinetics_scope == 'washin_pkpd'`) have 1 descriptive scope label
            if tbl_path.stem not in {"subject_pkpd_kinetics"} and obs_labels != {"washin_pkpd"}:
                if expected_analysis_labels is not None:
                    # Only compare against expected_analysis_labels when labels belong to the stage/phase domain
                    if obs_labels <= expected_analysis_labels and obs_labels != expected_analysis_labels:
                        missing_labs = sorted(expected_analysis_labels - obs_labels)
                        issues.append(
                            _issue(
                                "MISSING_PROTOCOL_STAGES",
                                tbl_path,
                                f"Subject table is missing declared analysis stage(s) {missing_labs}.",
                            )
                        )
                else:
                    if len(all_proto_phases) >= 2 and obs_labels < all_proto_phases:
                        missing_phases = sorted(all_proto_phases - obs_labels)
                        issues.append(
                            _issue(
                                "MISSING_PROTOCOL_STAGES",
                                tbl_path,
                                f"Subject table dropped protocol phase(s) {missing_phases} from bundle.events.",
                            )
                        )

                # Per-subject `(inference_unit_id, analysis_label)` pair completeness check:
                # catches deleting even a SINGLE subject's stage row (e.g. 6 rows -> 5 rows)
                # even when every subject and every stage still appear elsewhere in the table.
                target_labels = expected_analysis_labels if expected_analysis_labels is not None else obs_labels
                expected_pairs: set[tuple[str, str]] = set()
                raw_decl_pairs = manifest_extra.get("expected_subject_stage_pairs")
                if isinstance(raw_decl_pairs, dict):
                    for s_key, labs in raw_decl_pairs.items():
                        if isinstance(labs, (list, tuple, set)):
                            for lab in labs:
                                expected_pairs.add((str(s_key).strip(), str(lab).strip()))
                elif all_proto_phases and obs_labels <= all_proto_phases and target_labels <= all_proto_phases:
                    for subj, phs in protocol_phases_by_subject.items():
                        for ph in phs:
                            expected_pairs.add((subj, ph))
                elif len(target_labels) >= 2:
                    for subj, caps in subject_semantic_caps.items():
                        for lab in target_labels:
                            lab_low = lab.lower()
                            if lab_low == "baseline":
                                if "baseline" in caps:
                                    expected_pairs.add((subj, lab))
                            elif any(k in lab_low for k in ("washout", "wash", "recovery")):
                                if "washout" in caps:
                                    expected_pairs.add((subj, lab))
                            elif any(k in lab_low for k in ("kcl", "viability", "high_k")):
                                if "viability" in caps:
                                    expected_pairs.add((subj, lab))
                            else:
                                if "treatment" in caps:
                                    expected_pairs.add((subj, lab))

                missing_pairs = sorted(expected_pairs - obs_pairs)
                if missing_pairs:
                    preview = ", ".join(f"({s}, {l})" for s, l in missing_pairs[:8])
                    suffix = f" (+{len(missing_pairs) - 8} more)" if len(missing_pairs) > 8 else ""
                    issues.append(
                        _issue(
                            "MISSING_SUBJECT_STAGE_PAIRS",
                            tbl_path,
                            f"Subject table is missing {len(missing_pairs)} expected (inference_unit_id, analysis_label) "
                            f"pair(s): {preview}{suffix}.",
                        )
                    )

        # 4c. Recording-level completeness on any non-sparse table carrying `recording_id`
        if "recording_id" in cols and not is_sparse_obs and not inf_present:
            obs_recs = set(df["recording_id"].astype(str))
            missing_recs = sorted(expected_recordings - obs_recs)
            if missing_recs:
                issues.append(
                    _issue(
                        "MISSING_PROTOCOL_RECORDINGS",
                        tbl_path,
                        f"Table is missing recording(s) {missing_recs} from bundle_lock.json.",
                    )
                )

        # 4d. Protocol window completeness on any non-sparse `(recording_id, event_id/window_id)` table
        win_cols = [c for c in _GRID_WINDOW_COLUMNS if c in cols]
        if "recording_id" in cols and win_cols and not is_sparse_obs and not inf_present:
            win_col = win_cols[0]
            is_sliding_table = ("parent_event_id" in cols) or ("bin_rank" in cols) or (win_col == "window_id")
            for rec_id, rec_grp in df.groupby(df["recording_id"].astype(str), sort=False):
                if rec_id not in expected_recordings:
                    continue
                obs_windows = set(rec_grp[win_col].astype(str))
                if is_sliding_table:
                    if declared_sliding_by_rec is None or rec_id not in declared_sliding_by_rec:
                        issues.append(
                            _issue(
                                "UNDECLARED_SLIDING_WINDOWS",
                                tbl_path,
                                f"Sliding-window table {tbl_path.name} has no declared_windows_by_recording[{rec_id!r}] in run_manifest.json.",
                            )
                        )
                    else:
                        missing_sw = sorted(declared_sliding_by_rec[rec_id] - obs_windows)
                        if missing_sw:
                            issues.append(
                                _issue(
                                    "MISSING_DECLARED_WINDOWS",
                                    tbl_path,
                                    f"Recording {rec_id!r} is missing {len(missing_sw)} declared sliding window(s): {missing_sw[:5]}",
                                )
                            )
                    if "parent_event_id" in cols:
                        obs_parents = set(rec_grp["parent_event_id"].astype(str))
                        missing_parents = sorted(protocol_events_by_rec[rec_id] - obs_parents)
                        if missing_parents:
                            issues.append(
                                _issue(
                                    "MISSING_PROTOCOL_WINDOWS",
                                    tbl_path,
                                    f"Recording {rec_id!r} dropped protocol phase event_id(s) {missing_parents} in sliding-window table.",
                                )
                            )
                    # Check that stage-aligned sliding window bin labels are strictly unique per
                    # (recording_id, entity_id) — catches rounding collisions that collapse distinct windows.
                    ent_key = [c for c in _GRID_ENTITY_COLUMNS if c in cols][:1]
                    if "bin_rank" in cols:
                        dup_bin_mask = rec_grp.duplicated([*ent_key, "bin_rank"])
                        if dup_bin_mask.any():
                            dup_bins = sorted(rec_grp.loc[dup_bin_mask, "bin_rank"].astype(str).unique().tolist())
                            issues.append(
                                _issue(
                                    "DUPLICATE_STAGE_WINDOW_BIN",
                                    tbl_path,
                                    f"Recording {rec_id!r} has duplicate stage window bin_rank value(s) "
                                    f"{dup_bins[:8]} within the same {'entity' if ent_key else 'recording'}.",
                                )
                            )
                    if {"pkpd_epoch", "epoch_bin_index"} <= cols:
                        finite_idx = rec_grp.loc[pd.to_numeric(rec_grp["epoch_bin_index"], errors="coerce").notna()]
                        if not finite_idx.empty:
                            dup_ep_mask = finite_idx.duplicated([*ent_key, "pkpd_epoch", "epoch_bin_index"])
                            if dup_ep_mask.any():
                                dup_pairs = sorted(
                                    {
                                        f"{ep}:{idx}"
                                        for ep, idx in zip(
                                            finite_idx.loc[dup_ep_mask, "pkpd_epoch"].astype(str),
                                            finite_idx.loc[dup_ep_mask, "epoch_bin_index"].astype(str),
                                        )
                                    }
                                )
                                issues.append(
                                    _issue(
                                        "DUPLICATE_STAGE_WINDOW_BIN",
                                        tbl_path,
                                        f"Recording {rec_id!r} has duplicate (pkpd_epoch, epoch_bin_index) value(s) "
                                        f"{dup_pairs[:8]} within the same {'entity' if ent_key else 'recording'}.",
                                    )
                                )
                else:
                    expected_evs = protocol_events_by_rec[rec_id]
                    missing_evs = sorted(expected_evs - obs_windows)
                    if missing_evs:
                        issues.append(
                            _issue(
                                "MISSING_PROTOCOL_WINDOWS",
                                tbl_path,
                                f"Recording {rec_id!r} is missing locked protocol event_id(s) {missing_evs} from bundle.events.",
                            )
                        )

        # 4e. Entity x Window rate table invariants (valid_duration_s + complete 0-Hz grid)
        rate_cols = [c for c in _RATE_COLUMNS if c in cols]
        ent_cols = [c for c in _GRID_ENTITY_COLUMNS if c in cols]
        if "recording_id" in cols and rate_cols and ent_cols and win_cols:
            ent_col = ent_cols[0]
            win_col = win_cols[0]
            if "valid_duration_s" not in cols:
                issues.append(
                    _issue(
                        "MISSING_VALID_DURATION",
                        tbl_path,
                        f"Rate table has {rate_cols} at ({ent_col}, {win_col}) granularity without 'valid_duration_s'.",
                    )
                )
            else:
                val_dur = pd.to_numeric(df["valid_duration_s"], errors="coerce")
                zero_dur = val_dur <= 0.0
                for rc in rate_cols:
                    r_vals = pd.to_numeric(df[rc], errors="coerce")
                    if (zero_dur & r_vals.notna()).any():
                        issues.append(
                            _issue(
                                "FAKE_ZERO_RATE_ON_UNOBSERVED_WINDOW",
                                tbl_path,
                                f"Column {rc!r} reports finite values where valid_duration_s <= 0 (must be NaN).",
                            )
                        )

            for rec_id, rec_grp in df.groupby(df["recording_id"].astype(str), sort=False):
                obs_entities = set(rec_grp[ent_col].astype(str))
                obs_windows = set(rec_grp[win_col].astype(str))
                expected_n = len(obs_entities) * len(obs_windows)
                if len(rec_grp) != expected_n or rec_grp.duplicated([ent_col, win_col]).any():
                    issues.append(
                        _issue(
                            "INCOMPLETE_ENTITY_WINDOW_GRID",
                            tbl_path,
                            f"Recording {rec_id!r} has {len(rec_grp)} rows for {len(obs_entities)} {ent_col}(s) x "
                            f"{len(obs_windows)} {win_col}(s) (expected rectangular {expected_n} rows; "
                            "silent 0-Hz windows must not be dropped).",
                        )
                    )
                if ent_col == "unit_id" and rec_id in expected_units_by_rec:
                    expected_roster = expected_units_by_rec[rec_id]
                    missing_units = sorted(expected_roster - obs_entities)
                    if missing_units:
                        issues.append(
                            _issue(
                                "SILENT_UNITS_DROPPED",
                                tbl_path,
                                f"Recording {rec_id!r} dropped curated unit(s) {missing_units[:10]} from {tbl_path.name} "
                                "(active-only filtering biases population rates upward).",
                            )
                        )

    # 5. Check figure files and paired CSV source data
    fig_dir = out / "figures"
    fig_files = (
        sorted(
            p
            for p in fig_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".svg", ".png", ".pdf"}
        )
        if fig_dir.is_dir()
        else []
    )
    for fig_path in fig_files:
        if fig_path.stat().st_size == 0:
            issues.append(_issue("EMPTY_FIGURE_FILE", fig_path, f"Figure file is empty (0 bytes): {fig_path.name}"))

    if fig_files:
        nonempty_csvs = [p for p in csv_files if p.stat().st_size > 0]
        if not nonempty_csvs:
            issues.append(
                _issue(
                    "MISSING_SOURCE_DATA_CSV",
                    out,
                    "Figures were generated in figures/, but no non-empty .csv source-data tables exist alongside them.",
                )
            )

    return len(issues) == 0, issues


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate scientific & provenance exit contracts on a custom MEA downstream output directory."
    )
    parser.add_argument("output_dir", help="Custom downstream analysis output directory to validate")
    parser.add_argument("--bundle", required=True, help="Path to locked project derivatives/ directory")
    parser.add_argument("--json", action="store_true", help="Emit validation report as JSON")
    args = parser.parse_args(argv)

    ok, issues = validate_custom_analysis_dir(args.output_dir, args.bundle)
    payload: dict[str, Any] = {
        "valid": ok,
        "output_dir": str(Path(args.output_dir).expanduser().resolve()),
        "bundle_derivatives": str(Path(args.bundle).expanduser().resolve()),
        "n_issues": len(issues),
        "issues": issues,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        if ok:
            print(f"[PASS] Custom analysis passed all exit contracts: {payload['output_dir']}")
        else:
            print(f"[FAIL] Custom analysis failed {len(issues)} exit contract(s): {payload['output_dir']}")
            for item in issues:
                print(f"  - [{item['code']}] {item['path']}: {item['message']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
