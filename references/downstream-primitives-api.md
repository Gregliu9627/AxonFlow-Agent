# `maxone_mea.downstream` Guardrailed Primitives API Reference

Every custom downstream Python script authored by the agent MUST load data through `load_canonical_bundle()` and compute rates, normalizations, kinetics, and statistics through these core guardrailed primitives.

```python
from maxone_mea.downstream import (
    load_canonical_bundle,
    ExposureClock,
    BaselineAnchor,
    detrend_rundown,
    verify_terminal_viability,
    EvokedResponseExtractor,
    ChallengeKineticsExtractor,
    SubjectInferenceEngine,
    assert_inference_unit_table,
    bh_adjust,
)
```

## 0. Canonical Bundle File & Column Quick Reference (`derivatives/`)

For the full directory map and copy-paste Python / R / MATLAB / Prism recipes, see [`docs/OUTPUT_DATA_GUIDE.md`](https://github.com/Gregliu9627/AxonFlow/blob/main/docs/OUTPUT_DATA_GUIDE.md). Key frozen tables under `derivatives/` (all indexed by `bundle_lock.json`):

- `metadata/recordings.csv`: `recording_id`, `recording_path`, `experimental_unit_id`, `subject_id`, `group`, `treatment_arm`.
- `metadata/events.csv`: `recording_id`, `event_id`, `phase`, `condition`, `role`, `concentration_nM` (optional), `start_s`, `stop_s`.
- `recordings/<id>/artifacts/channel_qc_effective.parquet`: `channel_id`, `x_um`, `y_um`, `is_good` (post-demotion authoritative channel QC).
- `recordings/<id>/artifacts/bad_intervals.parquet`: `recording_id`, `channel_id` (blank/null = shared array-wide; non-empty = channel-local), `start_s`, `stop_s`, `reason`, `source`.
- `recordings/<id>/pulses/stim_pulses.parquet`: `pulse_id`, `train_id`, `stim_type`, `pulse_time_s`, `blank_before_ms`, `blank_after_ms`.
- `recordings/<id>/spikes/<sorter>/sua/unit_quality_metrics_manual_curated.parquet`: `unit_id`, `quality_tier` (`SUA_strict`, `SUA_lenient`, `multi_unit_or_noise`), `num_spikes`, `isi_violations_ratio_valid_time`, `snr_valid_noise`, `presence_ratio_valid_time`, `duplicate_candidate_exclude`.
- `recordings/<id>/spikes/<sorter>/sua/unit_waveform_features.parquet`: `unit_id`, `main_channel_id`, coordinates (`x_um`/`y_um`), `waveform_metric_valid`, `trough_to_peak_ms_upsampled`, `negative_half_width_ms_upsampled`, `peak_to_trough_ratio_upsampled`, `repolarization_slope_normalized_per_ms`, `waveform_was_inverted`.
- `recordings/<id>/spikes/<sorter>/features/sorted_unit_spikes.parquet`: `recording_id`, `unit_id`, `main_channel_id`, `frame_no_relative`, `time_s`, `sorting_duration_s`, `time_is_good` (always filter to `True` for clean spikes).
- `recordings/<id>/spikes/<sorter>/features/unit_condition_features.parquet`: `unit_id`, `event_id`, `valid_duration_s`, `excluded_duration_s`, `n_spikes`, `firing_rate_hz`, `isi_median_s`, `isi_cv`, `cv2`, `burst_isi_fraction`.
- `recordings/<id>/spikes/<sorter>/network/{network_bursts,sttc_edges,network_condition_summary,network_node_metrics}.parquet`: array bursts and pairwise STTC edges.
- `recordings/<id>/lfp/lfp_channel_band_power.parquet` (only when `lfp_eligibility.json` confirms `hardware_hpf_hz <= 5 Hz` and `output_class == "standard_lfp"`).
- `recipes/<recipe>/*.{csv,parquet}`: dual CSV/Parquet recipe tables (`unit_phase_features`, `subject_phase_summary`, `paired_contrast_statistics`, `vehicle_did_statistics`, `evoked_psth`, `challenge_timecourse`, etc.) ready for direct plotting or secondary analysis.

## 1. `load_canonical_bundle(derivatives, verify_hashes=True)`
- Verifies SHA-256 fingerprints of `recordings.csv`, `events.csv`, and every per-recording upstream table against `bundle_lock.json`.
- Key methods: `bundle.recording_ids`, `bundle.recordings`, `bundle.events`, `bundle.unit_spike_trains(rec_id, clean_only=True)` (preserves 0-spike curated units and filters to `time_is_good` spikes when `clean_only=True`!), `bundle.bad_intervals(rec_id)`, `bundle.pulses(rec_id)`, `bundle.lfp_band_power(rec_id)` (returns `None` on ineligible 300 Hz HPF files).

## 2. `ExposureClock(recording_id, total_duration_s, bad_intervals=..., pulses=..., retained_channel_ids=...)`
- `clock.build_sliding_windows(start_s, stop_s, window_s, step_s=..., min_valid_fraction=0.5, phase=..., role=..., anchor="start" | "end")`
- `clock.measure_spike_trains(entity_spikes, windows, entity_column="unit_id", window_id_column="event_id", entity_channels=..., min_burst_spikes=3)` — applies pulse blanking (`excluded_intervals`) and per-channel local masks (when `entity_channels` is supplied) to rate denominators while using `macro_bad_intervals` (excluding sub-25 ms pulse blanks) for ISI/burst metrics so high-frequency stimulation does not fragment spike trains.
- **Anti-pattern (PROHIBITED)**: `len(spikes_in_win) / (stop_s - start_s)` or `df.groupby("unit_id")` on spike rows alone (which drops silent units!).

## 3. `BaselineAnchor`, `detrend_rundown`, & `verify_terminal_viability`
- `anchor = BaselineAnchor.from_events(bundle.events)` — raises `ValueError` if any `drug`/`blocker`/`challenge`/`washout` event is included.
- `anchor.audit_stationarity(clock, trains, entity_channels=...)` — checks pre-drug split-half stability over equal-clean-time baseline halves using per-unit channel masks when `entity_channels` is supplied.
- `anchor.normalize_features(df, value_columns=("firing_rate_hz",))` — emits `<col>_baseline`, `<col>_delta_vs_baseline`, `<col>_log2fc_vs_baseline`, and `<col>_within_entity_scaled` (scaled strictly by baseline maximum without post-drug leakage) as distinct columns.
- `detrend_rundown(df, anchor, method="baseline_washout_linear" | "baseline_washout_loglinear" | "vehicle_cohort_curve", ..., recordings_metadata=bundle.recordings)` — weights baseline/washout spans by `valid_duration_s` and aggregates Vehicle reference curves by recording -> subject when `recordings_metadata` is supplied.
- `verify_terminal_viability(entity_features, events, recording_id=..., clock=clock, entity_spikes=trains, entity_channels=..., bin_s=10.0)` — evaluates transient 10 s peak firing during terminal High-K+ / viability challenges with per-channel local mask accounting so slices entering rapid depolarization block are still recognized as viable.

## 4. `EvokedResponseExtractor` & `ChallengeKineticsExtractor`
- `EvokedResponseExtractor(rec_id, dur_s, bad_intervals=...).extract(trains, pulses, events, entity_channels=...)` -> `(psth_df, unit_metrics_df, phase_summary_df)` (isolates per-unit channel-local bad intervals when `entity_channels` is provided without leaking masks across unrelated units, and respects `blank_before_ms` / `blank_after_ms`).
- `ChallengeKineticsExtractor(clock, bin_s=10.0).extract(trains, events)` -> `(timecourse_df, unit_kinetics_df, rec_summary_df)`.

## 5. `SubjectInferenceEngine(bundle.recordings, inference_unit="auto", minimum_n_for_test=6)`
- `subj_df = engine.aggregate_to_inference_units(unit_or_rec_table, label_column="phase", passthrough_recording_cols=...)` — collapses multiple windows per `(recording_id, analysis_label, entity)` before taking across-entity summaries, performs 3-stage rollup (`recording -> experimental_unit -> subject`), and excludes non-endpoint clock/metadata columns by default.
- `engine.paired_contrasts(subj_df, contrasts=[("baseline_VEH", "drug_X")], stratify_by=("group", "treatment_arm"))` — emits exact Walsh-average `hodges_lehmann_delta`, auto-stratifies split-animal designs by `treatment_arm`, and withholds finite p-values (`NaN`) when `n_pairs < max(4, minimum_n_for_test)`.
- `engine.difference_in_differences(subj_df, pre_label="baseline_VEH", post_label="drug_X", vehicle_arm="Vehicle", treatment_arm="Drug")` — filters by `arm_column` before indexing, runs paired within-subject Wilcoxon DiD (`tested_wilcoxon_paired_did`) on split-animal block designs vs Mann-Whitney U on independent arms, and gates finite p-values on `N >= max(4, minimum_n_for_test)`.
- `engine.score_drug_rescue_trajectories(subj_df, feature_columns=[...], healthy_group="Sham", disease_group="SNI", baseline_label="baseline_VEH", post_label="drug_X", vehicle_arm="Vehicle", reference_rescue_arm="Ketamine")` — uses `class_weight="balanced"`, label-blind class-balanced fold midpoint imputation (`baseline_imputation_scope="fold_local_class_balanced_blind_midpoint"`), matched held-out fold models for BOTH `prob_pre` and `prob_post` (zero synthetic `R_disease` bias when `X_post == X_pre`), leave-one-out Ketamine reference vectors (`reference_rescue_vector_loo_applied`), emits `rescue_score_vehicle_centered`, retains silenced post-treatment slices with `NaN` conditional features (penalized via `post_feature_missingness`), and records `weak_baseline_separation_warning` in `model_info`.

## 6. Custom Analysis Manifest Keys (for `validate_custom_analysis.py`)
Write `run_manifest.json` via `write_run_manifest(..., command="playbook:<name>", inputs=[bundle_lock_path(bundle.derivatives)], config=..., extra={...})` and declare:
- `declared_windows_by_recording` (when emitting custom sliding-window tables);
- `expected_analysis_labels` (and optionally `expected_subject_stage_pairs`) for subject-level stage completeness;
- `config["minimum_n_for_test"]` matching the `SubjectInferenceEngine` floor used.
