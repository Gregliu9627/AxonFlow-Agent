# `maxone_mea.downstream` Guardrailed Primitives API Reference

Every custom downstream Python script authored by the agent MUST load data through `load_canonical_bundle()` and compute rates, normalizations, kinetics, and statistics through these five primitives.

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
)
```

## 1. `load_canonical_bundle(derivatives_dir, verify_hashes=True)`
- Verifies SHA-256 fingerprints of `recordings.csv`, `events.csv`, and every per-recording upstream table against `bundle_lock.json`.
- Key methods: `bundle.recording_ids`, `bundle.recordings`, `bundle.events`, `bundle.unit_spike_trains(rec_id)` (preserves 0-spike curated units!), `bundle.bad_intervals(rec_id)`, `bundle.pulses(rec_id)`, `bundle.lfp_band_power(rec_id)` (returns `None` on ineligible 300 Hz HPF files).

## 2. `ExposureClock(recording_id, total_duration_s, bad_intervals=..., pulses=...)`
- `clock.build_sliding_windows(start_s, stop_s, window_s, step_s=..., min_valid_fraction=0.5, phase=..., role=...)`
- `clock.measure_spike_trains(entity_spikes, windows, entity_column="unit_id", window_id_column="event_id")`
- **Anti-pattern (PROHIBITED)**: `len(spikes_in_win) / (stop_s - start_s)` or `df.groupby("unit_id")` on spike rows alone (which drops silent units!).

## 3. `BaselineAnchor` & `detrend_rundown`
- `anchor = BaselineAnchor.from_events(bundle.events)` — raises `ValueError` if any `drug`/`blocker`/`challenge`/`washout` event is included.
- `anchor.audit_stationarity(clock, trains)` — checks pre-drug split-half stability.
- `anchor.normalize_features(df, value_columns=("firing_rate_hz",))` — emits `<col>_baseline`, `<col>_delta_vs_baseline`, `<col>_log2fc_vs_baseline`, and `<col>_within_entity_scaled` as distinct columns.
- `detrend_rundown(df, anchor, method="baseline_washout_linear" | "baseline_washout_loglinear" | "vehicle_cohort_curve")`.

## 4. `EvokedResponseExtractor` & `ChallengeKineticsExtractor`
- `EvokedResponseExtractor(rec_id, dur_s, bad_intervals=...).extract(trains, pulses, events)` -> `(psth_df, unit_metrics_df, phase_summary_df)`.
- `ChallengeKineticsExtractor(clock, bin_s=10.0).extract(trains, events)` -> `(timecourse_df, unit_kinetics_df, rec_summary_df)`.

## 5. `SubjectInferenceEngine(bundle.recordings, inference_unit="auto", minimum_n_for_test=6)`
- `subj_df = engine.aggregate_to_inference_units(unit_or_rec_table, label_column="phase")` — collapses units/electrodes to slice, and multiple slices per animal to `subject_id`.
- `engine.paired_contrasts(subj_df, contrasts=[("baseline_VEH", "drug_X")])`
- `engine.difference_in_differences(subj_df, pre_label="baseline_VEH", post_label="drug_X", vehicle_arm="Vehicle", treatment_arm="Drug")`
- `engine.score_drug_rescue_trajectories(subj_df, feature_columns=[...], healthy_group="Sham", disease_group="SNI", baseline_label="baseline_VEH", post_label="drug_X", vehicle_arm="Vehicle", reference_rescue_arm="Ketamine")`
