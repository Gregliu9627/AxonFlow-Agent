# Reversible phenotype signatures and drug-screen scoring

## 1. Scientific estimand

The signature workflow separates three questions:

1. Which electrophysiology endpoints differ between healthy and disease baseline?
2. Which endpoints move in the opposite direction under a reference intervention
   and become equivalent or closer to healthy?
3. Does a baseline-only multivariable disease axis move toward healthy under a
   candidate intervention without moving far off that axis?

An intervention-induced change alone is not a disease feature. A
`selected_reversible_feature` additionally requires a baseline disease effect,
paired reversal in disease, bootstrap direction stability, and a
model-by-intervention effect that is stronger in disease than healthy. TOST
equivalence to healthy is reported (alpha configurable via `tost_alpha`) and
can be made a required gate in YAML. Bootstrap reversal CIs exclude
near-zero-denominator replicates (`bootstrap_reversal_excluded_replicates`),
and `require_within_disease_drug_effect: true` optionally adds the
within-disease drug effect (`within_disease_drug_effect_significant`, always
reported) to the selection conjunction.

## 2. Required design

The recommended minimum factorial design is:

| Model | Baseline/vehicle | Reference intervention |
|---|---|---|
| Healthy | required | required for specificity |
| Disease | required | required for paired reversal |

Candidate compounds can then be added as extra event labels. `recordings.csv`
defines `group`, `subject_id`, and `experimental_unit_id`; `events.csv` defines
the baseline/intervention labels. If one subject contributes multiple slices,
the workflow averages slices to `subject_id` before screening, cross-validation,
or confidence calculations.

Use equal-duration, predeclared analysis windows when possible. Do not count
electrodes, channels, or units as independent replicates.

## 3. Phenotype matrix

`phenotype-signatures` combines:

- SUA firing/ISI/burst distributions;
- shared waveform-class proportions and class-specific firing/activity;
- baseline-only A-class proportions and class-specific physiology;
- network summaries;
- vendor MUA distributions;
- eligible LFP band-power distributions when explicitly supplied;
- optional recording/event endpoint tables, including spatial propagation or
  evoked-response features.

The feature catalog marks duration, counts, estimability, and yield columns as
QC rather than default model inputs. Missing values are imputed and features are
robust-scaled inside each cross-validation fold.

Optional endpoint tables require `recording_id`, `event_id`, and one or more
numeric columns. For example:

```text
recording_id,event_id,evoked_response_probability,evoked_latency_ms,
recruitment_area_um2,propagation_speed_um_per_ms,paired_pulse_ratio
```

Pass this table with `--endpoint-table`. Stimulus artifacts and recovery samples
must be excluded before those endpoints are calculated.

Optional fixed-label inputs are:

- `--baseline-activity-classes`: A labels fitted only from the reviewed
  baseline. Their proportions and baseline physiology are eligible candidate
  disease-axis features;
- `--pharmacodynamic-patterns`: P labels constructed from
  baseline/treatment/recovery trajectories. Their composition is descriptive
  and available for reversal reporting, but is marked
  `post_treatment_response_descriptor` and cannot enter disease-axis training.

This prohibition also applies when a user lists a P-derived column explicitly
under `model_features`; the command stops rather than accepting leakage.

## 4. Reviewed signature plan

Generate a starter plan from the packaged example config (`signature_plan.example.yaml` bundled inside `maxone_mea/bundled_configs/`):

```bash
python -c "from maxone_mea.config import bundled_config_path; print(bundled_config_path('signature_plan.example.yaml').read_text())" > PROJECT/signature_plan.yaml
```

The values of `healthy_group`, `disease_group`, `baseline_label`, and every
intervention `label` must exactly match the metadata. A reference intervention
such as ketamine may mark both acute and recovery labels with
`reference_signature: true`. Candidate labels remain false.

Do not select model features after looking at ketamine coefficients. By default
the elastic-net disease axis sees all endpoints marked
`recommended_for_model`; the reference intervention is never used during
disease-axis fitting. If a user-supplied `model_features` list overlaps the
reversal screen's selected features, the command prints a loud
circular-selection warning and records
`model_features_overlap_with_screen` in the saved model artifact.

## 5. Run discovery and internal validation

The stage is opt-in because group and phase names are study-specific:

```bash
python -m maxone_mea.bundled_workflows.run_mea_pipeline \
  --recordings DERIVATIVES/metadata/recordings.csv \
  --events DERIVATIVES/metadata/events.csv \
  --config maxwell_pharmacology.yaml \
  --output-root DERIVATIVES \
  --stages phenotype-signatures \
  --signature-plan PROJECT/signature_plan.yaml \
  --execute
```

This command expects previously generated per-recording SUA features, network
summaries, and vendor MUA rates. Manual waveform curation is a mandatory
two-step boundary between `postprocess` and downstream stages:

1. Run through `export-waveform-review` (`mea upstream` or the driver stage),
   inspect `spike_waveform_review.html`, and export `manual_waveform_review.csv`.
2. Apply the review via `mea apply-waveform-curation` (or `mea resume`), then
   run the post-review downstream stages:

```bash
python -m maxone_mea.bundled_workflows.run_mea_pipeline \
  --recordings DERIVATIVES/metadata/recordings.csv \
  --events DERIVATIVES/metadata/events.csv \
  --config maxwell_pharmacology.yaml \
  --output-root DERIVATIVES \
  --stages unit-features,cluster-waveforms-group,cluster-baseline-activity,network,sua-cluster-downstream,phenotype-signatures \
  --signature-plan PROJECT/signature_plan.yaml \
  --execute
```

The direct CLI additionally accepts `--lfp-band-power`,
`--waveform-classes`, `--baseline-activity-classes`,
`--pharmacodynamic-patterns`, and `--endpoint-table`.

## 6. Validation model

The disease axis is an elastic-net logistic model trained only on healthy and
disease baseline rows. It uses nested stratified group cross-validation with
`subject_id` as the group, fold-local median imputation and robust scaling,
bootstrap AUC confidence intervals, label-permutation testing, and outer-fold
coefficient stability. Feature eligibility (missingness/near-constancy) is
re-derived from each outer training fold
(`cv_feature_eligibility_filter: outer_train_fold_only`, per-fold lists in
`outer_fold_features`); the frozen deployment model keeps the full-baseline
filter.

After the final baseline model is frozen, all intervention rows are projected
without refitting. For disease probability \(S\):

```text
rescue = (median disease baseline S - intervention S)
         / (median disease baseline S - median healthy baseline S)
```

Values near 0 indicate no rescue and values near 1 indicate movement to the
healthy baseline. The two anchor medians come from the **out-of-fold**
cross-validation predictions, not from the final model's in-sample predictions
(`baseline_probability_median_source: out_of_fold_cross_validation`; the
in-sample values are kept as `*_insample` audit fields, and
`rescue_anchors_degenerate` flags an undefined scale → NaN rescue).
`off_axis_distance` quantifies movement orthogonal to the
learned disease direction. The exploratory rank subtracts an off-axis penalty,
but it is not a final hit call because the MEA workflow does not measure
viability or general toxicity.

## 7. Independent validation

Internal cross-validation is not external validation. Build a phenotype matrix
for a new animal/donor/batch cohort using the same feature definitions, then
apply the saved model without refitting:

```bash
mea score-phenotype-signature \
  --phenotype-matrix VALIDATION/phenotype_inference_unit_level.parquet \
  --model DISCOVERY/disease_signature_model.json \
  --signature-plan PROJECT/signature_plan.yaml \
  --output-dir VALIDATION/frozen_signature_scores
```

Predeclare success criteria for external AUC, direction of selected features,
reference-drug rescue, off-axis distance, and orthogonal viability/safety.

## 8. Interpretation limits

- A reversible endpoint is disease-associated, not proven causal.
- Acute ketamine effects may reflect direct NMDAR pharmacology; sustained
  recovery and behavior association provide stronger construct validity.
- High AUC with few animals is unstable even when there are thousands of
  electrodes or units.
- The exploratory compound score is efficacy-profile evidence only until an
  independent viability/toxicity assay is supplied.
- Shared waveform classes are putative phenotypes, not confirmed cell types.
