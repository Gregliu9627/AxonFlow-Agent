# SUA, clustering, PSTH, raster, and waveform figures

## Contents

1. Required inputs
2. Unit curation
3. Waveform-based clustering
4. Baseline activity/dynamics clustering
5. Pharmacodynamic activity-pattern classification
6. Fixed-label multi-view downstream analysis
7. Raster and PSTH definitions
8. Scaling and normalization
9. Representative waveforms
10. Detailed SUA outputs
11. Interpretation limits

## 1. Required inputs

Require:

- whole-recording sorting;
- `sua/unit_quality_metrics.parquet`;
- waveform features/classes and sorting analyzer;
- `features/sorted_unit_spikes.parquet`;
- `features/unit_condition_features.parquet`;
- reviewed `events.csv`;
- `artifacts/bad_intervals.parquet`.

Do not build SUA figures only from vendor spike detections.

## 2. Unit curation

Use strict and lenient quality tiers as explicit labels. Preserve:

- spike count;
- SNR;
- ISI violation ratio;
- amplitude cutoff where available;
- main channel and spatial location;
- waveform template and time axis.

Show strict/lenient composition in source data. Do not hide the effect of
curation thresholds.

### Review diagnostics before bundle lock

Run `axonflow-agent review-qc --review-dir REVIEW_DIR --json` to verify the three exported files against the manifest and summarize them. This step never creates decisions. Distinguish missing evidence from zero observed overlap. Report the candidate ID, the recording and the page number together.

- The main trace uses the largest peak-to-peak channel. The tier SNR can come from another channel. Report both values with their channels. A missing display-channel denominator stays unavailable.
- Check the event count required for strict selection against the valid exposure. Short records can exclude stable low-rate cells. A missing amplitude cutoff limits assessment of completeness.
- Compare signed single snippets, median, template, peak offset and the pre-AP trace when available. Weak recovery, positive-first morphology or a narrow valley alone do not justify exclusion or a cell-type label.
- Signed asymmetry uses baseline-relative positive peaks on either side of the negative trough. Negative values mean the earlier peak is taller. Small peaks are sensitive to baseline choice. The clustering features may use a polarity correction. Inspect the signed template and the first and last half of the recording together. Temporal agreement can also occur for a stable artifact.
- The refractory screen uses the recorded Kilosort4 duplicate window. Report `unavailable` for unknown settings and `missing` for absent evidence. For `insufficient`, even zero pairs could not establish the 10% bound. For `not_supported`, there was enough opportunity but the observed pairs exceeded the model target. A `supported` result only meets this model criterion. Never infer a probability of SUA identity from the bound. Keep every status separate from the automatic tier and human decision.
- Check the five-neighbor label agreement with its named template peer and shared contacts. This balanced, in-sample comparison covers one pair and can miss other competitors. Keep the time-overlap peer distinct. Do not apply probe-specific separation thresholds to the MEA report.
- Inspect overlap in both directions and compare the time-shift control and means of matching and remaining snippets. Nearby correlated neurons and network bursts can produce coincidences. A timing warning does not authorize a deletion or merge. The template similarity panel may select a different peer.

## 3. Waveform-based clustering

The bundled generic pipeline derives waveform features including:

- 10× cubic-spline trough-to-peak time;
- 10× cubic-spline negative half-width;
- post-trough peak / negative-trough-depth ratio;
- amplitude-normalized repolarization slope;
- normalized-waveform principal components;
- spatial spread and footprint size.

Native sample-grid width and raw amplitude are audit fields, not clustering
inputs. The default primary feature space block-balances interpolated scalar
morphology and the first three gain-normalized template PCs; morphology-only is
the declared fallback. HD-MEA spatial spread and footprint size remain a
sensitivity feature set because electrode layout and neuron–electrode distance
can otherwise become a false biological class.

The primary model is selected from Gaussian mixtures with `k=1–6` and
full/tied/diagonal/spherical covariance. `k=1` is an explicit null, not merely
another BIC row, and the null is the **best one-component model across
covariance families**, not the candidate's own family. A `full` `k=1` fit is
always added to the grid even when the configured candidate families exclude
it, because a correlated single population needs a null able to express that
correlation: comparing a diagonal `k=2` only against a diagonal `k=1` lets one
correlated continuum be split into two "phenotypes" that pass every downstream
robustness gate. A `k>1` GMM is accepted only when all of the following pass:

- ΔBIC versus the best cross-family `k=1` model (the family used is recorded in
  `null_bic_covariance_type`);
- realized and high-confidence minimum class size;
- silhouette separation;
- repeated 80% unit-subsample ARI;
- leave-one-subject/donor/recording-out ARI when multiple independent groups
  are available;
- minimum multi-group coverage and maximum single-group dominance per class;
- assigned fraction and posterior confidence;
- ARI agreement with an independently fitted K-means, Ward, or HDBSCAN
  candidate at the **same realized k** that passed the same non-consensus
  gates.

Confident-class-size gates are evaluated in each method's own confidence units.
GMM posteriors and HDBSCAN membership probabilities are compared against
`minimum_assignment_probability`; K-means/Ward report a remapped per-sample
silhouette, which is held to the silhouette gate instead of being treated as a
posterior (the posterior threshold would silently demand silhouette ≥ 0.6 of
them and starve the consensus gate of partners).

Selection prioritizes the weakest robustness score, then separation and simpler
`k`, rather than choosing the visually cleanest or lowest-BIC split. If no
multi-cluster model passes, every valid waveform is labelled
`single_waveform_continuum`; low-confidence multi-cluster assignments are
`waveform_ambiguous`, and invalid morphology remains `waveform_invalid`.
The pipeline additionally runs strict-only, strict+lenient, and high-confidence
cohorts plus waveform-PCA and HD-MEA spatial sensitivity feature sets.
Store:

- unit assignment;
- posterior/probability and ambiguous status;
- feature centers;
- representative real templates;
- class size and quality-tier composition.
- BIC/AIC/ΔBIC, covariance, convergence, cluster-size, silhouette, 80%
  subsample ARI, leave-one-group-out ARI, coverage, and consensus diagnostics
  for every model;
- all sensitivity assignments.
- the feature manifest, waveform-PCA explained variance, and one-row selection
  summary stating the accepted model or the exact null/fallback reason.

The selection summary additionally discloses `gate_statistics_scope:
in_sample_grid_maximum` and `n_candidates_evaluated` — gate statistics are
in-sample maxima over the model grid, not held-out estimates — and its fallback
reasons distinguish a missing qualified independent-method partner
(`no_qualified_independent_method_partner`) from genuine same-k disagreement
(`independent_method_disagreement`). A candidate stability-group column is used
only when fully non-null on the clustered rows; partially annotated columns are
skipped and recorded as `stability_group_column_skipped_missing_values` rather
than fillna'd into a pseudo-group. The feature tables record the
`interpolation_backend` and a `waveform_was_inverted` flag for positive-dominant
spikes folded into the negative convention.

Label results `waveform class 0/1/2` or putative broad/narrow classes only after
visual review. Extracellular spike width alone does not prove inhibitory versus
excitatory identity.

## 4. Baseline activity/dynamics clustering

Activity phenotypes are only comparable **within** a putative waveform class: a
narrow-spiking unit at 20 Hz and a broad-spiking unit at 20 Hz are not the same
activity phenotype, and pooling them makes the activity view a partly redundant,
noisier proxy for the waveform view. The primary A-view path is therefore the
two-level taxonomy in section 4b; the flat all-unit fit below remains available
and is the **declared fallback** used when the waveform view returns one
continuum — not a parallel paradigm.

Run the flat fit globally across recordings with the exact reviewed baseline
label:

```bash
mea cluster-baseline-activity \
  --recordings DERIVATIVES/metadata/recordings.csv \
  --events DERIVATIVES/metadata/events.csv \
  --baseline-label baseline_VEHICLE \
  --spikes DERIVATIVES/recordings/REC1/spikes/kilosort4/features/sorted_unit_spikes.parquet \
  --spikes DERIVATIVES/recordings/REC2/spikes/kilosort4/features/sorted_unit_spikes.parquet \
  --bad-intervals DERIVATIVES/recordings/REC1/artifacts/bad_intervals.parquet \
  --bad-intervals DERIVATIVES/recordings/REC2/artifacts/bad_intervals.parquet \
  --output-dir DERIVATIVES/group/kilosort4/baseline_activity_clustering \
  --config maxwell_pharmacology.yaml
```

Only the half-open intervals whose label exactly equals `--baseline-label` are
used. Treatment, washout, recovery, and delayed periods are excluded before any
feature is calculated. The equal-weight feature blocks are:

- log baseline firing rate;
- gap-safe ISI CV, CV2, LV, and pause fraction;
- burst rate, fraction of spikes in bursts, duration, and spikes/burst;
- positive-lag ACG short:long density and short-pair fraction.

Units with fewer than `min_acg_pairs` spike pairs in the 2–100 ms ACG window
are excluded with reason `insufficient_acg_pairs` instead of collapsing onto a
degenerate smoothed value that would cluster as a fake phenotype; curated units
with zero baseline spikes are excluded as `no_baseline_spikes` when a curated
unit universe is supplied (`--unit-quality`).

The model explores the configured GMM candidate families at k=1–5 plus
K-means, Ward, and HDBSCAN sensitivity, and shares one clustering engine with
the W view (`src/maxone_mea/clustering.py`), so both apply the same contract.
A k>1 GMM must pass class size, confidence, silhouette, repeated 80%
subsampling, leave-one-subject/recording-out stability, multi-subject coverage,
assigned fraction, k=1 BIC improvement, and independent-method agreement at the
same realized k. The BIC comparison uses the best one-component model across
covariance families — a `full` k=1 null is always fitted even when the
candidate grid is diagonal-only. This matters most here: the A-view rate, burst
and ACG blocks are strongly correlated, so a diagonal-only null would reject
k=1 on data that is one correlated continuum. Otherwise all eligible units
remain `single_activity_continuum`. Accepted labels are ordered by baseline
firing rate as A1, A2, etc.

Four equal-clean-exposure baseline subwindows provide rate CV and first-versus-
last drift diagnostics. These stationarity fields are QC outputs and are not
clustering inputs. This avoids creating a hidden “rundown class.”

## 4b. Two-level taxonomy: waveform strata → within-stratum activity leaves

This is the primary phenotype path. Run it after the waveform view has been
accepted:

```bash
python -m maxone_mea.bundled_workflows.run_mea_pipeline \
  --recordings DERIVATIVES/metadata/recordings.csv \
  --events DERIVATIVES/metadata/events.csv \
  --config maxwell_pharmacology.yaml \
  --output-root DERIVATIVES \
  --stages cluster-waveforms-group,cluster-hierarchical-taxonomy \
  --baseline-label baseline_VEHICLE \
  --execute
```

**Level 1 consumes the accepted waveform solution verbatim and never refits it**
(`hier_waveform_stratum_refit` is always False). There is exactly one waveform
vocabulary in the pipeline; a second, differently gated fit inside the taxonomy
would silently create two incompatible definitions of "cell class". The four
outcomes are disjoint: an accepted `waveform_class_N` becomes its own stratum;
`single_waveform_continuum` becomes one all-unit `Wall` stratum (the declared
fallback); `waveform_ambiguous`/`waveform_invalid` stay withheld exactly as the
waveform view left them; and a unit absent from the waveform table gets
`missing_from_waveform_view_not_clustered` rather than being dropped or
clustered.

**Level 2 fits activity phenotypes inside each stratum**, re-standardizing the
feature blocks on that stratum's units, with leaves named `W1-A1`, `W1-A2`
ordered by baseline activity. Three rules keep nesting safe:

- **Depth is earned.** A stratum below `min_stratum_units` or
  `min_stratum_subjects` (evaluated on post-QC fit-eligible units and subjects,
  with `n_subjects_fit_eligible` reported alongside total stratum counts) is
  not subdivided; it stays whole and becomes the terminal taxon with an
  explicit reason.
- **An unsplit stratum keeps every member**, including units ineligible for the
  activity fit. Membership of a terminal taxon never depends on feature
  eligibility — `excluded_from_level2_fit` and
  `excluded_from_taxonomy_membership` are separate columns for exactly this.
- **Cross-method consensus is advisory at level 2, not a gate.** Within-stratum
  n is small, and forcing consensus there would force-split or force-collapse;
  `method_agreement_ari` and `consensus_partner_status` are still reported.

Minimum cluster size scales with stratum size
(`max(level2_min_cluster_floor, ceil(level2_min_cluster_fraction · n))`), so a
large stratum cannot be split into one big class plus a sliver. Group labels
never reach feature construction, fitting, selection, label ordering, or
validation; `hierarchical_taxonomy_group_blindness_manifest` records this and
the bundled tests assert it rather than trusting the literal.

## 5. Pharmacodynamic activity-pattern classification

Keep activity patterns separate from waveform classes. Patterns are derived from
baseline, treatment, and recovery firing responses using a log2 response
threshold (default 0.5), a Gamma–Poisson credible-direction check, and recovery
relative to baseline rather than merely relative to treatment. Baseline-silent,
low-information, uncertain and partial-recovery cases remain explicit. The
pipeline also evaluates the declared threshold × rate-floor sensitivity grid;
the grid varies only the response threshold (the recovery tolerance stays at
its configured value), always contains the primary configuration cell
(`sensitivity_is_primary_cell`), and retains the credible-interval columns.
Generic labels include:

- `treatment_suppressed_recovered` (Treatment↓ / recovered);
- `treatment_suppressed_persistent` (Treatment↓ / persistent);
- `treatment_suppressed_partial_recovery`;
- `stable_mixed` (Stable / mixed);
- `treatment_activated_reversed` (Treatment↑ / reversed);
- `treatment_activated_persistent` (Treatment↑ / persistent);
- `treatment_activated_partial_reversal`;
- `recovery_recruited` (Recovery recruitment);
- `recovery_suppressed` (Recovery suppression);
- baseline-silent or insufficient-data handling where applicable.

Store the exact rate floor/pseudocount and threshold. Cross-tabulate activity
patterns against waveform classes rather than assuming correspondence.

P labels are treatment-derived. They may be used for response composition,
reversal, and validation, but are forbidden from entering the baseline disease
axis.

## 6. Fixed-label multi-view downstream analysis

The registry is extensible rather than hard-coded to exactly three views:

- W (`--primary-view waveform`): waveform morphology;
- T (`--primary-view hierarchical_taxonomy`): the two-level taxonomy (waveform stratum → within-stratum activity leaf),
  the primary phenotype view;
- A (`--primary-view baseline_activity`): baseline-only spontaneous activity/dynamics, flat across all units — the
  declared fallback, kept readable for comparison;
- P (`--primary-view pharmacodynamic`): pharmacodynamic trajectory or the retained rule-based activity pattern;
- E (`--primary-view evoked`): optional evoked-response class from declared stimulus windows.

Run the downstream stage after fixed assignments exist:

```bash
mea sua-cluster-downstream \
  --recordings DERIVATIVES/metadata/recordings.csv \
  --events DERIVATIVES/metadata/events.csv \
  --features DERIVATIVES/recordings/REC1/spikes/kilosort4/features/unit_condition_features.parquet \
  --features DERIVATIVES/recordings/REC2/spikes/kilosort4/features/unit_condition_features.parquet \
  --waveform-classes DERIVATIVES/group/kilosort4/waveform_clustering/global_waveform_cluster_assignments.parquet \
  --baseline-activity-classes DERIVATIVES/group/kilosort4/baseline_activity_clustering/baseline_activity_cluster_assignments.parquet \
  --primary-view none \
  --network-view none \
  --output-dir DERIVATIVES/group/kilosort4/cluster_downstream
```

The stage never refits or renames labels. It writes:

- a neutral view catalog and user-selection record;
- all-candidate composition with `unassigned_withheld` as an explicit part;
- animal/donor-level composition contrasts and Aitchison PERMANOVA;
- fixed-phenotype firing/ISI/burst summaries and contrasts;
- conditional cross-view reorganization and phenotype diversity;
- optional mask-aware trajectory cluster permutation;
- optional STTC by phenotype after an explicit `--network-view`.

Never select the primary view by the largest group effect. For paired
trajectories, the implementation aligns pairs, uses a one-sample t statistic on
within-pair differences, and sign-flips each entire trajectory. Time bins pass a
declared coverage gate; an isolated missing bin does not delete the whole
animal. `--network-view auto` is deliberately rejected. `--paired` analyses
validate the design first — every inference unit must appear exactly once in
each group, otherwise the command stops instead of silently returning null
results. Cluster tests form positive and negative suprathreshold runs
separately (`cluster_sign`) with per-bin Welch–Satterthwaite thresholds, BH
correction is applied within the declared family (`bh_family_scope`), and
contrasts report standardized effects (`effect_hedges_g` / `effect_paired_d`)
alongside `effect_raw`.

## 7. Raster and PSTH definitions

Generate both:

- transition-aligned views around treatment onset and recovery (washout) onset;
- full-recording views with reviewed phase spans.

Documented defaults (constants in the scripts):

- transition window: −300 to +900 s;
- transition bin: 10 s;
- full-recording bin: 60 s;
- transition masks: −10 to +60 s around each transition.

Use half-open bins and exclude bad intervals from rate denominators. Sort raster
rows deterministically and save the row-order table.

Produce:

1. raw firing-rate PSTH in Hz;
2. within-unit scaled PSTH for comparing temporal shape;
3. baseline-normalized PSTH, with the normalization statistic named;
4. cluster/pattern aggregate with unit-level variability or distribution.

## 8. Scaling and normalization

Keep estimands explicit:

- **raw**: spikes / valid time in each bin;
- **scaled**: within-unit transformation, normally range or z-style scaling;
- **baseline-normalized**: ratio or log2 fold change relative to each unit's
  baseline.

Never interpret a scaled curve as an absolute rate. Avoid unstable ratios for
near-zero baseline units; label or separate baseline-silent units. Store the
raw rate alongside every normalized representation.

## 9. Representative waveforms

Use extracted, trough-aligned templates from the sorting analyzer. Resample only
for common plotting coordinates and retain:

- source unit ID;
- main channel;
- original sampling rate;
- time axis;
- amplitude units;
- cluster/pattern assignment;
- quality tier.

Choose representatives by distance to a robust class/template center, not by
manual preference alone. Show multiple examples where within-class variability
matters.

## 10. Detailed SUA outputs

Run:

```bash
python -m maxone_mea.bundled_workflows.run_mea_pipeline \
  --recordings DERIVATIVES/metadata/recordings.csv \
  --events DERIVATIVES/metadata/events.csv \
  --config maxwell_pharmacology.yaml \
  --output-root DERIVATIVES \
  --stages sua-detailed,summary-figures --execute
```

or, for one recording via the packaged per-recording modules:

```bash
python -m maxone_mea.bundled_workflows.analyze_sua_detailed \
  --derivatives DERIVATIVES \
  --recording-id RECORDING_ID \
  --events DERIVATIVES/metadata/events.csv
python -m maxone_mea.bundled_workflows.plot_sua_detailed \
  --derivatives DERIVATIVES \
  --recording-id RECORDING_ID \
  --events DERIVATIVES/metadata/events.csv
python -m maxone_mea.bundled_workflows.plot_summary \
  --derivatives DERIVATIVES \
  --recording-id RECORDING_ID \
  --events DERIVATIVES/metadata/events.csv
```

This drives `analyze_sua_detailed.py`, `plot_sua_detailed.py`, and
`plot_summary.py`, which produce eight main SUA figures:

1. waveform clustering and representative waveforms;
2. waveform-cluster transition raster and PSTH;
3. waveform-cluster full-recording raster and raw PSTH;
4. waveform-cluster scaled/normalized PSTH;
5. activity-pattern raster and scaled PSTH;
6. activity-pattern definition and composition;
7. activity-pattern representative waveform atlas;
8. activity-pattern baseline-normalized PSTH.

It also writes assignment, raster-order, PSTH, waveform, summary, cross-tab, and
manifest tables under the recording's `spikes/<sorter>/sua_detailed/` directory
(the summary figure goes to `spikes/<sorter>/summary_figures/`), including
activity-pattern sensitivity assignments and concordance summaries.

For shared labels across recordings, run:

```bash
mea cluster-waveforms-group \
  --waveform-table DERIV/recordings/REC1/spikes/kilosort4/sua/putative_waveform_classes.parquet \
  --waveform-table DERIV/recordings/REC2/spikes/kilosort4/sua/putative_waveform_classes.parquet \
  --manual-decisions DERIV/group/kilosort4/waveform_review/manual_waveform_decisions.csv \
  --output-dir DERIV/group/kilosort4/waveform_clustering \
  --config maxwell_pharmacology.yaml
```

Pass `--manual-decisions` (the hash-verified `manual_waveform_decisions.csv` written by `apply-waveform-curation`) whenever running `cluster-waveforms-group` directly; omit it only with explicit exploratory bypass (`--ignore-manual-curation`). For two-level waveform-then-activity phenotyping, invoke `mea cluster-hierarchical-taxonomy` (configured via the `hierarchical_taxonomy:` section of `default.yaml`) or the `cluster-hierarchical-taxonomy` driver stage above.

The group output also includes global-vs-local and leave-one-recording-out ARI
stability tables. Its scientific selection already uses recording/subject
coverage and leave-one-group-out gates when those identifiers are present; the
held-out prediction table is an additional label-transfer audit. The detailed
workflow automatically uses the shared assignment table when it exists.

Per-recording and group postprocessing write:

- `waveform_cluster_feature_manifest.parquet`;
- `waveform_cluster_pca_explained_variance.parquet`;
- `waveform_cluster_model_diagnostics.parquet`;
- `waveform_cluster_selection_summary.parquet`;
- `waveform_cluster_sensitivity_assignments.parquet`.

The group command prefixes these names with `global_`.

Every workflow script takes the same arguments and resolves all directories
through `maxone_mea.paths`:

- `--derivatives` (the root holding `metadata/`, `recordings/`, `group/`);
- `--recording-id`;
- `--sorter` (optional; detected when only one sorter tree carries SUA);
- `--events` (required: the reviewed table `unit-features` was computed with);
- `--config` (optional: pipeline YAML; defaults to the configuration saved by `postprocess`);
- `--ignore-manual-curation` (optional exploratory bypass flag; never pass without explicit researcher authorization).

No script reads its location from environment variables.

The scripts resolve phase roles (baseline/treatment/recovery) from the reviewed
events by the `baseline_`, `drug_`, and `washout_after_` prefixes and enumerate
waveform classes and counts from the data. Nothing about the protocol, drug,
phase times, or unit counts is hard-coded; only the transition-window/bin
constants above are shared defaults.

## 11. Interpretation limits

- One slice remains `n=1`, regardless of unit count.
- Cluster-level curves summarize units but do not create independent biological
  replicates.
- Waveform class and activity pattern answer different questions.
- Taxonomy leaves are anonymous extracellular classes. `W1-A2` is not a cell
  type, not FS/RS, not excitatory/inhibitory, and not a transmitter identity.
- Comparing activity across waveform strata is exactly what the nesting exists
  to prevent; compare leaves within a stratum, or compare stratum composition.
- Apparent washout/recovery can be confounded by slow rundown.
- Treatment effects near transition windows can be contaminated by perfusion
  handling; keep transition masks visible.
- Normalization can exaggerate low-baseline units; always retain raw-rate panels.
