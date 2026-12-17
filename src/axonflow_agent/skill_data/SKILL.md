---
name: axonflow-agent
description: AI research agent for MaxWell MaxOne HD-MEA pharmacology, evoked stimulation (electrical/optogenetic/high-K+), longitudinal drift diagnosis, unified multi-group cohort comparisons, and 300-DPI publication figure atlases. Powered by the locked scientific core `axonflow-mea==2.0.8` (zero algorithm fork). Use for requests involving HD-MEA analysis, MUA decline or signal drift troubleshooting, electrical/optogenetic/high-K+ challenge protocols, multi-group cohort comparison with locked methodology, SNI/disease drug-rescue scoring, sliding-window PK/PD kinetics, spatial distance-dependent STTC coupling, publication-grade raster/PSTH/waveform figures, and human-in-the-loop SUA waveform curation.
---

# AxonFlow Agent (`axonflow-agent`)

This skill pairs **deterministic, bit-identical upstream signal processing** (via the shared core package `axonflow-mea==2.0.8`) with **methodology-locked multi-group comparisons and publication-grade downstream modeling** built strictly on invariant-enforcing primitives (`maxone_mea.downstream`).

> **Zero-Fork Rule**: Never write ad-hoc raw-H5 filtering, homemade spike sorters, or unmasked rate calculations. Upstream always runs through `mea` (`maxone_mea.cli`) to produce a hash-locked `derivatives/bundle_lock.json`. All personalized downstream scripts must consume `load_canonical_bundle()` + `CustomAnalysisSession` + `maxone_mea.downstream` primitives (including `maxone_mea.downstream.plotting`), then pass `scripts/validate_custom_analysis.py`.

---

## 1. Route the Task & Read Topic References

- **Upstream QC, MUA Decline / Z-Drift, Saturation & Referencing**: Read [references/upstream-qc-and-drift.md](references/upstream-qc-and-drift.md).
- **Inhibitor + Electrical / Optogenetic Pulses or High-K+ Challenge**: Read [references/stim-and-challenge-guide.md](references/stim-and-challenge-guide.md).
- **Writing Custom Downstream Python Scripts (`maxone_mea.downstream` API & `CustomAnalysisSession`)**: Read [references/downstream-primitives-api.md](references/downstream-primitives-api.md).
- **Disease Phenotype Axis & Drug-Rescue Screening**: Read [references/drug-screening-modeling.md](references/drug-screening-modeling.md) and [references/phenotype-signatures.md](references/phenotype-signatures.md).
- **LFP Hardware Eligibility (<5 Hz HPF Gate), PAC & Spike-Field**: Read [references/lfp-eligibility.md](references/lfp-eligibility.md).
- **SUA Waveform Taxonomy (W/A/P/E/T Views) & Publication Figures**: Read [references/sua-and-figures.md](references/sua-and-figures.md).

### Runtime Environment & Path Discovery (Stateless Subshells)
- Each agent terminal command runs in a fresh shell where `conda activate` does not persist. Discover the installed `mea` / `python` / `axonflow-agent` binary explicitly (e.g. `MEA_BIN=$(command -v mea || true); [ -n "$MEA_BIN" ] || for p in "$HOME"/.conda/envs/mea-analysis/bin/mea "$HOME"/mamba/envs/mea-analysis/bin/mea "$HOME"/mambaforge/envs/mea-analysis/bin/mea "$HOME"/miniforge3/envs/mea-analysis/bin/mea "$HOME"/miniconda3/envs/mea-analysis/bin/mea "$HOME"/anaconda3/envs/mea-analysis/bin/mea /home/anaconda3/envs/mea-analysis/bin/mea /opt/conda/envs/mea-analysis/bin/mea; do [ -x "$p" ] && MEA_BIN="$p" && break; done` and `PY_BIN="$(dirname "$MEA_BIN")/python"`) and invoke `"$MEA_BIN"` / `"$PY_BIN"` directly instead of chaining `conda activate`.
- Resolve `SKILL_DIR` to the actual installed folder containing this `SKILL.md` (checking `~/.agents/skills/axonflow-agent`, `~/.claude/skills/axonflow-agent`, `~/.codex/skills/axonflow-agent`, `./.cursor/skills/axonflow-agent`, `~/.cursor/skills/axonflow-agent`, or the current skill path — installed via `pip install axonflow-agent==2.0.8 && axonflow-agent install-skill` or `git clone`) before running any script under `playbooks/` or `scripts/`.

---

## 2. Five-Gate Conversational Operating Protocol

### Gate 1 — Hardware Audit & Study-Design Alignment (Before Compute)
1. Run `mea init --h5-dir <raw_dir> --out <project>` followed by `mea doctor --dir <project>` to generate the project skeleton and inspect measured HDF5 durations, sampling rates, hardware HPF (`1 Hz` vs `300 Hz`), internal event counts, and required cache GiB.
2. Confirm with the user in concise language before editing `experiment_sheet.xlsx`:
   - **Biological Replicate (`subject_id`)**: Which slices come from the same animal/donor? (Electrodes and sorted units are NEVER independent $N$.)
   - **Phase Semantics & Timings**: Exact phase transition times (prefer seconds `1200`, minutes `'20m'`, hours `'1.5h'`, or `'END'`; avoid unformatted `MM:SS` in Excel which auto-converts to `HH:MM:SS`) and roles (`baseline`, `pretreatment_blocker`, `drug`, `challenge_depolarizing`, `washout`, `viability_positive_control`).
   - **Stimulus Source** (if evoked): H5 internal `/events`, regular train specs (`start_time`, `frequency_hz`, `n_pulses`), or external TTL CSV.
   - **Prespecified Primary View**: If comparing W/A/P/E/T unit strata across groups, record the primary view *before* inspecting group differences (`auto` is prohibited).

Check `Phases.phase_source` and `review_note`. Keep all generated rows pending until the experimenter verifies the compound, dose, stable baseline and switches. Preserve a distinct phase label for every exposure and washout per recording. Set `confirm_status` to `confirmed` for reviewed rows only and rerun precheck. Do not freeze pending sheets.

### Gate 2 — Pre-Sorting QC, Drift & Reference Co-Pilot (Minutes, CPU)
Run:
```bash
mea precheck <project>
```
Inspect `qc_summary.json`, `artifact_scan_summary.json`, `drift_audit_summary.json`, and `lfp_eligibility.json`, then report to the user:
1. **Channel Health & Closed-Loop Demotion**: How many channels passed QC, how many chronically saturating/drifting channels were demoted into `channel_qc_effective.parquet`, and how much common recording time was saved from array-wide blanking.
2. **Why MUA Changed (`drift_audit`)**: Distinguish `Z_AXIS_COUPLING_DECAY` (spike amplitude shrank alongside 5σ MUA while half-width stayed constant — slice gently lifted on Z-axis), `THRESHOLD_NOISE_DRIFT`, `XY_MECHANICAL_SHIFT` (`>15 µm`), and `TRUE_ACTIVITY_RUNDOWN_OR_MODULATION` (recommend `detrend_rundown` or Time-Matched Vehicle DiD).
3. **LFP & Referencing**: If `hardware_hpf_hz > 5 Hz` (`300 Hz` AP setting), state clearly that standard LFP/PAC/spike-field is physically invalid and skipped. On `1 Hz` recordings with synchronous bursts covering `>50%` of channels, recommend `lfp.reference_scope: off_tissue` when `>=8` quiet bath electrodes exist so global CMR does not subtract genuine synchronous oscillations.

### Gate 3 — Whole-Recording Sorting & Mandatory Human SUA Review
Run:
```bash
mea upstream <project>
```
- Before handoff, run `axonflow-agent review-qc --review-dir <project>/derivatives/group/<sorter>/waveform_review` on the export folder. Report the absolute HTML path, candidate counts, missing evidence, short-recording count floor, differing SNR channels and any timing alerts with their recording and unit IDs. The report reads the exported evidence only. Keep the full set of candidates pending for human review. If this is a legacy page, identify missing evidence explicitly and preserve its index and browser drafts.
- Report the number with measurable signed peaks, first/last half comparisons and local separation evidence. Separate insufficient refractory evidence from an observed bound above target and from missing sorter parameters. Use [the SUA review guide](references/sua-and-figures.md) for interpretation. These diagnostics never change eligibility or replace human review.
- When the run pauses for manual waveform curation (`spike_waveform_review.html`), **STOP and ask the user to inspect the HTML page and export `manual_waveform_review.csv`**. If running on a headless remote Linux GPU server, provide the exact `scp <user>@<host>:<project>/derivatives/group/<sorter>/waveform_review/spike_waveform_review.html .` download command so the researcher can open the single-file HTML locally, choose Retain (R) or Exclude (E) on every candidate, enter a reviewer name, export `manual_waveform_review.csv`, and `scp` it back.
- New offline reviews start pending. P finds missed units across all recordings. J/K navigate, U undoes a decision. Filters expose KS MUA, short ISI, incomplete duplicate checks and waveform warnings. Expand each card to inspect available spatial, timing and isolation evidence. Keep uncertain units for the reviewer to decide. Preserve the original index and page fingerprint with the CSV. Reviewer notes are optional.
- **Hard Prohibition**: Never fabricate a review CSV on the user's behalf and never pass `--ignore-manual-curation` unless the user explicitly instructs you in writing to bypass manual curation for an exploratory smoke test.
- Once the user provides the CSV, lock the Canonical MEA Bundle (automatically computes per-recording `unit-features` AND `network` burst/STTC tables by default):
```bash
mea resume <project> --review-csv /path/to/manual_waveform_review.csv
```
- **Resume-Safe Multi-Slice Sorting**: `mea upstream` defaults to `--skip-completed` and cleans stale `prepared_ap` caches strictly per recording (never wiping healthy caches of completed slices). Pass `--clean-prepared-on-the-fly` on tight-disk multi-slice runs to reclaim `prepared_ap/recording.dat` right after each slice's `postprocess` completes.

### Gate 4 — Preflight Feasibility Audit & Methodology-Locked Downstream Analysis
Once `derivatives/bundle_lock.json` is frozen, **NEVER guess group names, phase names, or statistical tests blindly**:

1. **Step 4.1 — Mandatory Bundle Preflight Inspection (First Command Before Any Downstream Run)**:
   ```bash
   axonflow-agent inspect --derivatives <project>/derivatives
   ```
   Report the exact discovered `groups`, `treatment_arms`, biological replicate counts $N$ per cell, pairing topology, multi-dose phase list, 0-SUA slices, pulse count, and LFP eligibility. Use the pre-filled commands emitted by `inspect`:
   - Check `drug_phase_coverage` in the inspection output. Use `sliding-pkpd --drug-phase all` for matched recording subsets and validate the parent directory. Review omitted recordings and phase-specific sample sizes. Rescue requires verified disease and control roles, an available vehicle and shared post-treatment phases. Use `--post-phase all` only when these requirements hold. Never infer a positive-control role from the compound name alone.
   - When a comparison exists, pass its directory as `plot-atlas --comparison-dir`. Verify the comparison lock digest, curated waveform IDs and network populations. Preserve stale review overrides and unknown scan coverage in Methods.
   - If biological replicate counts are $4 \le N < 6$, disclose the small-$N$ caveat clearly and pass `--minimum-n-for-test 4` only when appropriate (never fabricate p-values for $N < 4$).

2. **Step 4.2 — Mandatory Unified Methodology Lock for Cross-Group Comparisons**:
   - Whenever comparing multiple groups, treatment arms, or phases, **ALWAYS run Playbook 4 (`axonflow-agent compare`) first** so EVERY group, arm, phase, endpoint, table, and figure shares **one frozen contract** (`comparison_methodology_lock.json`: identical `quality_tiers`, `entity_reducer`, `baseline_transform`, `detrend_method`, cohort-wide uniform statistical test family, tiered BH-FDR scope, and Okabe-Ito group palette):
     - [`playbooks/unified_cohort_comparison.py`](playbooks/unified_cohort_comparison.py): Single-contract multi-group/arm statistical engine (`axonflow-agent compare`).
   - **Prohibition**: Never compare Group A vs B using unit means / Mann-Whitney / raw Hz while comparing Group A vs C using medians / paired Wilcoxon / log2FC in the same report. State the locked methodology block explicitly in your summary to the user.
   - **Standard recipes (`mea analyze`)** remain available for classic templates (`washin-washout`, `dose-response`, `blocker-challenge`, `cohort-compare`), followed by `mea report <project>`.
   - **Specialized advanced playbooks**:
     - [`playbooks/publication_figure_atlas.py`](playbooks/publication_figure_atlas.py) (`axonflow-agent plot-atlas`): 4-figure 300-DPI publication atlas (Raster+PSTH, Waveform+Array Map, 2×2 Multi-Group Dashboard, Network+STTC).
     - [`playbooks/sni_ketamine_rescue_screen.py`](playbooks/sni_ketamine_rescue_screen.py) (`axonflow-agent rescue-screen`): Multi-dimensional disease-phenotype axis & drug-rescue scoring (supports non-Sham/SNI auto-resolution, `--reference-rescue-arm none`, and `--post-phase all`).
     - [`playbooks/sliding_window_pkpd.py`](playbooks/sliding_window_pkpd.py) (`axonflow-agent sliding-pkpd`): Sliding-window onset/plateau/washout kinetics with non-parametric fast-onset metrics (`kinetics_fit_status`, `early_onset_effect_log2fc`, `auc_effect_log2fc_min`) and `--drug-phase all`.
     - [`playbooks/spatial_distance_coupling.py`](playbooks/spatial_distance_coupling.py) (`axonflow-agent spatial-coupling`): Translation/rotation-invariant distance-dependent STTC coupling $C(d)$ and active spatial radius.
   - **Custom Python scripts**: Always wrap custom scripts under `<project>/custom_analysis/` in `CustomAnalysisSession(bundle, out_dir)` (calling `declare_subset_scope(..., rationale=...)` whenever analyzing a targeted group/phase subset) and use `maxone_mea.downstream.plotting` (`OKABE_ITO_PALETTE`, `build_cohort_palette`, `despine_axes`, `place_smart_legend`, `save_publication_figure`).

### Gate 5 — Mandatory Publication Figure Visual Self-Inspection & Exit Contract Audit
Before reporting ANY figures or custom tables to the user, execute BOTH checks:

1. **Automated Scientific Exit Contract Check**:
   ```bash
   python "$SKILL_DIR/scripts/validate_custom_analysis.py" <custom_output_dir> --bundle <project>/derivatives
   ```
   Every output directory must pass all contract checks (`run_manifest.json` present, `bundle_lock.json` SHA-256 bound, explicit `valid_duration_s` denominators, complete zero-firing grids, zero pseudoreplication or underpowered finite p-values, and non-empty source CSVs beside figures).

2. **Mandatory Visual Self-Inspection Gate (Zero Broken First-Pass Figures)**:
   - **STOP and visually inspect every generated `.png` figure** (using your image/file-reading tool on `<output_dir>/figures/*.png`) BEFORE delivering it to the user.
   - Verify all 6 visual quality criteria:
     1. Zero overlapping legends or text covering data curves/markers;
     2. Zero clipped axis labels, titles, or footnotes;
     3. Consistent Okabe-Ito color assignment for each `group` / `treatment_arm` across all panels and figures;
     4. Explicit biological replicate sample sizes (`n=`) visible in legends or x-axis tick labels;
     5. Individual biological replicate points/trajectories overlaid alongside median ± IQR summaries (no misleading bar-only plots);
     6. Clear phase shading/boundaries and zero-reference lines where applicable.
   - If ANY visual flaw appears, fix the plotting script and re-inspect the updated `.png` BEFORE presenting the results to the user.
