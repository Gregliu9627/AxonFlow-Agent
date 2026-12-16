# Disease Network Modeling & Ketamine Drug-Rescue Screening Specification

 Use this framework when analyzing replicated disease cohorts (e.g., `Sham` vs `SNI` neuropathic pain / depression brain slices) with a positive-control therapeutic intervention (`Ketamine`) and candidate compounds.

The example below assumes that the experimental protocol identifies Ketamine as the positive reference. Specify `--reference-rescue-arm Ketamine` only in that design. Automatic selection recognizes a unique explicitly named reference arm. It leaves molecule names unassigned. Without a reference, the model omits the reference-vector term and cannot report reference-normalized scores. Check the resolved arm and weights in `disease_rescue_model_audit.json`.

## 1. Experimental & Spatial Boundaries

1. **Minimum 4-Arm Cohort Structure**: `Sham + Vehicle`, `SNI + Vehicle`, `SNI + Ketamine` (positive rescue reference), and ideally `Sham + Ketamine` (to test disease specificity vs state-independent shift), plus `SNI + Candidate_X`.
2. **Paired Longitudinal Design**: Prefer within-slice `Baseline -> Vehicle / Ketamine / Candidate -> Washout [+ optional terminal High-K+]`, combined with `SubjectInferenceEngine.difference_in_differences` against `SNI + Vehicle` to remove slow ex-vivo rundown.
3. **Prohibit Rigid Cortical Layer Assignment Without Registration**: Acute slices under a harp mesh undergo translation, rotation, and non-rigid compression. Do NOT assign electrodes to `L2/3`, `L5`, `L6` by raw chip `(x, y)` coordinates across slices. Instead, extract **translation- and rotation-invariant spatial features**:
   - Distance-binned connectivity decay $C(d)$ (short-range `<150 µm` vs medium `150–500 µm` vs long-range `>500 µm` STTC ratio);
   - Active area & spatial dispersion / entropy;
   - Relative burst recruitment fraction.

## 2. Two-Stage Modeling Architecture (`SubjectInferenceEngine.score_drug_rescue_trajectories`)

### Stage A — Frozen Disease Phenotype Model (Baseline Only)
- Fit `RobustScaler`, Healthy-state `LedoitWolf` shrinkage precision matrix, and subject-grouped Elastic-Net Logistic Regression $D(x) = P(\text{SNI} \mid x)$ **strictly on `Sham` and `SNI` baseline rows**.
- **Zero Intervention Leakage**: Post-drug `Ketamine` or `Candidate` rows must NEVER enter feature scaling, covariance estimation, or disease-axis training (`intervention_rows_in_disease_axis_fit == 0`).

### Stage B — Four-Component Composite Rescue Score
For each paired animal trajectory $(z_{\text{pre}}, z_{\text{post}})$:
$$\mathrm{Rescue\ Score} = w_1 R_{\mathrm{disease}} + w_2 R_{\mathrm{distance}} + w_3 R_{\mathrm{ket}} - w_4 P_{\mathrm{abnormal}}$$

1. **$R_{\mathrm{disease}} = D(x_{\mathrm{pre}}) - D(x_{\mathrm{post}})$**: Reduction in calibrated SNI probability.
2. **$R_{\mathrm{distance}} = \frac{d_{\mathrm{Mahal}}(z_{\mathrm{pre}}, C_{\mathrm{Sham}}) - d_{\mathrm{Mahal}}(z_{\mathrm{post}}, C_{\mathrm{Sham}})}{d_0}$**: Approach toward the Healthy centroid measured in units of Healthy physiological covariance (prevents over-suppression past Sham from looking close to Sham).
3. **$R_{\mathrm{ket}}$**: Fractional projection & overshoot-damped cosine alignment with the `SNI + Ketamine` rescue vector $\bar{v}_{\mathrm{ket}}$ (penalizes `>1.25x` overshoot into silence).
4. **$P_{\mathrm{abnormal}}$ (Mandatory Neurotoxicity / Abnormal-State Penalty)**:
   - Log-octave penalty for `severe_activity_silencing` when post-drug firing rate drops below `15%` of Healthy median (prevents TTX/channel-blockade silencing from scoring as a therapeutic hit!);
   - Penalty for `pathological_hypersynchrony` (`>4 MAD` above Healthy STTC/synchrony) and `off_manifold_excursion`.

## 3. Mandatory Claim Boundaries
- Normalize assay-level scores to `SNI + Vehicle median = 0` and `SNI + Ketamine median = 1`.
- Always stamp outputs with `exploratory_assay_ranking;requires_external_validation_and_viability` — an ex-vivo network rescue score is a prioritization readout, not standalone clinical efficacy or orthogonal cell-viability proof.
