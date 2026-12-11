# Inhibitor + Stimulus / Depolarizing Challenge Guide

## 1. Electrical & Optogenetic Pulse Mode (`stim_blanking.py` + `EvokedResponseExtractor`)

### Why Standard Saturation Masks Fail on Stimulation
Default saturation masks pad `[-10 ms, +20 ms]` and merge gaps `<=50 ms`. On electrical stimulation, that wipes out the `2–20 ms` monosynaptic/polysynaptic evoked window — and silences 100% of a `>=20 Hz` pulse train! Furthermore, passing an unblanked rail transient into a zero-phase IIR band-pass filter (`sosfiltfilt`) rings backward and forward into the evoked response.

### Required Upstream Workflow
1. Supply pulse timestamps via any of the three supported sources (merged and deduplicated automatically):
   - MaxOne `.raw.h5` `/data_store/data0000/events` (`auto_read_h5_events=True`);
   - `Pulses` sheet regular train specs (`start_time`, `frequency_hz`, `n_pulses` or `stop_time`);
   - External TTL CSV (`pulse_time_s`).
2. `scan-artifacts --pulses ...` automatically marks `[t_pulse - 1 ms, t_pulse + 5 ms]` as `known_stimulus_pulse` (exempting it from `bad_intervals`).
3. `prepare --pulses ...` bridges `[-0.2 ms, +1.5 ms]` (configurable per pulse via `blank_before_ms` / `blank_after_ms`) with smooth raised-cosine ramp interpolation **before** zero-phase filtering.
4. For `stim_type == "optogenetic"`, `mea scan-artifacts --pulses ...` automatically invokes `audit_optogenetic_becquerel_artifact()` (zero-fork, built into the upstream stage) and writes `artifacts/optogenetic_becquerel_audit.parquet` flagging illuminated electrodes exhibiting zero-lag photoelectric voltage steps.

### Downstream Estimands (`EvokedResponseExtractor`)
- **Direct axonal / opsin activation (`2–8 ms`)**: Short latency, low jitter (`IQR < 0.5–1.0 ms`), resistant to glutamatergic/GABAergic synaptic blockers (`CNQX + APV + Bicuculline`), abolished by `TTX`.
- **Synaptic recruitment (`8–50 ms`)**: Longer latency, higher jitter, abolished or attenuated by synaptic blockers.
- Report `net_response_probability` (spontaneous Poisson expectation subtracted), `direct_net_rate_hz`, `synaptic_net_rate_hz`, `first_spike_latency_median_ms`, `first_spike_jitter_iqr_ms`, and `paired_pulse_ratio`.

---

## 2. Depolarizing Chemical Challenge Mode (`High K+` / `4-AP` / Agonist)

### Upstream Curation Protection (`postprocessing.py`)
Perfusing `20–40 mM KCl` drives intense synchronous firing followed rapidly by **physiological depolarization block** ($\text{Na}^+$ channel inactivation: spike amplitude shrinks and firing pauses).
- Label the phase with `role: challenge_depolarizing` (or `viability_positive_control` when applied at recording end).
- Pass `--events` to `postprocess`: `presence_ratio_reference_span` and `amplitude_cv_range_reference_span` are then evaluated strictly over non-challenge reference spans so genuine neurons entering depolarization block are never discarded as low-presence or unstable-amplitude noise!

### Downstream Estimands (`ChallengeKineticsExtractor`)
Steady-state phase-average firing rate is misleading when a strong challenge peaks in 30 s and enters depolarization block for the remaining 5 minutes. Always quantify transient kinetics via `ChallengeKineticsExtractor`:
- `onset_latency_s` & `time_to_peak_s`
- `peak_rate_hz` & `net_peak_rate_hz`
- `net_auc_spikes` (mask-weighted excess spikes integrated above pre-challenge rate)
- `recruited_entity_fraction` & `depolarization_block_entity_fraction`
