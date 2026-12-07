# Upstream QC, Saturation Demotion, MUA Drift & Referencing Guide

## 1. Two-Stage Closed-Loop Channel QC (`artifacts.py`)

Sampled QC (`qc.py`, ~6.5 s across uniform chunks + condition midpoints) catches dead, flat, or continuously noisy electrodes quickly, but cannot see an electrode that begins hitting ADC rails (`0 / 1023`) or analog front-end flat-tops (`flat_top_clipping`) halfway through a 90-minute recording.

- **Closed-loop demotion**: `scan-artifacts` scans every sampled-QC-passing channel across 100% of frames. Any channel with `full_scan_local_bad_fraction > 0.005` (0.5% of recording duration) or `full_scan_noise_window_fraction > 0.25` is demoted in `artifacts/channel_qc_effective.parquet` (`demoted_by_artifact_scan = True`), and its local saturation intervals are stripped from the shared array mask.
- **Tapered & per-channel masking**: Shared intervals (array-wide saturation, perfusion transitions) zero all channels inside `[start, stop)` with `3 ms` outer half-cosine tapers (`silence_taper_ms: 3.0`) prior to band-pass filtering. Rare brief local glitches (`<0.5%`) on retained channels blank only that specific channel (`local_mask_scope: per_channel`).

## 2. Diagnosing Long-Recording MUA Decline (`drift_audit.py`)

When overall MUA declines over 1–2 hours, inspect `drift_audit/drift_audit_summary.json`:

| `primary_status` | Physical / Biological Mechanism | Recommended Downstream Action |
|---|---|---|
| `Z_AXIS_COUPLING_DECAY` | Slice gently lifts/relaxes away from CMOS surface by a few µm: `spike_amp_p90` drops `>=14%` alongside `-5σ/-6σ` MUA while `spike_half_width_ms_p50` stays stable and `-4σ` retains more spikes | Warn user not to interpret raw rate decline as pure drug inhibition; enable `detrend_rundown` and/or Time-Matched Vehicle DiD; check terminal High-K+ viability |
| `THRESHOLD_NOISE_DRIFT` | Background thermal/perfusion `MAD` shifted `>=25%`, causing fixed t=0 thresholds (`vendor-mua`) to diverge from adaptive SNR | Prefer curated whole-recording sorted SUA (template matching) over `vendor-mua` |
| `XY_MECHANICAL_SHIFT` | Activity center-of-mass jumped `>=15 µm` (~1 MaxOne pitch), often during rapid solution switching | Inspect peri-transition unit survival; do not interpret sudden unit disappearance at transition as pharmacological silencing |
| `TRUE_ACTIVITY_RUNDOWN_OR_MODULATION` | Spike amplitudes and `MAD` are stable while rates drop across `-4σ/-5σ/-6σ` alike | Genuine firing reduction (metabolic rundown + drug effect); separate net drug effect via `detrend_rundown(method="baseline_washout_linear")` or `difference_in_differences` against Vehicle |

## 3. Referencing Strategy: AP vs LFP (`preprocessing.py`, `lfp.py`)

- **AP Sorting & Offline MUA (`300–6000 Hz`)**: Keep `common_reference: median` (`global` CMR). Unlike CAR (mean), median resists large-amplitude multi-electrode spikes without injecting inverted ghost spikes onto quiet channels.
- **LFP (`0.5–300 Hz`, eligible only when `hardware_hpf_hz <= 5 Hz`)**:
  - When synchronous oscillations or network bursts recruit `>50%` of routed channels (`synchrony_cancellation_warning: True`), `global` CMR subtracts the biological LFP itself and injects inverted oscillations onto bath electrodes!
  - Use `lfp.reference_scope: off_tissue` when `>=8` quiet bath electrodes (`MUA <= 0.05 Hz`, low HF MAD) exist on the chip, or `lfp.reference_scope: local_annulus` (`[50, 250] µm`) for focal current-source-density-like contrast.
