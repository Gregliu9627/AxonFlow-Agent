# LFP eligibility and low-frequency guardrails

## Contents

1. Decision gate
2. Why residual low frequency is not restored LFP
3. Permitted outputs by acquisition setting
4. MaxOne-specific evidence
5. Running the implemented LFP branch

## 1. Decision gate

Before LFP work, establish all of:

1. a stored continuous voltage stream;
2. `spike_only=false`;
3. hardware HPF low enough for the intended bands, normally 1 Hz on MaxOne;
4. known sampling rate and scale;
5. artifact/reference strategy compatible with the biological question.

Run the project precheck (or direct `mea lfp` stage) from the installed `AxonFlow` (`axonflow`) environment:

```bash
mea precheck PROJECT_DIR
```

Interpret statuses:

- `candidate_wideband_for_lfp`: proceed to a separately validated LFP branch;
- `not_valid_for_standard_lfp`: do not report conventional LFP bands;
- `not_available`: no usable continuous voltage;
- `unknown`: the hardware HPF could not be read. This is refused like a high
  HPF rather than assumed low — an unreadable setting is not evidence of a
  wideband acquisition.

## 2. Why residual low frequency is not restored LFP

A hardware high-pass filter is not an ideal brick wall. Sub-cutoff values may
remain because of finite roll-off, filter transients, synchronized AP waveforms,
common-mode motion/perfusion signals, saturation recovery, and numerical
leakage. Their presence in a PSD does not prove valid LFP.

After a 300 Hz hardware HPF:

- amplitude below cutoff is frequency-dependently attenuated;
- phase is distorted;
- the exact original waveform is not identifiable from the stored signal;
- digital low-pass filtering cannot restore removed information;
- inverse filtering without the exact analog transfer function amplifies noise
  and does not yield a validated biological LFP.

Call any exploratory output `300-Hz-HPF residual`, `spike-band envelope`, or
`common-mode residual`, not LFP.

## 3. Permitted outputs by acquisition setting

With hardware HPF around 1 Hz and continuous raw:

- low-frequency traces;
- Welch or multitaper PSD;
- delta/theta/alpha/beta/gamma power with declared bands;
- event-aligned LFP;
- spectrograms;
- phase/coherence analyses after reference/artifact validation.

With hardware HPF 300 Hz:

- AP/SUA/MUA analysis;
- 300–6000 Hz spike-band power;
- high-frequency activity envelope;
- line-noise and artifact QC;
- low-frequency residual audit only.

Do not publish delta/theta/alpha/beta/low-gamma power, phase, coherence, or
standard LFP traces from a 300 Hz hardware-HPF recording.

## 4. MaxOne-specific evidence

MaxLab Live Manual v25.1 states that the Filter setting controls the HPF at the
hardware level, recommends 300 Hz for action potentials, and recommends 1 Hz to
record lower-frequency components such as LFP.

Official manual:

https://www.integra-biosciences.com/sites/default/files/documents/mxw-maxlab-live-manual-v25.1.pdf

Worked example of an ineligible recording. A file may present as:

- one routed continuous stream;
- a high sampling rate (e.g. 20 kHz);
- `spike_only=false`;
- `hpf=300 Hz`;
- no second low-HPF/LFP stream or alternate wideband file.

Such a recording's standard LFP branch is scientifically ineligible even though a
short spectral audit detects non-zero values below 300 Hz. `spike_only=false`
confirms only that continuous data were stored, not that they were acquired with
a low hardware HPF.

## 5. Running the implemented LFP branch

The LFP implementation lives in `maxone_mea.lfp` inside `axonflow-mea==2.0.9`, exposed as the `mea lfp` CLI command and executed automatically during `mea precheck`. It is config-driven through the `lfp:` section of bundled `default.yaml` / `maxwell_pharmacology.yaml`.

The command re-reads the recording's hardware HPF and applies the same gate:

```bash
mea lfp \
  --recording RECORDING.h5 \
  --recording-id RECORDING_ID \
  --events DERIVATIVES/metadata/events.csv \
  --channel-qc DERIVATIVES/recordings/RECORDING_ID/qc/channel_qc.parquet \
  --bad-intervals DERIVATIVES/recordings/RECORDING_ID/artifacts/bad_intervals.parquet \
  --output-dir DERIVATIVES/recordings/RECORDING_ID/lfp \
  --config maxwell_pharmacology.yaml
```

Behavior:

- **Closed-loop channel QC & filter-before-reference order**: When
  `artifacts/channel_qc_effective.parquet` exists beside `bad_intervals.parquet`,
  `mea lfp`, `mea lfp-pac`, and `mea spike-field` automatically upgrade from
  initial sampled `channel_qc.parquet` to the post-artifact-scan effective QC
  table (and auto-discover sibling `vendor_mua/vendor_mua_condition_rates.parquet` and
  `artifacts/stim_pulses.parquet`). Inside `build_lfp_recording()`, stimulus
  pulse blanking, pre-filter median-centered cosine-tapered bad-interval blanking,
  and zero-phase LFP bandpass filtering (`0.5–300 Hz`) run
  **before** cross-channel referencing (`global` / `off_tissue` /
  `local_annulus`), so per-electrode CMOS DC offsets and rail steps never corrupt the
  cross-channel reference or ring into neighboring clean windows.
- On a `not_valid_for_standard_lfp` / `not_available` / `unknown` recording
  (e.g. any 300 Hz hardware-HPF file) with `enforce_eligibility: true`, it
  writes only `lfp_eligibility.json` (plus its run manifest) and stops without
  producing band tables.
- The gate clamps `max_hardware_hpf_hz` to a 10 Hz hard ceiling
  (`LFP_GATE_HARD_CEILING_HZ`): a 300 Hz-HPF recording is ineligible under any
  configuration, and the verdict records `configured_max_hardware_hpf_hz`,
  `effective_max_hardware_hpf_hz`, and a clamp warning when a config exceeded
  the ceiling.
- On an eligible recording (continuous stream, hardware HPF ≤
  `max_hardware_hpf_hz`, normally the ~1 Hz MaxOne LFP setting) it produces:
  - `lfp_channel_band_power.parquet` — per condition/channel absolute and
    relative power in each declared band, on bad-interval-free windows
    (rectangular integration over half-open bands, so declared bands tile the
    total exactly);
  - `lfp_condition_psd.parquet` — channel-median Welch PSD per condition;
  - `lfp_band_power_timecourse.parquet` — channel-median band power per time
    bin, with `analyzed_duration_s` (the clean sub-interval actually Welched)
    reported alongside `valid_duration_s`;
  - `lfp_spectrogram.npz` — the median across channels in the **power** domain
    over a bounded, evenly spaced channel subset
    (`lfp.spectrogram.max_channels`, chosen `channel_ids` recorded); medianing
    power, not traces, means the default global-median reference cannot cancel
    the signal;
  - `lfp_coherence.parquet` — only when `lfp.coherence.enabled` is true;
  - `lfp_summary.json` and a run manifest.

Every per-row output table carries an `output_class` column: `standard_lfp` on
an eligible recording, `300hz_hpf_residual` when `enforce_eligibility: false`
was used to audit an ineligible one. The column travels with the data, so a
residual table cannot be mistaken for standard LFP by a downstream reader —
`build_phenotype_matrix` refuses any LFP row whose `output_class` is not
`standard_lfp`, and also refuses a table that lacks the column entirely. The
spectral library functions themselves require `output_class` as an explicit
argument, so a direct caller cannot mint `standard_lfp` tables by omission.

Spectra never bridge a masked gap: estimators select contiguous valid windows
and exclude bad intervals instead of zero-filling them. Bands are half-open and
declared in config; do not relabel a residual as delta/theta/etc. Aggregate
per-condition band power to the experimental unit before any group inference,
exactly as for spike endpoints.

## 6. Phase-resolved coupling: `lfp-pac` and `spike-field`

Both are opt-in driver stages and CLI commands. They build the recording from
the same `lfp` configuration block, run the same eligibility gate first, and on
a 300 Hz-HPF acquisition write only `lfp_eligibility.json` and a manifest with
`computed: false`: the slow-band phase they need was removed at the amplifier.

```bash
python -m maxone_mea.bundled_workflows.run_mea_pipeline \
  --recordings DERIVATIVES/metadata/recordings.csv \
  --events DERIVATIVES/metadata/events.csv \
  --config maxwell_pharmacology.yaml \
  --output-root DERIVATIVES \
  --stages lfp-pac --execute

python -m maxone_mea.bundled_workflows.run_mea_pipeline \
  --recordings DERIVATIVES/metadata/recordings.csv \
  --events DERIVATIVES/metadata/events.csv \
  --config maxwell_pharmacology.yaml \
  --output-root DERIVATIVES \
  --stages spike-field --execute
```

**`lfp-pac`** → `recordings/RECORDING_ID/lfp_pac/` (`lfp_pac` config block)

- `lfp_pac_channel.{parquet,csv}`: per event, channel and (phase band,
  amplitude band): Tort modulation index, circular-shift surrogate mean / SD /
  z / p, preferred phase, second-harmonic ratio and `bimodal` flag, profile
  modulation depth, analyzed seconds, `estimable`.
- `lfp_pac_phase_profile.parquet`: the 18-bin amplitude-by-phase profile behind
  each MI. A phase shift that leaves the MI unchanged is only visible here.
- `lfp_pac_condition_summary.{parquet,csv}`: channel median per event — a
  recording-level descriptor; channels are not replicates.
- `figures/lfp_pac_phase_profile.png`, `lfp_pac_summary.json`.

The profile is pooled over every bad-interval-free window of an event (never
across a masked gap, with both window ends trimmed) and the MI is formed once
from the pooled profile. The null shifts the amplitude envelope circularly
inside each window. An event with less than `min_total_s` of analyzed signal is
reported as not estimable.

**`spike-field`** → `recordings/RECORDING_ID/spikes/SORTER/spike_field/`
(`spike_field` config block)

- `spike_field_unit_band.{parquet,csv}`: per event, unit and band: spike count,
  PPC (Vinck 2010), mean resultant length, preferred phase, second-harmonic
  ratio, Rayleigh z / p, surrogate mean / SD / z / p, and `ppc_equal_n` /
  `mrl_equal_n` re-estimated at the unit's smallest spike count across events.
- `spike_field_phase_histogram.parquet`, `spike_field_condition_summary`,
  `spike_field_unit_channels.parquet` (which field channel each unit used),
  `figures/spike_field_summary.png`, `spike_field_summary.json`.

Rules the implementation enforces:

- **The field is read off-electrode.** A spike leaks into the low-pass signal
  of the electrode that recorded it and manufactures locking in every band.
  Each unit is paired with the nearest QC-passing channel between
  `min_field_distance_um` and `max_field_distance_um` from its main channel;
  a unit with none is reported, not paired with a distant field.
- **Only manually reviewed units.** The spike table comes from `unit-features`.
- **Masked spikes and masked time are excluded**; fewer than `min_spikes`
  spikes in valid windows is `not estimable`.
- **The null** shifts the field phase circularly against the spike train inside
  each window, keeping each unit's firing statistics and the field's rhythm.

Interpretation:

- Phase convention: 0° is the peak of the band-passed referenced LFP, 180° its
  trough. The median reference and signal polarity define "peak"; compare
  preferred phases only within one referencing scheme.
- A non-sinusoidal slow wave has harmonics that register as PAC. Inspect the
  phase profile and the PSD before calling an MI coupling between two rhythms.
- Drug conditions change firing rate. Compare locking across conditions with
  `ppc_equal_n`, not raw PPC or mean resultant length.
- The Rayleigh p treats spikes as independent, which bursts violate; it is a
  screen. The surrogate p is the test.
- Per-channel and per-unit rows are descriptive. A group claim needs one value
  per experimental unit (for example the condition-summary median per
  recording, aggregated per subject).

Not ported from the in-vivo ephys pipeline: imaginary coherence / PLV /
envelope correlation, the non-sinusoidal waveform-shape test, Lempel-Ziv
complexity, and pre-stimulus phase versus evoked spiking (which needs stimulus
events a wash-in protocol does not have).
