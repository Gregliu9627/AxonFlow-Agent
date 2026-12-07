# AxonFlow-Agent

**Version 2.0.4** · Companion AI Research Agent for [`AxonFlow`](../AxonFlow/README.md)

`AxonFlow-Agent` is the AI-agent distribution for researchers tackling **personalized experimental designs, multi-drug pharmacology kinetics, evoked blocker challenges, and disease-rescue compound screening** on MaxWell MaxOne HD-MEA recordings.

## Architecture & Zero-Fork Guarantee

- **Exact Shared Core**: Pins `axonflow==2.0.4` in [`requirements.txt`](requirements.txt). No signal-processing, QC, masking, or sorting math is duplicated here — upstream results are 100% bit-identical to [`AxonFlow`](../AxonFlow/README.md).
- **Conversational Upstream Guardrails ([`SKILL.md`](SKILL.md))**: Guides experimental unit definition, closed-loop saturation demotion, Z-axis drift vs physiological rundown diagnosis, pulse blanking, and mandatory human SUA waveform review.
- **Personalized Downstream Playbooks ([`playbooks/`](playbooks))**:
  - `sni_ketamine_rescue_screen.py` — Sham/SNI baseline disease axis + Ketamine trajectory cosine + log-octave silencing/hypersynchrony toxicity penalty.
  - `sliding_window_pkpd.py` — Multi-scale sliding-window PK/PD kinetics and rundown detrending.
  - `spatial_distance_coupling.py` — Rotation/deformation-invariant distance-dependent STTC coupling decay $C(d)$.
- **Automated Exit Auditor ([`scripts/validate_custom_analysis.py`](scripts/validate_custom_analysis.py))**: Verifies provenance binding, valid-exposure denominators, complete zero-firing grids, and absence of unit/electrode pseudoreplication in any AI-authored downstream analysis.
