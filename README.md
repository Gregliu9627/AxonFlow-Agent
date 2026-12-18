# AxonFlow-Agent

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Gregliu9627/AxonFlow/blob/main/notebooks/AxonFlow_Colab_Stress_Test.ipynb)

**Version 2.0.9** · Companion AI Research Agent for [AxonFlow](https://github.com/Gregliu9627/AxonFlow) (`axonflow-mea==2.0.9`) · [Output Files & Custom Downstream Guide](https://github.com/Gregliu9627/AxonFlow/blob/main/docs/OUTPUT_DATA_GUIDE.md)

`AxonFlow-Agent` is a general-purpose **AI Research Agent Skill and guardrailed downstream analysis playbook package** (PyPI: `axonflow-agent`) for high-density microelectrode array (HD-MEA) electrophysiology, featuring full built-in support for MaxWell MaxOne/MaxTwo recordings and platform extensibility via SpikeInterface.

Simply open your preferred AI chat client, point to your local folder of raw `.h5` recordings, and describe your experimental design. The agent orchestrates the version-locked scientific core [`AxonFlow`](https://github.com/Gregliu9627/AxonFlow) (`axonflow-mea==2.0.9`) from protocol verification, QC/drift diagnostics, and full-recording spike sorting through methodology-locked multi-group comparisons, 300-DPI publication figure atlases, and publication-ready Methods drafts — **automatically pausing at the mandatory human waveform curation gate** until you inspect units in the browser and return the signed review CSV.

---

## Protocol and output checks

- Verify recording IDs, animal IDs, settling periods, drug identities, concentrations and switch times in the lab log. Review `Phases.review_note`, mark each reviewed row `confirmed` in `Phases.confirm_status` and rerun precheck before freezing. Unreviewed sheets are limited to exploratory QC.
- Read the recording coverage in `inspect`. Group order and compound names cannot establish a healthy, disease or rescue reference group. Specify the intended control arms. Only run rescue screening with shared post-treatment phases.
- Use `sliding-pkpd --drug-phase all` to run each dose on its matching recordings. Check included and omitted IDs in the child reports. Pass the parent directory to `validate` to check all children and the combined kinetics.
- For matched figures use `plot-atlas --comparison-dir` pointing at a validated comparison from the same bundle. The locked tiers, arm column, reducer and duplicate policy take precedence. Figure 2 separates arrays by recording. Read `atlas_waveform_units.csv` and `run_manifest.json` for plotted and network populations. Regenerate old comparisons and atlases without the new checksums before validation.

## 1. End-to-End Analysis Workflow

![AxonFlow-Agent End-to-End HD-MEA Research Workflow](https://raw.githubusercontent.com/Gregliu9627/AxonFlow-Agent/main/assets/workflow_overview.svg)

Download: [High-Res PNG (6960 × 6840)](https://github.com/Gregliu9627/AxonFlow-Agent/blob/main/assets/workflow_overview.png) · [Editable SVG](https://github.com/Gregliu9627/AxonFlow-Agent/blob/main/assets/workflow_overview.svg) · [Vector PDF](https://github.com/Gregliu9627/AxonFlow-Agent/blob/main/assets/workflow_overview.pdf)

### Core Scientific Guardrails (Non-Bypassable)
- **Zero Algorithm Fork**: All filtering, closed-loop bad-channel demotion, artifact masking, stimulus blanking, and spike sorting execute locally via the shared core `axonflow-mea==2.0.9`, the same implementation used by the `AxonFlow` CLI.
- **Unified Methodology Lock & Visual Self-Inspection Gate (`v2.0.8`)**: Preflight inspection (`axonflow-agent inspect`), single-contract cross-group comparisons (`axonflow-agent compare` → `comparison_methodology_lock.json`), 4-figure 300-DPI Okabe-Ito publication atlases (`axonflow-agent plot-atlas`), and mandatory visual inspection of every rendered `.png` eliminate inconsistent cross-group statistics and broken first-pass figures.
- **Mandatory Human Waveform Review Halt**: At `spike_waveform_review.html`, both the skill protocol ([`SKILL.md`](https://github.com/Gregliu9627/AxonFlow-Agent/blob/main/SKILL.md)) and the underlying core refuse to proceed until a researcher reviews candidate units and supplies the SHA-256-fingerprinted review CSV.
- **Biological Replication & Valid-Time Rigor**: Strictly separates independent animals/slices (`subject_id`) from neurons and electrodes (blocking pseudoreplication), divides all firing rates by mask- and pulse-blank-adjusted `valid_duration_s`, and preserves complete zero-firing rectangular unit grids.
- **100% Local Data Processing**: Raw `.raw.h5` recordings stay strictly on your local workstation or lab GPU server and are never uploaded to cloud models.

---

## 2. FAQ: What Is an AI Chat Client? Do I Need an LLM API Key?

- **No LLM API key configuration or web server deployment is required in this repository.**
- `AxonFlow-Agent` follows the open **Agent Skill** standard ([`SKILL.md`](https://github.com/Gregliu9627/AxonFlow-Agent/blob/main/SKILL.md) + [`agents/openai.yaml`](https://github.com/Gregliu9627/AxonFlow-Agent/blob/main/agents/openai.yaml)) and plugs directly into your existing AI terminal or IDE assistant:
  - **Antigravity** / **Claude Code** / **OpenAI Codex CLI** (terminal chat clients)
  - **Cursor** / **Windsurf** / **VS Code Agent** (IDE chat sidebars)
- Model inference reuses your existing client account or model settings. Without any AI client at all, the `axonflow-agent` CLI, [`playbooks/`](https://github.com/Gregliu9627/AxonFlow-Agent/tree/main/playbooks), and [`scripts/validate_custom_analysis.py`](https://github.com/Gregliu9627/AxonFlow-Agent/blob/main/scripts/validate_custom_analysis.py) also run completely offline from the command line.

---

## 3. Quickstart (Dual-Mode Installation)

### Option A: Install the paired GitHub release and deploy the Skill
```bash
# 1) Install the version-locked computation core and companion Agent package (CLI + 5 playbooks)
pip install "axonflow-mea[sorting] @ https://github.com/Gregliu9627/AxonFlow/archive/refs/tags/v2.0.9.zip" "axonflow-agent @ https://github.com/Gregliu9627/AxonFlow-Agent/archive/refs/tags/v2.0.9.zip"

# 2) Deploy the bundled Skill into your AI client's skills directory
#    (supported targets: antigravity / claude / codex / cursor)
axonflow-agent install-skill --target antigravity
# Or target another client / custom path:
# axonflow-agent install-skill --target claude
# axonflow-agent install-skill --target codex
# axonflow-agent install-skill --target cursor
# axonflow-agent install-skill --dest /custom/path/axonflow-agent

# 3) Verify core/skill version alignment, Python, CUDA GPU, installed sorters, and free disk space
axonflow-agent doctor
axonflow-agent list-playbooks
mea doctor --dir .
```

> After installation, `axonflow-mea`, `axonflow`, and `mea` are equivalent upstream CLI entry points; `axonflow-agent` provides `install-skill`, `doctor`, `list-playbooks`, `inspect`, `compare`, `plot-atlas`, `validate`, `rescue-screen`, `sliding-pkpd`, and `spatial-coupling`.

### Option B: Clone directly from Git into your AI Skills directory
```bash
# Step 1: Install the locked AxonFlow core
pip install "axonflow-mea[sorting] @ https://github.com/Gregliu9627/AxonFlow/archive/refs/tags/v2.0.9.zip" "matplotlib>=3.8"

# Step 2: Clone into the skills directory for your AI client
# Antigravity / generic Agents (recommended default path)
git clone --branch v2.0.9 https://github.com/Gregliu9627/AxonFlow-Agent.git ~/.agents/skills/axonflow-agent

# Claude Code
git clone --branch v2.0.9 https://github.com/Gregliu9627/AxonFlow-Agent.git ~/.claude/skills/axonflow-agent

# OpenAI Codex CLI
git clone --branch v2.0.9 https://github.com/Gregliu9627/AxonFlow-Agent.git ~/.codex/skills/axonflow-agent

# Cursor / Windsurf (workspace or global skills directory)
git clone --branch v2.0.9 https://github.com/Gregliu9627/AxonFlow-Agent.git .cursor/skills/axonflow-agent
```

### Option C: Isolated Stress Test in Google Colab (Public Real HD-MEA Datasets)
Launch the clean-room end-to-end stress-test notebook to benchmark **AxonFlow + AxonFlow-Agent** (`doctor`, `install-skill`, `pytest`, GPU Kilosort4 / MountainSort5 sorting, `review-qc`, `inspect`, `compare`, `plot-atlas`, `sliding-pkpd`, `spatial-coupling`, and `validate`) on auto-downloaded public real HD-MEA datasets (DANDI `001132` human hippocampal slices on MaxWell HD-MEA, GIN native MaxOne/MaxTwo `.raw.h5`, DANDI `000618` SpikeForest ground truth, or DANDI `000223` primary cortical HD-MEA):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Gregliu9627/AxonFlow/blob/main/notebooks/AxonFlow_Colab_Stress_Test.ipynb)

Select `INSTALL_SOURCE = "github_main"` to test both v2.0.9 tags. The default `google_drive` mode reproduces the earlier pinned transfer bundle. Section 8 waits for a review CSV by default. The unattended benchmark records its bypass in the bundle and scorecard.

### Step 3: Open your AI chat client and describe your data path and study design
Start a new chat and describe your `.h5` folder path and experimental protocol in natural language. The agent will run precheck and sorting, pause automatically at the interactive waveform curation page, and resume downstream statistical modeling and report generation once you send back the exported `manual_waveform_review.csv` path.

---

## 4. Representative Prompt Examples

### Example 1: Standard Pharmacology Study (End-to-End + Human Curation Gate)
> "Use `$axonflow-agent` to run the full analysis on the MaxOne H5 recordings in `/data/pharma_cohort/`. The protocol is 20 min baseline, 20 min drug, and 20 min washout across Vehicle and Drug arms, with animal IDs encoded in filenames. Start with QC and drift precheck, run sorting, pause for my waveform review, and then run washin-washout and Vehicle DiD statistics."

### Example 2: Diagnosing Longitudinal MUA Decline
> "Use `$axonflow-agent` to inspect the long recordings in `/data/long_recording/` where MUA drops in the second half. Run precheck to determine whether the drop is driven by Z-axis tissue-coupling decay, noise threshold drift, or true physiological rundown, and recommend the appropriate downstream detrending strategy."

### Example 3: Antagonist + Electrical / Optogenetic Pulses + High-K+ Viability Challenge
> "Use `$axonflow-agent` to analyze the slice recordings in `/data/evoked_blocker/`: baseline, synaptic blocker pretreatment with 20 Hz pulse trains, and a terminal High-K+ viability challenge. Enable pre-filter pulse blanking to preserve 2–50 ms evoked responses and protect neurons entering depolarization block during High-K+."

### Example 4: Personalized Multi-Cohort Modeling (Disease Axis / Sliding PK/PD / Spatial STTC)
> "I have completed waveform curation and locked `/data/sni_screen/derivatives`. Use `$axonflow-agent` on this multi-arm cohort (Sham/SNI + Ketamine reference + candidate compounds) to compute the baseline disease-phenotype axis and drug-rescue scores, 30 s sliding-window PK/PD kinetics with time-matched Vehicle rundown correction, and distance-dependent functional coupling $C(d)$, then run exit validation before reporting."

---

## 5. Offline Standalone CLI Usage (Optional, No AI Client Required)

Once a project has a locked `PROJECT/derivatives/bundle_lock.json`, you can execute all three built-in advanced playbooks and the scientific exit validator directly via `axonflow-agent` (or via scripts inside `$SKILL_DIR`). For a full directory map, column schema, and Excel/Prism, Python, R, and MATLAB examples covering every table under `PROJECT/derivatives/`, see the [AxonFlow Output Files & Custom Downstream Analysis Guide](https://github.com/Gregliu9627/AxonFlow/blob/main/docs/OUTPUT_DATA_GUIDE.md):

```bash
# Option 1: Installed CLI
# Before manual review, verify the offline export and summarize the evidence
axonflow-agent review-qc --review-dir PROJECT/derivatives/group/kilosort4/waveform_review

# After bundle lock
axonflow-agent inspect --derivatives PROJECT/derivatives

axonflow-agent compare \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/unified_comparison

axonflow-agent plot-atlas \
  --derivatives PROJECT/derivatives \
  --comparison-dir PROJECT/custom_analysis/unified_comparison \
  --output-dir PROJECT/custom_analysis/publication_atlas

axonflow-agent sliding-pkpd \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/pkpd \
  --window-s 30 --step-s 30 --detrend-method auto

axonflow-agent spatial-coupling \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/spatial_coupling

axonflow-agent rescue-screen \
  --derivatives PROJECT/derivatives \
  --reference-rescue-arm Ketamine \
  --output-dir PROJECT/custom_analysis/rescue_screen

axonflow-agent validate \
  PROJECT/custom_analysis/unified_comparison \
  --bundle PROJECT/derivatives
```

```bash
# Option 2: Direct Zero-Fork scripts inside the installed Skill directory
export SKILL_DIR=~/.agents/skills/axonflow-agent

python "$SKILL_DIR/playbooks/sliding_window_pkpd.py" \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/pkpd \
  --window-s 30 --step-s 30 --detrend-method auto

python "$SKILL_DIR/playbooks/spatial_distance_coupling.py" \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/spatial_coupling

python "$SKILL_DIR/playbooks/sni_ketamine_rescue_screen.py" \
  --derivatives PROJECT/derivatives \
  --reference-rescue-arm Ketamine \
  --output-dir PROJECT/custom_analysis/rescue_screen

python "$SKILL_DIR/scripts/validate_custom_analysis.py" \
  PROJECT/custom_analysis/pkpd \
  --bundle PROJECT/derivatives
```

---

## 6. Repository Structure

- [`pyproject.toml`](https://github.com/Gregliu9627/AxonFlow-Agent/blob/main/pyproject.toml) — PyPI package metadata (`axonflow-agent==2.0.9`, pinning `axonflow-mea==2.0.9`)
- [`src/axonflow_agent/`](https://github.com/Gregliu9627/AxonFlow-Agent/tree/main/src/axonflow_agent) — Python package, CLI (`install-skill` / `doctor` / `review-qc` / `inspect` / `compare` / `plot-atlas` / `validate` / Playbooks), Zero-Fork validator entry point, and bundled `skill_data/`
- [`SKILL.md`](https://github.com/Gregliu9627/AxonFlow-Agent/blob/main/SKILL.md) — AI orchestration protocol and 5 mandatory scientific & visual self-inspection gates
- [`agents/openai.yaml`](https://github.com/Gregliu9627/AxonFlow-Agent/blob/main/agents/openai.yaml) — Agent discovery metadata and default prompt
- [`references/`](https://github.com/Gregliu9627/AxonFlow-Agent/tree/main/references) — 7 on-demand technical reference guides (QC & drift, stimulation & High-K+ challenges, LFP hardware gating, downstream primitive API, drug-rescue modeling, phenotype signatures, SUA taxonomy & publication figures)
- [`playbooks/`](https://github.com/Gregliu9627/AxonFlow-Agent/tree/main/playbooks) — 5 regression-tested advanced downstream playbooks (Zero-Fork compatibility shims)
- [`scripts/validate_custom_analysis.py`](https://github.com/Gregliu9627/AxonFlow-Agent/blob/main/scripts/validate_custom_analysis.py) — Automated statistical and provenance exit-contract validator
- [`requirements.txt`](https://github.com/Gregliu9627/AxonFlow-Agent/blob/main/requirements.txt) — Pins `axonflow-mea==2.0.9` and `matplotlib>=3.8`
- [`tests/`](https://github.com/Gregliu9627/AxonFlow-Agent/tree/main/tests) — End-to-end playbook, negative-control validator, packaging metadata, and cross-repo parity regression tests
