"""End-to-end tests for `AxonFlow-Agent` playbooks, exit validator, recovery controls, and cross-repo parity."""

from __future__ import annotations

import importlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import maxone_mea
import numpy as np
import pandas as pd
import pytest
import typer
from maxone_mea.cli import app as cli_app
from maxone_mea.config import bundled_config_path
from maxone_mea.downstream import (
    ChallengeKineticsExtractor,
    EvokedResponseExtractor,
    ExposureClock,
    bundle_lock_path,
    freeze_canonical_bundle,
    load_canonical_bundle,
)
from maxone_mea.paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, ProjectLayout
from maxone_mea.provenance import write_run_manifest
from maxone_mea.waveform_review import SOURCE_METRICS_HASH_COLUMN, metrics_file_sha256

import axonflow_agent
from axonflow_agent.cli import app as agent_cli_app
from playbooks import (
    sliding_window_pkpd,
    sni_ketamine_rescue_screen,
    spatial_distance_coupling,
)
from scripts import validate_custom_analysis

SKILL_ROOT = Path(__file__).resolve().parents[1]
FLOW_ROOT = SKILL_ROOT.parent / "AxonFlow"


def _poisson_spikes(rng: np.random.Generator, start_s: float, stop_s: float, rate_hz: float) -> np.ndarray:
    dur = max(0.0, stop_s - start_s)
    if dur <= 0 or rate_hz <= 0:
        return np.empty(0, dtype=float)
    n = int(rng.poisson(rate_hz * dur))
    if n <= 0:
        return np.empty(0, dtype=float)
    return np.sort(rng.uniform(start_s, stop_s, size=n))


def _deterministic_spikes(start_s: float, stop_s: float, rate_hz: float) -> np.ndarray:
    dur = max(0.0, stop_s - start_s)
    n = round(dur * rate_hz)
    if n <= 0:
        return np.empty(0, dtype=float)
    step = dur / n
    return start_s + (np.arange(n, dtype=float) + 0.5) * step


def _bursty_spikes(
    rng: np.random.Generator,
    start_s: float,
    stop_s: float,
    burst_rate_hz: float,
    spikes_per_burst: int = 4,
) -> np.ndarray:
    dur = max(0.0, stop_s - start_s)
    if dur <= 0 or burst_rate_hz <= 0:
        return np.empty(0, dtype=float)
    n_bursts = int(rng.poisson(burst_rate_hz * dur))
    if n_bursts <= 0:
        return np.empty(0, dtype=float)
    centers = np.sort(rng.uniform(start_s + 0.05, stop_s - 0.05, size=n_bursts))
    all_t = [c + np.arange(spikes_per_burst) * 0.012 + rng.normal(0.0, 0.001, size=spikes_per_burst) for c in centers]
    merged = np.sort(np.concatenate(all_t))
    return merged[(merged >= start_s) & (merged < stop_s)]


def _write_curated_recording(
    deriv: Path,
    rec_id: str,
    unit_coords: list[tuple[str, float, float]],
    spikes_by_unit: dict[str, np.ndarray],
    *,
    duration_s: float,
    bad_intervals_rows: list[dict] | None = None,
) -> None:
    layout = ProjectLayout(deriv, rec_id, "kilosort4")
    for folder in (layout.qc, layout.artifacts, layout.sua, layout.features, layout.lfp):
        folder.mkdir(parents=True, exist_ok=True)

    ch_rows = [
        {"channel_id": str(i), "x_um": float(x), "y_um": float(y), "is_good": True}
        for i, (_, x, y) in enumerate(unit_coords)
    ]
    pd.DataFrame(ch_rows).to_parquet(layout.artifacts / "channel_qc_effective.parquet", index=False)

    bad_df = (
        pd.DataFrame(bad_intervals_rows)
        if bad_intervals_rows
        else pd.DataFrame(columns=["recording_id", "channel_id", "start_s", "stop_s", "reason", "source"])
    )
    bad_df.to_parquet(layout.artifacts / "bad_intervals.parquet", index=False)
    (layout.artifacts / "artifact_scan_summary.json").write_text(
        json.dumps({"n_bad_intervals": len(bad_df), "full_recording_scanned": True}) + "\n",
        encoding="utf-8",
    )

    auto_metrics = pd.DataFrame(
        [
            {
                "recording_id": rec_id,
                "unit_id": uid,
                "extremum_channel_id": str(idx),
                "x_um": float(x),
                "y_um": float(y),
                "quality_tier": "SUA_strict",
                "total_duration_s": float(duration_s),
                "num_spikes": len(spikes_by_unit.get(uid, [])),
            }
            for idx, (uid, x, y) in enumerate(unit_coords)
        ]
    )
    auto_path = layout.sua / AUTOMATIC_METRICS_NAME
    auto_metrics.to_parquet(auto_path, index=False)

    curated = auto_metrics.copy()
    curated[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(auto_path)
    curated.to_parquet(layout.sua / CURATED_METRICS_NAME, index=False)

    spike_parts = [
        pd.DataFrame({"recording_id": rec_id, "unit_id": uid, "time_s": np.asarray(times, dtype=float)})
        for uid, times in spikes_by_unit.items()
        if len(times) > 0
    ]
    spikes_df = (
        pd.concat(spike_parts, ignore_index=True)
        if spike_parts
        else pd.DataFrame(columns=["recording_id", "unit_id", "time_s"])
    )
    spikes_df.to_parquet(layout.features / "sorted_unit_spikes.parquet", index=False)


# --------------------------------------------------------------------------- #
# 1. Cross-Repo Version Pinning (`2.0.1`) & Deep Documentation Code-Block Audit (#16)
# --------------------------------------------------------------------------- #
def test_cross_repo_version_pin_and_deep_markdown_command_audit() -> None:
    assert maxone_mea.__version__ == "2.0.9"
    assert axonflow_agent.__version__ == "2.0.9"
    req_text = (SKILL_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert f"axonflow-mea=={maxone_mea.__version__}" in req_text
    assert "git+https://" not in req_text

    # Repo A must stay 100% free of AI/Skill artifacts
    if FLOW_ROOT.is_dir():
        assert not (FLOW_ROOT / "SKILL.md").exists()
        assert not (FLOW_ROOT / "agents").exists()
        assert not (FLOW_ROOT / "playbooks").exists()

    # Repo C must NOT fork upstream signal/sorting modules (ignoring hidden caches/venvs)
    def _non_hidden(paths):
        return [
            p for p in paths
            if not any(part.startswith(".") for part in p.relative_to(SKILL_ROOT).parts)
        ]

    for forbidden_fork in ("preprocessing.py", "sorting.py", "artifacts.py", "drift_audit.py", "stim_blanking.py"):
        assert _non_hidden(SKILL_ROOT.rglob(forbidden_fork)) == []

    # Collect registered `mea` CLI subcommands
    click_group = typer.main.get_command(cli_app)
    registered_cmds = set(click_group.commands.keys())

    # Audit EVERY Markdown file in Repo C (`SKILL.md`, `README.md`, and all `references/*.md`)
    md_files = sorted(_non_hidden(SKILL_ROOT.rglob("*.md")))
    assert len(md_files) >= 9
    forbidden_legacy_tokens = (
        "scripts/pipeline",
        "run_pipeline.py",
        "audit_maxwell_recording.py",
        "run_detailed_analysis.py",
        "maxone-mea-flow",
        "maxone-mea-skill",
        "axonflow==2.0.0",
        "axonflow==2.0.1",
        "axonflow==2.0.2",
        "axonflow==2.0.3",
        "axonflow==2.0.4",
        "axonflow==2.0.5",
        "axonflow==2.0.6",
        "axonflow-mea==2.0.6",
        "@v2.0.5",
        "@v2.0.6",
    )
    for md_path in md_files:
        content = md_path.read_text(encoding="utf-8")
        for bad_tok in forbidden_legacy_tokens:
            assert bad_tok not in content, f"Legacy token {bad_tok!r} found in {md_path}"

        # Check relative markdown links
        for rel in re.findall(r"\]\((?!https?://|file://|#)([^)#]+)\)", content):
            target = (md_path.parent / rel).resolve()
            assert target.exists(), f"Broken link in {md_path}: {rel} -> {target}"

        # Check bash code blocks for `mea <subcmd>`, CLI `--options`, `python -m <mod>`, `$SKILL_DIR/<rel>`, and `--config <yaml>`
        for block in re.findall(r"```bash\n(.*?)```", content, flags=re.DOTALL):
            joined_lines = re.sub(r"\\\n\s*", " ", block)
            for line in joined_lines.splitlines():
                m_cmd = re.match(r"^\s*mea\s+([a-zA-Z0-9_-]+)(.*)$", line)
                if m_cmd:
                    subcmd = m_cmd.group(1)
                    rest = m_cmd.group(2)
                    assert subcmd in registered_cmds, f"Unknown `mea {subcmd}` in {md_path}"
                    cmd_obj = click_group.commands[subcmd]
                    allowed_opts = set()
                    for param in getattr(cmd_obj, "params", ()):
                        allowed_opts.update(getattr(param, "opts", ()))
                        allowed_opts.update(getattr(param, "secondary_opts", ()))
                    for opt in re.findall(r"(?<!\S)(--[a-zA-Z][a-zA-Z0-9_-]*)", rest):
                        assert opt in allowed_opts, (
                            f"Unknown option {opt!r} for `mea {subcmd}` in {md_path} (allowed: {sorted(allowed_opts)})"
                        )
            for mod_name in re.findall(r"python\s+-m\s+([a-zA-Z0-9_.]+)", block):
                importlib.import_module(mod_name)
            for skill_rel in re.findall(r'(?:\$SKILL_DIR|SKILL_DIR)/([a-zA-Z0-9_./-]+)', block):
                assert (SKILL_ROOT / skill_rel).exists(), f"Missing skill script {skill_rel} referenced in {md_path}"
            for cfg_ref in re.findall(r"--config\s+([a-zA-Z0-9_.-]+\.yaml)", block):
                assert bundled_config_path(cfg_ref).is_file(), f"Unbundled config {cfg_ref} referenced in {md_path}"


# --------------------------------------------------------------------------- #
# 2. Playbook 1: SNI-Ketamine Rescue Screen + Multi-Dose `--post-phase` Isolation (#15)
# --------------------------------------------------------------------------- #
def test_playbook1_sni_ketamine_rescue_screen_and_strict_post_phase_audit(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261203)
    deriv = tmp_path / "derivatives"
    (deriv / "metadata").mkdir(parents=True)

    rec_rows: list[dict] = []
    ev_rows: list[dict] = []
    coords = [("u1", 100.0, 100.0), ("u2", 140.0, 110.0), ("u3", 600.0, 500.0), ("u_silent", 900.0, 800.0)]

    cohort_specs = [
        *[("Sham", "Vehicle", f"sham_{i}", [f"rec_sham_{i}"]) for i in range(1, 5)],
        ("SNI", "Vehicle", "sni_veh_1", ["rec_sni_veh_1a", "rec_sni_veh_1b"]),
        *[("SNI", "Vehicle", f"sni_veh_{i}", [f"rec_sni_veh_{i}"]) for i in range(2, 5)],
        *[("SNI", "Ketamine", f"sni_ket_{i}", [f"rec_sni_ket_{i}"]) for i in range(1, 5)],
        *[("SNI", "CmpdRescue", f"sni_cmpd_{i}", [f"rec_sni_cmpd_{i}"]) for i in range(1, 5)],
        *[("SNI", "ToxicSilencer", f"sni_tox_{i}", [f"rec_sni_tox_{i}"]) for i in range(1, 5)],
    ]

    for group, arm, subj_id, rec_ids in cohort_specs:
        for rec_id in rec_ids:
            rec_rows.append(
                {
                    "recording_id": rec_id,
                    "recording_path": f"/archived/{rec_id}.raw.h5",
                    "experimental_unit_id": f"slice_{rec_id}",
                    "subject_id": subj_id,
                    "group": group,
                    "treatment_arm": arm,
                }
            )
            ev_rows.extend(
                [
                    {"recording_id": rec_id, "event_id": "ev_base", "phase": "baseline_VEH", "condition": "VEH", "role": "baseline", "start_s": 0.0, "stop_s": 120.0},
                    {"recording_id": rec_id, "event_id": "ev_drug", "phase": f"drug_{arm}", "condition": arm, "role": "drug", "start_s": 120.0, "stop_s": 240.0},
                ]
            )
            if group == "Sham":
                b_rate, b_burst, p_rate, p_burst = 2.2, 0.12, 2.1, 0.12
            else:
                b_rate, b_burst = 7.5, 0.90
                if arm == "Vehicle":
                    p_rate, p_burst = 7.1, 0.85
                elif arm == "Ketamine":
                    p_rate, p_burst = 2.5, 0.16
                elif arm == "CmpdRescue":
                    p_rate, p_burst = 2.8, 0.20
                else:
                    p_rate, p_burst = 0.0, 0.0

            trains: dict[str, np.ndarray] = {}
            for uid in ("u1", "u2", "u3"):
                t_base = np.sort(np.concatenate([_poisson_spikes(rng, 0.0, 120.0, b_rate), _bursty_spikes(rng, 0.0, 120.0, b_burst)]))
                t_post = (
                    np.sort(np.concatenate([_poisson_spikes(rng, 120.0, 240.0, p_rate), _bursty_spikes(rng, 120.0, 240.0, p_burst)]))
                    if p_rate > 0
                    else np.empty(0, dtype=float)
                )
                trains[uid] = np.concatenate([t_base, t_post])
            trains["u_silent"] = np.empty(0, dtype=float)
            _write_curated_recording(deriv, rec_id, coords, trains, duration_s=240.0)

    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    out_dir = tmp_path / "custom_rescue_screen"
    assert sni_ketamine_rescue_screen.main(["--derivatives", str(deriv), "--output-dir", str(out_dir), "--minimum-n-for-test", "4"]) == 0
    ok, issues = validate_custom_analysis.validate_custom_analysis_dir(out_dir, deriv)
    assert ok is True, f"Unexpected validator issues: {issues}"

    ranking = pd.read_parquet(out_dir / "compound_rescue_ranking.parquet")
    sni_rank = ranking.loc[ranking["group"] == "SNI"].set_index("treatment_arm")
    assert sni_rank.loc["Ketamine", "median_rescue_score_raw"] > sni_rank.loc["Vehicle", "median_rescue_score_raw"]
    assert sni_rank.loc["ToxicSilencer", "median_P_abnormal"] > 0.5
    assert sni_rank.loc["ToxicSilencer", "median_rescue_score_raw"] < sni_rank.loc["Vehicle", "median_rescue_score_raw"]

    # Finding #15: Multi-dose cohort (`dose_low` = healthy rescue, `dose_high` = 0 Hz toxic silencing, BOTH role="drug")
    deriv_md = tmp_path / "deriv_multidose"
    (deriv_md / "metadata").mkdir(parents=True)
    md_recs, md_evs = [], []
    for group, arm, prefix in (("Sham", "Vehicle", "sh"), ("SNI", "Vehicle", "sv"), ("SNI", "Ketamine", "sk")):
        for idx in range(1, 4):
            rid = f"{prefix}_{idx}"
            md_recs.append({"recording_id": rid, "recording_path": f"/arch/{rid}.h5", "experimental_unit_id": rid, "subject_id": rid, "group": group, "treatment_arm": arm})
            md_evs.extend(
                [
                    {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "VEH", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                    {"recording_id": rid, "event_id": "e2", "phase": "dose_low", "condition": arm, "role": "drug", "start_s": 60.0, "stop_s": 120.0},
                    {"recording_id": rid, "event_id": "e3", "phase": "dose_high", "condition": arm, "role": "drug", "start_s": 120.0, "stop_s": 180.0},
                ]
            )
            b_hz = 2.0 if group == "Sham" else 8.0
            low_hz = 2.0 if (group == "Sham" or arm == "Ketamine") else 7.8
            high_hz = 2.0 if group == "Sham" else (0.0 if arm == "Ketamine" else 7.5)
            tr = {
                "u1": np.concatenate([_deterministic_spikes(0, 60, b_hz), _deterministic_spikes(60, 120, low_hz), _deterministic_spikes(120, 180, high_hz)]),
                "u2": np.concatenate([_deterministic_spikes(0, 60, b_hz), _deterministic_spikes(60, 120, low_hz), _deterministic_spikes(120, 180, high_hz)]),
            }
            _write_curated_recording(deriv_md, rid, [("u1", 0.0, 0.0), ("u2", 50.0, 50.0)], tr, duration_s=180.0)
    pd.DataFrame(md_recs).to_csv(deriv_md / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(md_evs).to_csv(deriv_md / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_md, sorter="kilosort4")

    # Omitting `--post-phase` on multi-dose recordings MUST fail loudly rather than merging dose_low + dose_high!
    with pytest.raises(ValueError, match="multiple post_treatment events"):
        sni_ketamine_rescue_screen.run_sni_ketamine_rescue_screen(deriv_md, tmp_path / "md_fail")

    # Nonexistent `--post-phase` MUST fail with per-recording missing check!
    with pytest.raises(ValueError, match="0 matching post_treatment events"):
        sni_ketamine_rescue_screen.run_sni_ketamine_rescue_screen(
            deriv_md, tmp_path / "md_missing", post_phase="dose_nonexistent"
        )

    # `--post-phase dose_low` isolates ONLY `dose_low` (zero silencing flags despite `dose_high` being 0 Hz!)
    sni_ketamine_rescue_screen.run_sni_ketamine_rescue_screen(
        deriv_md, tmp_path / "md_low", post_phase="dose_low", minimum_n_for_test=3
    )
    low_scores = pd.read_parquet(tmp_path / "md_low" / "subject_rescue_scores.parquet")
    ket_low = low_scores.loc[low_scores["treatment_arm"] == "Ketamine"]
    assert (ket_low["P_abnormal"] == 0.0).all()
    assert (ket_low["rescue_score_raw"] > 0.3).all()


# --------------------------------------------------------------------------- #
# 3. Playbook 2: PK/PD 3-Way Washout Recovery Controls (No / Partial / Full, #6)
# --------------------------------------------------------------------------- #
def test_playbook2_pkpd_three_way_washout_recovery_controls(tmp_path: Path) -> None:
    # Exact auditor counterexample: 6 recordings, 30s window & step, testing:
    #   (a) Persistent suppression (`10 Hz -> 2 Hz -> 2 Hz`) -> recovery == 0.0 (NOT ~1.02!)
    #   (b) Partial recovery       (`10 Hz -> 2 Hz -> 6 Hz`) -> recovery == 0.5
    #   (c) Full recovery          (`10 Hz -> 2 Hz -> 10 Hz`) -> recovery == 1.0
    cases = [
        ("no_recovery", 10.0, 2.0, 2.0, 0.0),
        ("partial_recovery", 10.0, 2.0, 6.0, 0.5),
        ("full_recovery", 10.0, 2.0, 10.0, 1.0),
    ]
    coords = [("u1", 50.0, 50.0), ("u2", 200.0, 200.0), ("u_silent", 400.0, 400.0)]

    for case_name, base_hz, drug_hz, wash_hz, expected_rec in cases:
        deriv = tmp_path / f"deriv_{case_name}"
        (deriv / "metadata").mkdir(parents=True)
        rec_rows, ev_rows = [], []
        for i in range(1, 7):
            rec_id = f"rec_{i:02d}"
            rec_rows.append(
                {
                    "recording_id": rec_id,
                    "recording_path": f"/archived/{rec_id}.raw.h5",
                    "experimental_unit_id": f"slice_{i:02d}",
                    "subject_id": f"animal_{i:02d}",
                    "group": "SNI",
                }
            )
            ev_rows.extend(
                [
                    {"recording_id": rec_id, "event_id": "e_base", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 180.0},
                    {"recording_id": rec_id, "event_id": "e_drug", "phase": "drug_washin", "condition": "DrugA", "role": "drug", "start_s": 180.0, "stop_s": 420.0},
                    {"recording_id": rec_id, "event_id": "e_wash", "phase": "washout", "condition": "ACSF_wash", "role": "washout", "start_s": 420.0, "stop_s": 600.0},
                ]
            )
            sp = np.concatenate(
                [
                    _deterministic_spikes(0.0, 180.0, base_hz),
                    _deterministic_spikes(180.0, 420.0, drug_hz),
                    _deterministic_spikes(420.0, 600.0, wash_hz),
                ]
            )
            _write_curated_recording(
                deriv,
                rec_id,
                coords,
                {"u1": sp, "u2": sp, "u_silent": np.empty(0, dtype=float)},
                duration_s=600.0,
            )

        pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
        pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
        freeze_canonical_bundle(deriv, sorter="kilosort4")

        out_default = tmp_path / f"out_{case_name}_default"
        assert (
            sliding_window_pkpd.main(
                ["--derivatives", str(deriv), "--output-dir", str(out_default), "--window-s", "30", "--step-s", "30"]
            )
            == 0
        )
        ok, issues = validate_custom_analysis.validate_custom_analysis_dir(out_default, deriv)
        assert ok is True, f"Validator issues on {case_name}: {issues}"

        subj_kin = pd.read_parquet(out_default / "subject_pkpd_kinetics.parquet")
        assert subj_kin["washout_recovery_fraction"].median() == pytest.approx(expected_rec, abs=0.02)

        # Even if user explicitly requests `--detrend-method baseline_washout_linear`, `washout_recovery_fraction`
        # must STILL report 0.0 on `no_recovery` (never circularly using its own detrended washout anchor!)
        if case_name == "no_recovery":
            out_lin = tmp_path / "out_no_recovery_linear"
            sliding_window_pkpd.run_sliding_window_pkpd(
                deriv, out_lin, window_s=30.0, step_s=30.0, detrend_method="baseline_washout_linear"
            )
            kin_lin = pd.read_parquet(out_lin / "subject_pkpd_kinetics.parquet")
            assert kin_lin["washout_recovery_fraction"].median() == pytest.approx(0.0, abs=0.02)


# --------------------------------------------------------------------------- #
# 4. Playbook 3: Spatial Distance Coupling C(d) Rotation/Translation Invariance
# --------------------------------------------------------------------------- #
def test_playbook3_spatial_distance_coupling_invariance_and_validator(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261205)
    base_coords = [
        ("u_loc_a", 100.0, 100.0),
        ("u_loc_b", 180.0, 120.0),
        ("u_meso", 400.0, 220.0),
        ("u_dist", 1100.0, 900.0),
        ("u_silent", 700.0, 500.0),
    ]
    theta = np.deg2rad(37.0)
    cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))
    transformed_coords = [(uid, cos_t * x - sin_t * y + 420.0, sin_t * x + cos_t * y - 310.0) for uid, x, y in base_coords]

    shared_trains_by_rec: dict[str, dict[str, np.ndarray]] = {}
    for i in range(1, 4):
        rec_id = f"sp_{i:02d}"
        driver = _poisson_spikes(rng, 0.0, 180.0, 4.0)
        base_driver = driver[driver < 90.0]
        u_b = np.sort(np.concatenate([base_driver + rng.normal(0.0, 0.003, size=len(base_driver)), _poisson_spikes(rng, 90.0, 180.0, 4.0)]))
        shared_trains_by_rec[rec_id] = {
            "u_loc_a": driver,
            "u_loc_b": u_b[(u_b >= 0.0) & (u_b < 180.0)],
            "u_meso": _poisson_spikes(rng, 0.0, 180.0, 3.0),
            "u_dist": _poisson_spikes(rng, 0.0, 180.0, 3.0),
            "u_silent": np.empty(0, dtype=float),
        }

    summaries: list[pd.DataFrame] = []
    for label, coord_set in (("original", base_coords), ("rotated_translated", transformed_coords)):
        deriv = tmp_path / f"deriv_{label}"
        (deriv / "metadata").mkdir(parents=True)
        rec_rows, ev_rows = [], []
        for rec_id, trains in shared_trains_by_rec.items():
            rec_rows.append({"recording_id": rec_id, "recording_path": f"/archived/{rec_id}.raw.h5", "experimental_unit_id": f"slice_{rec_id}", "subject_id": f"subj_{rec_id}", "group": "WT"})
            ev_rows.extend(
                [
                    {"recording_id": rec_id, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 90.0},
                    {"recording_id": rec_id, "event_id": "e2", "phase": "drug_gap_blocker", "condition": "CBX", "role": "drug", "start_s": 90.0, "stop_s": 180.0},
                ]
            )
            _write_curated_recording(deriv, rec_id, coord_set, trains, duration_s=180.0)
        pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
        pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
        freeze_canonical_bundle(deriv, sorter="kilosort4")

        out_dir = tmp_path / f"out_{label}"
        assert spatial_distance_coupling.main(["--derivatives", str(deriv), "--output-dir", str(out_dir)]) == 0
        ok, issues = validate_custom_analysis.validate_custom_analysis_dir(out_dir, deriv)
        assert ok is True, f"Validator failed on {label}: {issues}"
        summaries.append(pd.read_parquet(out_dir / "subject_spatial_coupling_summary.parquet"))

    orig_df, rot_df = summaries
    for col in ("short_local_mean_sttc", "medium_mesoscale_mean_sttc", "long_range_mean_sttc", "local_minus_long_sttc", "sttc_slope_per_mm", "active_radius_gyration_um"):
        np.testing.assert_allclose(orig_df[col].to_numpy(float), rot_df[col].to_numpy(float), rtol=1e-10, atol=1e-10)


# --------------------------------------------------------------------------- #
# 5. Exit Validator Negative Controls Including Whole-Phase & Whole-Recording Deletion (#9)
# --------------------------------------------------------------------------- #
def test_validator_rejects_whole_phase_deletion_whole_recording_deletion_and_pseudoreplication(tmp_path: Path) -> None:
    deriv = tmp_path / "derivatives"
    (deriv / "metadata").mkdir(parents=True)
    coords = [("u1", 10.0, 10.0), ("u2", 50.0, 50.0), ("u3", 120.0, 40.0), ("u4", 400.0, 300.0), ("u_silent", 900.0, 800.0)]
    rec_rows, ev_rows = [], []
    for rid in ("r01", "r02", "r03"):
        rec_rows.append({"recording_id": rid, "recording_path": f"/arch/{rid}.h5", "experimental_unit_id": rid, "subject_id": rid, "group": "WT"})
        ev_rows.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "VEH", "role": "baseline", "start_s": 0.0, "stop_s": 30.0},
                {"recording_id": rid, "event_id": "e2", "phase": "drug", "condition": "DRG", "role": "drug", "start_s": 30.0, "stop_s": 60.0},
            ]
        )
        _write_curated_recording(
            deriv,
            rid,
            coords,
            {
                "u1": _deterministic_spikes(0, 60, 2.0),
                "u2": _deterministic_spikes(0, 60, 2.0),
                "u3": _deterministic_spikes(0, 60, 2.0),
                "u4": _deterministic_spikes(0, 60, 2.0),
                "u_silent": np.empty(0, dtype=float),
            },
            duration_s=60.0,
        )
    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    valid_dir = tmp_path / "clean_out"
    spatial_distance_coupling.run_spatial_distance_coupling(deriv, valid_dir)
    ok0, issues0 = validate_custom_analysis.validate_custom_analysis_dir(valid_dir, deriv)
    assert ok0 is True and issues0 == []

    # Finding #9 Counterexample 1: Delete entire `drug` phase (`e2`) from BOTH Parquet AND CSV (`30 -> 15` rows)!
    bad_drop_phase = tmp_path / "bad_drop_phase"
    shutil.copytree(valid_dir, bad_drop_phase)
    rates_full = pd.read_parquet(bad_drop_phase / "unit_spatial_event_rates.parquet")
    assert len(rates_full) == 30
    rates_half = rates_full.loc[rates_full["event_id"] != "e2"].copy()
    assert len(rates_half) == 15
    rates_half.to_parquet(bad_drop_phase / "unit_spatial_event_rates.parquet", index=False)
    rates_half.to_csv(bad_drop_phase / "unit_spatial_event_rates.csv", index=False)
    ok_p, issues_p = validate_custom_analysis.validate_custom_analysis_dir(bad_drop_phase, deriv)
    assert not ok_p
    assert any(i["code"] == "MISSING_PROTOCOL_WINDOWS" for i in issues_p), f"Expected MISSING_PROTOCOL_WINDOWS, got {issues_p}"

    # Finding #9 Counterexample 2: Delete entire recording `r03` from BOTH Parquet AND CSV (`30 -> 20` rows)!
    bad_drop_rec = tmp_path / "bad_drop_rec"
    shutil.copytree(valid_dir, bad_drop_rec)
    rates_no_r3 = rates_full.loc[rates_full["recording_id"] != "r03"].copy()
    rates_no_r3.to_parquet(bad_drop_rec / "unit_spatial_event_rates.parquet", index=False)
    rates_no_r3.to_csv(bad_drop_rec / "unit_spatial_event_rates.csv", index=False)
    ok_r, issues_r = validate_custom_analysis.validate_custom_analysis_dir(bad_drop_rec, deriv)
    assert not ok_r
    assert any(i["code"] == "MISSING_PROTOCOL_RECORDINGS" for i in issues_r)

    # Case 3: Pseudoreplicated unit-level p_value table
    bad_pseudo = tmp_path / "bad_pseudo"
    shutil.copytree(valid_dir, bad_pseudo)
    pd.DataFrame([{"recording_id": "r01", "unit_id": "u1", "delta": -1.2, "p_value": 0.0001}]).to_parquet(
        bad_pseudo / "illegal_unit_stats.parquet", index=False
    )
    ok_a, issues_a = validate_custom_analysis.validate_custom_analysis_dir(bad_pseudo, deriv)
    assert not ok_a
    assert any(i["code"] == "PSEUDOREPLICATION_VIOLATION" for i in issues_a)

    # Case 4: Active-only filtering (dropping 0-spike unit `u_silent` & missing valid_duration_s)
    bad_grid = tmp_path / "bad_grid"
    shutil.copytree(valid_dir, bad_grid)
    ragged = rates_full.loc[rates_full["unit_id"] != "u_silent"].drop(columns=["valid_duration_s"])
    ragged.to_parquet(bad_grid / "unit_spatial_event_rates.parquet", index=False)
    ragged.to_csv(bad_grid / "unit_spatial_event_rates.csv", index=False)
    ok_b, issues_b = validate_custom_analysis.validate_custom_analysis_dir(bad_grid, deriv)
    assert not ok_b
    codes_b = {i["code"] for i in issues_b}
    assert {"SILENT_UNITS_DROPPED", "MISSING_VALID_DURATION"} <= codes_b

    # Case 5: Stale `bundle_lock.json` hash after re-freezing
    stale_dir = tmp_path / "stale_out"
    shutil.copytree(valid_dir, stale_dir)
    freeze_canonical_bundle(deriv, sorter="kilosort4")
    ok_d, issues_d = validate_custom_analysis.validate_custom_analysis_dir(stale_dir, deriv)
    assert not ok_d
    assert any(i["code"] in {"STALE_BUNDLE_LOCK_HASH", "STALE_MANIFEST_INPUT"} for i in issues_d)

    # Case 6 (v2.0.2 Finding #7): Delete ONLY 1 subject's `drug` row from subject summary (`6 -> 5` rows)!
    # Re-run cleanly against the new bundle lock first so only the single-row deletion is tested.
    valid_dir2 = tmp_path / "clean_out_v2"
    spatial_distance_coupling.run_spatial_distance_coupling(deriv, valid_dir2)
    ok_v2, issues_v2 = validate_custom_analysis.validate_custom_analysis_dir(valid_dir2, deriv)
    assert ok_v2 is True and issues_v2 == []

    bad_drop_one_pair = tmp_path / "bad_drop_one_subject_stage"
    shutil.copytree(valid_dir2, bad_drop_one_pair)
    subj_full = pd.read_parquet(bad_drop_one_pair / "subject_spatial_coupling_summary.parquet")
    assert len(subj_full) == 6
    subj_5 = subj_full.loc[
        ~((subj_full["inference_unit_id"].astype(str) == "r02") & (subj_full["analysis_label"].astype(str) == "drug"))
    ].copy()
    assert len(subj_5) == 5
    subj_5.to_parquet(bad_drop_one_pair / "subject_spatial_coupling_summary.parquet", index=False)
    subj_5.to_csv(bad_drop_one_pair / "subject_spatial_coupling_summary.csv", index=False)
    ok_pair, issues_pair = validate_custom_analysis.validate_custom_analysis_dir(bad_drop_one_pair, deriv)
    assert not ok_pair
    pair_issues = [i for i in issues_pair if i["code"] == "MISSING_SUBJECT_STAGE_PAIRS"]
    assert pair_issues, f"Expected MISSING_SUBJECT_STAGE_PAIRS, got {issues_pair}"
    assert "r02" in pair_issues[0]["message"] and "drug" in pair_issues[0]["message"]


# --------------------------------------------------------------------------- #
# 6. v2.0.2 Finding #6: Vehicle-Cohort PK/PD Detrending (`none`, `auto`, `vehicle_cohort_curve`)
# --------------------------------------------------------------------------- #
def test_pkpd_vehicle_cohort_curve_and_auto_detrend_without_keyerror(tmp_path: Path) -> None:
    """6 recordings (3 Vehicle + 3 Drug) with shared 20% linear rundown + 50% drug suppression."""
    deriv = tmp_path / "pkpd_veh_cohort"
    (deriv / "metadata").mkdir(parents=True)
    coords = [("u1", 10.0, 10.0), ("u2", 80.0, 20.0)]
    rec_rows, ev_rows = [], []

    # 300s recording: baseline [0, 90), drug [90, 210), washout [210, 300)
    # Vehicle undergoes physiological rundown: 10 Hz -> 8 Hz -> 6.5 Hz.
    # Drug undergoes the same rundown PLUS 50% reversible suppression during drug (4 Hz), returning to 6.5 Hz in washout!
    cohort_spec = [
        ("v1", "Vehicle", 10.0, 8.0, 6.5),
        ("v2", "Vehicle", 10.0, 8.0, 6.5),
        ("v3", "Vehicle", 10.0, 8.0, 6.5),
        ("d1", "Drug", 10.0, 4.0, 6.5),
        ("d2", "Drug", 10.0, 4.0, 6.5),
        ("d3", "Drug", 10.0, 4.0, 6.5),
    ]
    for rid, grp, r_base, r_drug, r_wash in cohort_spec:
        rec_rows.append(
            {
                "recording_id": rid,
                "recording_path": f"/arch/{rid}.h5",
                "experimental_unit_id": rid,
                "subject_id": rid,
                "group": grp,
                "treatment_arm": grp,
            }
        )
        ev_rows.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 90.0},
                {"recording_id": rid, "event_id": "e2", "phase": "drug", "condition": grp, "role": "drug", "start_s": 90.0, "stop_s": 210.0},
                {"recording_id": rid, "event_id": "e3", "phase": "washout", "condition": "ACSF", "role": "washout", "start_s": 210.0, "stop_s": 300.0},
            ]
        )
        sp = np.concatenate(
            [
                _deterministic_spikes(0.0, 90.0, r_base),
                _deterministic_spikes(90.0, 210.0, r_drug),
                _deterministic_spikes(210.0, 300.0, r_wash),
            ]
        )
        _write_curated_recording(deriv, rid, coords, {"u1": sp, "u2": sp}, duration_s=300.0)

    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    for method in ("none", "auto", "vehicle_cohort_curve"):
        out_dir = tmp_path / f"pkpd_{method}"
        res = sliding_window_pkpd.run_sliding_window_pkpd(
            deriv,
            out_dir,
            window_s=30.0,
            step_s=30.0,
            detrend_method=method,
            minimum_n_for_test=3,
        )
        ok, issues = validate_custom_analysis.validate_custom_analysis_dir(out_dir, deriv)
        assert ok is True, f"PK/PD method={method} failed validator: {issues}"
        if method in {"auto", "vehicle_cohort_curve"}:
            assert res["detrend_method_applied"] == "vehicle_cohort_curve"
            kin = pd.read_parquet(out_dir / "subject_pkpd_kinetics.parquet")
            drug_kin = kin.loc[kin["group"] == "Drug"]
            # Vehicle-adjusted steady-state drug effect is log2(4/8) = -1.0 and washout returns to ~100% of Vehicle!
            assert float(drug_kin["steady_state_effect_log2fc"].median()) == pytest.approx(-1.0, abs=0.12)
            assert float(drug_kin["washout_recovery_fraction"].median()) == pytest.approx(1.0, abs=0.15)


# --------------------------------------------------------------------------- #
# 7. v2.0.3 Finding #1: Stage-Anchored Vehicle Alignment Across Unequal
#    Baseline Lengths, Unequal Drug Durations, and Recording Artifact Gaps
# --------------------------------------------------------------------------- #
def test_pkpd_vehicle_alignment_across_unequal_baselines_drug_durations_and_gaps(tmp_path: Path) -> None:
    coords = [("u1", 10.0, 10.0), ("u2", 80.0, 20.0)]

    # Scenario A (EXACT review counterexample):
    # Vehicle: 90s baseline, 120s drug, 90s washout (10 -> 8 -> 6.5 Hz)
    # Drug:   120s baseline, 120s drug, 90s washout (IDENTICAL 10 -> 8 -> 6.5 Hz!)
    deriv_a = tmp_path / "unequal_baseline"
    (deriv_a / "metadata").mkdir(parents=True)
    rec_rows, ev_rows = [], []
    for rid, arm, b_len in [
        ("v1", "Vehicle", 90.0),
        ("v2", "Vehicle", 90.0),
        ("v3", "Vehicle", 90.0),
        ("d1", "Drug", 120.0),
        ("d2", "Drug", 120.0),
        ("d3", "Drug", 120.0),
    ]:
        d_end = b_len + 120.0
        w_end = d_end + 90.0
        rec_rows.append(
            {
                "recording_id": rid,
                "recording_path": f"/arch/{rid}.h5",
                "experimental_unit_id": rid,
                "subject_id": rid,
                "group": arm,
                "treatment_arm": arm,
            }
        )
        ev_rows.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": b_len},
                {"recording_id": rid, "event_id": "e2", "phase": "drug", "condition": arm, "role": "drug", "start_s": b_len, "stop_s": d_end},
                {"recording_id": rid, "event_id": "e3", "phase": "washout", "condition": "ACSF", "role": "washout", "start_s": d_end, "stop_s": w_end},
            ]
        )
        sp = np.concatenate(
            [
                _deterministic_spikes(0.0, b_len, 10.0),
                _deterministic_spikes(b_len, d_end, 8.0),
                _deterministic_spikes(d_end, w_end, 6.5),
            ]
        )
        _write_curated_recording(deriv_a, rid, coords, {"u1": sp, "u2": sp}, duration_s=w_end)
    pd.DataFrame(rec_rows).to_csv(deriv_a / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv_a / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_a, sorter="kilosort4")

    out_a = tmp_path / "out_unequal_baseline"
    res_a = sliding_window_pkpd.run_sliding_window_pkpd(
        deriv_a, out_a, window_s=30.0, step_s=30.0, detrend_method="auto", minimum_n_for_test=3
    )
    ok_a, issues_a = validate_custom_analysis.validate_custom_analysis_dir(out_a, deriv_a)
    assert ok_a is True, f"Validator failed on Scenario A: {issues_a}"
    assert res_a["unmatched_aligned_bins"] == ["baseline:-004"]

    tc_a = pd.read_parquet(out_a / "unit_sliding_pkpd_timecourse.parquet")
    drug_tc_a = tc_a.loc[tc_a["recording_id"].isin({"d1", "d2", "d3"})]
    # ALL drug and washout bins MUST match 1-to-1 with exact 0.0 difference (zero cross-stage leakage!)
    post_a = drug_tc_a.loc[drug_tc_a["pkpd_epoch"].isin({"drug", "washout"})]
    assert (post_a["vehicle_match_status"] == "matched").all()
    np.testing.assert_allclose(post_a["firing_rate_hz_vehicle_adjusted_log2fc"].to_numpy(float), 0.0, atol=1e-6)
    # Drug's 3 matched baseline bins (-003..-001) also have exact 0.0 difference; earliest extra bin (-004) is explicitly unmatched!
    base_matched_a = drug_tc_a.loc[drug_tc_a["bin_rank"].isin({"baseline:-003", "baseline:-002", "baseline:-001"})]
    assert (base_matched_a["vehicle_match_status"] == "matched").all()
    np.testing.assert_allclose(base_matched_a["firing_rate_hz_vehicle_adjusted_log2fc"].to_numpy(float), 0.0, atol=1e-6)
    base_extra_a = drug_tc_a.loc[drug_tc_a["bin_rank"] == "baseline:-004"]
    assert not base_extra_a.empty
    assert (base_extra_a["vehicle_match_status"] == "unmatched_no_vehicle_window_in_stage").all()
    assert base_extra_a["firing_rate_hz_vehicle_adjusted_log2fc"].isna().all()

    # Scenario B: Unequal drug durations (Vehicle drug=90s vs Drug drug=120s), both followed by 90s washout!
    deriv_b = tmp_path / "unequal_drug_dur"
    (deriv_b / "metadata").mkdir(parents=True)
    rec_rows_b, ev_rows_b = [], []
    for rid, arm, d_len in [
        ("v1", "Vehicle", 90.0),
        ("v2", "Vehicle", 90.0),
        ("v3", "Vehicle", 90.0),
        ("d1", "Drug", 120.0),
        ("d2", "Drug", 120.0),
        ("d3", "Drug", 120.0),
    ]:
        d_end = 90.0 + d_len
        w_end = d_end + 90.0
        rec_rows_b.append(
            {
                "recording_id": rid,
                "recording_path": f"/arch/{rid}.h5",
                "experimental_unit_id": rid,
                "subject_id": rid,
                "group": arm,
                "treatment_arm": arm,
            }
        )
        ev_rows_b.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 90.0},
                {"recording_id": rid, "event_id": "e2", "phase": "drug", "condition": arm, "role": "drug", "start_s": 90.0, "stop_s": d_end},
                {"recording_id": rid, "event_id": "e3", "phase": "washout", "condition": "ACSF", "role": "washout", "start_s": d_end, "stop_s": w_end},
            ]
        )
        sp = np.concatenate(
            [
                _deterministic_spikes(0.0, 90.0, 10.0),
                _deterministic_spikes(90.0, d_end, 8.0),
                _deterministic_spikes(d_end, w_end, 6.5),
            ]
        )
        _write_curated_recording(deriv_b, rid, coords, {"u1": sp, "u2": sp}, duration_s=w_end)
    pd.DataFrame(rec_rows_b).to_csv(deriv_b / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows_b).to_csv(deriv_b / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_b, sorter="kilosort4")

    out_b = tmp_path / "out_unequal_drug"
    res_b = sliding_window_pkpd.run_sliding_window_pkpd(
        deriv_b, out_b, window_s=30.0, step_s=30.0, detrend_method="auto", minimum_n_for_test=3
    )
    ok_b, issues_b = validate_custom_analysis.validate_custom_analysis_dir(out_b, deriv_b)
    assert ok_b is True, f"Validator failed on Scenario B: {issues_b}"
    assert res_b["unmatched_aligned_bins"] == ["drug:+003"]
    tc_b = pd.read_parquet(out_b / "unit_sliding_pkpd_timecourse.parquet")
    drug_tc_b = tc_b.loc[tc_b["recording_id"].isin({"d1", "d2", "d3"})]
    # Extra 4th drug bin MUST be explicitly unmatched (NOT paired with Vehicle washout!)
    extra_d_b = drug_tc_b.loc[drug_tc_b["bin_rank"] == "drug:+003"]
    assert (extra_d_b["vehicle_match_status"] == "unmatched_no_vehicle_window_in_stage").all()
    assert extra_d_b["firing_rate_hz_vehicle_adjusted_log2fc"].isna().all()
    # All 3 washout bins STILL align 1-to-1 with exact 0.0 difference!
    wash_b = drug_tc_b.loc[drug_tc_b["pkpd_epoch"] == "washout"]
    assert (wash_b["vehicle_match_status"] == "matched").all()
    np.testing.assert_allclose(wash_b["firing_rate_hz_vehicle_adjusted_log2fc"].to_numpy(float), 0.0, atol=1e-6)

    # Scenario C: Recording artifact gap inside drug on Vehicle (drops drug:+001 [120, 150)s)
    # Non-constant identical trajectory across drug bins: 8 -> 6 -> 4 -> 2 Hz!
    deriv_c = tmp_path / "gap_in_vehicle"
    (deriv_c / "metadata").mkdir(parents=True)
    rec_rows_c, ev_rows_c = [], []
    for rid, arm, has_gap in [
        ("v1", "Vehicle", True),
        ("v2", "Vehicle", True),
        ("v3", "Vehicle", True),
        ("d1", "Drug", False),
        ("d2", "Drug", False),
        ("d3", "Drug", False),
    ]:
        rec_rows_c.append(
            {
                "recording_id": rid,
                "recording_path": f"/arch/{rid}.h5",
                "experimental_unit_id": rid,
                "subject_id": rid,
                "group": arm,
                "treatment_arm": arm,
            }
        )
        ev_rows_c.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 90.0},
                {"recording_id": rid, "event_id": "e2", "phase": "drug", "condition": arm, "role": "drug", "start_s": 90.0, "stop_s": 210.0},
                {"recording_id": rid, "event_id": "e3", "phase": "washout", "condition": "ACSF", "role": "washout", "start_s": 210.0, "stop_s": 300.0},
            ]
        )
        sp = np.concatenate(
            [
                _deterministic_spikes(0.0, 90.0, 10.0),
                _deterministic_spikes(90.0, 120.0, 8.0),
                _deterministic_spikes(120.0, 150.0, 6.0),
                _deterministic_spikes(150.0, 180.0, 4.0),
                _deterministic_spikes(180.0, 210.0, 2.0),
                _deterministic_spikes(210.0, 300.0, 6.5),
            ]
        )
        bad_rows = (
            [{"recording_id": rid, "channel_id": None, "start_s": 120.0, "stop_s": 150.0, "reason": "saturation", "source": "voltage_scan"}]
            if has_gap
            else None
        )
        _write_curated_recording(deriv_c, rid, coords, {"u1": sp, "u2": sp}, duration_s=300.0, bad_intervals_rows=bad_rows)
    pd.DataFrame(rec_rows_c).to_csv(deriv_c / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows_c).to_csv(deriv_c / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_c, sorter="kilosort4")

    out_c = tmp_path / "out_gap_in_vehicle"
    res_c = sliding_window_pkpd.run_sliding_window_pkpd(
        deriv_c, out_c, window_s=30.0, step_s=30.0, detrend_method="auto", minimum_n_for_test=3
    )
    ok_c, issues_c = validate_custom_analysis.validate_custom_analysis_dir(out_c, deriv_c)
    assert ok_c is True, f"Validator failed on Scenario C: {issues_c}"
    assert res_c["unmatched_aligned_bins"] == ["drug:+001"]
    tc_c = pd.read_parquet(out_c / "unit_sliding_pkpd_timecourse.parquet")
    drug_tc_c = tc_c.loc[tc_c["recording_id"].isin({"d1", "d2", "d3"})]
    # Gap at drug:+001 MUST NOT shift drug:+002 (4 Hz) or drug:+003 (2 Hz)!
    kept_d_c = drug_tc_c.loc[drug_tc_c["bin_rank"].isin({"drug:+000", "drug:+002", "drug:+003"})]
    assert (kept_d_c["vehicle_match_status"] == "matched").all()
    np.testing.assert_allclose(kept_d_c["firing_rate_hz_vehicle_adjusted_log2fc"].to_numpy(float), 0.0, atol=1e-6)
    gapped_d_c = drug_tc_c.loc[drug_tc_c["bin_rank"] == "drug:+001"]
    assert (gapped_d_c["vehicle_match_status"] == "unmatched_no_vehicle_window_in_stage").all()
    assert gapped_d_c["firing_rate_hz_vehicle_adjusted_log2fc"].isna().all()


# --------------------------------------------------------------------------- #
# 8. v2.0.4 P2 Fix: Backward-Anchored Baseline Grid for Non-Multiple Lengths
#    (90 / 100 / 105 / 120 s with 30 s Step), Non-Constant Baseline Trajectory,
#    and Exit Validator Detection of Duplicate Stage Window Bins
# --------------------------------------------------------------------------- #
def test_pkpd_fractional_baselines_90_100_105_120s_nonconstant_trajectory_and_dup_bin_validator(
    tmp_path: Path,
) -> None:
    coords = [("u1", 10.0, 10.0), ("u2", 80.0, 20.0)]

    def _nonconstant_spikes(b_len: float) -> np.ndarray:
        """Non-constant baseline anchored to drug onset:
        [-90,-60)=12 Hz, [-60,-30)=10 Hz, [-30,0)=8 Hz (mean=10 Hz); any earlier prefix [0, b_len-90)
        also fires at 10 Hz so both Vehicle (90s) and Drug (90/100/105/120s) share mean=10 Hz AND
        identical non-constant trajectory across [-90, 0), drug (8 Hz), and washout (6.5 Hz)."""
        parts: list[np.ndarray] = []
        prefix_len = b_len - 90.0
        if prefix_len > 1e-6:
            parts.append(_deterministic_spikes(0.0, prefix_len, 10.0))
        parts.extend(
            [
                _deterministic_spikes(prefix_len, prefix_len + 30.0, 12.0),
                _deterministic_spikes(prefix_len + 30.0, prefix_len + 60.0, 10.0),
                _deterministic_spikes(prefix_len + 60.0, b_len, 8.0),
                _deterministic_spikes(b_len, b_len + 120.0, 8.0),
                _deterministic_spikes(b_len + 120.0, b_len + 210.0, 6.5),
            ]
        )
        return np.concatenate(parts)

    expected_cases = [
        (90.0, 3, [-75.0, -45.0, -15.0], None, None),
        (100.0, 4, [-95.0, -75.0, -45.0, -15.0], "baseline:partial[-100.00,-90.00]s", "unmatched_source_nan"),
        (105.0, 4, [-97.5, -75.0, -45.0, -15.0], "baseline:partial[-105.00,-90.00]s", "unmatched_no_vehicle_window_in_stage"),
        (120.0, 4, [-105.0, -75.0, -45.0, -15.0], "baseline:-004", "unmatched_no_vehicle_window_in_stage"),
    ]
    out_105_dir: Path | None = None
    deriv_105_dir: Path | None = None

    for b_drug, exp_n_base, exp_centers, extra_bin_rank, extra_status in expected_cases:
        deriv = tmp_path / f"frac_base_{int(b_drug)}"
        (deriv / "metadata").mkdir(parents=True)
        rec_rows, ev_rows = [], []
        for rid, arm, b_len in [
            ("v1", "Vehicle", 90.0),
            ("v2", "Vehicle", 90.0),
            ("v3", "Vehicle", 90.0),
            ("d1", "Drug", b_drug),
            ("d2", "Drug", b_drug),
            ("d3", "Drug", b_drug),
        ]:
            d_end = b_len + 120.0
            w_end = d_end + 90.0
            rec_rows.append(
                {
                    "recording_id": rid,
                    "recording_path": f"/arch/{rid}.h5",
                    "experimental_unit_id": rid,
                    "subject_id": rid,
                    "group": arm,
                    "treatment_arm": arm,
                }
            )
            ev_rows.extend(
                [
                    {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": b_len},
                    {"recording_id": rid, "event_id": "e2", "phase": "drug", "condition": arm, "role": "drug", "start_s": b_len, "stop_s": d_end},
                    {"recording_id": rid, "event_id": "e3", "phase": "washout", "condition": "ACSF", "role": "washout", "start_s": d_end, "stop_s": w_end},
                ]
            )
            sp = _nonconstant_spikes(b_len)
            _write_curated_recording(deriv, rid, coords, {"u1": sp, "u2": sp}, duration_s=w_end)
        pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
        pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
        freeze_canonical_bundle(deriv, sorter="kilosort4")

        out_dir = tmp_path / f"out_frac_{int(b_drug)}"
        sliding_window_pkpd.run_sliding_window_pkpd(
            deriv, out_dir, window_s=30.0, step_s=30.0, detrend_method="auto", minimum_n_for_test=3
        )
        ok, issues = validate_custom_analysis.validate_custom_analysis_dir(out_dir, deriv)
        assert ok is True, f"Validator failed on {b_drug}s baseline: {issues}"

        # Subject-level timecourse must keep ALL `exp_n_base` baseline rows per Drug subject (NEVER merged!)
        subj_tc = pd.read_parquet(out_dir / "subject_sliding_pkpd_timecourse.parquet")
        d1_base = subj_tc.loc[(subj_tc["inference_unit_id"] == "d1") & (subj_tc["pkpd_epoch"] == "baseline")].sort_values(
            "time_from_drug_onset_s"
        )
        assert len(d1_base) == exp_n_base, f"Expected {exp_n_base} baseline rows for {b_drug}s, got {len(d1_base)}"
        assert not d1_base["bin_rank"].duplicated().any()
        np.testing.assert_allclose(d1_base["time_from_drug_onset_s"].to_numpy(float), exp_centers, atol=1e-6)

        # Unit-level timecourse: ALL matched full baseline bins (-003=12Hz, -002=10Hz, -001=8Hz) AND all drug/washout
        # bins align 1-to-1 with Vehicle and yield exact 0.0 vehicle-adjusted log2FC!
        unit_tc = pd.read_parquet(out_dir / "unit_sliding_pkpd_timecourse.parquet")
        drug_u = unit_tc.loc[unit_tc["recording_id"].isin({"d1", "d2", "d3"})]
        full_base_matched = drug_u.loc[drug_u["bin_rank"].isin({"baseline:-003", "baseline:-002", "baseline:-001"})]
        assert len(full_base_matched) == 3 * 2 * 3
        assert (full_base_matched["vehicle_match_status"] == "matched").all()
        np.testing.assert_allclose(
            full_base_matched["firing_rate_hz_vehicle_adjusted_log2fc"].to_numpy(float), 0.0, atol=1e-6
        )
        post_u = drug_u.loc[drug_u["pkpd_epoch"].isin({"drug", "washout"})]
        assert (post_u["vehicle_match_status"] == "matched").all()
        np.testing.assert_allclose(
            post_u["firing_rate_hz_vehicle_adjusted_log2fc"].to_numpy(float), 0.0, atol=1e-6
        )
        if extra_bin_rank is not None:
            extra_rows = drug_u.loc[drug_u["bin_rank"] == extra_bin_rank]
            assert len(extra_rows) == 3 * 2
            assert (extra_rows["vehicle_match_status"] == extra_status).all()
            assert extra_rows["firing_rate_hz_vehicle_adjusted_log2fc"].isna().all()

        if b_drug == 105.0:
            out_105_dir = out_dir
            deriv_105_dir = deriv

    # Negative control: inject duplicate `bin_rank` (-3, -3, -1, -1) into `unit_sliding_pkpd_timecourse` ->
    # exit validator MUST reject with `DUPLICATE_STAGE_WINDOW_BIN`!
    assert out_105_dir is not None and deriv_105_dir is not None
    corrupt_dir = tmp_path / "corrupt_dup_bin_105"
    shutil.copytree(out_105_dir, corrupt_dir)
    tc_bad = pd.read_parquet(corrupt_dir / "unit_sliding_pkpd_timecourse.parquet")
    tc_bad.loc[
        (tc_bad["recording_id"] == "d1") & (tc_bad["bin_rank"] == "baseline:partial[-105.00,-90.00]s"),
        "bin_rank",
    ] = "baseline:-003"
    tc_bad.loc[
        (tc_bad["recording_id"] == "d1") & (tc_bad["bin_rank"] == "baseline:-002"),
        "bin_rank",
    ] = "baseline:-001"
    tc_bad.to_parquet(corrupt_dir / "unit_sliding_pkpd_timecourse.parquet", index=False)
    tc_bad.to_csv(corrupt_dir / "unit_sliding_pkpd_timecourse.csv", index=False)

    ok_dup, issues_dup = validate_custom_analysis.validate_custom_analysis_dir(corrupt_dir, deriv_105_dir)
    assert not ok_dup
    dup_issues = [i for i in issues_dup if i["code"] == "DUPLICATE_STAGE_WINDOW_BIN"]
    assert dup_issues, f"Expected DUPLICATE_STAGE_WINDOW_BIN, got {issues_dup}"
    assert "d1" in dup_issues[0]["message"]


# --------------------------------------------------------------------------- #
# 9. v2.0.4 Full Audit Remediation: Validator Negative & Positive Controls
# --------------------------------------------------------------------------- #
def test_validator_v204_negative_and_positive_controls(tmp_path: Path) -> None:
    deriv = tmp_path / "deriv_val"
    (deriv / "metadata").mkdir(parents=True)
    coords = [("u1", 10.0, 10.0), ("u2", 80.0, 20.0), ("u_silent", 400.0, 300.0)]
    rec_rows, ev_rows = [], []
    pulses_by_rec: dict[str, pd.DataFrame] = {}

    for rid in ("r01", "r02", "r03"):
        rec_rows.append(
            {
                "recording_id": rid,
                "recording_path": f"/arch/{rid}.h5",
                "experimental_unit_id": rid,
                "subject_id": rid,
                "group": "WT",
            }
        )
        ev_rows.extend(
            [
                {"recording_id": rid, "event_id": "e_base", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 30.0},
                {"recording_id": rid, "event_id": "e_stim", "phase": "stim", "condition": "Stim", "role": "drug", "start_s": 30.0, "stop_s": 60.0},
                {"recording_id": rid, "event_id": "e_kcl", "phase": "high_k", "condition": "KCl", "role": "viability_positive_control", "start_s": 60.0, "stop_s": 120.0},
            ]
        )
        p_times = np.arange(31.0, 59.0, 2.0)
        pulses_by_rec[rid] = pd.DataFrame(
            [
                {"recording_id": rid, "pulse_time_s": float(t), "blank_before_ms": 0.2, "blank_after_ms": 1.5}
                for t in p_times
            ]
        )
        sp_u1 = np.sort(
            np.concatenate(
                [
                    _deterministic_spikes(0.0, 30.0, 2.0),
                    p_times + 0.006,
                    _deterministic_spikes(60.0, 70.0, 15.0),
                ]
            )
        )
        sp_u2 = np.sort(
            np.concatenate(
                [
                    _deterministic_spikes(0.0, 30.0, 2.0),
                    _deterministic_spikes(30.0, 60.0, 2.0),
                    _deterministic_spikes(60.0, 70.0, 12.0),
                ]
            )
        )
        _write_curated_recording(
            deriv,
            rid,
            coords,
            {"u1": sp_u1, "u2": sp_u2, "u_silent": np.empty(0, dtype=float)},
            duration_s=120.0,
        )
    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    # Positive control: EvokedResponseExtractor + ChallengeKineticsExtractor + non-graph `source` column
    bundle = load_canonical_bundle(deriv, verify_hashes=True)
    valid_out = tmp_path / "valid_evoked_and_challenge"
    valid_out.mkdir(parents=True)
    psth_parts, emet_parts, esum_parts = [], [], []
    ctc_parts, ckin_parts, csum_parts = [], [], []
    rate_parts = []
    subj_rows = []
    for rid in bundle.recording_ids:
        trains = bundle.unit_spike_trains(rid)
        rec_ev = bundle.events.loc[bundle.events["recording_id"] == rid].copy()
        clk = ExposureClock(rid, 120.0, pulses=pulses_by_rec[rid])
        meas = clk.measure_spike_trains(trains, rec_ev)
        meas["source"] = "sorted_sua"  # non-graph provenance column
        rate_parts.append(meas)

        ev_ext = EvokedResponseExtractor(rid, 120.0)
        psth_df, emet_df, esum_df = ev_ext.extract(trains, pulses_by_rec[rid], rec_ev)
        psth_parts.append(psth_df)
        emet_parts.append(emet_df)
        esum_parts.append(esum_df)

        ch_ext = ChallengeKineticsExtractor(clk, bin_s=10.0)
        ctc_df, ckin_df, csum_df = ch_ext.extract(trains, rec_ev)
        ctc_parts.append(ctc_df)
        ckin_parts.append(ckin_df)
        csum_parts.append(csum_df)

        for ph in ("baseline", "stim", "high_k"):
            subj_rows.append(
                {
                    "inference_unit_id": rid,
                    "inference_unit_type": "subject_id",
                    "group": "WT",
                    "analysis_label": ph,
                    "firing_rate_hz": 2.0,
                    "source": "canonical_bundle",
                }
            )

    pd.concat(rate_parts, ignore_index=True).to_parquet(valid_out / "unit_event_rates.parquet", index=False)
    pd.concat(psth_parts, ignore_index=True).to_parquet(valid_out / "evoked_psth.parquet", index=False)
    pd.concat(emet_parts, ignore_index=True).to_parquet(valid_out / "evoked_unit_metrics.parquet", index=False)
    pd.concat(esum_parts, ignore_index=True).to_parquet(valid_out / "evoked_phase_summary.parquet", index=False)
    pd.concat(ctc_parts, ignore_index=True).to_parquet(valid_out / "challenge_timecourse.parquet", index=False)
    pd.concat(ckin_parts, ignore_index=True).to_parquet(valid_out / "challenge_unit_kinetics.parquet", index=False)
    pd.concat(csum_parts, ignore_index=True).to_parquet(valid_out / "challenge_rec_summary.parquet", index=False)
    pd.DataFrame(subj_rows).to_parquet(valid_out / "subject_summary.parquet", index=False)
    write_run_manifest(
        valid_out / "run_manifest.json",
        command="playbook:evoked-challenge-test",
        inputs=[bundle_lock_path(deriv)],
        config={"minimum_n_for_test": 6},
        extra={"expected_analysis_labels": ["baseline", "high_k", "stim"]},
    )
    ok_pos, issues_pos = validate_custom_analysis.validate_custom_analysis_dir(valid_out, deriv)
    assert ok_pos is True and issues_pos == [], f"Valid evoked/challenge outputs failed validator: {issues_pos}"

    # Negative Control 1: 1-row summary inferential table with n_pairs=120 > n_subjects=3 (no unit_id column!)
    bad_summary_pseudo = tmp_path / "bad_summary_pseudo"
    shutil.copytree(valid_out, bad_summary_pseudo)
    pd.DataFrame([{"endpoint": "firing_rate_hz", "n_pairs": 120, "p_value": 1e-6}]).to_parquet(
        bad_summary_pseudo / "summary_stats.parquet", index=False
    )
    ok_1, issues_1 = validate_custom_analysis.validate_custom_analysis_dir(bad_summary_pseudo, deriv)
    assert not ok_1 and any(i["code"] == "PSEUDOREPLICATION_VIOLATION" for i in issues_1)

    # Negative Control 2: regex alias `pval` with unit_id AND underpowered finite `p_primary` (n_obs=3 < 6)
    bad_alias = tmp_path / "bad_alias"
    shutil.copytree(valid_out, bad_alias)
    pd.DataFrame([{"recording_id": "r01", "unit_id": "u1", "pval": 0.002}]).to_parquet(
        bad_alias / "alias_unit_p.parquet", index=False
    )
    pd.DataFrame([{"endpoint": "firing_rate_hz", "n_obs": 3, "p_primary": 0.03}]).to_parquet(
        bad_alias / "underpowered_stats.parquet", index=False
    )
    ok_2, issues_2 = validate_custom_analysis.validate_custom_analysis_dir(bad_alias, deriv)
    codes_2 = {i["code"] for i in issues_2}
    assert not ok_2 and {"PSEUDOREPLICATION_VIOLATION", "UNDERPOWERED_PVALUE_REPORTED"} <= codes_2

    # Negative Control 3: corrupt table hidden inside a subdirectory (`subtables/bad_stats.parquet`)
    bad_subdir = tmp_path / "bad_subdir"
    shutil.copytree(valid_out, bad_subdir)
    (bad_subdir / "subtables").mkdir()
    pd.DataFrame([{"endpoint": "firing_rate_hz", "n_subjects": 50, "fdr": 0.01}]).to_parquet(
        bad_subdir / "subtables" / "bad_stats.parquet", index=False
    )
    ok_3, issues_3 = validate_custom_analysis.validate_custom_analysis_dir(bad_subdir, deriv)
    assert not ok_3 and any(i["code"] == "PSEUDOREPLICATION_VIOLATION" for i in issues_3)

    # Negative Control 4: bare `source` column no longer bypasses MISSING_PROTOCOL_RECORDINGS
    bad_source_bypass = tmp_path / "bad_source_bypass"
    shutil.copytree(valid_out, bad_source_bypass)
    rates_src = pd.read_parquet(bad_source_bypass / "unit_event_rates.parquet")
    rates_src.loc[rates_src["recording_id"] != "r03"].to_parquet(
        bad_source_bypass / "unit_event_rates.parquet", index=False
    )
    ok_4, issues_4 = validate_custom_analysis.validate_custom_analysis_dir(bad_source_bypass, deriv)
    assert not ok_4 and any(i["code"] == "MISSING_PROTOCOL_RECORDINGS" for i in issues_4)

    # Negative Control 5: firing-rate arithmetic mismatch (`firing_rate_hz != n_spikes / valid_duration_s`)
    bad_arith = tmp_path / "bad_arith"
    shutil.copytree(valid_out, bad_arith)
    rates_bad = pd.read_parquet(bad_arith / "unit_event_rates.parquet")
    rates_bad.loc[0, "firing_rate_hz"] = 999.0
    rates_bad.to_parquet(bad_arith / "unit_event_rates.parquet", index=False)
    ok_5, issues_5 = validate_custom_analysis.validate_custom_analysis_dir(bad_arith, deriv)
    assert not ok_5 and any(i["code"] == "FIRING_RATE_ARITHMETIC_MISMATCH" for i in issues_5)


# --------------------------------------------------------------------------- #
# 10. v2.0.4 Full Audit Remediation: Playbooks 1, 2, 3 Hardening
# --------------------------------------------------------------------------- #
def test_playbooks_v204_audit_remediations(tmp_path: Path) -> None:
    # Playbook 2 unit checks: anchored mono-exponential tau fit recovers known tau and rejects noise
    t_grid = np.arange(5.0, 180.0, 10.0)
    y_clean = -1.5 * (1.0 - np.exp(-t_grid / 35.0))
    tau_est = sliding_window_pkpd._fit_mono_exponential_tau(t_grid, y_clean)
    assert tau_est == pytest.approx(35.0, abs=2.0)

    rng = np.random.default_rng(77)
    tau_noise = sliding_window_pkpd._fit_mono_exponential_tau(t_grid, rng.normal(0.0, 0.02, size=len(t_grid)))
    assert np.isnan(tau_noise)

    # Playbook 3 unit check: exponential decay constant `lambda_decay_um` recovery
    d_grid = np.array([40.0, 100.0, 200.0, 350.0, 500.0, 800.0])
    c_grid = 0.8 * np.exp(-d_grid / 300.0)
    lam_est = spatial_distance_coupling._estimate_exponential_decay_lambda_um(d_grid, c_grid)
    assert lam_est == pytest.approx(300.0, abs=15.0)

    # Playbook 1: honest NaN mean_sttc (no mean_sttc_filled) + transient 10s High-K+ viability pass
    deriv_p1 = tmp_path / "deriv_p1_viab"
    (deriv_p1 / "metadata").mkdir(parents=True)
    rec_rows_1, ev_rows_1 = [], []
    coords_1 = [("u1", 10.0, 10.0), ("u2", 60.0, 10.0)]
    for grp, arm, prefix in (("Sham", "Vehicle", "sh"), ("SNI", "Vehicle", "sv"), ("SNI", "ToxicSilencer", "st")):
        for idx in range(1, 4):
            rid = f"{prefix}_{idx}"
            rec_rows_1.append(
                {
                    "recording_id": rid,
                    "recording_path": f"/arch/{rid}.h5",
                    "experimental_unit_id": rid,
                    "subject_id": rid,
                    "group": grp,
                    "treatment_arm": arm,
                }
            )
            ev_rows_1.extend(
                [
                    {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                    {"recording_id": rid, "event_id": "e2", "phase": "drug_post", "condition": arm, "role": "drug", "start_s": 60.0, "stop_s": 120.0},
                    {"recording_id": rid, "event_id": "e3", "phase": "high_k", "condition": "KCl", "role": "viability_positive_control", "start_s": 120.0, "stop_s": 240.0},
                ]
            )
            b_hz = 2.0 if grp == "Sham" else 8.0
            p_hz = 0.0 if arm == "ToxicSilencer" else b_hz
            # Transient 10s High-K+ burst [120, 130) followed by 110s depolarization block [130, 240)
            kcl_burst = _deterministic_spikes(120.0, 130.0, 15.0)
            tr = {
                "u1": np.concatenate([_deterministic_spikes(0, 60, b_hz), _deterministic_spikes(60, 120, p_hz), kcl_burst]),
                "u2": np.concatenate([_deterministic_spikes(0, 60, b_hz), _deterministic_spikes(60, 120, p_hz), kcl_burst]),
            }
            _write_curated_recording(deriv_p1, rid, coords_1, tr, duration_s=240.0)
    pd.DataFrame(rec_rows_1).to_csv(deriv_p1 / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows_1).to_csv(deriv_p1 / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_p1, sorter="kilosort4")

    out_p1 = tmp_path / "out_p1"
    sni_ketamine_rescue_screen.run_sni_ketamine_rescue_screen(deriv_p1, out_p1, minimum_n_for_test=3)
    subj_p1 = pd.read_parquet(out_p1 / "subject_stage_features.parquet")
    assert "mean_sttc_filled" not in subj_p1.columns
    tox_post = subj_p1.loc[
        (subj_p1["treatment_arm"] == "ToxicSilencer") & (subj_p1["analysis_label"] == "post_treatment")
    ]
    assert tox_post["mean_sttc"].isna().all()
    viab_p1 = pd.read_parquet(out_p1 / "terminal_viability_audit.parquet")
    assert (viab_p1["viability_status"] == "VIABLE_COUPLED").all()
    assert (viab_p1["viability_measurement_mode"] == "sliding_10s_peak").all()

    # Playbook 2: multi-dose guard (`--drug-phase`) + per-group factorial `vehicle_cohort_curve`
    deriv_p2 = tmp_path / "deriv_p2_fact"
    (deriv_p2 / "metadata").mkdir(parents=True)
    rec_rows_2, ev_rows_2 = [], []
    # Sham Vehicle decays 10 -> 8 Hz; SNI Vehicle decays 10 -> 4 Hz; each group's Drug matches its OWN group's Vehicle!
    for grp, veh_post_hz in (("Sham", 8.0), ("SNI", 4.0)):
        for arm in ("Vehicle", "Drug"):
            for idx in range(1, 3):
                rid = f"{grp}_{arm}_{idx}"
                rec_rows_2.append(
                    {
                        "recording_id": rid,
                        "recording_path": f"/arch/{rid}.h5",
                        "experimental_unit_id": rid,
                        "subject_id": rid,
                        "group": grp,
                        "treatment_arm": arm,
                    }
                )
                ev_rows_2.extend(
                    [
                        {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                        {"recording_id": rid, "event_id": "e2", "phase": "dose_low", "condition": arm, "role": "drug", "start_s": 60.0, "stop_s": 120.0},
                        {"recording_id": rid, "event_id": "e3", "phase": "dose_high", "condition": arm, "role": "drug", "start_s": 120.0, "stop_s": 180.0},
                    ]
                )
                sp = np.concatenate(
                    [
                        _deterministic_spikes(0, 60, 10.0),
                        _deterministic_spikes(60, 120, veh_post_hz),
                        _deterministic_spikes(120, 180, veh_post_hz),
                    ]
                )
                _write_curated_recording(deriv_p2, rid, coords_1, {"u1": sp, "u2": sp}, duration_s=180.0)
    pd.DataFrame(rec_rows_2).to_csv(deriv_p2 / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows_2).to_csv(deriv_p2 / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_p2, sorter="kilosort4")

    # Multi-dose without `--drug-phase` MUST raise ValueError
    with pytest.raises(ValueError, match="multiple distinct drug phases"):
        sliding_window_pkpd.run_sliding_window_pkpd(deriv_p2, tmp_path / "out_p2_fail", window_s=30.0)

    # With `drug_phase="dose_low"` and `detrend_method="vehicle_cohort_curve"`, BOTH Sham:Drug and SNI:Drug yield 0.0 adjusted shift!
    out_p2 = tmp_path / "out_p2_ok"
    sliding_window_pkpd.run_sliding_window_pkpd(
        deriv_p2, out_p2, window_s=30.0, step_s=30.0, detrend_method="vehicle_cohort_curve", drug_phase="dose_low", minimum_n_for_test=3
    )
    tc_p2 = pd.read_parquet(out_p2 / "unit_sliding_pkpd_timecourse.parquet")
    drug_rows_p2 = tc_p2.loc[tc_p2["pkpd_epoch"] == "drug"]
    np.testing.assert_allclose(
        drug_rows_p2["firing_rate_hz_vehicle_adjusted_log2fc"].to_numpy(float), 0.0, atol=1e-6
    )

    # Playbook 3: `main_channel_x_um`/`y_um` fallback & `min_pair_distance_um=15.0` exclusion
    deriv_p3 = tmp_path / "deriv_p3_geom"
    (deriv_p3 / "metadata").mkdir(parents=True)
    rid = "sp_geom"
    layout = ProjectLayout(deriv_p3, rid, "kilosort4")
    for folder in (layout.qc, layout.artifacts, layout.sua, layout.features, layout.lfp):
        folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"channel_id": "0", "x_um": 0.0, "y_um": 0.0, "is_good": True}]).to_parquet(
        layout.artifacts / "channel_qc_effective.parquet", index=False
    )
    pd.DataFrame(columns=["recording_id", "channel_id", "start_s", "stop_s", "reason", "source"]).to_parquet(
        layout.artifacts / "bad_intervals.parquet", index=False
    )
    (layout.artifacts / "artifact_scan_summary.json").write_text(
        json.dumps({"n_bad_intervals": 0, "full_recording_scanned": True}) + "\n", encoding="utf-8"
    )
    sp_sync = _deterministic_spikes(0.0, 60.0, 4.0)
    # u_dup_a & u_dup_b are 5 um apart (< 15 um); u_short is 80 um away; u_long is 700 um away
    auto_m = pd.DataFrame(
        [
            {"recording_id": rid, "unit_id": "u_dup_a", "main_channel_x_um": 100.0, "main_channel_y_um": 100.0, "quality_tier": "SUA_strict", "total_duration_s": 60.0, "num_spikes": len(sp_sync)},
            {"recording_id": rid, "unit_id": "u_dup_b", "main_channel_x_um": 105.0, "main_channel_y_um": 100.0, "quality_tier": "SUA_strict", "total_duration_s": 60.0, "num_spikes": len(sp_sync)},
            {"recording_id": rid, "unit_id": "u_short", "main_channel_x_um": 180.0, "main_channel_y_um": 100.0, "quality_tier": "SUA_strict", "total_duration_s": 60.0, "num_spikes": len(sp_sync)},
            {"recording_id": rid, "unit_id": "u_long", "main_channel_x_um": 800.0, "main_channel_y_um": 100.0, "quality_tier": "SUA_strict", "total_duration_s": 60.0, "num_spikes": len(sp_sync)},
        ]
    )
    auto_p = layout.sua / AUTOMATIC_METRICS_NAME
    auto_m.to_parquet(auto_p, index=False)
    cur_m = auto_m.copy()
    cur_m[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(auto_p)
    cur_m.to_parquet(layout.sua / CURATED_METRICS_NAME, index=False)
    pd.concat(
        [pd.DataFrame({"recording_id": rid, "unit_id": u, "time_s": sp_sync}) for u in ("u_dup_a", "u_dup_b", "u_short", "u_long")],
        ignore_index=True,
    ).to_parquet(layout.features / "sorted_unit_spikes.parquet", index=False)
    pd.DataFrame(
        [{"recording_id": rid, "recording_path": "/arch/sp.h5", "experimental_unit_id": rid, "subject_id": rid, "group": "WT"}]
    ).to_csv(deriv_p3 / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(
        [{"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0}]
    ).to_csv(deriv_p3 / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_p3, sorter="kilosort4")

    out_p3 = tmp_path / "out_p3"
    spatial_distance_coupling.run_spatial_distance_coupling(deriv_p3, out_p3, min_pair_distance_um=15.0)
    edges_p3 = pd.read_parquet(out_p3 / "pairwise_distance_sttc_edges.parquet")
    dup_edge = edges_p3.loc[
        ((edges_p3["source"] == "u_dup_a") & (edges_p3["target"] == "u_dup_b"))
        | ((edges_p3["source"] == "u_dup_b") & (edges_p3["target"] == "u_dup_a"))
    ]
    assert len(dup_edge) == 1
    assert dup_edge.iloc[0]["distance_bin"] == "excluded_near_zero_distance"
    rec_sum_p3 = pd.read_parquet(out_p3 / "recording_spatial_coupling_summary.parquet")
    # 6 total pairs minus 1 near-zero pair = 5 estimable pairs
    assert int(rec_sum_p3.loc[0, "n_estimable_pairs"]) == 5
    assert "lambda_decay_um" in rec_sum_p3.columns
    assert "long_range_mean_distance_um" in rec_sum_p3.columns


# --------------------------------------------------------------------------- #
# 11. v2.0.4 Deep Re-Audit Fixes: Playbooks 1–3 & Exit Validator Hardening
# --------------------------------------------------------------------------- #
def test_v204_deep_reaudit_playbooks_and_validator_hardening(tmp_path: Path) -> None:
    # A) Playbook 3: deterministic 4,000-pair cap + unbiased nonlinear exponential decay with <=0 noise tail
    rng = np.random.default_rng(202607)
    d_large = rng.uniform(30.0, 1500.0, size=6000)
    v_large = 0.5 * np.exp(-d_large / 300.0) + rng.normal(0.0, 0.05, size=6000)
    s1 = spatial_distance_coupling._estimate_spatial_decay_slope_per_mm(d_large, v_large)
    s2 = spatial_distance_coupling._estimate_spatial_decay_slope_per_mm(d_large, v_large)
    assert np.isfinite(s1) and s1 == s2 and s1 < 0.0

    d_tail = np.array([40.0, 80.0, 140.0, 220.0, 320.0, 480.0, 750.0, 1000.0, 1300.0, 1600.0])
    c_tail = 0.65 * np.exp(-d_tail / 250.0)
    c_tail[-4:] = np.array([0.02, 0.0, -0.02, -0.01])  # zero/negative long-range noise must NOT be trimmed
    lam_tail = spatial_distance_coupling._estimate_exponential_decay_lambda_um(d_tail, c_tail)
    assert lam_tail == pytest.approx(250.0, abs=45.0)

    # Playbook 3: sequential coordinate fallback (u1 via x_um/y_um, u2 via main_channel_x_um/y_um)
    deriv_coord = tmp_path / "deriv_coord"
    (deriv_coord / "metadata").mkdir(parents=True)
    lay_c = ProjectLayout(deriv_coord, "rc1", "kilosort4")
    for folder in (lay_c.qc, lay_c.artifacts, lay_c.sua, lay_c.features):
        folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"channel_id": "0", "x_um": 0.0, "y_um": 0.0, "is_good": True}]).to_parquet(
        lay_c.artifacts / "channel_qc_effective.parquet", index=False
    )
    pd.DataFrame(columns=["recording_id", "channel_id", "start_s", "stop_s", "reason", "source"]).to_parquet(
        lay_c.artifacts / "bad_intervals.parquet", index=False
    )
    (lay_c.artifacts / "artifact_scan_summary.json").write_text('{"n_bad_intervals": 0, "full_recording_scanned": true}\n', encoding="utf-8")
    sp_c = _deterministic_spikes(0.0, 60.0, 3.0)
    auto_c = pd.DataFrame(
        [
            {"recording_id": "rc1", "unit_id": "u1", "x_um": 10.0, "y_um": 20.0, "main_channel_x_um": np.nan, "main_channel_y_um": np.nan, "quality_tier": "SUA_strict", "total_duration_s": 60.0, "num_spikes": len(sp_c)},
            {"recording_id": "rc1", "unit_id": "u2", "x_um": np.nan, "y_um": np.nan, "main_channel_x_um": 210.0, "main_channel_y_um": 20.0, "quality_tier": "SUA_strict", "total_duration_s": 60.0, "num_spikes": len(sp_c)},
        ]
    )
    auto_c_p = lay_c.sua / AUTOMATIC_METRICS_NAME
    auto_c.to_parquet(auto_c_p, index=False)
    cur_c = auto_c.copy()
    cur_c[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(auto_c_p)
    cur_c.to_parquet(lay_c.sua / CURATED_METRICS_NAME, index=False)
    pd.concat([pd.DataFrame({"recording_id": "rc1", "unit_id": u, "time_s": sp_c}) for u in ("u1", "u2")], ignore_index=True).to_parquet(
        lay_c.features / "sorted_unit_spikes.parquet", index=False
    )
    pd.DataFrame([{"recording_id": "rc1", "recording_path": "/arch/rc1.h5", "experimental_unit_id": "rc1", "subject_id": "rc1", "group": "WT"}]).to_csv(
        deriv_coord / "metadata" / "recordings.csv", index=False
    )
    pd.DataFrame([{"recording_id": "rc1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0}]).to_csv(
        deriv_coord / "metadata" / "events.csv", index=False
    )
    bundle_c = freeze_canonical_bundle(deriv_coord, sorter="kilosort4")
    coords_res = spatial_distance_coupling._resolve_unit_coordinates_um(bundle_c, "rc1", cur_c).set_index("unit_id")
    assert coords_res.loc["u1", "x_um"] == pytest.approx(10.0)
    assert coords_res.loc["u2", "x_um"] == pytest.approx(210.0)

    # B) Playbook 2: overlapping-window exact protocol baseline anchor, NaN plateau_iqr with 1 late bin,
    #    estimable_tau_unit_fraction, and factorial `auto` Vehicle coverage guard
    deriv_pk = tmp_path / "deriv_pk_deep"
    (deriv_pk / "metadata").mkdir(parents=True)
    coords_2 = [("u1", 10.0, 10.0), ("u2", 60.0, 10.0)]
    rec_pk, ev_pk = [], []
    for grp, arm in (("Sham", "Vehicle"), ("Sham", "Drug"), ("SNI", "Drug")):
        for idx in range(1, 3):
            rid = f"{grp}_{arm}_{idx}"
            rec_pk.append({"recording_id": rid, "recording_path": f"/arch/{rid}.h5", "experimental_unit_id": rid, "subject_id": rid, "group": grp, "treatment_arm": arm})
            ev_pk.extend(
                [
                    {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                    {"recording_id": rid, "event_id": "e2", "phase": "drug_main", "condition": arm, "role": "drug", "start_s": 60.0, "stop_s": 90.0},
                ]
            )
            # Non-uniform baseline: 10 Hz in [0, 30), 2 Hz in [30, 60) -> exact protocol baseline = 6.0 Hz!
            sp = np.concatenate([_deterministic_spikes(0.0, 30.0, 10.0), _deterministic_spikes(30.0, 60.0, 2.0), _deterministic_spikes(60.0, 90.0, 3.0)])
            _write_curated_recording(deriv_pk, rid, coords_2, {"u1": sp, "u2": sp}, duration_s=90.0)
    pd.DataFrame(rec_pk).to_csv(deriv_pk / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_pk).to_csv(deriv_pk / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_pk, sorter="kilosort4")

    # Factorial design where SNI lacks Vehicle:
    # - detrend_method="auto" safely falls back to "none" (never borrows Sham Vehicle for SNI)
    # - explicit detrend_method="vehicle_cohort_curve" isolates SNI as unmatched_no_vehicle_group (NaN adjusted log2FC)
    auto_res = sliding_window_pkpd.run_sliding_window_pkpd(
        deriv_pk, tmp_path / "out_pk_auto_safe", window_s=30.0, step_s=15.0, detrend_method="auto"
    )
    assert auto_res["detrend_method_applied"] == "none"
    out_pk_veh = tmp_path / "out_pk_veh_isolated"
    sliding_window_pkpd.run_sliding_window_pkpd(
        deriv_pk, out_pk_veh, window_s=30.0, step_s=15.0, detrend_method="vehicle_cohort_curve"
    )
    tc_veh = pd.read_parquet(out_pk_veh / "unit_sliding_pkpd_timecourse.parquet")
    sni_tc = tc_veh.loc[tc_veh["recording_id"].astype(str).str.startswith("SNI_")]
    sham_drug_tc = tc_veh.loc[tc_veh["recording_id"].astype(str).str.startswith("Sham_Drug_") & (tc_veh["pkpd_epoch"] == "drug")]
    assert not sni_tc.empty and (sni_tc["vehicle_match_status"] == "unmatched_no_vehicle_group").all()
    assert sni_tc["firing_rate_hz_vehicle_adjusted_log2fc"].isna().all()
    assert sham_drug_tc["firing_rate_hz_vehicle_adjusted_log2fc"].notna().all()

    out_pk_ov = tmp_path / "out_pk_ov"
    sliding_window_pkpd.run_sliding_window_pkpd(deriv_pk, out_pk_ov, window_s=30.0, step_s=15.0, detrend_method="none")
    tc_ov = pd.read_parquet(out_pk_ov / "unit_sliding_pkpd_timecourse.parquet")
    assert float(tc_ov["firing_rate_hz_baseline"].median()) == pytest.approx(6.0, abs=0.2)
    kin_u = pd.read_parquet(out_pk_ov / "unit_pkpd_kinetics.parquet")
    # 30 s drug phase with window_s=30.0, step_s=15.0 produces only 1 full 30 s drug bin -> plateau_iqr_log2fc is NaN
    assert kin_u["plateau_iqr_log2fc"].isna().all()
    kin_s = pd.read_parquet(out_pk_ov / "subject_pkpd_kinetics.parquet")
    assert "estimable_tau_unit_fraction" in kin_s.columns

    # C) Playbook 1: baseline-only feature selection retains mean_sttc on silenced cohort + deterministic bootstrap CIs
    deriv_p1 = tmp_path / "deriv_p1_deep"
    (deriv_p1 / "metadata").mkdir(parents=True)
    rec_1, ev_1 = [], []
    for grp, arm, prefix in (("Sham", "Vehicle", "sh"), ("SNI", "Vehicle", "sv"), ("SNI", "Ketamine", "sk"), ("SNI", "ToxicSilencer", "st")):
        for idx in range(1, 5):
            rid = f"{prefix}_{idx}"
            rec_1.append({"recording_id": rid, "recording_path": f"/arch/{rid}.h5", "experimental_unit_id": rid, "subject_id": rid, "group": grp, "treatment_arm": arm})
            ev_1.extend(
                [
                    {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                    {"recording_id": rid, "event_id": "e2", "phase": f"drug_{arm}", "condition": arm, "role": "drug", "start_s": 60.0, "stop_s": 120.0},
                ]
            )
            b_hz = 2.0 + 0.1 * idx if grp == "Sham" else 8.0 + 0.1 * idx
            p_hz = 0.0 if arm == "ToxicSilencer" else (2.2 if arm == "Ketamine" else b_hz)
            sp = np.concatenate([_deterministic_spikes(0.0, 60.0, b_hz), _deterministic_spikes(60.0, 120.0, p_hz)])
            _write_curated_recording(deriv_p1, rid, coords_2, {"u1": sp, "u2": sp}, duration_s=120.0)
    pd.DataFrame(rec_1).to_csv(deriv_p1 / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_1).to_csv(deriv_p1 / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_p1, sorter="kilosort4")

    out_p1 = tmp_path / "out_p1_deep"
    sni_ketamine_rescue_screen.run_sni_ketamine_rescue_screen(deriv_p1, out_p1, minimum_n_for_test=4)
    audit_p1 = json.loads((out_p1 / "disease_rescue_model_audit.json").read_text(encoding="utf-8"))
    assert "mean_sttc" in audit_p1["feature_columns"]
    scores_p1 = pd.read_parquet(out_p1 / "subject_rescue_scores.parquet")
    tox_s = scores_p1.loc[scores_p1["treatment_arm"] == "ToxicSilencer"]
    assert len(tox_s) == 4
    assert (tox_s["n_post_features_missing"] >= 1).all()
    rank_p1 = pd.read_parquet(out_p1 / "compound_rescue_ranking.parquet")
    assert {"ci95_low_rescue_score_raw", "ci95_high_rescue_score_raw"} <= set(rank_p1.columns)
    assert (rank_p1["ci95_low_rescue_score_raw"] <= rank_p1["median_rescue_score_raw"] + 1e-9).all()
    assert (rank_p1["median_rescue_score_raw"] <= rank_p1["ci95_high_rescue_score_raw"] + 1e-9).all()

    # D) Exit validator deep checks: ExposureClock denominator, missing n_spikes, missing replicate count,
    #    sub-subject recording_id on inferential tables, min_n >= 4 hard floor, paired vs unpaired DiD,
    #    and partial-pulse evoked / non-LFP exemptions
    deriv_v = tmp_path / "deriv_val_deep"
    (deriv_v / "metadata").mkdir(parents=True)
    # 2 slices from mouse m1 -> inference_unit_type == "subject"!
    rec_v = [
        {"recording_id": "r1a", "recording_path": "/arch/r1a.h5", "experimental_unit_id": "s1a", "subject_id": "m1", "group": "WT", "treatment_arm": "Vehicle"},
        {"recording_id": "r1b", "recording_path": "/arch/r1b.h5", "experimental_unit_id": "s1b", "subject_id": "m1", "group": "WT", "treatment_arm": "Vehicle"},
        {"recording_id": "r2", "recording_path": "/arch/r2.h5", "experimental_unit_id": "s2", "subject_id": "m2", "group": "WT", "treatment_arm": "Vehicle"},
        {"recording_id": "r3", "recording_path": "/arch/r3.h5", "experimental_unit_id": "s3", "subject_id": "m3", "group": "WT", "treatment_arm": "Vehicle"},
        {"recording_id": "r4", "recording_path": "/arch/r4.h5", "experimental_unit_id": "s4", "subject_id": "m4", "group": "WT", "treatment_arm": "Vehicle"},
    ]
    ev_v = [
        {"recording_id": r["recording_id"], "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0}
        for r in rec_v
    ]
    for r in rec_v:
        rid = r["recording_id"]
        bad_rows = [{"recording_id": rid, "channel_id": None, "start_s": 10.0, "stop_s": 30.0, "reason": "saturation", "source": "scan"}]
        _write_curated_recording(deriv_v, rid, [("u1", 0.0, 0.0)], {"u1": _deterministic_spikes(0.0, 60.0, 2.0)}, duration_s=60.0, bad_intervals_rows=bad_rows)
        lay_v = ProjectLayout(deriv_v, rid, "kilosort4")
        # Only r1a has pulses and LFP band power
        if rid == "r1a":
            lay_v.pulses.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([{"recording_id": rid, "pulse_id": "p1", "train_id": "t1", "stim_type": "electrical", "pulse_time_s": 5.0, "blank_before_ms": 0.2, "blank_after_ms": 1.5}]).to_parquet(
                lay_v.pulses / "stim_pulses.parquet", index=False
            )
            lay_v.lfp.mkdir(parents=True, exist_ok=True)
            (lay_v.lfp / "lfp_eligibility.json").write_text('{"eligible": true, "hardware_hpf_hz": 1.0}\n', encoding="utf-8")
            pd.DataFrame([{"recording_id": rid, "event_id": "e1", "channel_id": "0", "output_class": "standard_lfp", "alpha_power": 1.5}]).to_parquet(
                lay_v.lfp / "lfp_channel_band_power.parquet", index=False
            )
    pd.DataFrame(rec_v).to_csv(deriv_v / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_v).to_csv(deriv_v / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_v, sorter="kilosort4")

    # Positive control: partial-pulse evoked + partial-LFP + valid unpaired DiD (n_paired_subjects=0) ALL PASS
    val_ok = tmp_path / "val_ok"
    val_ok.mkdir()
    pd.DataFrame([{"recording_id": "r1a", "event_id": "e1", "unit_id": "u1", "n_scheduled_pulses": 1, "n_clean_pulses": 1}]).to_parquet(
        val_ok / "evoked_unit_metrics.parquet", index=False
    )
    pd.DataFrame([{"recording_id": "r1a", "event_id": "e1", "output_class": "standard_lfp", "alpha_power": 1.5}]).to_parquet(
        val_ok / "lfp_summary.parquet", index=False
    )
    pd.DataFrame(
        [{"endpoint": "firing_rate_hz", "n_vehicle_subjects": 4, "n_treatment_subjects": 4, "n_paired_subjects": 0, "test_status": "tested_mannwhitney_did", "p_value": 0.02}]
    ).to_parquet(val_ok / "did_unpaired.parquet", index=False)
    write_run_manifest(val_ok / "run_manifest.json", command="playbook:val-ok", inputs=[bundle_lock_path(deriv_v)], config={"minimum_n_for_test": 4})
    ok_clean, issues_clean = validate_custom_analysis.validate_custom_analysis_dir(val_ok, deriv_v)
    assert ok_clean is True and issues_clean == [], f"Unexpected issues: {issues_clean}"

    # Negative controls in one directory: all 6 newly hardened failure codes MUST fire!
    val_bad = tmp_path / "val_bad"
    val_bad.mkdir()
    # 1) Unmasked valid_duration_s (60 s instead of 40 s) + missing n_spikes
    pd.DataFrame(
        [{"recording_id": r["recording_id"], "event_id": "e1", "unit_id": "u1", "valid_duration_s": 60.0, "firing_rate_hz": 2.0} for r in rec_v]
    ).to_parquet(val_bad / "unmasked_rates.parquet", index=False)
    # 2) Inferential table without replicate count column
    pd.DataFrame([{"endpoint": "firing_rate_hz", "p_value": 0.01}]).to_parquet(
        val_bad / "no_rep_count.parquet", index=False
    )
    # 3) Sub-subject recording_id leaked onto inferential table when inference_unit_type == "subject"
    pd.DataFrame([{"recording_id": "r1a", "n_subjects": 4, "p_value": 0.01}]).to_parquet(
        val_bad / "slice_leaked_stats.parquet", index=False
    )
    # 4) Underpowered p-value with n_subjects=3 despite config={"minimum_n_for_test": 2}
    pd.DataFrame([{"endpoint": "firing_rate_hz", "n_subjects": 3, "p_value": 0.04}]).to_parquet(
        val_bad / "hard_floor_stats.parquet", index=False
    )
    # 5) Underpowered paired Wilcoxon DiD with n_paired_subjects=3
    pd.DataFrame(
        [{"endpoint": "firing_rate_hz", "n_vehicle_subjects": 4, "n_treatment_subjects": 4, "n_paired_subjects": 3, "test_status": "tested_wilcoxon_paired_did", "p_value": 0.04}]
    ).to_parquet(val_bad / "did_paired_underpowered.parquet", index=False)
    write_run_manifest(val_bad / "run_manifest.json", command="playbook:val-bad", inputs=[bundle_lock_path(deriv_v)], config={"minimum_n_for_test": 2})
    ok_bad, issues_bad = validate_custom_analysis.validate_custom_analysis_dir(val_bad, deriv_v)
    bad_codes = {i["code"] for i in issues_bad}
    assert not ok_bad
    assert {
        "UNMASKED_VALID_DURATION_DENOMINATOR",
        "MISSING_SPIKE_COUNTS_FOR_RATE_AUDIT",
        "MISSING_REPLICATE_COUNT_ON_INFERENTIAL_TABLE",
        "PSEUDOREPLICATION_VIOLATION",
        "UNDERPOWERED_PVALUE_REPORTED",
    } <= bad_codes
    # Confirm BOTH hard-floor and paired-DiD underpowered tables were individually caught
    underpowered_files = {Path(i["path"]).name for i in issues_bad if i["code"] == "UNDERPOWERED_PVALUE_REPORTED"}
    assert {"hard_floor_stats.parquet", "did_paired_underpowered.parquet"} <= underpowered_files


# --------------------------------------------------------------------------- #
# 12. v2.0.5 Release Hardening: Validator & Playbook Regressions
# --------------------------------------------------------------------------- #
def test_v205_validator_and_playbook_hardening(tmp_path: Path) -> None:
    # A) Role-first + word-boundary semantic stage classification: never mislabel drug_washin as washout
    assert validate_custom_analysis._classify_semantic_stage("", "drug_washin", "KET") == "treatment"
    assert validate_custom_analysis._classify_semantic_stage("drug", "washin_phase", "DRUG") == "treatment"
    assert validate_custom_analysis._classify_semantic_stage("washout", "post_wash", "ACSF") == "washout"
    assert validate_custom_analysis._classify_semantic_stage("", "washout_after_drug", "ACSF") == "washout"

    # B) Hardened exponential spatial decay fit: recovers plateau offset, rejects noise/flat clouds
    d = np.linspace(30.0, 900.0, 30)
    y_plateau = 0.45 * np.exp(-d / 220.0) + 0.06
    lam_fit = spatial_distance_coupling._estimate_exponential_decay_lambda_um(d, y_plateau)
    assert np.isfinite(lam_fit) and lam_fit == pytest.approx(220.0, rel=0.08)

    rng = np.random.default_rng(77)
    y_flat_noise = 0.15 + rng.normal(0.0, 0.05, size=len(d))
    assert np.isnan(spatial_distance_coupling._estimate_exponential_decay_lambda_um(d, y_flat_noise))

    # C) Exit validator v2.0.5 hardening: within-arm replicate inflation, all-NaN replicate counts with
    #    p_ttest/p_anova, unmasked sliding-window valid_duration_s, baseline scaling leakage, header-only CSV
    deriv = tmp_path / "deriv_v205"
    (deriv / "metadata").mkdir(parents=True)
    rec_rows = []
    ev_rows = []
    for arm in ("Vehicle", "Ketamine"):
        for idx in range(1, 5):
            rid = f"rec_{arm.lower()}_{idx}"
            rec_rows.append(
                {
                    "recording_id": rid,
                    "recording_path": f"/arch/{rid}.h5",
                    "experimental_unit_id": rid,
                    "subject_id": rid,
                    "group": "SNI",
                    "treatment_arm": arm,
                }
            )
            ev_rows.extend(
                [
                    {"recording_id": rid, "event_id": "e1", "phase": "baseline_ACSF", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                    {"recording_id": rid, "event_id": "e2", "phase": f"drug_washin_{arm}", "condition": arm, "role": "drug", "start_s": 60.0, "stop_s": 120.0},
                ]
            )
            bad_rows = [{"recording_id": rid, "channel_id": None, "start_s": 10.0, "stop_s": 30.0, "reason": "saturation", "source": "scan"}]
            _write_curated_recording(
                deriv,
                rid,
                [("u1", 0.0, 0.0)],
                {"u1": _deterministic_spikes(0.0, 120.0, 2.0)},
                duration_s=120.0,
                bad_intervals_rows=bad_rows,
            )
    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    bad_dir = tmp_path / "val_v205_bad"
    bad_dir.mkdir()
    (bad_dir / "figures").mkdir()
    (bad_dir / "figures" / "fig.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")
    # Header-only CSV (0 data rows!)
    (bad_dir / "header_only.csv").write_text("col_a,col_b\n", encoding="utf-8")
    # 1) Within-arm replicate inflation: n_pairs=8 inside a 4-animal arm of an 8-animal cohort
    pd.DataFrame(
        [{"group": "SNI", "treatment_arm": "Ketamine", "n_pairs": 8, "p_ttest": 0.002}]
    ).to_parquet(bad_dir / "inflated_arm_stats.parquet", index=False)
    # 2) All-NaN replicate count column with finite p_anova
    pd.DataFrame(
        [{"endpoint": "firing_rate_hz", "n_subjects": np.nan, "p_anova": 0.01}]
    ).to_parquet(bad_dir / "nan_count_anova.parquet", index=False)
    # 3) Unmasked sliding-window valid_duration_s (reports 30 s over [0, 30] which has 20 s masked!)
    decl_sw = {r["recording_id"]: ["w1", "w2"] for r in rec_rows}
    sw_rows = []
    for r in rec_rows:
        sw_rows.append(
            {
                "recording_id": r["recording_id"],
                "window_id": "w1",
                "parent_event_id": "e1",
                "start_s": 0.0,
                "stop_s": 30.0,
                "valid_duration_s": 30.0,
            }
        )
        sw_rows.append(
            {
                "recording_id": r["recording_id"],
                "window_id": "w2",
                "parent_event_id": "e2",
                "start_s": 60.0,
                "stop_s": 90.0,
                "valid_duration_s": 30.0,
            }
        )
    pd.DataFrame(sw_rows).to_parquet(bad_dir / "unmasked_sliding.parquet", index=False)
    # 4) Baseline post-drug scaling leakage (baseline _within_entity_scaled > 1.0)
    ev_leak_rows = []
    for r in rec_rows:
        ev_leak_rows.append(
            {
                "recording_id": r["recording_id"],
                "event_id": "e1",
                "unit_id": "u1",
                "valid_duration_s": 40.0,
                "n_spikes": 80,
                "firing_rate_hz": 2.0,
                "firing_rate_hz_within_entity_scaled": 1.35,
            }
        )
        ev_leak_rows.append(
            {
                "recording_id": r["recording_id"],
                "event_id": "e2",
                "unit_id": "u1",
                "valid_duration_s": 60.0,
                "n_spikes": 120,
                "firing_rate_hz": 2.0,
                "firing_rate_hz_within_entity_scaled": 1.0,
            }
        )
    pd.DataFrame(ev_leak_rows).to_parquet(bad_dir / "baseline_scale_leak.parquet", index=False)
    write_run_manifest(
        bad_dir / "run_manifest.json",
        command="playbook:v205-neg",
        inputs=[bundle_lock_path(deriv)],
        config={"minimum_n_for_test": 4},
        extra={"declared_windows_by_recording": decl_sw},
    )

    ok_v205, issues_v205 = validate_custom_analysis.validate_custom_analysis_dir(bad_dir, deriv)
    codes_v205 = {i["code"] for i in issues_v205}
    assert not ok_v205
    assert {
        "PSEUDOREPLICATION_VIOLATION",
        "MISSING_REPLICATE_COUNT_ON_INFERENTIAL_TABLE",
        "UNMASKED_VALID_DURATION_DENOMINATOR",
        "BASELINE_SCALING_POST_LEAKAGE",
        "MISSING_SOURCE_DATA_CSV",
    } <= codes_v205


def test_v205_final_release_validator_and_zero_sua_slice_resilience(tmp_path: Path) -> None:
    # 1) Cross-repo release packaging hygiene: LICENSE files exist and AxonFlow manual has zero SKILL_DIR refs
    assert (SKILL_ROOT / "LICENSE").is_file()
    if FLOW_ROOT.is_dir():
        assert (FLOW_ROOT / "LICENSE").is_file()
        for part_md in sorted((FLOW_ROOT / "docs" / "parts").glob("*.md")):
            assert "SKILL_DIR" not in part_md.read_text(encoding="utf-8"), f"Legacy SKILL_DIR found in {part_md}"

    # 2) Multi-recording cohort containing 1 reviewed 0-SUA slice runs cleanly through ALL 3 playbooks & passes validator
    rng = np.random.default_rng(20261210)
    deriv = tmp_path / "deriv_with_zero_sua"
    (deriv / "metadata").mkdir(parents=True)
    coords = [("u1", 100.0, 100.0), ("u2", 180.0, 140.0), ("u3", 650.0, 500.0)]

    rec_rows: list[dict] = []
    ev_rows: list[dict] = []
    cohort_specs = [
        *[("Sham", "Vehicle", f"sham_{i}", False) for i in range(1, 5)],
        *[("SNI", "Vehicle", f"sni_veh_{i}", False) for i in range(1, 5)],
        ("SNI", "Vehicle", "sni_veh_zero", True),  # Reviewed 0-SUA slice!
        *[("SNI", "Ketamine", f"sni_ket_{i}", False) for i in range(1, 5)],
    ]
    for grp, arm, rid, is_zero in cohort_specs:
        rec_rows.append(
            {
                "recording_id": rid,
                "recording_path": f"/arch/{rid}.raw.h5",
                "experimental_unit_id": rid,
                "subject_id": rid,
                "group": grp,
                "treatment_arm": arm,
            }
        )
        ev_rows.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 90.0},
                {"recording_id": rid, "event_id": "e2", "phase": f"drug_{arm}", "condition": arm, "role": "drug", "start_s": 90.0, "stop_s": 180.0},
                {"recording_id": rid, "event_id": "e3", "phase": "washout", "condition": "ACSF", "role": "washout", "start_s": 180.0, "stop_s": 270.0},
            ]
        )
        if is_zero:
            layout = ProjectLayout(deriv, rid, "kilosort4")
            for folder in (layout.qc, layout.artifacts, layout.sua, layout.features, layout.lfp):
                folder.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([{"channel_id": "0", "x_um": 0.0, "y_um": 0.0, "is_good": True}]).to_parquet(
                layout.artifacts / "channel_qc_effective.parquet", index=False
            )
            pd.DataFrame(columns=["recording_id", "channel_id", "start_s", "stop_s", "reason", "source"]).to_parquet(
                layout.artifacts / "bad_intervals.parquet", index=False
            )
            (layout.artifacts / "artifact_scan_summary.json").write_text(
                json.dumps({"n_bad_intervals": 0, "full_recording_scanned": True}) + "\n",
                encoding="utf-8",
            )
            auto_empty = pd.DataFrame(
                columns=["recording_id", "unit_id", "extremum_channel_id", "x_um", "y_um", "quality_tier", "total_duration_s", "num_spikes"]
            )
            auto_path = layout.sua / AUTOMATIC_METRICS_NAME
            auto_empty.to_parquet(auto_path, index=False)
            cur_empty = auto_empty.copy()
            cur_empty[SOURCE_METRICS_HASH_COLUMN] = pd.Series(dtype="object")
            cur_empty.to_parquet(layout.sua / CURATED_METRICS_NAME, index=False)
            pd.DataFrame(columns=["recording_id", "unit_id", "time_s"]).to_parquet(
                layout.features / "sorted_unit_spikes.parquet", index=False
            )
        else:
            b_hz = 2.5 if grp == "Sham" else 7.0
            d_hz = 2.4 if (grp == "Sham" or arm == "Ketamine") else 6.8
            w_hz = 2.5 if grp == "Sham" else 6.0
            trains = {
                uid: np.concatenate(
                    [
                        _poisson_spikes(rng, 0.0, 90.0, b_hz),
                        _poisson_spikes(rng, 90.0, 180.0, d_hz),
                        _poisson_spikes(rng, 180.0, 270.0, w_hz),
                    ]
                )
                for uid, _, _ in coords
            }
            _write_curated_recording(deriv, rid, coords, trains, duration_s=270.0)

    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    # Playbook 1 (SNI-Ketamine Rescue) with 0-SUA slice
    out_p1 = tmp_path / "p1_zero_sua"
    sni_ketamine_rescue_screen.run_sni_ketamine_rescue_screen(deriv, out_p1, minimum_n_for_test=4)
    ok_p1, issues_p1 = validate_custom_analysis.validate_custom_analysis_dir(out_p1, deriv)
    assert ok_p1 is True, f"Playbook 1 failed on 0-SUA cohort: {issues_p1}"

    # Playbook 2 (Sliding-Window PK/PD) with 0-SUA slice
    out_p2 = tmp_path / "p2_zero_sua"
    sliding_window_pkpd.run_sliding_window_pkpd(deriv, out_p2, window_s=30.0, step_s=30.0, detrend_method="auto", minimum_n_for_test=4)
    ok_p2, issues_p2 = validate_custom_analysis.validate_custom_analysis_dir(out_p2, deriv)
    assert ok_p2 is True, f"Playbook 2 failed on 0-SUA cohort: {issues_p2}"

    # Playbook 3 (Spatial Distance Coupling) with 0-SUA slice
    out_p3 = tmp_path / "p3_zero_sua"
    spatial_distance_coupling.run_spatial_distance_coupling(deriv, out_p3, minimum_n_for_test=4)
    ok_p3, issues_p3 = validate_custom_analysis.validate_custom_analysis_dir(out_p3, deriv)
    assert ok_p3 is True, f"Playbook 3 failed on 0-SUA cohort: {issues_p3}"

    # 3) Exit validator negative controls: uncurated units, unapproved quality_tiers, non-rate ragged grid,
    #    partial-NaN two-arm counts, two-sided valid_duration_s under-duration, and nested 0-byte figure
    bad_dir = tmp_path / "val_final_neg"
    bad_dir.mkdir()
    (bad_dir / "figures" / "subpanel").mkdir(parents=True)
    (bad_dir / "figures" / "subpanel" / "empty_nested.svg").write_bytes(b"")
    (bad_dir / "source_data.csv").write_text("k,v\n1,2\n", encoding="utf-8")

    # (a) Partial-NaN two-arm replicate count (n_vehicle_subjects=6, n_treatment_subjects=NaN)
    pd.DataFrame(
        [{"endpoint": "firing_rate_hz", "n_vehicle_subjects": 6, "n_treatment_subjects": np.nan, "p_value": 0.02}]
    ).to_parquet(bad_dir / "partial_nan_did.parquet", index=False)

    # (b) Non-rate (unit_id x event_id) table with ragged grid (dropped u3 on e2) + uncurated unit u_noise + under-duration valid_duration_s
    nonempty_rids = [r["recording_id"] for r in rec_rows if r["recording_id"] != "sni_veh_zero"]
    bad_unit_rows = []
    for rid in nonempty_rids:
        for ev_id in ("e1", "e2", "e3"):
            for uid in ("u1", "u2", "u3"):
                if rid == nonempty_rids[0] and ev_id == "e2" and uid == "u3":
                    continue  # Ragged grid without any rate column!
                bad_unit_rows.append(
                    {
                        "recording_id": rid,
                        "event_id": ev_id,
                        "unit_id": uid,
                        "valid_duration_s": 20.0 if (rid == nonempty_rids[0] and ev_id == "e1") else 90.0,
                        "burst_index": 0.5,
                    }
                )
        # Inject an uncurated noise unit
        bad_unit_rows.append(
            {
                "recording_id": rid,
                "event_id": "e1",
                "unit_id": "u_noise_excluded",
                "valid_duration_s": 90.0,
                "burst_index": 0.9,
            }
        )
    pd.DataFrame(bad_unit_rows).to_parquet(bad_dir / "custom_nonrate_unit_table.parquet", index=False)

    write_run_manifest(
        bad_dir / "run_manifest.json",
        command="playbook:final-neg",
        inputs=[bundle_lock_path(deriv)],
        config={"minimum_n_for_test": 4, "quality_tiers": ["NONE"]},
    )
    ok_neg, issues_neg = validate_custom_analysis.validate_custom_analysis_dir(bad_dir, deriv)
    codes_neg = {i["code"] for i in issues_neg}
    assert not ok_neg
    assert {
        "UNAPPROVED_QUALITY_TIERS",
        "MISSING_REPLICATE_COUNT_ON_INFERENTIAL_TABLE",
        "INCOMPLETE_ENTITY_WINDOW_GRID",
        "UNCURATED_OR_EXCLUDED_UNITS_PRESENT",
        "UNMASKED_VALID_DURATION_DENOMINATOR",
        "EMPTY_FIGURE_FILE",
    } <= codes_neg


def test_v205_real_postprocess_schema_and_validator_closure(tmp_path: Path) -> None:
    """Verify real postprocess split-table coordinates, 0-SUA sibling network honesty, PKPD scale parity, and validator updates."""
    from maxone_mea.core.bundle import bundle_lock_path, freeze_canonical_bundle
    from maxone_mea.provenance import write_run_manifest

    deriv = tmp_path / "deriv_real_schema"
    (deriv / "metadata").mkdir(parents=True)
    rng = np.random.default_rng(404)
    rec_rows, ev_rows = [], []

    # 4 Sham + 4 SNI Vehicle + 4 SNI Ketamine; sni_veh_0 has 2 slices (Slice A active bursting, Slice B 0-SUA)
    specs = []
    for i in range(4):
        specs.append((f"sham_v_{i}", f"sham_v_{i}", f"sham_v_{i}", "Sham", "Vehicle", False))
        specs.append((f"sni_v_{i}", f"sni_v_{i}", f"sni_v_{i}_a", "SNI", "Vehicle", False))
        specs.append((f"sni_k_{i}", f"sni_k_{i}", f"sni_k_{i}", "SNI", "Ketamine", False))
    specs.append(("sni_v_0_zero", "sni_v_0", "sni_v_0_b", "SNI", "Vehicle", True))

    coords = [("u1", 0.0, 0.0), ("u2", 35.0, 0.0), ("u3", 120.0, 0.0), ("u4", 350.0, 0.0)]
    for rid, sid, euid, grp, arm, is_zero in specs:
        rec_rows.append(
            {
                "recording_id": rid,
                "recording_path": str(tmp_path / f"{rid}.raw.h5"),
                "subject_id": sid,
                "experimental_unit_id": euid,
                "group": grp,
                "treatment_arm": arm,
                "duration_s": 270.0,
            }
        )
        for ev_id, ph, role, s0, s1 in (
            ("e1", "baseline", "baseline", 0.0, 90.0),
            ("e2", "drug_post", "drug", 90.0, 180.0),
            ("e3", "washout", "washout", 180.0, 270.0),
        ):
            ev_rows.append(
                {
                    "recording_id": rid,
                    "event_id": ev_id,
                    "phase": ph,
                    "condition": ph,
                    "role": role,
                    "start_s": s0,
                    "stop_s": s1,
                }
            )
        rec_root = deriv / "recordings" / rid
        (rec_root / "qc").mkdir(parents=True)
        (rec_root / "artifacts").mkdir(parents=True)
        (rec_root / "spikes" / "kilosort4" / "sua").mkdir(parents=True)
        (rec_root / "spikes" / "kilosort4" / "features").mkdir(parents=True)
        pd.DataFrame(
            [{"channel_id": str(c), "is_good": True, "x_um": float(c * 20.0), "y_um": 0.0} for c in range(4)]
        ).to_parquet(rec_root / "qc" / "channel_qc.parquet", index=False)
        # Include channel-local bad intervals on channel 0 & 1 (15 s each) + shared bad interval (5 s)
        pd.DataFrame(
            [
                {"bad_interval_id": "b1", "recording_id": rid, "channel_id": None, "start_s": 10.0, "stop_s": 15.0, "duration_s": 5.0, "reason": "saturation", "source": "scan"},
                {"bad_interval_id": "b2", "recording_id": rid, "channel_id": "0", "start_s": 20.0, "stop_s": 35.0, "duration_s": 15.0, "reason": "saturation", "source": "scan"},
                {"bad_interval_id": "b3", "recording_id": rid, "channel_id": "1", "start_s": 40.0, "stop_s": 55.0, "duration_s": 15.0, "reason": "saturation", "source": "scan"},
            ]
        ).to_parquet(rec_root / "artifacts" / "bad_intervals.parquet", index=False)
        (rec_root / "artifacts" / "artifact_scan_summary.json").write_text(
            json.dumps({"full_recording_scanned": True, "scan_duration_s": 270.0, "recording_duration_s": 270.0, "n_bad_intervals": 3}),
            encoding="utf-8",
        )
        if is_zero:
            auto_df = pd.DataFrame(columns=["unit_id", "quality_tier", "quality_tier_enhanced", "num_spikes"])
            auto_path = rec_root / "spikes" / "kilosort4" / "sua" / AUTOMATIC_METRICS_NAME
            auto_df.to_parquet(auto_path, index=False)
            cur_df = auto_df.copy()
            cur_df[SOURCE_METRICS_HASH_COLUMN] = pd.Series(dtype="object")
            cur_df.to_parquet(rec_root / "spikes" / "kilosort4" / "sua" / CURATED_METRICS_NAME, index=False)
            pd.DataFrame(columns=["unit_id", "unit_x_um", "unit_y_um"]).to_parquet(
                rec_root / "spikes" / "kilosort4" / "sua" / "unit_waveform_features.parquet", index=False
            )
            pd.DataFrame(columns=["unit_id", "time_s"]).to_parquet(
                rec_root / "spikes" / "kilosort4" / "features" / "sorted_unit_spikes.parquet", index=False
            )
        else:
            sp_rows = []
            qm_rows = []
            wf_rows = []
            # Create synchronized bursts every 10 s on SNI Vehicle so network_bursts_per_min > 0
            burst_times = np.arange(5.0, 265.0, 10.0)
            for uid, x_um, y_um in coords:
                b_hz = 2.0 if grp == "Sham" else 6.0
                d_hz = 2.0 if (grp == "Sham" or arm == "Ketamine") else 6.0
                w_hz = 2.0 if grp == "Sham" else 5.0
                base_sp = np.concatenate(
                    [
                        _poisson_spikes(rng, 0.0, 90.0, b_hz),
                        _poisson_spikes(rng, 90.0, 180.0, d_hz),
                        _poisson_spikes(rng, 180.0, 270.0, w_hz),
                    ]
                )
                if rid == "sni_v_0":
                    b_extra = np.concatenate([bt + np.array([0.0, 0.01, 0.02, 0.03]) for bt in burst_times])
                    base_sp = np.sort(np.concatenate([base_sp, b_extra]))
                for ts in base_sp:
                    sp_rows.append({"unit_id": uid, "time_s": float(ts)})
                # REAL postprocess schema: NO x_um/y_um in unit_quality_metrics/curated_unit_quality_metrics.parquet!
                qm_rows.append({"unit_id": uid, "quality_tier": "SUA_strict", "quality_tier_enhanced": "SUA_strict", "num_spikes": len(base_sp)})
                wf_rows.append({"unit_id": uid, "unit_x_um": x_um, "unit_y_um": y_um})
            auto_df = pd.DataFrame(qm_rows)
            auto_path = rec_root / "spikes" / "kilosort4" / "sua" / AUTOMATIC_METRICS_NAME
            auto_df.to_parquet(auto_path, index=False)
            cur_df = auto_df.copy()
            cur_df[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(auto_path)
            cur_df.to_parquet(rec_root / "spikes" / "kilosort4" / "sua" / CURATED_METRICS_NAME, index=False)
            pd.DataFrame(wf_rows).to_parquet(rec_root / "spikes" / "kilosort4" / "sua" / "unit_waveform_features.parquet", index=False)
            pd.DataFrame(sp_rows).to_parquet(rec_root / "spikes" / "kilosort4" / "features" / "sorted_unit_spikes.parquet", index=False)

    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    # 1) Playbook 3 (spatial_distance_coupling) succeeds on REAL postprocess schema (coordinates solely in unit_waveform_features.parquet)
    out_sp = tmp_path / "p3_real_schema"
    spatial_distance_coupling.run_spatial_distance_coupling(deriv, out_sp, minimum_n_for_test=4)
    ok_sp, issues_sp = validate_custom_analysis.validate_custom_analysis_dir(out_sp, deriv)
    assert ok_sp, f"Spatial coupling failed on real postprocess schema: {issues_sp}"

    # 2) Playbook 1: 0-SUA sibling slice (`sni_v_0_zero`) must NOT dilute `sni_v_0`'s network_bursts_per_min by 50%
    out_p1 = tmp_path / "p1_zero_sibling"
    sni_ketamine_rescue_screen.run_sni_ketamine_rescue_screen(deriv, out_p1, minimum_n_for_test=4)
    net_rec = pd.read_parquet(out_p1 / "recording_network_metrics.parquet")
    subj_feat = pd.read_parquet(out_p1 / "subject_stage_features.parquet")
    a_base_burst = float(net_rec.loc[(net_rec["recording_id"] == "sni_v_0") & (net_rec["event_id"] == "e1"), "network_bursts_per_min"].iloc[0])
    z_base_burst = float(net_rec.loc[(net_rec["recording_id"] == "sni_v_0_zero") & (net_rec["event_id"] == "e1"), "network_bursts_per_min"].iloc[0])
    s_base_burst = float(subj_feat.loc[(subj_feat["inference_unit_id"] == "sni_v_0") & (subj_feat["analysis_label"] == "baseline"), "network_bursts_per_min"].iloc[0])
    assert np.isnan(z_base_burst)
    assert s_base_burst == pytest.approx(a_base_burst, rel=1e-6)

    # 3) sliding_window_pkpd: washout_recovery_fraction linear-scale parity (0.500) under raw vs flat Vehicle detrending
    #    and temporal late-half slicing before dropna
    base_df = pd.DataFrame(
        [
            {"pkpd_epoch": "baseline", "start_s": 0.0, "stop_s": 30.0, "center_s": 15.0, "time_from_drug_onset_s": -75.0, "firing_rate_hz": 10.0, "firing_rate_hz_log2fc_vs_baseline": 0.0, "firing_rate_hz_vehicle_adjusted_log2fc": 0.0, "estimable": True},
            {"pkpd_epoch": "drug", "start_s": 90.0, "stop_s": 120.0, "center_s": 105.0, "time_from_drug_onset_s": 15.0, "firing_rate_hz": 2.0, "firing_rate_hz_log2fc_vs_baseline": np.log2(2.05 / 10.05), "firing_rate_hz_vehicle_adjusted_log2fc": np.log2(2.0 / 10.0), "estimable": True},
            {"pkpd_epoch": "drug", "start_s": 120.0, "stop_s": 150.0, "center_s": 135.0, "time_from_drug_onset_s": 45.0, "firing_rate_hz": 2.0, "firing_rate_hz_log2fc_vs_baseline": np.log2(2.05 / 10.05), "firing_rate_hz_vehicle_adjusted_log2fc": np.log2(2.0 / 10.0), "estimable": True},
            {"pkpd_epoch": "washout", "start_s": 180.0, "stop_s": 210.0, "center_s": 195.0, "time_from_drug_onset_s": 105.0, "firing_rate_hz": 2.0, "firing_rate_hz_log2fc_vs_baseline": np.log2(2.05 / 10.05), "firing_rate_hz_vehicle_adjusted_log2fc": np.log2(2.0 / 10.0), "estimable": True},
            {"pkpd_epoch": "washout", "start_s": 210.0, "stop_s": 240.0, "center_s": 225.0, "time_from_drug_onset_s": 135.0, "firing_rate_hz": 6.0, "firing_rate_hz_log2fc_vs_baseline": np.log2(6.05 / 10.05), "firing_rate_hz_vehicle_adjusted_log2fc": np.log2(6.0 / 10.0), "estimable": True},
        ]
    )
    kin_raw = sliding_window_pkpd._summarize_entity_kinetics(
        base_df.drop(columns=["firing_rate_hz_vehicle_adjusted_log2fc"]),
        effect_col="firing_rate_hz_log2fc_vs_baseline",
    )
    kin_veh = sliding_window_pkpd._summarize_entity_kinetics(
        base_df,
        effect_col="firing_rate_hz_vehicle_adjusted_log2fc",
    )
    assert kin_raw["washout_recovery_fraction"] == pytest.approx(0.5, abs=1e-3)
    assert kin_veh["washout_recovery_fraction"] == pytest.approx(0.5, abs=1e-3)
    # If the late half of washout is masked (NaN), must return NaN rather than pulling early washout into late half
    masked_late = base_df.copy()
    masked_late.loc[4, ["firing_rate_hz", "firing_rate_hz_vehicle_adjusted_log2fc"]] = np.nan
    assert np.isnan(
        sliding_window_pkpd._summarize_entity_kinetics(
            masked_late,
            effect_col="firing_rate_hz_vehicle_adjusted_log2fc",
        )["washout_recovery_fraction"]
    )

    # 4) Exit validator positive & negative controls for partially-paired status, per-channel valid_duration_s bounds,
    #    phenotype-stratified subject tables, and two-group slice-inflated pseudoreplication
    val_pos = tmp_path / "val_pos_closure"
    val_pos.mkdir()
    (val_pos / "source_data.csv").write_text("k,v\n1,2\n", encoding="utf-8")
    # (a) Partially-paired permutation DiD with n_paired_subjects=2 < min_n=4, n_veh=4, n_trt=4 -> MUST PASS
    pd.DataFrame(
        [
            {
                "endpoint": "firing_rate_hz",
                "vehicle_arm": "Vehicle",
                "treatment_arm": "Ketamine",
                "group": "SNI",
                "n_vehicle_subjects": 4,
                "n_treatment_subjects": 4,
                "n_paired_subjects": 2,
                "p_value": 0.01,
                "test_status": "tested_stratified_permutation_partially_paired_did",
            }
        ]
    ).to_parquet(val_pos / "did_pp.parquet", index=False)
    # (b) Per-channel table across complete (recording_id x event_id x channel_id) grid where channel 0/1 have
    #     valid_duration_s = 70 s (strictly inside [D_union=55, D_shared=85]) and channel 2/3 have 85 s -> MUST PASS
    ch_mua_rows = []
    for rid, _, _, _, _, _ in specs:
        for ev_id in ("e1", "e2", "e3"):
            for ch_s in ("0", "1", "2", "3"):
                if ev_id == "e1":
                    vd_ch = 70.0 if ch_s in {"0", "1"} else 85.0
                else:
                    vd_ch = 90.0
                ch_mua_rows.append(
                    {
                        "recording_id": rid,
                        "event_id": ev_id,
                        "channel_id": ch_s,
                        "valid_duration_s": vd_ch,
                        "n_spikes": int(vd_ch),
                        "firing_rate_hz": 1.0,
                    }
                )
    pd.DataFrame(ch_mua_rows).to_parquet(val_pos / "per_channel_mua.parquet", index=False)
    # (c) Phenotype-stratified subject summary (`waveform_cluster`) -> MUST PASS (not flagged as DUPLICATE_INFERENCE_ROWS)
    strat_rows = []
    for rid, sid, _, grp, arm, is_zero in specs:
        if is_zero:
            continue
        for wcls in ("W1", "W2"):
            for stage in ("baseline", "drug_post", "washout"):
                strat_rows.append(
                    {"inference_unit_id": sid, "group": grp, "treatment_arm": arm, "waveform_cluster": wcls, "analysis_label": stage, "firing_rate_hz": 3.0}
                )
    pd.DataFrame(strat_rows).to_parquet(val_pos / "subject_by_waveform.parquet", index=False)
    write_run_manifest(val_pos / "run_manifest.json", command="custom:closure-pos", inputs=[bundle_lock_path(deriv)], config={"minimum_n_for_test": 4})
    ok_vp, issues_vp = validate_custom_analysis.validate_custom_analysis_dir(val_pos, deriv)
    assert ok_vp, f"Validator falsely rejected valid closure tables: {issues_vp}"

    # Negative: two-group slice-inflated table (Sham has 4 subjects, SNI has 8 subjects; reporting n_group_a=7 > 4 MUST FAIL)
    val_neg = tmp_path / "val_neg_twogroup"
    val_neg.mkdir()
    (val_neg / "source_data.csv").write_text("k,v\n1,2\n", encoding="utf-8")
    pd.DataFrame(
        [{"endpoint": "firing_rate_hz", "group_a": "Sham", "group_b": "SNI", "n_group_a": 7, "n_group_b": 7, "p_value": 0.005}]
    ).to_parquet(val_neg / "two_group_inflated.parquet", index=False)
    # Also test deflated per-channel valid_duration_s (5.0 s < D_union=55 s) -> MUST FAIL
    pd.DataFrame(
        [{"recording_id": "sni_v_0", "event_id": "e1", "channel_id": "0", "valid_duration_s": 5.0, "n_spikes": 5, "firing_rate_hz": 1.0}]
    ).to_parquet(val_neg / "per_channel_deflated.parquet", index=False)
    write_run_manifest(val_neg / "run_manifest.json", command="custom:closure-neg", inputs=[bundle_lock_path(deriv)], config={"minimum_n_for_test": 4})
    ok_vn, issues_vn = validate_custom_analysis.validate_custom_analysis_dir(val_neg, deriv)
    codes_vn = {i["code"] for i in issues_vn}
    assert not ok_vn
    assert {"PSEUDOREPLICATION_VIOLATION", "UNMASKED_VALID_DURATION_DENOMINATOR"} <= codes_vn


def test_v206_agent_validator_and_playbook_hardening(tmp_path: Path) -> None:
    """Verify Zero-Fork validator wrapper + v2.0.6 playbook fixes."""
    from maxone_mea.downstream import validator as core_validator

    # 1) Zero-Fork identity: AxonFlow-Agent wrapper re-exports core maxone_mea.downstream.validator
    assert validate_custom_analysis.validate_custom_analysis_dir is core_validator.validate_custom_analysis_dir
    assert validate_custom_analysis.main is core_validator.main

    # 2) sliding_window_pkpd: single drug bin yields t50_onset_s = NaN (no single-bin onset fabrication)
    one_drug_bin = pd.DataFrame(
        [
            {"pkpd_epoch": "baseline", "start_s": 0.0, "stop_s": 30.0, "center_s": 15.0, "valid_duration_s": 30.0, "firing_rate_hz": 4.0, "firing_rate_hz_baseline": 4.0, "firing_rate_hz_log2fc_vs_baseline": 0.0},
            {"pkpd_epoch": "drug", "start_s": 30.0, "stop_s": 60.0, "center_s": 45.0, "valid_duration_s": 30.0, "firing_rate_hz": 1.0, "firing_rate_hz_baseline": 4.0, "firing_rate_hz_log2fc_vs_baseline": -2.0},
        ]
    )
    kin_1 = sliding_window_pkpd._summarize_entity_kinetics(
        one_drug_bin, effect_col="firing_rate_hz_log2fc_vs_baseline"
    )
    assert np.isnan(kin_1["t50_onset_s"])

    # 3) spatial_distance_coupling: negative c_inf + noisy high-density binned fallback vs flat noise NaN
    rng = np.random.default_rng(2026)
    d_noisy = np.linspace(25.0, 900.0, 120)
    # True exponential decay with lambda=200 um, negative baseline c_inf=-0.05, plus realistic pair scatter
    y_noisy = -0.05 + 0.30 * np.exp(-d_noisy / 200.0) + rng.normal(0.0, 0.14, size=len(d_noisy))
    lam_noisy = spatial_distance_coupling._estimate_exponential_decay_lambda_um(d_noisy, y_noisy)
    assert np.isfinite(lam_noisy) and 80.0 < lam_noisy < 500.0

    # Pure flat noise MUST still return NaN (binned R^2 >= 0.50 protects against false decay fits)
    y_flat = rng.normal(0.05, 0.15, size=len(d_noisy))
    lam_flat = spatial_distance_coupling._estimate_exponential_decay_lambda_um(d_noisy, y_flat)
    assert np.isnan(lam_flat)

    # 4) End-to-end overlapping sliding-window detrend + duplicate exclusion in sni_ketamine & spatial_distance
    deriv = tmp_path / "deriv_v206"
    (deriv / "metadata").mkdir(parents=True)
    rec_rows, ev_rows = [], []
    specs = [
        ("sham_0", "S0", "Sham", "Vehicle", False),
        ("sham_1", "S1", "Sham", "Vehicle", False),
        ("sham_2", "S2", "Sham", "Vehicle", True),   # 1-SUA sparse slice -> NaN network features, >=70% coverage kept!
        ("sham_3", "S3", "Sham", "Vehicle", False),
        ("sni_v0", "D0", "SNI", "Vehicle", False),
        ("sni_v1", "D1", "SNI", "Vehicle", False),
        ("sni_k0", "D2", "SNI", "Ketamine", False),
        ("sni_k1", "D3", "SNI", "Ketamine", False),
    ]
    for rid, sid, grp, arm, sparse_1unit in specs:
        rec_rows.append(
            {
                "recording_id": rid,
                "recording_path": f"/arch/{rid}.h5",
                "experimental_unit_id": rid,
                "subject_id": sid,
                "group": grp,
                "treatment_arm": arm,
                "duration_s": 180.0,
            }
        )
        for ev_id, ph, role, s0, s1 in (
            ("e1", "baseline", "baseline", 0.0, 60.0),
            ("e2", "drug_post", "drug", 60.0, 120.0),
            ("e3", "washout", "washout", 120.0, 180.0),
        ):
            ev_rows.append(
                {"recording_id": rid, "event_id": ev_id, "phase": ph, "condition": ph, "role": role, "start_s": s0, "stop_s": s1}
            )
        rec_root = deriv / "recordings" / rid
        for sub in ("qc", "artifacts", "spikes/kilosort4/sua", "spikes/kilosort4/features"):
            (rec_root / sub).mkdir(parents=True)
        pd.DataFrame([{"channel_id": str(c), "is_good": True, "x_um": float(c * 50), "y_um": 0.0} for c in range(4)]).to_parquet(
            rec_root / "qc" / "channel_qc.parquet", index=False
        )
        pd.DataFrame(columns=["recording_id", "channel_id", "start_s", "stop_s", "reason", "source"]).to_parquet(
            rec_root / "artifacts" / "bad_intervals.parquet", index=False
        )
        (rec_root / "artifacts" / "artifact_scan_summary.json").write_text(
            json.dumps({"full_recording_scanned": True, "scan_duration_s": 180.0, "recording_duration_s": 180.0}),
            encoding="utf-8",
        )
        u_specs = [("u1", 0.0, 0.0, False)] if sparse_1unit else [
            ("u1", 0.0, 0.0, False),
            ("u2", 80.0, 0.0, False),
            ("u3", 300.0, 0.0, False),
            ("u_dup", 25.0, 0.0, True),  # duplicate candidate MUST be excluded from STTC edges!
        ]
        qm_rows, wf_rows, sp_rows = [], [], []
        base_r = 2.0 if grp == "Sham" else 6.0
        post_r = 2.2 if (grp == "Sham" or arm == "Ketamine") else 5.8
        wash_r = 2.0 if grp == "Sham" else 5.0
        shared_sp = np.sort(
            np.concatenate(
                [
                    _poisson_spikes(rng, 0.0, 60.0, base_r),
                    _poisson_spikes(rng, 60.0, 120.0, post_r),
                    _poisson_spikes(rng, 120.0, 180.0, wash_r),
                ]
            )
        )
        for uid, ux, uy, is_dup in u_specs:
            sp_u = shared_sp if is_dup else np.sort(
                np.concatenate(
                    [
                        _poisson_spikes(rng, 0.0, 60.0, base_r),
                        _poisson_spikes(rng, 60.0, 120.0, post_r),
                        _poisson_spikes(rng, 120.0, 180.0, wash_r),
                    ]
                )
            )
            qm_rows.append(
                {
                    "unit_id": uid,
                    "quality_tier": "SUA_strict",
                    "quality_tier_enhanced": "SUA_strict",
                    "num_spikes": len(sp_u),
                    "duplicate_candidate_exclude": is_dup,
                }
            )
            wf_rows.append({"unit_id": uid, "unit_x_um": ux, "unit_y_um": uy})
            for ts in sp_u:
                sp_rows.append({"unit_id": uid, "time_s": float(ts)})
        auto_p = rec_root / "spikes/kilosort4/sua" / AUTOMATIC_METRICS_NAME
        auto_df = pd.DataFrame(qm_rows)
        auto_df.to_parquet(auto_p, index=False)
        cur_df = auto_df.copy()
        cur_df[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(auto_p)
        cur_df.to_parquet(rec_root / "spikes/kilosort4/sua" / CURATED_METRICS_NAME, index=False)
        pd.DataFrame(wf_rows).to_parquet(rec_root / "spikes/kilosort4/sua/unit_waveform_features.parquet", index=False)
        pd.DataFrame(sp_rows).to_parquet(rec_root / "spikes/kilosort4/features/sorted_unit_spikes.parquet", index=False)

    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    # Playbook 1: >=70% coverage retains network features despite sham_2 having NaN network_bursts_per_min
    out_p1 = tmp_path / "out_p1_v206"
    sni_ketamine_rescue_screen.run_sni_ketamine_rescue_screen(deriv, out_p1, minimum_n_for_test=4)
    audit_p1 = json.loads((out_p1 / "disease_rescue_model_audit.json").read_text(encoding="utf-8"))
    assert "network_bursts_per_min" in audit_p1["feature_columns"]
    assert "mean_sttc" in audit_p1["feature_columns"]
    ok_p1, iss_p1 = validate_custom_analysis.validate_custom_analysis_dir(out_p1, deriv)
    assert ok_p1, f"Playbook 1 failed validator: {iss_p1}"

    # Playbook 2: overlapping sliding windows (window=30, step=15) + baseline_washout_linear uses protocol anchors
    out_p2 = tmp_path / "out_p2_v206"
    sliding_window_pkpd.run_sliding_window_pkpd(
        deriv, out_p2, window_s=30.0, step_s=15.0, detrend_method="baseline_washout_linear", minimum_n_for_test=4
    )
    ok_p2, iss_p2 = validate_custom_analysis.validate_custom_analysis_dir(out_p2, deriv)
    assert ok_p2, f"Playbook 2 overlapping detrend failed validator: {iss_p2}"

    # Playbook 3: duplicate_candidate_exclude unit (`u_dup`) is excluded from STTC edges while retained in unit grid
    out_p3 = tmp_path / "out_p3_v206"
    spatial_distance_coupling.run_spatial_distance_coupling(deriv, out_p3, minimum_n_for_test=4)
    edges_p3 = pd.read_parquet(out_p3 / "pairwise_distance_sttc_edges.parquet")
    assert "u_dup" not in set(edges_p3["source"]) | set(edges_p3["target"])
    ok_p3, iss_p3 = validate_custom_analysis.validate_custom_analysis_dir(out_p3, deriv)
    assert ok_p3, f"Playbook 3 failed validator: {iss_p3}"


def test_v207_pypi_packaging_cli_and_playbook_scientific_hardening(tmp_path: Path) -> None:
    """Verify v2.0.7 PyPI wheel hygiene, axonflow-agent CLI, and Playbook 1/2/3 upgrades."""
    from typer.testing import CliRunner

    runner = CliRunner()

    # 1) CLI --version and install-skill byte-parity with repo-root skill files
    ver_res = runner.invoke(agent_cli_app, ["--version"])
    assert ver_res.exit_code == 0
    assert "axonflow-agent 2.0.9" in ver_res.stdout

    installed_dir = tmp_path / "installed_skill"
    inst_res = runner.invoke(agent_cli_app, ["install-skill", "--dest", str(installed_dir)])
    assert inst_res.exit_code == 0, inst_res.stdout
    assert (installed_dir / "SKILL.md").read_text(encoding="utf-8") == (SKILL_ROOT / "SKILL.md").read_text(encoding="utf-8")
    assert (installed_dir / "agents" / "openai.yaml").read_text(encoding="utf-8") == (
        SKILL_ROOT / "agents" / "openai.yaml"
    ).read_text(encoding="utf-8")
    for ref_md in sorted((SKILL_ROOT / "references").glob("*.md")):
        assert (installed_dir / "references" / ref_md.name).read_text(encoding="utf-8") == ref_md.read_text(encoding="utf-8")
    for pb_name in (
        "sni_ketamine_rescue_screen.py",
        "sliding_window_pkpd.py",
        "spatial_distance_coupling.py",
        "unified_cohort_comparison.py",
        "publication_figure_atlas.py",
    ):
        assert (installed_dir / "playbooks" / pb_name).is_file()
    assert (installed_dir / "scripts" / "validate_custom_analysis.py").is_file()

    # 2) PEP 517 wheel build hygiene: top_level.txt == {"axonflow_agent"}, PyPI dependency pin, no PNG/PDF bloat
    wheel_dir = tmp_path / "wheelhouse"
    wheel_dir.mkdir()
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-w", str(wheel_dir), str(SKILL_ROOT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"pip wheel failed:\n{proc.stdout}\n{proc.stderr}"
    wheels = sorted(wheel_dir.glob("axonflow_agent-2.0.9-*.whl"))
    assert len(wheels) == 1, f"Expected 1 axonflow_agent wheel, found {wheels}"
    with zipfile.ZipFile(wheels[0], "r") as zf:
        names = set(zf.namelist())
        top_level_files = [n for n in names if n.endswith(".dist-info/top_level.txt")]
        meta_files = [n for n in names if n.endswith(".dist-info/METADATA")]
        assert top_level_files and meta_files
        top_levels = {line.strip() for line in zf.read(top_level_files[0]).decode("utf-8").splitlines() if line.strip()}
        assert top_levels == {"axonflow_agent"}
        metadata_text = zf.read(meta_files[0]).decode("utf-8")
        assert "Requires-Dist: axonflow-mea==2.0.9" in metadata_text
        assert "git+https://" not in metadata_text
        assert "axonflow_agent/py.typed" in names
        assert "axonflow_agent/skill_data/SKILL.md" in names
        assert not any(n.endswith(("workflow_overview.png", "workflow_overview.pdf")) for n in names)

    # 3) Playbook 1: fold-local group-specific baseline imputation in SNI-heavy cohort + assay-normalized ranking sort
    rng = np.random.default_rng(20260707)
    deriv_p1 = tmp_path / "deriv_p1_v207"
    (deriv_p1 / "metadata").mkdir(parents=True)
    rec_1, ev_1 = [], []
    # 3 Sham (1 sparse 1-SUA slice with NaN mean_sttc) vs 9 SNI (3 Vehicle, 3 Ketamine, 3 CmpdGood)
    specs_1 = [
        ("sh_1", "Sham", "Vehicle", False),
        ("sh_2", "Sham", "Vehicle", False),
        ("sh_3_sparse", "Sham", "Vehicle", True),
        ("sv_1", "SNI", "Vehicle", False),
        ("sv_2", "SNI", "Vehicle", False),
        ("sv_3", "SNI", "Vehicle", False),
        ("sk_1", "SNI", "Ketamine", False),
        ("sk_2", "SNI", "Ketamine", False),
        ("sk_3", "SNI", "Ketamine", False),
        ("sc_1", "SNI", "CmpdGood", False),
        ("sc_2", "SNI", "CmpdGood", False),
        ("sc_3", "SNI", "CmpdGood", False),
    ]
    for rid, grp, arm, sparse_1u in specs_1:
        rec_1.append({"recording_id": rid, "recording_path": f"/arch/{rid}.h5", "experimental_unit_id": rid, "subject_id": rid, "group": grp, "treatment_arm": arm})
        ev_1.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                {"recording_id": rid, "event_id": "e2", "phase": "drug_post", "condition": arm, "role": "drug", "start_s": 60.0, "stop_s": 120.0},
            ]
        )
        b_hz = 2.0 if grp == "Sham" else 8.0
        p_hz = 2.0 if grp == "Sham" else (2.2 if arm in {"Ketamine", "CmpdGood"} else 7.8)
        coords_r = [("u1", 0.0, 0.0)] if sparse_1u else [("u1", 0.0, 0.0), ("u2", 50.0, 0.0), ("u3", 120.0, 0.0)]
        # Make SNI baseline highly synchronous and Sham baseline asynchronous so Sham vs SNI mean_sttc differs strongly
        if grp == "SNI":
            drv = _poisson_spikes(rng, 0.0, 60.0, b_hz)
            drv_p = _poisson_spikes(rng, 60.0, 120.0, p_hz)
            tr = {
                uid: np.sort(
                    np.concatenate(
                        [
                            drv + rng.normal(0.0, 0.002, size=len(drv)),
                            drv_p + rng.normal(0.0, 0.002, size=len(drv_p)) if arm == "Vehicle" else _poisson_spikes(rng, 60.0, 120.0, p_hz),
                        ]
                    )
                )
                for uid, _, _ in coords_r
            }
            tr = {uid: t[(t >= 0.0) & (t < 120.0)] for uid, t in tr.items()}
        else:
            tr = {
                uid: np.sort(np.concatenate([_poisson_spikes(rng, 0.0, 60.0, b_hz), _poisson_spikes(rng, 60.0, 120.0, p_hz)]))
                for uid, _, _ in coords_r
            }
        _write_curated_recording(deriv_p1, rid, coords_r, tr, duration_s=120.0)
    pd.DataFrame(rec_1).to_csv(deriv_p1 / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_1).to_csv(deriv_p1 / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_p1, sorter="kilosort4")

    out_p1 = tmp_path / "out_p1_v207"
    # This simulated assay specifies Ketamine as its positive reference.
    sni_ketamine_rescue_screen.run_sni_ketamine_rescue_screen(
        deriv_p1, out_p1, minimum_n_for_test=4, reference_rescue_arm="Ketamine"
    )
    audit_1 = json.loads((out_p1 / "disease_rescue_model_audit.json").read_text(encoding="utf-8"))
    assert audit_1["baseline_imputation_scope"] == "fold_local_class_balanced_blind_midpoint"
    assert audit_1["baseline_imputed_cells_by_feature"].get("mean_sttc", 0) == 1
    val_cli = runner.invoke(agent_cli_app, ["validate", str(out_p1), "--bundle", str(deriv_p1)])
    assert val_cli.exit_code == 0, val_cli.stdout
    rank_1 = pd.read_parquet(out_p1 / "compound_rescue_ranking.parquet")
    sni_norm_scores = rank_1.loc[rank_1["group"] == "SNI", "median_rescue_score_assay_normalized"].to_numpy(float)
    assert np.all(np.diff(sni_norm_scores) <= 1e-12)

    # 4) Playbook 2: overlapping sliding windows do not inflate epoch valid_duration_s / n_spikes + rapid kinetics interpolation
    deriv_p2 = tmp_path / "deriv_p2_v207"
    (deriv_p2 / "metadata").mkdir(parents=True)
    rec_2, ev_2 = [], []
    for idx in range(1, 5):
        rid = f"pk_{idx}"
        rec_2.append({"recording_id": rid, "recording_path": f"/arch/{rid}.h5", "experimental_unit_id": rid, "subject_id": rid, "group": "WT"})
        ev_2.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 90.0},
                {"recording_id": rid, "event_id": "e2", "phase": "drug", "condition": "DRG", "role": "drug", "start_s": 90.0, "stop_s": 180.0},
                {"recording_id": rid, "event_id": "e3", "phase": "washout", "condition": "ACSF", "role": "washout", "start_s": 180.0, "stop_s": 270.0},
            ]
        )
        sp = np.concatenate([_deterministic_spikes(0.0, 90.0, 4.0), _deterministic_spikes(90.0, 180.0, 1.0), _deterministic_spikes(180.0, 270.0, 4.0)])
        _write_curated_recording(deriv_p2, rid, [("u1", 0.0, 0.0), ("u2", 50.0, 0.0)], {"u1": sp, "u2": sp}, duration_s=270.0)
    pd.DataFrame(rec_2).to_csv(deriv_p2 / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_2).to_csv(deriv_p2 / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_p2, sorter="kilosort4")

    out_p2 = tmp_path / "out_p2_v207"
    sliding_window_pkpd.run_sliding_window_pkpd(deriv_p2, out_p2, window_s=30.0, step_s=10.0, detrend_method="none", minimum_n_for_test=4)
    epochs_p2 = pd.read_parquet(out_p2 / "subject_epoch_summary.parquet")
    base_ep = epochs_p2.loc[epochs_p2["analysis_label"] == "baseline"]
    assert (base_ep["valid_duration_s"] <= 90.0 + 1e-6).all()
    assert (base_ep["n_spikes"] <= 360.0 + 1e-6).all()

    t_rapid = np.array([15.0, 45.0, 75.0, 105.0])
    y_rapid = -2.0 * (1.0 - np.exp(-t_rapid / 5.0))
    tau_rapid = sliding_window_pkpd._fit_mono_exponential_tau(t_rapid, y_rapid)
    assert np.isfinite(tau_rapid) and tau_rapid == pytest.approx(5.0, rel=0.20)

    rapid_df = pd.DataFrame(
        [
            {"pkpd_epoch": "baseline", "start_s": 0.0, "stop_s": 30.0, "center_s": 15.0, "valid_duration_s": 30.0, "firing_rate_hz": 4.0, "firing_rate_hz_baseline": 4.0, "firing_rate_hz_log2fc_vs_baseline": 0.0},
            {"pkpd_epoch": "drug", "start_s": 30.0, "stop_s": 60.0, "center_s": 45.0, "valid_duration_s": 30.0, "firing_rate_hz": 1.0, "firing_rate_hz_baseline": 4.0, "firing_rate_hz_log2fc_vs_baseline": -2.0},
            {"pkpd_epoch": "drug", "start_s": 60.0, "stop_s": 90.0, "center_s": 75.0, "valid_duration_s": 30.0, "firing_rate_hz": 1.0, "firing_rate_hz_baseline": 4.0, "firing_rate_hz_log2fc_vs_baseline": -2.0},
        ]
    )
    kin_rapid = sliding_window_pkpd._summarize_entity_kinetics(rapid_df, effect_col="firing_rate_hz_log2fc_vs_baseline")
    assert kin_rapid["t50_onset_s"] == pytest.approx(7.5, abs=0.5)

    # 5) Playbook 3: active_to_array_rg_ratio and survivorship-free common_pair_*_mean_sttc
    deriv_p3 = tmp_path / "deriv_p3_v207"
    (deriv_p3 / "metadata").mkdir(parents=True)
    rec_3, ev_3 = [], []
    coords_3 = [
        ("u_loc1", 0.0, 0.0),
        ("u_loc2", 80.0, 0.0),
        ("u_long_surv", 700.0, 0.0),
        ("u_long_drop", 800.0, 100.0),
    ]
    for idx in range(1, 5):
        rid = f"sp_{idx}"
        rec_3.append({"recording_id": rid, "recording_path": f"/arch/{rid}.h5", "experimental_unit_id": rid, "subject_id": rid, "group": "WT"})
        ev_3.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 90.0},
                {"recording_id": rid, "event_id": "e2", "phase": "drug", "condition": "DRG", "role": "drug", "start_s": 90.0, "stop_s": 180.0},
            ]
        )
        base_sync = _poisson_spikes(rng, 0.0, 90.0, 4.0)
        drug_sync = _poisson_spikes(rng, 90.0, 180.0, 4.0)
        both_sync = np.sort(np.concatenate([base_sync, drug_sync]))
        tr_3 = {
            "u_loc1": both_sync,
            "u_loc2": np.clip(both_sync + 0.002, 0.0, 179.99),
            "u_long_surv": np.clip(both_sync + 0.003, 0.0, 179.99),
            # Fires asynchronously in baseline, silenced in drug -> excluded from common_pair_*!
            "u_long_drop": _poisson_spikes(rng, 0.0, 90.0, 4.0),
        }
        _write_curated_recording(deriv_p3, rid, coords_3, tr_3, duration_s=180.0)
    pd.DataFrame(rec_3).to_csv(deriv_p3 / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_3).to_csv(deriv_p3 / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_p3, sorter="kilosort4")

    out_p3 = tmp_path / "out_p3_v207"
    spatial_distance_coupling.run_spatial_distance_coupling(deriv_p3, out_p3, minimum_n_for_test=4)
    ok_3, iss_3 = validate_custom_analysis.validate_custom_analysis_dir(out_p3, deriv_p3)
    assert ok_3, f"Playbook 3 v2.0.7 failed validator: {iss_3}"
    rec_sp3 = pd.read_parquet(out_p3 / "recording_spatial_coupling_summary.parquet")
    assert {"routed_array_radius_gyration_um", "active_to_array_rg_ratio", "n_common_estimable_pairs", "common_pair_short_local_mean_sttc", "common_pair_long_range_mean_sttc"} <= set(rec_sp3.columns)
    assert (rec_sp3["n_common_estimable_pairs"] == 3).all()  # only pairs among (u_loc1, u_loc2, u_long_surv)
    assert rec_sp3["active_to_array_rg_ratio"].notna().all()
    # Surviving long-range pair stays highly synchronous across BOTH baseline and drug (zero survivorship drift!)
    assert (rec_sp3["common_pair_long_range_mean_sttc"] > 0.85).all()
    contrasts_sp3 = pd.read_parquet(out_p3 / "subject_spatial_coupling_contrasts.parquet")
    assert {"common_pair_short_local_mean_sttc", "common_pair_long_range_mean_sttc", "active_to_array_rg_ratio"} <= set(
        contrasts_sp3["endpoint"].astype(str)
    )


def test_round1_audit_agent_cli_security_and_playbook_contracts(tmp_path: Path) -> None:
    """Round 1 regression tests: install_skill symlink defense, doctor/list-playbooks CLI, and playbook scientific contracts."""
    from typer.testing import CliRunner

    runner = CliRunner()

    # 1) CLI doctor --json and list-playbooks --json
    doc_res = runner.invoke(agent_cli_app, ["doctor", "--json"])
    assert doc_res.exit_code == 0, doc_res.stdout
    doc_payload = json.loads(doc_res.stdout)
    assert doc_payload["healthy"] is True
    assert doc_payload["versions_aligned"] is True
    assert doc_payload["axonflow_agent_version"] == "2.0.9"
    assert doc_payload["axonflow_mea_version"] == "2.0.9"

    pb_res = runner.invoke(agent_cli_app, ["list-playbooks", "--json"])
    assert pb_res.exit_code == 0, pb_res.stdout
    pb_payload = json.loads(pb_res.stdout)
    assert len(pb_payload["playbooks"]) == 5

    # 2) install_skill symlink defense (symlink dest, symlink intermediate parent, interior symlink) + standalone playbook overlay
    real_target = tmp_path / "real_target"
    real_target.mkdir()
    sym_dest = tmp_path / "sym_dest"
    sym_dest.symlink_to(real_target)
    with pytest.raises(ValueError, match="symlink"):
        axonflow_agent.install_skill(dest=sym_dest)

    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_target)
    with pytest.raises(ValueError, match="symlink"):
        axonflow_agent.install_skill(dest=sym_parent / "nested_skill")

    existing_dir = tmp_path / "existing_with_interior_symlink"
    existing_dir.mkdir()
    (existing_dir / "escape").symlink_to(real_target)
    with pytest.raises(ValueError, match="symlink"):
        axonflow_agent.install_skill(dest=existing_dir, force=True)

    clean_install = tmp_path / "clean_skill_install"
    installed = axonflow_agent.install_skill(dest=clean_install)
    # Standalone playbook overlay replaces 40-line shim with full self-contained playbook (>10 KB)
    pb1_installed = installed / "playbooks" / "sni_ketamine_rescue_screen.py"
    assert pb1_installed.stat().st_size > 10_000
    assert "def run_sni_ketamine_rescue_screen" in pb1_installed.read_text(encoding="utf-8")

    # 3) Playbook 1: washout/viability stage separation takes priority over unselected_phase
    assert (
        sni_ketamine_rescue_screen._canonical_stage_label(
            pd.Series({"recording_id": "r1", "event_id": "e3", "phase": "washout_post", "role": "washout"}),
            set(),
            None,
            "drug_10uM",
        )
        == "washout"
    )
    assert (
        sni_ketamine_rescue_screen._canonical_stage_label(
            pd.Series({"recording_id": "r1", "event_id": "e4", "phase": "high_k_viability", "role": "viability_positive_control"}),
            set(),
            None,
            "drug_10uM",
        )
        == "viability"
    )

    # 4) Playbook 2: masked-transition left-censoring and flat-plateau guard emit NaN t50/tau
    left_censored_df = pd.DataFrame(
        [
            {"pkpd_epoch": "baseline", "start_s": 0.0, "stop_s": 30.0, "center_s": 15.0, "valid_duration_s": 30.0, "firing_rate_hz": 4.0, "firing_rate_hz_baseline": 4.0, "firing_rate_hz_log2fc_vs_baseline": 0.0},
            # Drug starts at 30 s, [30, 60) was masked (non-estimable NaN row preserved by Playbook 2) -> first finite window starts at 60 s!
            {"pkpd_epoch": "drug", "start_s": 30.0, "stop_s": 60.0, "center_s": 45.0, "valid_duration_s": 0.0, "firing_rate_hz": np.nan, "firing_rate_hz_baseline": 4.0, "firing_rate_hz_log2fc_vs_baseline": np.nan},
            {"pkpd_epoch": "drug", "start_s": 60.0, "stop_s": 90.0, "center_s": 75.0, "valid_duration_s": 30.0, "firing_rate_hz": 1.0, "firing_rate_hz_baseline": 4.0, "firing_rate_hz_log2fc_vs_baseline": -2.0},
            {"pkpd_epoch": "drug", "start_s": 90.0, "stop_s": 120.0, "center_s": 105.0, "valid_duration_s": 30.0, "firing_rate_hz": 1.0, "firing_rate_hz_baseline": 4.0, "firing_rate_hz_log2fc_vs_baseline": -2.0},
        ]
    )
    kin_lc = sliding_window_pkpd._summarize_entity_kinetics(
        left_censored_df, effect_col="firing_rate_hz_log2fc_vs_baseline"
    )
    assert np.isnan(kin_lc["t50_onset_s"])
    assert np.isnan(kin_lc["tau_exp_onset_s"])
    # Flat-plateau drug trajectory with 0 variance across observed drug bins must also yield NaN tau
    assert np.isnan(
        sliding_window_pkpd._fit_mono_exponential_tau(
            np.array([15.0, 45.0, 75.0]), np.array([-2.0, -2.0, -2.0]), y_pre=0.0, first_window_start_rel_s=0.0
        )
    )


def test_round2_audit_playbook_security_kinetics_and_pairing_contracts(tmp_path: Path) -> None:
    """Round 2 regression tests: safe output dirs, catalog filenames, paired rescue ranking, flat-plateau r2_obs guard, washout tautology withholding, and spatial geometry/challenge guards."""
    from typer.testing import CliRunner

    from axonflow_agent.playbooks import sliding_window_pkpd as pb2_mod
    from axonflow_agent.playbooks import sni_ketamine_rescue_screen as pb1_mod
    from axonflow_agent.playbooks import spatial_distance_coupling as pb3_mod

    runner = CliRunner()

    # 1) Playbook catalog filenames match actual outputs
    pb_res = runner.invoke(agent_cli_app, ["list-playbooks", "--json"])
    assert pb_res.exit_code == 0, pb_res.stdout
    catalog = {item["cli_command"]: set(item["primary_outputs"]) for item in json.loads(pb_res.stdout)["playbooks"]}
    assert "vehicle_did_contrasts.parquet" in catalog["axonflow-agent rescue-screen"]
    assert {
        "unit_sliding_pkpd_timecourse.parquet",
        "subject_pkpd_kinetics.parquet",
        "subject_pkpd_contrasts.parquet",
    } <= catalog["axonflow-agent sliding-pkpd"]

    # 2) _validate_safe_output_dir rejects symlinks, derivatives root, and canonical subtrees while permitting custom_analysis
    deriv_dir = tmp_path / "proj" / "derivatives"
    (deriv_dir / "recordings").mkdir(parents=True)
    for bad_out in (deriv_dir, deriv_dir / "recordings", deriv_dir / "metadata", deriv_dir / "group", tmp_path):
        with pytest.raises(ValueError, match="unsafe directory"):
            pb1_mod._validate_safe_output_dir(bad_out, deriv_dir)
    sym_out = tmp_path / "sym_out"
    sym_out.symlink_to(tmp_path / "proj")
    with pytest.raises(ValueError, match="symlink"):
        pb2_mod._validate_safe_output_dir(sym_out, deriv_dir)
    safe_out = pb3_mod._validate_safe_output_dir(deriv_dir / "custom_analysis" / "out", deriv_dir)
    assert safe_out == (deriv_dir / "custom_analysis" / "out").resolve()
    # install_skill rejects CWD/home ancestors
    with pytest.raises(ValueError, match="unsafe destination"):
        axonflow_agent.install_skill(dest=Path.home().parent)

    # 3) Playbook 2: noisy flat step plateau rejected by r2_obs < 0.25 while true rapid exponential still fits
    t_step = np.array([15.0, 45.0, 75.0, 105.0, 135.0])
    y_noisy_step = np.array([-2.02, -1.96, -2.04, -1.98, -2.00])
    assert np.isnan(
        pb2_mod._fit_mono_exponential_tau(t_step, y_noisy_step, y_pre=0.0, first_window_start_rel_s=0.0)
    )
    t_rapid = np.array([15.0, 45.0, 75.0, 105.0])
    y_rapid = -2.0 * (1.0 - np.exp(-t_rapid / 5.0))
    tau_rapid = pb2_mod._fit_mono_exponential_tau(t_rapid, y_rapid)
    assert np.isfinite(tau_rapid) and tau_rapid == pytest.approx(5.0, rel=0.20)

    # 4) Playbook 2: baseline_washout_linear withholds tautological (baseline, washout) on detrended endpoint + restores bool dtypes
    deriv_pk = tmp_path / "deriv_pk_r2"
    (deriv_pk / "metadata").mkdir(parents=True)
    rec_pk, ev_pk = [], []
    for idx in range(1, 5):
        rid = f"pk_r2_{idx}"
        rec_pk.append({"recording_id": rid, "recording_path": f"/arch/{rid}.h5", "experimental_unit_id": rid, "subject_id": rid, "group": "WT"})
        ev_pk.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 90.0},
                {"recording_id": rid, "event_id": "e2", "phase": "drug", "condition": "DRG", "role": "drug", "start_s": 90.0, "stop_s": 180.0},
                {"recording_id": rid, "event_id": "e3", "phase": "washout", "condition": "ACSF", "role": "washout", "start_s": 180.0, "stop_s": 270.0},
            ]
        )
        sp = np.concatenate([_deterministic_spikes(0.0, 90.0, 4.0), _deterministic_spikes(90.0, 180.0, 1.5), _deterministic_spikes(180.0, 270.0, 3.0)])
        _write_curated_recording(deriv_pk, rid, [("u1", 0.0, 0.0), ("u2", 50.0, 0.0)], {"u1": sp, "u2": sp}, duration_s=270.0)
    pd.DataFrame(rec_pk).to_csv(deriv_pk / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_pk).to_csv(deriv_pk / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_pk, sorter="kilosort4")

    out_pk = tmp_path / "out_pk_r2"
    sliding_window_pkpd.run_sliding_window_pkpd(
        deriv_pk,
        out_pk,
        window_s=30.0,
        step_s=15.0,
        detrend_method="baseline_washout_linear",
        minimum_n_for_test=4,
    )
    unit_pk = pd.read_parquet(out_pk / "unit_sliding_pkpd_timecourse.parquet")
    assert pd.api.types.is_bool_dtype(unit_pk["estimable"])
    assert pd.api.types.is_bool_dtype(unit_pk["is_partial_window"])
    ctr_pk = pd.read_parquet(out_pk / "subject_pkpd_contrasts.parquet")
    taut_rows = ctr_pk.loc[
        (ctr_pk["endpoint"] == "firing_rate_hz_detrended_log2fc")
        & (ctr_pk["reference"] == "baseline")
        & (ctr_pk["comparison"] == "washout")
    ]
    assert not taut_rows.empty
    assert taut_rows["p_value"].isna().all()
    assert (taut_rows["test_status"] == "withheld_washout_anchor_tautology").all()

    # 5) Playbook 1: paired within-subject split-slice rescue ranking uses paired Wilcoxon + emits subject & trajectory counts
    deriv_pb1 = tmp_path / "deriv_pb1_r2"
    (deriv_pb1 / "metadata").mkdir(parents=True)
    rec_1, ev_1 = [], []
    for i in range(1, 5):
        # Sham baseline subjects (4)
        rid_s = f"sham_{i}"
        rec_1.append({"recording_id": rid_s, "recording_path": f"/arch/{rid_s}.h5", "experimental_unit_id": rid_s, "subject_id": rid_s, "group": "Sham", "treatment_arm": "Vehicle"})
        ev_1.extend(
            [
                {"recording_id": rid_s, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                {"recording_id": rid_s, "event_id": "e2", "phase": "drug_veh", "condition": "Veh", "role": "drug", "start_s": 60.0, "stop_s": 120.0},
            ]
        )
        sp_s = _deterministic_spikes(0.0, 120.0, 2.0)
        _write_curated_recording(deriv_pb1, rid_s, [("u1", 0.0, 0.0), ("u2", 50.0, 0.0)], {"u1": sp_s, "u2": sp_s}, duration_s=120.0)
        # SNI paired split-slice subjects (each animal sni_i has BOTH Vehicle and Ketamine slices!)
        for arm, post_hz in (("Vehicle", 8.0), ("Ketamine", 2.2)):
            rid = f"sni_{i}_{arm}"
            rec_1.append({"recording_id": rid, "recording_path": f"/arch/{rid}.h5", "experimental_unit_id": rid, "subject_id": f"sni_subj_{i}", "group": "SNI", "treatment_arm": arm})
            ev_1.extend(
                [
                    {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                    {"recording_id": rid, "event_id": "e2", "phase": f"drug_{arm}", "condition": arm, "role": "drug", "start_s": 60.0, "stop_s": 120.0},
                ]
            )
            sp_d = np.concatenate([_deterministic_spikes(0.0, 60.0, 8.0), _deterministic_spikes(60.0, 120.0, post_hz)])
            _write_curated_recording(deriv_pb1, rid, [("u1", 0.0, 0.0), ("u2", 50.0, 0.0)], {"u1": sp_d, "u2": sp_d}, duration_s=120.0)
    pd.DataFrame(rec_1).to_csv(deriv_pb1 / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_1).to_csv(deriv_pb1 / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_pb1, sorter="kilosort4")

    out_pb1 = tmp_path / "out_pb1_r2"
    res_pb1 = sni_ketamine_rescue_screen.run_sni_ketamine_rescue_screen(deriv_pb1, out_pb1, minimum_n_for_test=4)
    assert res_pb1["n_scored_subjects"] == 8
    assert res_pb1["n_scored_trajectories"] == 12
    rank_pb1 = pd.read_parquet(out_pb1 / "compound_rescue_ranking.parquet")
    ket_row = rank_pb1.loc[(rank_pb1["group"] == "SNI") & (rank_pb1["treatment_arm"] == "Ketamine")].iloc[0]
    assert int(ket_row["n_paired_subjects"]) == 4
    assert int(ket_row["n_vehicle_subjects"]) == 4
    assert ket_row["vs_vehicle_test_status"] == "tested_paired_wilcoxon_vs_vehicle"
    assert "```text" in (out_pb1 / "report.md").read_text(encoding="utf-8")

    # 6) Playbook 3: channel_id "42.0" normalization + unknown_geometry excluded from pair count + challenge_depolarizing excluded from common pairs
    deriv_pb3 = tmp_path / "deriv_pb3_r2"
    (deriv_pb3 / "metadata").mkdir(parents=True)
    pd.DataFrame([{"recording_id": "sp_r2", "recording_path": "/arch/sp_r2.h5", "experimental_unit_id": "sp_r2", "subject_id": "sp_r2", "group": "WT"}]).to_csv(
        deriv_pb3 / "metadata" / "recordings.csv", index=False
    )
    pd.DataFrame(
        [
            {"recording_id": "sp_r2", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "sp_r2", "event_id": "e2", "phase": "kcl_challenge", "condition": "HighK", "role": "challenge_depolarizing", "start_s": 60.0, "stop_s": 120.0},
        ]
    ).to_csv(deriv_pb3 / "metadata" / "events.csv", index=False)
    sp_sync = _deterministic_spikes(0.0, 60.0, 4.0)
    _write_curated_recording(
        deriv_pb3,
        "sp_r2",
        [("u1", 0.0, 0.0), ("u2", 80.0, 0.0), ("u3", np.nan, np.nan)],
        {"u1": sp_sync, "u2": np.clip(sp_sync + 0.002, 0.0, 59.9), "u3": np.clip(sp_sync + 0.003, 0.0, 59.9)},
        duration_s=120.0,
    )
    # Give u1 channel_id "42.0" and channel_qc_effective "42" with NaN unit coords to test normalize_id_series fallback
    sua_r2 = deriv_pb3 / "recordings" / "sp_r2" / "spikes" / "kilosort4" / "sua"
    art_r2 = deriv_pb3 / "recordings" / "sp_r2" / "artifacts"
    qc_tbl = pd.read_parquet(art_r2 / "channel_qc_effective.parquet")
    qc_tbl.loc[0, "channel_id"] = "42"
    qc_tbl.to_parquet(art_r2 / "channel_qc_effective.parquet", index=False)
    qm_cur = pd.read_parquet(sua_r2 / "unit_quality_metrics_manual_curated.parquet")
    qm_cur["extremum_channel_id"] = ["42.0", "1", "999"]
    qm_cur.loc[0, ["x_um", "y_um"]] = np.nan
    qm_cur.to_parquet(sua_r2 / "unit_quality_metrics_manual_curated.parquet", index=False)
    freeze_canonical_bundle(deriv_pb3, sorter="kilosort4")

    out_pb3 = tmp_path / "out_pb3_r2"
    spatial_distance_coupling.run_spatial_distance_coupling(deriv_pb3, out_pb3, minimum_n_for_test=4)
    rec_sp = pd.read_parquet(out_pb3 / "recording_spatial_coupling_summary.parquet")
    base_sp = rec_sp.loc[rec_sp["event_id"] == "e1"].iloc[0]
    # Only (u1, u2) has known geometry (u1 resolved via "42.0"->"42"; u3 has unknown_geometry and is excluded!)
    assert int(base_sp["n_estimable_pairs"]) == 1
    # High-K challenge_depolarizing (where u1/u2 are silent) does NOT drop (u1, u2) from common_pair_keys!
    assert int(base_sp["n_common_estimable_pairs"]) == 1


def test_round3_audit_playbook_contracts_overlap_bias_custom_arm_and_spatial_bounds(tmp_path: Path) -> None:
    """Round 3 regressions: TMPDIR safety, Playbook 1 custom --arm-column validator parity & zero-centered partially-paired ranking, Playbook 2 overlap baseline normalization & per-channel estimable isolation, and Playbook 3 sttc_dt_s & high-asymptote lambda bounds."""
    import tempfile

    from maxone_mea.downstream import validate_custom_analysis_dir

    from axonflow_agent.playbooks import sliding_window_pkpd as pb2_mod
    from axonflow_agent.playbooks import sni_ketamine_rescue_screen as pb1_mod
    from axonflow_agent.playbooks import spatial_distance_coupling as pb3_mod

    # 1) TMPDIR blocked by install_skill and all 3 playbooks' _validate_safe_output_dir
    tmp_root = Path(tempfile.gettempdir())
    deriv_dummy = tmp_path / "proj" / "derivatives"
    deriv_dummy.mkdir(parents=True)
    with pytest.raises(ValueError, match="unsafe destination"):
        axonflow_agent.install_skill(dest=tmp_root)
    for mod in (pb1_mod, pb2_mod, pb3_mod):
        with pytest.raises(ValueError, match="unsafe directory"):
            mod._validate_safe_output_dir(tmp_root, deriv_dummy)

    # 2) Playbook 1: custom --arm-column on split-slice cohort passes validate_custom_analysis_dir
    deriv_carm = tmp_path / "deriv_pb1_r3"
    (deriv_carm / "metadata").mkdir(parents=True)
    rec_rows, ev_rows = [], []
    for i in range(1, 5):
        rid_s = f"sham_{i}"
        rec_rows.append({"recording_id": rid_s, "recording_path": f"/arch/{rid_s}.h5", "experimental_unit_id": rid_s, "subject_id": rid_s, "group": "Sham", "compound_arm": "Vehicle"})
        ev_rows.extend(
            [
                {"recording_id": rid_s, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                {"recording_id": rid_s, "event_id": "e2", "phase": "vehicle", "condition": "Veh", "start_s": 60.0, "stop_s": 120.0},
            ]
        )
        sp_s = _deterministic_spikes(0.0, 120.0, 2.0)
        _write_curated_recording(deriv_carm, rid_s, [("u1", 0.0, 0.0), ("u2", 50.0, 0.0)], {"u1": sp_s, "u2": sp_s}, duration_s=120.0)
        for arm, post_hz in (("Vehicle", 8.0), ("Ketamine", 2.1)):
            rid = f"sni_{i}_{arm}"
            rec_rows.append({"recording_id": rid, "recording_path": f"/arch/{rid}.h5", "experimental_unit_id": rid, "subject_id": f"sni_subj_{i}", "group": "SNI", "compound_arm": arm})
            ev_rows.extend(
                [
                    {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                    {"recording_id": rid, "event_id": "e2", "phase": f"drug_{arm}", "condition": arm, "role": "drug", "start_s": 60.0, "stop_s": 120.0},
                ]
            )
            sp_d = np.concatenate([_deterministic_spikes(0.0, 60.0, 8.0), _deterministic_spikes(60.0, 120.0, post_hz)])
            _write_curated_recording(deriv_carm, rid, [("u1", 0.0, 0.0), ("u2", 50.0, 0.0)], {"u1": sp_d, "u2": sp_d}, duration_s=120.0)
    # Add 1 extra unpaired Vehicle SNI subject to exercise one-sided unmatched paired-block fallback
    rec_rows.append({"recording_id": "sni_extra_veh", "recording_path": "/arch/sni_extra_veh.h5", "experimental_unit_id": "sni_extra_veh", "subject_id": "sni_subj_extra", "group": "SNI", "compound_arm": "Vehicle"})
    ev_rows.extend(
        [
            {"recording_id": "sni_extra_veh", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "sni_extra_veh", "event_id": "e2", "phase": "vehicle", "condition": "Veh", "start_s": 60.0, "stop_s": 120.0},
        ]
    )
    sp_ex = _deterministic_spikes(0.0, 120.0, 8.0)
    _write_curated_recording(deriv_carm, "sni_extra_veh", [("u1", 0.0, 0.0), ("u2", 50.0, 0.0)], {"u1": sp_ex, "u2": sp_ex}, duration_s=120.0)
    pd.DataFrame(rec_rows).to_csv(deriv_carm / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv_carm / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_carm, sorter="kilosort4")

    out_carm = tmp_path / "out_pb1_r3"
    sni_ketamine_rescue_screen.run_sni_ketamine_rescue_screen(
        deriv_carm, out_carm, arm_column="compound_arm", minimum_n_for_test=4
    )
    ok_carm, issues_carm = validate_custom_analysis_dir(out_carm, deriv_carm)
    assert ok_carm, f"Custom --arm-column output failed validator: {issues_carm}"
    rank_carm = pd.read_parquet(out_carm / "compound_rescue_ranking.parquet")
    ket_carm = rank_carm.loc[(rank_carm["group"] == "SNI") & (rank_carm["compound_arm"] == "Ketamine")].iloc[0]
    assert ket_carm["vs_vehicle_test_status"] == "tested_paired_wilcoxon_unpaired_excluded_vs_vehicle"

    # 3) Playbook 2: overlapping-window baseline normalization does NOT double-count overlapping windows
    # & local channel glitch does NOT wipe unaffected clean units' estimable flag
    deriv_pk3 = tmp_path / "deriv_pk_r3"
    (deriv_pk3 / "metadata").mkdir(parents=True)
    pd.DataFrame(
        [
            {"recording_id": "pk_r3", "recording_path": "/arch/pk_r3.h5", "experimental_unit_id": "pk_r3", "subject_id": "pk_r3", "group": "WT", "treatment_arm": "Drug"},
            {"recording_id": "pk_r3_veh0", "recording_path": "/arch/pk_r3_veh0.h5", "experimental_unit_id": "pk_r3_veh0", "subject_id": "pk_r3_veh0", "group": "WT", "treatment_arm": "Vehicle"},
        ]
    ).to_csv(deriv_pk3 / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(
        [
            {"recording_id": "pk_r3", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 120.0},
            {"recording_id": "pk_r3", "event_id": "e2", "phase": "drug", "condition": "DRG", "role": "drug", "start_s": 120.0, "stop_s": 240.0},
            {"recording_id": "pk_r3_veh0", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 120.0},
            {"recording_id": "pk_r3_veh0", "event_id": "e2", "phase": "vehicle", "condition": "Veh", "start_s": 120.0, "stop_s": 240.0},
        ]
    ).to_csv(deriv_pk3 / "metadata" / "events.csv", index=False)
    # 10 Hz in [0,30) U [90,120) and 2 Hz in [30,90) -> exact baseline mean = 6.0 Hz (overlap bug yielded 4.67 Hz!)
    sp_nonunif = np.concatenate(
        [
            _deterministic_spikes(0.0, 30.0, 10.0),
            _deterministic_spikes(30.0, 90.0, 2.0),
            _deterministic_spikes(90.0, 120.0, 10.0),
            _deterministic_spikes(120.0, 240.0, 2.0),
        ]
    )
    # Local 40 s mask on channel 1 (u2) during [120, 160) should make u2 non-estimable on [120, 180) only if >30s masked, while u1 (ch 0) stays estimable!
    _write_curated_recording(
        deriv_pk3,
        "pk_r3",
        [("u1", 0.0, 0.0), ("u2", 50.0, 0.0)],
        {"u1": sp_nonunif, "u2": sp_nonunif},
        duration_s=240.0,
        bad_intervals_rows=[{"recording_id": "pk_r3", "channel_id": "1", "start_s": 120.0, "stop_s": 160.0, "reason": "sat", "source": "scan"}],
    )
    # Vehicle recording has good channels but 0 curated SUA units -> detrend_method="auto" must cleanly fall back to "none"
    _write_curated_recording(deriv_pk3, "pk_r3_veh0", [("u_noise", 0.0, 0.0)], {}, duration_s=240.0)
    sua_veh0 = deriv_pk3 / "recordings" / "pk_r3_veh0" / "spikes" / "kilosort4" / "sua"
    auto_v0 = pd.read_parquet(sua_veh0 / AUTOMATIC_METRICS_NAME)
    auto_v0["quality_tier"] = "multi_unit_or_noise"
    auto_v0.to_parquet(sua_veh0 / AUTOMATIC_METRICS_NAME, index=False)
    cur_v0 = auto_v0.copy()
    cur_v0[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(sua_veh0 / AUTOMATIC_METRICS_NAME)
    cur_v0.to_parquet(sua_veh0 / CURATED_METRICS_NAME, index=False)
    freeze_canonical_bundle(deriv_pk3, sorter="kilosort4")

    out_pk3 = tmp_path / "out_pk_r3"
    res_pk3 = sliding_window_pkpd.run_sliding_window_pkpd(
        deriv_pk3, out_pk3, window_s=60.0, step_s=10.0, detrend_method="auto", minimum_n_for_test=4
    )
    assert res_pk3["detrend_method_applied"] == "none"
    tc_pk3 = pd.read_parquet(out_pk3 / "unit_sliding_pkpd_timecourse.parquet")
    u1_base = tc_pk3.loc[tc_pk3["unit_id"] == "u1", "firing_rate_hz_baseline"].iloc[0]
    assert float(u1_base) == pytest.approx(6.0, rel=0.03)
    w_drug0 = tc_pk3.loc[(tc_pk3["pkpd_epoch"] == "drug") & (tc_pk3["start_s"] == 120.0)].set_index("unit_id")
    assert bool(w_drug0.loc["u1", "estimable"]) is True
    assert np.isfinite(w_drug0.loc["u1", "firing_rate_hz"])
    assert bool(w_drug0.loc["u2", "estimable"]) is False
    assert np.isnan(w_drug0.loc["u2", "firing_rate_hz"])

    # 4) Playbook 3: sttc_dt_s <= 0 validation + high-asymptote c_inf=0.65 exponential decay fit
    with pytest.raises(ValueError, match="sttc_dt_s"):
        pb3_mod.run_spatial_distance_coupling(deriv_pk3, tmp_path / "out_pb3_bad", sttc_dt_s=0.0)
    d_arr = np.linspace(20.0, 1200.0, 24)
    sttc_hi = 0.65 + 0.25 * np.exp(-d_arr / 200.0)
    lam_hi = pb3_mod._estimate_exponential_decay_lambda_um(d_arr, sttc_hi)
    assert np.isfinite(lam_hi) and lam_hi == pytest.approx(200.0, rel=0.05)


def test_round4_playbooks_edge_cases_and_manifest_contracts(tmp_path: Path) -> None:
    """Round 4 regressions across all 3 standalone AxonFlow-Agent playbooks."""
    import json

    from maxone_mea.downstream.validator import validate_custom_analysis_dir

    from axonflow_agent.playbooks import sliding_window_pkpd as pb2_mod
    from axonflow_agent.playbooks import sni_ketamine_rescue_screen as pb1_mod
    from axonflow_agent.playbooks import spatial_distance_coupling as pb3_mod

    # 1) Playbook 1: explicit post_phase matching washout name overrides washout heuristic + parameter validation
    row_wash = pd.Series(
        {"recording_id": "r1", "event_id": "e3", "phase": "washout_after_KET", "condition": "ACSF", "role": "washout"}
    )
    assert pb1_mod._canonical_stage_label(row_wash, set(), None, "washout_after_KET") == "post_treatment"
    for bad_kw in (
        {"hypersynchrony_z_max": 0.0},
        {"hypersynchrony_z_max": float("nan")},
        {"silence_floor_fraction_of_healthy": -0.1},
        {"weights": (0.0, 0.0, 0.0, 1.0)},
    ):
        with pytest.raises(ValueError):
            pb1_mod.run_sni_ketamine_rescue_screen(tmp_path, tmp_path / "bad_pb1", **bad_kw)  # type: ignore[arg-type]

    # 2) Build an early-stopped cohort (duration=120s, but protocol declares terminal washout [120, 180) beyond recording!)
    deriv = tmp_path / "deriv_r4_early_stop"
    (deriv / "metadata").mkdir(parents=True)
    coords = [("u1", 10.0, 10.0), ("u2", 80.0, 20.0), ("u3", 300.0, 200.0)]
    rec_rows, ev_rows = [], []
    specs = [
        ("sh1", "Sham", "Vehicle", 2.0, 2.0),
        ("sh2", "Sham", "Vehicle", 2.2, 2.1),
        ("sh3", "Sham", "Vehicle", 1.9, 2.0),
        ("sn1", "SNI", "Vehicle", 6.0, 5.8),
        ("sn2", "SNI", "Ketamine", 6.2, 2.3),
        ("sn3", "SNI", "Ketamine", 5.9, 2.1),
    ]
    for rid, grp, arm, r_b, r_d in specs:
        rec_rows.append(
            {
                "recording_id": rid,
                "recording_path": f"/arch/{rid}.h5",
                "experimental_unit_id": rid,
                "subject_id": rid,
                "group": grp,
                "treatment_arm": arm,
            }
        )
        ev_rows.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline_ACSF", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                {"recording_id": rid, "event_id": "e2", "phase": "drug_main", "condition": arm, "role": "drug", "start_s": 60.0, "stop_s": 120.0},
                # Declared beyond recording end (120..180 on a 120s recording)!
                {"recording_id": rid, "event_id": "e3", "phase": "washout_late", "condition": "ACSF", "role": "washout", "start_s": 120.0, "stop_s": 180.0},
            ]
        )
        sp = np.concatenate([_deterministic_spikes(0.0, 60.0, r_b), _deterministic_spikes(60.0, 120.0, r_d)])
        _write_curated_recording(deriv, rid, coords, {"u1": sp, "u2": sp, "u3": sp}, duration_s=120.0)
    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    # Playbook 1 runs cleanly on early-stopped recording and records baseline_phase/post_phase in manifest
    out_pb1 = tmp_path / "out_pb1_r4"
    pb1_mod.run_sni_ketamine_rescue_screen(
        deriv, out_pb1, baseline_phase="baseline_ACSF", post_phase="drug_main", minimum_n_for_test=4
    )
    ok1, iss1 = validate_custom_analysis_dir(out_pb1, deriv)
    assert ok1, f"Playbook 1 failed validator on early-stopped recording: {iss1}"
    man1 = json.loads((out_pb1 / "run_manifest.json").read_text(encoding="utf-8"))
    assert man1["config"]["baseline_phase"] == "baseline_ACSF"
    assert man1["config"]["post_phase"] == "drug_main"

    # Playbook 2 retains unobservable beyond-recording washout placeholder -> validator passes AND vehicle_arm recorded
    out_pb2 = tmp_path / "out_pb2_r4"
    pb2_mod.run_sliding_window_pkpd(
        deriv, out_pb2, window_s=30.0, step_s=30.0, detrend_method="none", vehicle_arm="Vehicle", minimum_n_for_test=4
    )
    ok2, iss2 = validate_custom_analysis_dir(out_pb2, deriv)
    assert ok2, f"Playbook 2 failed validator on early-stopped recording: {iss2}"
    man2 = json.loads((out_pb2 / "run_manifest.json").read_text(encoding="utf-8"))
    assert man2["config"]["vehicle_arm"] == "Vehicle"
    tc2 = pd.read_parquet(out_pb2 / "unit_sliding_pkpd_timecourse.parquet")
    w_wash = tc2.loc[tc2["parent_event_id"] == "e3"]
    assert not w_wash.empty and not bool(w_wash["estimable"].any())

    # Playbook 3 runs cleanly on early-stopped recording without crashing compute_sttc_edges
    out_pb3 = tmp_path / "out_pb3_r4"
    pb3_mod.run_spatial_distance_coupling(deriv, out_pb3, minimum_n_for_test=4)
    ok3, iss3 = validate_custom_analysis_dir(out_pb3, deriv)
    assert ok3, f"Playbook 3 failed validator on early-stopped recording: {iss3}"


def test_round5_spatial_early_stop_common_pairs_and_blank_phase_fallbacks(tmp_path: Path) -> None:
    """Round 5 regressions: observable common_pair_* on early-stopped recordings & blank/NaN phase fallback in PB1/PB3."""
    from maxone_mea.downstream.validator import validate_custom_analysis_dir

    from axonflow_agent.playbooks import sni_ketamine_rescue_screen as pb1_mod
    from axonflow_agent.playbooks import spatial_distance_coupling as pb3_mod

    deriv = tmp_path / "deriv_r5_blank_phase"
    (deriv / "metadata").mkdir(parents=True)
    coords = [("u1", 10.0, 10.0), ("u2", 50.0, 20.0), ("u3", 300.0, 200.0)]
    rec_rows, ev_rows = [], []
    specs = [
        ("sh1", "Sham", "Vehicle", 2.0, 2.0),
        ("sh2", "Sham", "Vehicle", 2.2, 2.1),
        ("sh3", "Sham", "Vehicle", 1.9, 2.0),
        ("sn1", "SNI", "Vehicle", 6.0, 5.8),
        ("sn2", "SNI", "Ketamine", 6.2, 2.3),
        ("sn3", "SNI", "Ketamine", 5.9, 2.1),
    ]
    for rid, grp, arm, r_b, r_d in specs:
        rec_rows.append(
            {
                "recording_id": rid,
                "recording_path": f"/arch/{rid}.h5",
                "experimental_unit_id": rid,
                "subject_id": rid,
                "group": grp,
                "treatment_arm": arm,
            }
        )
        ev_rows.extend(
            [
                # Optional `phase` omitted (valid 5-column contract + role) + early-stopped washout [120, 180)
                {"recording_id": rid, "event_id": "e1", "condition": "baseline_ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                {"recording_id": rid, "event_id": "e2", "condition": "drug_main", "role": "drug", "start_s": 60.0, "stop_s": 120.0},
                {"recording_id": rid, "event_id": "e3", "condition": "washout_late", "role": "washout", "start_s": 120.0, "stop_s": 180.0},
            ]
        )
        sp = np.concatenate([_deterministic_spikes(0.0, 60.0, r_b), _deterministic_spikes(60.0, 120.0, r_d)])
        _write_curated_recording(deriv, rid, coords, {"u1": sp, "u2": sp, "u3": sp}, duration_s=120.0)
    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    # 1) Playbook 3 preserves common_pair_* on observable phases AND computes paired contrasts without "nan" label mismatch
    out_pb3 = tmp_path / "out_pb3_r5"
    pb3_mod.run_spatial_distance_coupling(deriv, out_pb3, minimum_n_for_test=4)
    ok3, iss3 = validate_custom_analysis_dir(out_pb3, deriv)
    assert ok3, f"Playbook 3 failed validator on blank-phase early-stopped recording: {iss3}"
    rec_sp = pd.read_parquet(out_pb3 / "recording_spatial_coupling_summary.parquet")
    obs_sp = rec_sp.loc[rec_sp["event_id"].isin({"e1", "e2"})]
    assert (obs_sp["n_common_estimable_pairs"] > 0).all()
    assert obs_sp["common_pair_short_local_mean_sttc"].notna().all()
    ctr_sp = pd.read_parquet(out_pb3 / "subject_spatial_coupling_contrasts.parquet")
    drug_ctr = ctr_sp.loc[
        (ctr_sp["comparison"] == "drug_main")
        & ctr_sp["endpoint"].isin({"short_local_mean_sttc", "common_pair_short_local_mean_sttc"})
    ]
    assert not drug_ctr.empty and (drug_ctr["n_pairs"] > 0).all()

    # 2) Playbook 1 runs cleanly with blank phase cells and does not leak non-baseline events into baseline burst calibration
    out_pb1 = tmp_path / "out_pb1_r5"
    pb1_mod.run_sni_ketamine_rescue_screen(deriv, out_pb1, post_phase="drug_main", minimum_n_for_test=4)
    ok1, iss1 = validate_custom_analysis_dir(out_pb1, deriv)
    assert ok1, f"Playbook 1 failed validator on blank-phase recording: {iss1}"


# --------------------------------------------------------------------------- #
# 16. Real-Data 0812 PVN Regression (R8): Multi-Dose Per-Arm Washout Isolation
#     and Pre-Baseline Settle Exclusion in Sliding-Window PK/PD Playbook
# --------------------------------------------------------------------------- #
def test_pkpd_multidose_per_arm_washout_isolation_and_settle_exclusion(tmp_path: Path) -> None:
    deriv = tmp_path / "deriv_r8_multidose"
    (deriv / "metadata").mkdir(parents=True)
    coords = [("u1", 10.0, 10.0), ("u2", 80.0, 20.0)]
    rec_rows = [
        {
            "recording_id": "pvn_01",
            "recording_path": "/arch/pvn_01.h5",
            "experimental_unit_id": "slice_01",
            "subject_id": "mouse_01",
            "group": "PVN",
        }
    ]
    ev_rows = [
        {"recording_id": "pvn_01", "event_id": "settle_01", "phase": "pre_baseline_settle", "condition": "ACSF", "role": "settle", "start_s": 0.0, "stop_s": 60.0},
        {"recording_id": "pvn_01", "event_id": "baseline_01", "phase": "baseline_ACSF", "condition": "ACSF", "role": "baseline", "start_s": 60.0, "stop_s": 150.0},
        {"recording_id": "pvn_01", "event_id": "drug_01", "phase": "dose_1", "condition": "KET", "role": "drug", "concentration_nM": 100000.0, "start_s": 150.0, "stop_s": 240.0},
        {"recording_id": "pvn_01", "event_id": "washout_01", "phase": "washout_1", "condition": "ACSF", "role": "washout", "start_s": 240.0, "stop_s": 330.0},
        {"recording_id": "pvn_01", "event_id": "drug_02", "phase": "dose_2", "condition": "KET", "role": "drug", "concentration_nM": 300000.0, "start_s": 330.0, "stop_s": 420.0},
        {"recording_id": "pvn_01", "event_id": "washout_02", "phase": "washout_2", "condition": "ACSF", "role": "washout", "start_s": 420.0, "stop_s": 510.0},
    ]
    sp = np.concatenate(
        [
            _deterministic_spikes(0.0, 60.0, 6.0),
            _deterministic_spikes(60.0, 150.0, 8.0),
            _deterministic_spikes(150.0, 240.0, 4.0),
            _deterministic_spikes(240.0, 330.0, 7.0),
            _deterministic_spikes(330.0, 420.0, 2.0),
            _deterministic_spikes(420.0, 510.0, 5.0),
        ]
    )
    _write_curated_recording(deriv, "pvn_01", coords, {"u1": sp, "u2": sp}, duration_s=510.0)
    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    # Without --drug-phase, multi-dose guard fires (and pre_baseline_settle is NOT listed as a drug phase)
    with pytest.raises(ValueError, match="multiple distinct drug phases") as exc_info:
        sliding_window_pkpd.run_sliding_window_pkpd(deriv, tmp_path / "out_fail", window_s=30.0, step_s=30.0)
    assert "pre_baseline_settle" not in str(exc_info.value)

    for dph, expected_wash in (("dose_1", {"washout_01"}), ("dose_2", {"washout_02"})):
        out_dir = tmp_path / f"out_{dph}"
        sliding_window_pkpd.run_sliding_window_pkpd(
            deriv, out_dir, window_s=30.0, step_s=30.0, drug_phase=dph, minimum_n_for_test=4
        )
        ok, issues = validate_custom_analysis.validate_custom_analysis_dir(out_dir, deriv)
        assert ok is True, f"{dph} failed validator: {issues}"
        tc = pd.read_parquet(out_dir / "unit_sliding_pkpd_timecourse.parquet")
        assert set(tc.loc[tc["pkpd_epoch"] == "washout", "parent_event_id"].astype(str)) == expected_wash
        assert set(tc.loc[tc["pkpd_epoch"] == "drug", "phase"].astype(str)) == {dph}
        assert set(tc.loc[tc["parent_event_id"] == "settle_01", "pkpd_epoch"].astype(str)) == {"other"}


# --------------------------------------------------------------------------- #
# 17. v2.0.8 User Feedback Upgrade: inspect, compare, plot-atlas,
#     non-Sham/SNI rescue-screen, --post-phase all, --drug-phase all, fast-onset PK/PD
# --------------------------------------------------------------------------- #
def test_v208_inspect_compare_plot_atlas_and_flexible_playbooks(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from axonflow_agent.playbooks import (
        publication_figure_atlas,
        unified_cohort_comparison,
    )

    runner = CliRunner()
    rng = np.random.default_rng(20260814)

    # Build a non-Sham/SNI, Ketamine-free, multi-dose cohort (WT vs KO × Saline vs DrugA, 2 doses)
    deriv = tmp_path / "deriv_v208"
    (deriv / "metadata").mkdir(parents=True)
    coords = [("u1", 40.0, 40.0), ("u2", 110.0, 50.0), ("u3", 380.0, 120.0), ("u4", 720.0, 300.0)]
    rec_rows, ev_rows = [], []
    cohort_specs = [
        *[("WT", "Saline", f"wt_sal_{i}") for i in range(1, 5)],
        *[("KO", "Saline", f"ko_sal_{i}") for i in range(1, 5)],
        *[("KO", "DrugA", f"ko_drg_{i}") for i in range(1, 5)],
    ]
    for grp, arm, rid in cohort_specs:
        rec_rows.append(
            {
                "recording_id": rid,
                "recording_path": f"/arch/{rid}.h5",
                "experimental_unit_id": rid,
                "subject_id": rid,
                "group": grp,
                "treatment_arm": arm,
            }
        )
        ev_rows.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline_ACSF", "condition": "ACSF", "role": "baseline", "concentration_nM": 0.0, "start_s": 0.0, "stop_s": 90.0},
                {"recording_id": rid, "event_id": "e2", "phase": "dose_low", "condition": arm, "role": "drug", "concentration_nM": 100.0, "start_s": 90.0, "stop_s": 180.0},
                {"recording_id": rid, "event_id": "e3", "phase": "dose_high", "condition": arm, "role": "drug", "concentration_nM": 1000.0, "start_s": 180.0, "stop_s": 270.0},
                {"recording_id": rid, "event_id": "e4", "phase": "washout", "condition": "ACSF", "role": "washout", "concentration_nM": 0.0, "start_s": 270.0, "stop_s": 360.0},
            ]
        )
        b_hz = 2.0 if grp == "WT" else 7.5
        d1_hz = 2.0 if grp == "WT" else (4.2 if arm == "DrugA" else 7.2)
        d2_hz = 2.0 if grp == "WT" else (2.3 if arm == "DrugA" else 7.0)
        w_hz = 2.0 if grp == "WT" else (5.0 if arm == "DrugA" else 6.8)
        tr = {}
        for uid, _, _ in coords:
            tr[uid] = np.sort(
                np.concatenate(
                    [
                        _poisson_spikes(rng, 0.0, 90.0, b_hz),
                        _poisson_spikes(rng, 90.0, 180.0, d1_hz),
                        _poisson_spikes(rng, 180.0, 270.0, d2_hz),
                        _poisson_spikes(rng, 270.0, 360.0, w_hz),
                    ]
                )
            )
        _write_curated_recording(deriv, rid, coords, tr, duration_s=360.0)
        # Attach realistic upsampled waveform features for Figure 2 Atlas
        wf_df = pd.DataFrame(
            [
                {
                    "recording_id": rid,
                    "unit_id": uid,
                    "main_channel_id": str(i),
                    "unit_x_um": float(x),
                    "unit_y_um": float(y),
                    "waveform_metric_valid": True,
                    "trough_to_peak_ms_upsampled": 0.32 if i % 2 == 0 else 0.64,
                    "negative_half_width_ms_upsampled": 0.19 if i % 2 == 0 else 0.34,
                }
                for i, (uid, x, y) in enumerate(coords)
            ]
        )
        wf_df.to_parquet(
            deriv / "recordings" / rid / "spikes" / "kilosort4" / "sua" / "unit_waveform_features.parquet",
            index=False,
        )

    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    # 1) CLI `axonflow-agent inspect --json` detects WT/KO, Saline/DrugA, multi-dose, N=4
    insp_res = runner.invoke(agent_cli_app, ["inspect", "--derivatives", str(deriv), "--json"])
    assert insp_res.exit_code == 0, insp_res.stdout
    insp = json.loads(insp_res.stdout)
    assert insp["bundle_locked"] is True
    assert insp["is_multi_dose"] is True
    assert insp["detected_healthy_group"] == "WT"
    assert insp["detected_disease_group"] == "KO"
    assert insp["detected_vehicle_arm"] == "Saline"
    assert insp["detected_reference_rescue_arm"] is None
    assert "--drug-phase all" in insp["feasibility"]["sliding_pkpd"]["recommended_cli"]
    assert "--post-phase all" in insp["feasibility"]["rescue_screen"]["recommended_cli"]

    # 2) CLI `axonflow-agent compare` runs unified methodology-locked comparison & passes validator
    cmp_out = tmp_path / "out_compare"
    cmp_res = runner.invoke(
        agent_cli_app,
        [
            "compare",
            "--derivatives",
            str(deriv),
            "--output-dir",
            str(cmp_out),
            "--vehicle-arm",
            "Saline",
            "--minimum-n-for-test",
            "4",
        ],
    )
    assert cmp_res.exit_code == 0, cmp_res.stdout
    ok_cmp, iss_cmp = validate_custom_analysis.validate_custom_analysis_dir(cmp_out, deriv)
    assert ok_cmp is True, f"compare failed validator: {iss_cmp}"
    lock_cmp = json.loads((cmp_out / "comparison_methodology_lock.json").read_text(encoding="utf-8"))
    assert lock_cmp["between_group_test_family"] == "uniform_independent_mannwhitney"
    assert lock_cmp["omnibus_test_family"] == "kruskal_wallis"
    between_df = pd.read_parquet(cmp_out / "between_group_contrasts.parquet")
    assert set(between_df["test_family"].unique()) == {"uniform_independent_mannwhitney"}
    assert (cmp_out / "figures" / "unified_group_comparison_dashboard.png").is_file()
    assert (cmp_out / "figures" / "unified_phase_trajectories.png").is_file()
    assert unified_cohort_comparison is not None

    # 3) CLI `axonflow-agent plot-atlas` generates all 4 300-DPI publication figures & passes validator
    atlas_out = tmp_path / "out_atlas"
    atlas_res = runner.invoke(
        agent_cli_app,
        ["plot-atlas", "--derivatives", str(deriv), "--output-dir", str(atlas_out), "--minimum-n-for-test", "4"],
    )
    assert atlas_res.exit_code == 0, atlas_res.stdout
    ok_at, iss_at = validate_custom_analysis.validate_custom_analysis_dir(atlas_out, deriv)
    assert ok_at is True, f"plot-atlas failed validator: {iss_at}"
    for stem in (
        "fig1_cohort_raster_and_psth",
        "fig2_waveform_morphology_and_array_map",
        "fig3_unified_group_comparison",
        "fig4_network_synchrony_and_coupling",
    ):
        assert (atlas_out / "figures" / f"{stem}.png").is_file()
        assert (atlas_out / "figures" / f"{stem}.svg").is_file()
    assert publication_figure_atlas is not None

    # 4) Non-Sham/SNI & Ketamine-free `rescue-screen` with `--post-phase all` succeeds cleanly
    resc_out = tmp_path / "out_rescue_all"
    resc_res = runner.invoke(
        agent_cli_app,
        [
            "rescue-screen",
            "--derivatives",
            str(deriv),
            "--output-dir",
            str(resc_out),
            "--post-phase",
            "all",
            "--minimum-n-for-test",
            "4",
        ],
    )
    assert resc_res.exit_code == 0, resc_res.stdout
    assert (resc_out / "multi_phase_rescue_ranking.csv").is_file()
    for ph in ("dose_low", "dose_high"):
        sub_r = resc_out / f"phase_{ph}"
        ok_r, iss_r = validate_custom_analysis.validate_custom_analysis_dir(sub_r, deriv)
        assert ok_r is True, f"rescue-screen phase_{ph} failed validator: {iss_r}"
        aud = json.loads((sub_r / "disease_rescue_model_audit.json").read_text(encoding="utf-8"))
        assert aud["healthy_group_resolved"] == "WT"
        assert aud["disease_group_resolved"] == "KO"
        assert aud["reference_rescue_arm_resolved"] is None

    # 5) Multi-dose `sliding-pkpd` with `--drug-phase all` + fast-onset non-parametric metrics
    pk_out = tmp_path / "out_pkpd_all"
    pk_res = runner.invoke(
        agent_cli_app,
        [
            "sliding-pkpd",
            "--derivatives",
            str(deriv),
            "--output-dir",
            str(pk_out),
            "--drug-phase",
            "all",
            "--vehicle-arm",
            "Saline",
            "--minimum-n-for-test",
            "4",
        ],
    )
    assert pk_res.exit_code == 0, pk_res.stdout
    assert (pk_out / "multi_phase_subject_pkpd_kinetics.csv").is_file()
    for ph in ("dose_low", "dose_high"):
        sub_pk = pk_out / f"phase_{ph}"
        ok_p, iss_p = validate_custom_analysis.validate_custom_analysis_dir(sub_pk, deriv)
        assert ok_p is True, f"sliding-pkpd phase_{ph} failed validator: {iss_p}"
        uk = pd.read_parquet(sub_pk / "unit_pkpd_kinetics.parquet")
        assert {"early_onset_effect_log2fc", "auc_effect_log2fc_min", "kinetics_fit_status"} <= set(uk.columns)
        assert uk["early_onset_effect_log2fc"].notna().all()
        assert uk["auc_effect_log2fc_min"].notna().all()









