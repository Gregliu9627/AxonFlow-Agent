"""End-to-end tests for `AxonFlow-Agent` playbooks, exit validator, recovery controls, and cross-repo parity."""

from __future__ import annotations

import importlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import typer

import maxone_mea
from maxone_mea.cli import app as cli_app
from maxone_mea.config import bundled_config_path
from maxone_mea.downstream import freeze_canonical_bundle
from maxone_mea.paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, ProjectLayout
from maxone_mea.waveform_review import SOURCE_METRICS_HASH_COLUMN, metrics_file_sha256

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
    n = int(round(dur * rate_hz))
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
        json.dumps({"n_bad_intervals": int(len(bad_df)), "full_recording_scanned": True}) + "\n",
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
                "num_spikes": int(len(spikes_by_unit.get(uid, []))),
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
    assert maxone_mea.__version__ == "2.0.4"
    req_text = (SKILL_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert f"axonflow=={maxone_mea.__version__}" in req_text

    # Repo A must stay 100% free of AI/Skill artifacts
    assert not (FLOW_ROOT / "SKILL.md").exists()
    assert not (FLOW_ROOT / "agents").exists()
    assert not (FLOW_ROOT / "playbooks").exists()

    # Repo C must NOT fork upstream signal/sorting modules
    for forbidden_fork in ("preprocessing.py", "sorting.py", "artifacts.py", "drift_audit.py", "stim_blanking.py"):
        assert list(SKILL_ROOT.rglob(forbidden_fork)) == []

    # Collect registered `mea` CLI subcommands
    click_group = typer.main.get_command(cli_app)
    registered_cmds = set(click_group.commands.keys())

    # Audit EVERY Markdown file in Repo C (`SKILL.md`, `README.md`, and all `references/*.md`)
    md_files = sorted(SKILL_ROOT.rglob("*.md"))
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
    )
    for md_path in md_files:
        content = md_path.read_text(encoding="utf-8")
        for bad_tok in forbidden_legacy_tokens:
            assert bad_tok not in content, f"Legacy token {bad_tok!r} found in {md_path}"

        # Check relative markdown links
        for rel in re.findall(r"\]\((?!https?://|file://|#)([^)#]+)\)", content):
            target = (md_path.parent / rel).resolve()
            assert target.exists(), f"Broken link in {md_path}: {rel} -> {target}"

        # Check bash code blocks for `mea <subcmd>`, `python -m <mod>`, `$SKILL_DIR/<rel>`, and `--config <yaml>`
        for block in re.findall(r"```bash\n(.*?)```", content, flags=re.DOTALL):
            for subcmd in re.findall(r"(?:^|\n)\s*mea\s+([a-zA-Z0-9_-]+)", block):
                assert subcmd in registered_cmds, f"Unknown `mea {subcmd}` in {md_path}"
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
