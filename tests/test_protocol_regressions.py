"""No laboratory data are required to run these regression tests."""
import json

import numpy as np
import pandas as pd
import pytest
from maxone_mea.core.bundle import freeze_canonical_bundle
from maxone_mea.downstream.comparison import ComparisonSpec, run_unified_cohort_comparison
from maxone_mea.downstream.preflight import inspect_bundle_capabilities
from maxone_mea.downstream.validator import validate_custom_analysis_dir
from maxone_mea.recipes import run_standard_recipe
from test_skill_playbooks_and_parity import _write_curated_recording

from axonflow_agent.playbooks.publication_figure_atlas import (
    _unit_coords_frame,
    run_publication_figure_atlas,
)
from axonflow_agent.playbooks.sliding_window_pkpd import run_sliding_window_pkpd


@pytest.fixture
def protocols(tmp_path):
    root = tmp_path / "derivatives"
    meta = root / "metadata"
    meta.mkdir(parents=True)
    recs, events = [], []
    for i, drug in enumerate(("KET", "SEMA")):
        rid = f"rec{i}"
        recs.append({"recording_id": rid, "recording_path": f"/archive/{rid}.h5", "group": "pvn_" + drug,
                         "treatment_arm": drug, "experimental_unit_id": f"slice{i}", "subject_id": f"mouse{i}"})
        coords = [("u1", 10., 12.), ("u2", 30., 25.)]
        sp = np.arange(.1, 450., .5)
        _write_curated_recording(root, rid, coords, {"u1": sp, "u2": sp + .01}, duration_s=450.)
        for j, role in enumerate(("baseline", "drug", "washout", "drug", "washout")):
            label = "baseline" if not j else f"{role}_{drug}_{j}"
            events.append({"recording_id": rid, "event_id": f"e{j}", "role": role, "phase": label,
                               "condition": drug if role == "drug" else "ACSF", "start_s": j*90., "stop_s": (j+1)*90.,
                               "concentration_nM": 100*j if role == "drug" else 0})
    pd.DataFrame(recs).to_csv(meta / "recordings.csv", index=False)
    pd.DataFrame(events).to_csv(meta / "events.csv", index=False)
    freeze_canonical_bundle(root, sorter="kilosort4")
    return root


def test_mixed_protocols_preserve_dose_windows_and_validate_children(protocols, tmp_path):
    info = inspect_bundle_capabilities(protocols)
    assert not info["feasibility"]["rescue_screen"]["feasible"]
    assert not any(info[k] for k in ("detected_healthy_group", "detected_disease_group", "detected_reference_rescue_arm"))
    assert len(info["drug_phase_coverage"]) == 4
    run_standard_recipe(protocols, "washin-washout")
    df = pd.read_parquet(protocols / "recipes/washin-washout/subject_phase_summary.parquet")
    assert len(df) == 10
    assert set(df.loc[df.analysis_label.str.startswith("drug_"), "start_s"]) == {90., 270.}
    out = tmp_path / "pkpd"
    run_sliding_window_pkpd(protocols, out, drug_phase="all", window_s=30., step_s=30.)
    assert len(list(out.glob("phase_*"))) == 4
    ok, issues = validate_custom_analysis_dir(out, protocols)
    assert ok, issues
    next(out.glob("phase_*/run_manifest.json")).write_text("{}")
    ok, issues = validate_custom_analysis_dir(out, protocols)
    assert not ok and any(i["code"] == "INVALID_PHASE_COLLECTION" for i in issues)


def test_atlas_uses_locked_comparison_and_rejects_tampering(protocols, tmp_path):
    comp = tmp_path / "comparison"
    spec = ComparisonSpec(entity_reducer="mean", exclude_duplicate_candidates=False, baseline_transform="delta")
    run_unified_cohort_comparison(protocols, comp, spec=spec)
    atlas = tmp_path / "atlas"
    run_publication_figure_atlas(protocols, atlas, comparison_dir=comp)
    manifest = json.loads((atlas / "run_manifest.json").read_text())
    assert manifest["config"]["entity_reducer"] == "mean"
    assert not manifest["config"]["exclude_duplicate_candidates"]
    pd.testing.assert_frame_equal(pd.read_parquet(comp / "unified_subject_summary.parquet"),
                                  pd.read_parquet(atlas / "atlas_subject_phase_summary.parquet"))
    (comp / "comparison_methodology_lock.json").write_text("{}")
    with pytest.raises(ValueError, match="Comparison validation failed"):
        run_publication_figure_atlas(protocols, tmp_path / "refused", comparison_dir=comp)


def test_atlas_never_joins_by_unit_id_alone():
    class Bundle:
        def curated_units(self, rec_id, quality_tiers):
            return pd.DataFrame({"unit_id": ["kept"]})

        def waveform_features(self, rec_id):
            return pd.DataFrame({"unit_id": ["kept", "deleted", "kept"], "recording_id": ["r", "r", "other"]})

    wf = _unit_coords_frame(Bundle(), "r", ("SUA_strict",))
    assert wf[["recording_id", "unit_id"]].values.tolist() == [["r", "kept"]]
