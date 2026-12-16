import json

import pytest
from maxone_mea.provenance import full_sha256
from maxone_mea.waveform_review import payload_fingerprint
from typer.testing import CliRunner

from axonflow_agent.cli import app
from axonflow_agent.review_qc import inspect_review


def write_export(folder, legacy=False, empty=False):
    evidence = (
        {}
        if legacy
        else {
            "snr_channel": "14",
            "channel_diff": True,
            "display_snr": 4.0,
            "floor_hz": 2.78,
            "short_recording": True,
            "timing": {"alert": True, "hits": 28, "n": 40, "peer": "1", "lag_ms": 1.7},
        }
    )
    digest = "a" * 64
    units = (
        []
        if empty
        else [
            {
                "key": "a|3",
                "no": 1,
                "rec": "a",
                "uid": "3",
                "tier": "SUA_strict",
                "source": digest,
                "ev": evidence,
                "ch": "28",
                "snr": 5.56,
            }
        ]
    )
    fp = payload_fingerprint(units)
    (folder / "units.json").write_text(json.dumps(units))
    (folder / "waveform_review_index.csv").write_text(
        "no,unit_key,unit_id,recording_id,review_fingerprint\n"
        + ("" if empty else f"1,a|3,3,a,{fp}\n")
    )
    (folder / "spike_waveform_review.html").write_text("<html></html>")
    extra = {
        "source_metrics_sha256": {"a": digest, "empty": digest},
        "review_fingerprint": fp,
        "n_units": len(units),
        "html_sha256": full_sha256(folder / "spike_waveform_review.html"),
        "units_json_sha256": full_sha256(folder / "units.json"),
        "index_sha256": full_sha256(folder / "waveform_review_index.csv"),
    }
    (folder / "run_manifest.json").write_text(
        json.dumps({"extra": extra, "command": "export-waveform-review"})
    )


def test_agent_read_only_before_review(tmp_path):
    write_export(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    for opts in ([], ["--json"]):
        r = CliRunner().invoke(app, ["review-qc", "--review-dir", str(tmp_path), *opts])
        assert r.exit_code == 0, r.output
        if opts:
            report = json.loads(r.output)
            assert report["recordings"]["empty"]["units"] == 0
            assert report["recordings"]["a"]["flags"]["timing_overlap"] == 1
            assert report["diagnostic_only"]
        else:
            assert "28/40" in r.output and "2.78 Hz" in r.output
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize(
    "filename", ["units.json", "waveform_review_index.csv", "spike_waveform_review.html"]
)
def test_agent_does_not_summarize_mixed_exports(tmp_path, filename):
    write_export(tmp_path)
    (tmp_path / filename).write_text("different")
    with pytest.raises(ValueError, match="manifest"):
        inspect_review(tmp_path)


def test_agent_legacy_and_empty(tmp_path):
    write_export(tmp_path, legacy=True)
    assert inspect_review(tmp_path)["recordings"]["a"]["flags"]["legacy_or_missing_evidence"] == 1
    write_export(tmp_path, empty=True)
    assert inspect_review(tmp_path)["n_units"] == 0
