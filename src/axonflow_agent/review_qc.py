"""Read-only audit of a waveform review export, available before bundle lock."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path


def inspect_review(folder: Path) -> dict:
    from maxone_mea.provenance import full_sha256
    from maxone_mea.waveform_review import payload_fingerprint

    manifest = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("command") != "export-waveform-review":
        raise ValueError("Expected a waveform review export")
    extra = manifest["extra"]
    for name, field in (
        ("units.json", "units_json_sha256"),
        ("waveform_review_index.csv", "index_sha256"),
        ("spike_waveform_review.html", "html_sha256"),
    ):
        if full_sha256(folder / name) != extra[field]:
            raise ValueError(f"Review file differs from the export manifest: {name}")
    units = json.loads((folder / "units.json").read_text(encoding="utf-8"))
    fp = payload_fingerprint(units)
    if fp != extra["review_fingerprint"] or len(units) != extra["n_units"]:
        raise ValueError("Review fingerprint or unit count mismatch")
    records = {}
    for rec in extra["source_metrics_sha256"]:
        records[rec] = {
            "units": 0,
            "tiers": Counter(),
            "flags": Counter(),
            "native_pairs": 0,
            "strict_floor_hz": [],
            "short_recording": False,
            "examples": 0,
        }
    with (folder / "waveform_review_index.csv").open(encoding="utf-8-sig", newline="") as f:
        index = list(csv.DictReader(f))
    if len(index) != len(units) or len({u["key"] for u in units}) != len(units):
        raise ValueError("Index length or unit key uniqueness check failed")
    alerts = []
    for item, u in zip(index, units):
        rec = u["rec"]
        if (
            item["unit_key"] != u["key"]
            or item["review_fingerprint"] != fp
            or int(item["no"]) != u["no"]
            or item["recording_id"] != rec
            or item["unit_id"] != u["uid"]
            or extra["source_metrics_sha256"][rec] != u["source"]
        ):
            raise ValueError("Index and review payload disagree")
        r = records[rec]
        r["units"] += 1
        r["tiers"][u["tier"]] += 1
        e = u.get("ev") or {}
        r["native_pairs"] += int(bool(e.get("native_n")))
        r["examples"] += int(bool(e.get("examples")))
        if e.get("floor_hz") is not None:
            r["strict_floor_hz"].append(e["floor_hz"])
        r["short_recording"] |= bool(e.get("short_recording"))
        pair = e.get("timing") or {}
        flags = {
            "channel_difference": e.get("channel_diff"),
            "timing_overlap": pair.get("alert"),
            "trough_offset": e.get("trough_offset") or e.get("edge"),
            "invalid_shape": not u.get("wfok", True),
            "below_strict_count": e.get("count_limited"),
            "missing_cutoff": u.get("cutoff") is None,
            "mask_unavailable": e.get("mask_unavailable"),
            "snr_unavailable": e.get("display_snr") is None,
            "no_eligible_peer": e.get("screened") == 0,
            "partial_screen": e.get("truncated"),
            "legacy_or_missing_evidence": "snr_channel" not in e,
            "mua": str(e.get("ks", "")).lower() == "mua",
            "short_isi": u.get("isi_alert") or (e.get("short", 0) > 0.02 * e.get("intervals", 0)),
        }
        names = [name for name, active in flags.items() if active]
        r["flags"].update(names)
        if names:
            alerts.append(
                {
                    "no": u["no"],
                    "key": u["key"],
                    "flags": names,
                    "channel": u["ch"],
                    "display_snr": e.get("display_snr"),
                    "snr_channel": e.get("snr_channel"),
                    "snr": u.get("snr"),
                    "timing": {
                        k: pair[k] for k in ("peer", "lag_ms", "hits", "n", "control") if k in pair
                    },
                }
            )
    for r in records.values():
        floors = r.pop("strict_floor_hz")
        r["strict_floor_hz_range"] = [min(floors), max(floors)] if floors else None
    return {
        "review_fingerprint": fp,
        "n_units": len(units),
        "recordings": records,
        "alerts": alerts,
        "scope": extra.get("scope"),
        "diagnostic_only": True,
        "review_page": str((folder / "spike_waveform_review.html").resolve()),
    }


def format_report(report: dict) -> str:
    lines = [
        f"波形质控  {report['review_fingerprint']}  ·  {report['n_units']} 个候选",
        "以下提示供人工复核。此报告未读取浏览器草稿，也不生成审核决定。",
    ]
    for rec, r in report["recordings"].items():
        lines.append(
            f"\n{rec}　{r['units']} 个候选，{r['examples']} 个有单次片段，{r['native_pairs']} 个有滤波前后对照"
        )
        if r["short_recording"] and r["strict_floor_hz_range"]:
            lo, hi = r["strict_floor_hz_range"]
            bounds = f"{lo:.2f}" if lo == hi else f"{lo:.2f}–{hi:.2f}"
            lines.append(f"短记录，达到严格级事件数门槛约需 {bounds} Hz")
        for name, title in (
            ("channel_difference", "通道不同"),
            ("timing_overlap", "邻簇重合"),
            ("trough_offset", "负峰偏移"),
            ("invalid_shape", "形态指标不可用"),
            ("below_strict_count", "低于严格级次数"),
            ("missing_cutoff", "幅度截断缺失"),
            ("snr_unavailable", "展示通道 SNR 不可用"),
            ("mask_unavailable", "掩码待核对"),
            ("no_eligible_peer", "无可比邻簇"),
            ("partial_screen", "邻簇筛查达上限"),
            ("legacy_or_missing_evidence", "旧版或证据缺失"),
            ("mua", "KS MUA"),
            ("short_isi", "ISI 提示"),
        ):
            if r["flags"][name]:
                lines.append(f"{title}　{r['flags'][name]}")
    for u in report["alerts"]:
        if "channel_difference" in u["flags"]:
            lines.append(
                f"#{u['no']} {u['key']}　展示通道 {u['channel']} 的 SNR {u['display_snr']}，"
                f"分级通道 {u['snr_channel']} 的 SNR {u['snr']}"
            )
        if "timing_overlap" in u["flags"]:
            p = u["timing"]
            lines.append(
                f"#{u['no']} {u['key']}　对照单元 {p['peer']}，时差 {p['lag_ms']} ms，"
                f"重合 {p['hits']}/{p['n']}"
            )
    return "\n".join(lines + ["", report["review_page"]])
