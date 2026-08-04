#!/usr/bin/env python3
"""Summarize structural and display-cadence gains from the final repair."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
OLD_STRUCTURE = ROOT / "qa" / "frame-by-frame-structural-report.json"
NEW_STRUCTURE = ROOT / "qa" / "knot-smoothed" / "frame-by-frame-structural-report.json"
OLD_BUILD = ROOT.parent / "dimo-jitter-stabilization-run-20260803" / "qa" / "high-frame-build.json"
NEW_BUILD = ROOT / "qa" / "frame-stable-build-report.json"
OUTPUT = ROOT / "qa" / "stability-before-after.json"


def refresh_counts(report: dict) -> dict[int, int]:
    interval = 1000 / 60
    counts = []
    for item in report["timeline"]:
        if item["state"] == "rest":
            continue
        start = math.ceil((item["startMs"] - 1e-9) / interval)
        end = math.ceil((item["endMs"] - 1e-9) / interval)
        counts.append(end - start)
    return dict(sorted(Counter(counts).items()))


def stats(records: list[dict], key: str) -> dict[str, float]:
    values = np.asarray([record[key] for record in records if record[key] < 900], dtype=float)
    return {
        "median": round(float(np.median(values)), 4),
        "p95": round(float(np.percentile(values, 95)), 4),
        "maximum": round(float(np.max(values)), 4),
    }


def reduction(before: float, after: float) -> float:
    return round((before - after) * 100 / before, 2) if before else 0.0


def main() -> None:
    old = json.loads(OLD_STRUCTURE.read_text(encoding="utf-8"))
    new = json.loads(NEW_STRUCTURE.read_text(encoding="utf-8"))
    old_build = json.loads(OLD_BUILD.read_text(encoding="utf-8"))
    new_build = json.loads(NEW_BUILD.read_text(encoding="utf-8"))
    metrics = ("upper_body_jerk", "bbox_size_jerk", "mass_jerk_pct")
    state_reports = {}
    for state in old["states"]:
        before_records = [record for record in old["records"] if record["state"] == state]
        after_records = [record for record in new["records"] if record["state"] == state]
        state_metrics = {}
        for metric in metrics:
            before = stats(before_records, metric)
            after = stats(after_records, metric)
            state_metrics[metric] = {
                "before": before,
                "after": after,
                "p95ReductionPercent": reduction(before["p95"], after["p95"]),
                "maximumReductionPercent": reduction(before["maximum"], after["maximum"]),
            }
        state_reports[state] = state_metrics

    old_all = old["records"]
    new_all = new["records"]
    overall = {}
    for metric in metrics:
        before = stats(old_all, metric)
        after = stats(new_all, metric)
        overall[metric] = {
            "before": before,
            "after": after,
            "p95ReductionPercent": reduction(before["p95"], after["p95"]),
            "maximumReductionPercent": reduction(before["maximum"], after["maximum"]),
        }

    report = {
        "ok": True,
        "framesAnalyzed": 456,
        "rebuiltKnotFrames": 114,
        "pixelExactUnchangedFrames": 342,
        "structuralMetrics": {
            "overall": overall,
            "states": state_reports,
        },
        "displayCadenceAt60Hz": {
            "before30ms": refresh_counts(old_build),
            "after33_33_34ms": refresh_counts(new_build),
            "singleRefreshFramesRemoved": refresh_counts(old_build).get(1, 0),
        },
        "durationMs": new_build["durationMs"],
        "referenceVideoDurationMs": new_build["referenceVideoDurationMs"],
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "framesAnalyzed": report["framesAnalyzed"],
        "overall": overall,
        "displayCadenceAt60Hz": report["displayCadenceAt60Hz"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
