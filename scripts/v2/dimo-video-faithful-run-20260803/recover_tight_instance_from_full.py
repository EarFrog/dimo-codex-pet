#!/usr/bin/env python3
"""Recover one tight Vision instance from a successful full-frame mask."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full_instance", type=Path)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--crop-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    report = json.loads(args.crop_report.read_text(encoding="utf-8"))
    item = next(item for item in report["frames"] if item["file"] == args.frame)
    with Image.open(args.full_instance) as opened:
        recovered = opened.convert("RGBA").crop(tuple(item["crop_box"]))
    if recovered.size != (600, 700):
        raise ValueError(f"unexpected recovered size: {recovered.size}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    recovered.save(args.output, optimize=True)
    print(args.output)


if __name__ == "__main__":
    main()
