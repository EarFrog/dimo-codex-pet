#!/usr/bin/env python3
"""Crop every source frame around tracked DiMo while preserving vertical motion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from refine_video_frames import choose_blue_seed


CROP_WIDTH = 600
CROP_TOP = 200
CROP_HEIGHT = 700


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    paths = sorted(args.source_dir.glob("frame-*.png"))
    if not paths:
        raise SystemExit("no source frames")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    previous_center: tuple[float, float] | None = None
    reports = []
    for path in paths:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        rgb = np.asarray(image, dtype=np.uint8)
        _, seed = choose_blue_seed(rgb, previous_center)
        previous_center = seed["center"]
        center_x = round(seed["center"][0])
        left = max(0, min(image.width - CROP_WIDTH, center_x - CROP_WIDTH // 2))
        top = max(0, min(image.height - CROP_HEIGHT, CROP_TOP))
        crop_box = (left, top, left + CROP_WIDTH, top + CROP_HEIGHT)
        image.crop(crop_box).save(args.output_dir / path.name, optimize=True)
        reports.append(
            {
                "file": path.name,
                "seed_bbox": list(seed["bbox"]),
                "seed_center": list(seed["center"]),
                "crop_box": list(crop_box),
            }
        )

    report = {
        "ok": len(reports) == len(paths),
        "frameCount": len(reports),
        "cropSize": [CROP_WIDTH, CROP_HEIGHT],
        "fixedVerticalCrop": True,
        "frames": reports,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in report.items() if key != "frames"}, indent=2))


if __name__ == "__main__":
    main()
