#!/usr/bin/env python3
"""Verify six synchronized cells in real Chromium screenshots."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


CELL_SIZE = (192, 208)
BACKGROUND = np.array([32, 32, 32], dtype=np.int16)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--strip", required=True, type=Path)
    args = parser.parse_args()

    paths = sorted(args.captures_dir.glob("background-*.png"))
    errors = []
    frames = []
    cells = []
    for path in paths:
        with Image.open(path) as opened:
            screenshot = opened.convert("RGB")
        if screenshot.size != (CELL_SIZE[0] * 6, CELL_SIZE[1]):
            errors.append(f"{path.name}: wrong size {screenshot.size}")
            continue
        first = screenshot.crop((0, 0, *CELL_SIZE))
        synchronized = all(
            np.array_equal(
                np.asarray(first),
                np.asarray(
                    screenshot.crop(
                        (column * CELL_SIZE[0], 0, (column + 1) * CELL_SIZE[0], CELL_SIZE[1])
                    )
                ),
            )
            for column in range(1, 6)
        )
        if not synchronized:
            errors.append(f"{path.name}: idle slots differ")
        array = np.asarray(first)
        foreground = np.max(np.abs(array.astype(np.int16) - BACKGROUND), axis=2) > 2
        ys, xs = np.nonzero(foreground)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        margin = min(box[0], box[1], CELL_SIZE[0] - box[2], CELL_SIZE[1] - box[3])
        if margin < 4:
            errors.append(f"{path.name}: rendered margin {margin}")
        frames.append(
            {
                "file": path.name,
                "sha256Rgb": hashlib.sha256(first.tobytes()).hexdigest(),
                "allSixIdleSlotsIdentical": synchronized,
                "foregroundBBox": box,
                "margin": margin,
            }
        )
        cells.append(first)

    columns = 4
    label_height = 20
    rows = (len(cells) + columns - 1) // columns
    strip = Image.new("RGB", (columns * CELL_SIZE[0], rows * (CELL_SIZE[1] + label_height)), "#151515")
    draw = ImageDraw.Draw(strip)
    font = ImageFont.load_default()
    for index, (path, cell) in enumerate(zip(paths, cells)):
        row, column = divmod(index, columns)
        x = column * CELL_SIZE[0]
        y = row * (CELL_SIZE[1] + label_height)
        strip.paste(cell, (x, y + label_height))
        draw.text((x + 4, y + 3), path.stem.replace("background-", ""), fill="white", font=font)
    args.strip.parent.mkdir(parents=True, exist_ok=True)
    strip.save(args.strip, optimize=True)

    report = {
        "ok": len(paths) == 12 and not errors,
        "renderer": "Google Chrome via Playwright",
        "screenshotsChecked": len(paths),
        "uniqueRenderedFrames": len({frame["sha256Rgb"] for frame in frames}),
        "allIdleSlotsSynchronized": all(frame["allSixIdleSlotsIdentical"] for frame in frames),
        "frames": frames,
        "errors": errors,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "frames"}, indent=2))
    if not report["ok"]:
        raise SystemExit("Chromium verification failed")


if __name__ == "__main__":
    main()
