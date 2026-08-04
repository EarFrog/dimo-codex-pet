#!/usr/bin/env python3
"""Verify the paced Dimo APNG at the Codex app's CSS cell geometry."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CELL_SIZE = (192, 208)
SCREENSHOT_SIZE = (1152, 208)
BACKGROUND = np.array([32, 32, 32], dtype=np.int16)


def digest(image: Image.Image) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def foreground_bbox(cell: Image.Image) -> list[int] | None:
    array = np.asarray(cell.convert("RGB"))
    mask = np.max(np.abs(array.astype(np.int16) - BACKGROUND), axis=2) > 2
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures-dir", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--sheet", required=True, type=Path)
    args = parser.parse_args()

    paths = sorted(args.captures_dir.glob("background-*.png"))
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    expected_count = len(plan["samples"])
    errors: list[str] = []
    frames: list[dict[str, object]] = []
    cells: list[Image.Image] = []
    digests: list[str] = []
    if len(paths) != expected_count:
        errors.append(
            f"expected {expected_count} screenshots, found {len(paths)}"
        )

    for path in paths:
        with Image.open(path) as opened:
            screenshot = opened.convert("RGB")
        if screenshot.size != SCREENSHOT_SIZE:
            errors.append(f"{path.name}: wrong size {screenshot.size}")
            continue
        reference = screenshot.crop((0, 0, *CELL_SIZE))
        synchronized = all(
            np.array_equal(
                np.asarray(reference),
                np.asarray(
                    screenshot.crop(
                        (
                            column * CELL_SIZE[0],
                            0,
                            (column + 1) * CELL_SIZE[0],
                            CELL_SIZE[1],
                        )
                    )
                ),
            )
            for column in range(1, 6)
        )
        if not synchronized:
            errors.append(f"{path.name}: six idle slots differ")
        box = foreground_bbox(reference)
        if box is None:
            errors.append(f"{path.name}: empty pet")
        elif box[0] == 0 or box[1] == 0 or box[2] == 192 or box[3] == 208:
            errors.append(f"{path.name}: pet touches boundary {box}")
        frame_digest = digest(reference)
        digests.append(frame_digest)
        cells.append(reference)
        frames.append(
            {
                "file": path.name,
                "sha256Rgb": frame_digest,
                "allSixIdleSlotsIdentical": synchronized,
                "foregroundBbox": box,
            }
        )

    columns = 10
    rows = (len(cells) + columns - 1) // columns
    label_height = 24
    sheet = Image.new(
        "RGB",
        (columns * CELL_SIZE[0], rows * (CELL_SIZE[1] + label_height)),
        "#151515",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, (path, cell) in enumerate(zip(paths, cells)):
        x = (index % columns) * CELL_SIZE[0]
        y = (index // columns) * (CELL_SIZE[1] + label_height)
        sheet.paste(cell, (x, y + label_height))
        draw.text(
            (x + 4, y + 5),
            path.stem.replace("background-", ""),
            fill="white",
            font=font,
        )
    args.sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.sheet)

    report = {
        "ok": not errors,
        "renderer": "Google Chrome via Playwright",
        "cssCellSize": list(CELL_SIZE),
        "cssBackgroundSize": "800% 900%",
        "screenshotsChecked": len(paths),
        "uniqueRenderedFrames": len(set(digests)),
        "allIdleSlotsSynchronized": all(
            frame["allSixIdleSlotsIdentical"] for frame in frames
        ),
        "frames": frames,
        "errors": errors,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "frames"},
            indent=2,
        )
    )
    if errors:
        raise SystemExit("Chromium verification failed")


if __name__ == "__main__":
    main()
