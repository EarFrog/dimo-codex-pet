#!/usr/bin/env python3
"""Audit all normalized video frames and render dense visual QA sheets."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


CELL_SIZE = (192, 208)
RANGES = {
    "energy-sweep": (42, 72, 2),
    "dash": (132, 228, 4),
    "charge-release": (354, 546, 6),
    "failed-frame-recovery": (520, 548, 2),
    "chant-settle": (624, 745, 5),
}


def make_sheet(
    cells: list[Image.Image], start: int, end: int, step: int, output: Path
) -> None:
    indices = list(range(start, min(end, len(cells)), step))
    columns = 8
    label_height = 18
    rows = math.ceil(len(indices) / columns)
    sheet = Image.new(
        "RGB", (columns * CELL_SIZE[0], rows * (CELL_SIZE[1] + label_height)), "#151515"
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for position, index in enumerate(indices):
        row, column = divmod(position, columns)
        x = column * CELL_SIZE[0]
        y = row * (CELL_SIZE[1] + label_height)
        panel = Image.new("RGBA", CELL_SIZE, "#d2d2d2")
        panel.alpha_composite(cells[index])
        sheet.paste(panel.convert("RGB"), (x, y + label_height))
        draw.text((x + 4, y + 3), f"{index:04d}", fill="white", font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cells_dir", type=Path)
    parser.add_argument("--normalize-report", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    paths = sorted(args.cells_dir.glob("frame-*.png"))
    if len(paths) != 745:
        raise ValueError(f"expected 745 cells, found {len(paths)}")
    cells = []
    minimum_margin = 999
    hidden_rgb = 0
    boxes = []
    for path in paths:
        with Image.open(path) as opened:
            cell = opened.convert("RGBA")
        if cell.size != CELL_SIZE:
            raise ValueError(f"{path}: wrong size {cell.size}")
        pixels = np.asarray(cell)
        hidden_rgb += int(
            np.count_nonzero(
                (pixels[:, :, 3] == 0) & np.any(pixels[:, :, :3] != 0, axis=2)
            )
        )
        ys, xs = np.nonzero(pixels[:, :, 3] > 8)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        boxes.append(box)
        margin = min(box[0], box[1], CELL_SIZE[0] - box[2], CELL_SIZE[1] - box[3])
        minimum_margin = min(minimum_margin, margin)
        cells.append(cell)

    for name, (start, end, step) in RANGES.items():
        make_sheet(cells, start, end, step, args.output_dir / f"{name}.png")

    normalize = json.loads(args.normalize_report.read_text(encoding="utf-8"))
    anchor_x = float(normalize["outputAnchorX"])
    baseline_y = float(normalize["outputBaselineY"])
    scale = float(normalize["sharedScale"])
    reference_bottom = float(normalize["referenceBottom"])
    x_residuals = []
    y_residuals = []
    removed_flower_fragments = 0
    for item in normalize["frames"]:
        crop_x, crop_y, _, _ = item["cropBox"]
        destination_x, destination_y = item["destination"]
        x_residuals.append(
            destination_x + (float(item["anchorX"]) - crop_x) * scale - anchor_x
        )
        adjustment = float(item["smoothedBottomY"]) - float(item["bottomY"])
        y_residuals.append(
            destination_y
            + (reference_bottom - (crop_y + adjustment)) * scale
            - baseline_y
        )
        removed_flower_fragments += len(item["removedFlowerFragments"])

    report = {
        "ok": minimum_margin >= 4 and hidden_rgb == 0,
        "frameCount": len(cells),
        "fps": 30,
        "durationMs": 24834,
        "minimumMargin": minimum_margin,
        "hiddenRgbPixels": hidden_rgb,
        "maximumHorizontalAnchorRoundingResidualPx": max(abs(v) for v in x_residuals),
        "maximumVerticalAnchorRoundingResidualPx": max(abs(v) for v in y_residuals),
        "removedFlowerFragmentCount": removed_flower_fragments,
        "bboxWidthRange": [min(b[2] - b[0] for b in boxes), max(b[2] - b[0] for b in boxes)],
        "bboxHeightRange": [min(b[3] - b[1] for b in boxes), max(b[3] - b[1] for b in boxes)],
        "qaSheets": {name: str((args.output_dir / f"{name}.png").resolve()) for name in RANGES},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise SystemExit("cell audit failed")


if __name__ == "__main__":
    main()
