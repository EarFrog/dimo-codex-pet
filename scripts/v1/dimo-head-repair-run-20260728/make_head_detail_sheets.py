#!/usr/bin/env python3
"""Render enlarged, labeled head crops for visual defect review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CELL_SIZE = (192, 208)
HEAD_CROP = (0, 0, 192, 148)
SCALE = 2
CARD_SIZE = (
    (HEAD_CROP[2] - HEAD_CROP[0]) * SCALE,
    (HEAD_CROP[3] - HEAD_CROP[1]) * SCALE,
)


def checker(size: tuple[int, int], tile: int = 16) -> Image.Image:
    output = Image.new("RGBA", size)
    draw = ImageDraw.Draw(output)
    colors = ("#242424", "#444444")
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            draw.rectangle(
                (x, y, x + tile - 1, y + tile - 1),
                fill=colors[(x // tile + y // tile) % 2],
            )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state",
        action="append",
        required=True,
        help="STATE=FRAME_DIRECTORY",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=16)
    report: dict[str, object] = {"ok": True, "states": {}}

    for value in args.state:
        state, directory_text = value.split("=", 1)
        directory = Path(directory_text)
        paths = sorted(directory.glob("frame-*.png"))
        if not paths:
            raise ValueError(f"{directory}: no frame PNGs")
        columns = 4
        label_height = 28
        rows = (len(paths) + columns - 1) // columns
        sheet = Image.new(
            "RGB",
            (
                columns * CARD_SIZE[0],
                rows * (CARD_SIZE[1] + label_height),
            ),
            "#171717",
        )
        draw = ImageDraw.Draw(sheet)
        frames: list[dict[str, object]] = []
        for index, path in enumerate(paths):
            with Image.open(path) as opened:
                cell = opened.convert("RGBA")
            if cell.size != CELL_SIZE:
                raise ValueError(f"{path}: expected {CELL_SIZE}, got {cell.size}")
            head = cell.crop(HEAD_CROP).resize(
                CARD_SIZE,
                Image.Resampling.NEAREST,
            )
            card = checker(CARD_SIZE)
            card.alpha_composite(head)
            x = (index % columns) * CARD_SIZE[0]
            y = (index // columns) * (CARD_SIZE[1] + label_height)
            sheet.paste(card.convert("RGB"), (x, y + label_height))
            kind = "source" if index % 2 == 0 else "midpoint"
            draw.text(
                (x + 6, y + 5),
                f"{state} {index:02d} {kind}",
                fill="white",
                font=font,
            )
            frames.append(
                {
                    "index": index,
                    "kind": kind,
                    "file": str(path.resolve()),
                }
            )
        output = args.output_dir / f"{state}-heads-2x.png"
        sheet.save(output, optimize=True)
        report["states"][state] = {
            "frameCount": len(paths),
            "sheet": str(output.resolve()),
            "frames": frames,
        }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"ok": True, "states": list(report["states"])}, indent=2))


if __name__ == "__main__":
    main()
