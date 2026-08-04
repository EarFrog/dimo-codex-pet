#!/usr/bin/env python3
"""Compare only the mouth frames marked by the user."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CELL_WIDTH = 192
CELL_HEIGHT = 208
MARKED_FRAMES = (
    ("jumping 4", 4, 4),
    ("failed 4", 5, 4),
    ("failed 5", 5, 5),
    ("failed 6", 5, 6),
    ("failed 7", 5, 7),
)


def load_rgba(path: Path) -> Image.Image:
    with Image.open(path) as opened:
        image = opened.convert("RGBA")
    if image.size != (1536, 1872):
        raise SystemExit(f"expected 1536x1872 atlas, got {image.size}: {path}")
    return image


def crop_cell(atlas: Image.Image, row: int, column: int) -> Image.Image:
    return atlas.crop(
        (
            column * CELL_WIDTH,
            row * CELL_HEIGHT,
            (column + 1) * CELL_WIDTH,
            (row + 1) * CELL_HEIGHT,
        )
    )


def checkerboard(size: tuple[int, int], tile: int = 16) -> Image.Image:
    image = Image.new("RGBA", size, "#f3f3f3")
    draw = ImageDraw.Draw(image)
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            if (x // tile + y // tile) % 2:
                draw.rectangle((x, y, x + tile - 1, y + tile - 1), fill="#dcdcdc")
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bad-atlas", required=True, type=Path)
    parser.add_argument("--current-atlas", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    bad = load_rgba(args.bad_atlas)
    current = load_rgba(args.current_atlas)
    scale = 2
    label_height = 48
    column_width = CELL_WIDTH * scale
    row_height = CELL_HEIGHT * scale + label_height
    canvas = Image.new(
        "RGB",
        (len(MARKED_FRAMES) * column_width, row_height * 2),
        "#171717",
    )
    font = ImageFont.load_default(size=22)
    draw = ImageDraw.Draw(canvas)

    for index, (label, row, column) in enumerate(MARKED_FRAMES):
        for version_index, (version, atlas) in enumerate(
            (("旧坏版", bad), ("当前回滚版", current))
        ):
            cell = crop_cell(atlas, row, column).resize(
                (column_width, CELL_HEIGHT * scale),
                Image.Resampling.NEAREST,
            )
            card = checkerboard(cell.size)
            card.alpha_composite(cell)
            x = index * column_width
            y = version_index * row_height + label_height
            canvas.paste(card.convert("RGB"), (x, y))
            draw.text(
                (x + 8, version_index * row_height + 10),
                f"{label} · {version}",
                fill="white",
                font=font,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output, format="PNG", optimize=True)


if __name__ == "__main__":
    main()
