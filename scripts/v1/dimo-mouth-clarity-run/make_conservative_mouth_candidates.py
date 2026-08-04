#!/usr/bin/env python3
"""Build review-only mouth-contrast candidates without changing mouth geometry."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

CELL_WIDTH = 192
CELL_HEIGHT = 208
ATLAS_SIZE = (1536, 1872)

# User-marked frames only. Each rectangle tightly surrounds the existing
# antialiased mouth line and excludes the nose, eyes, eyelids, and face edge.
MARKED_MOUTH_RECTS = {
    (4, 4): (14, 95, 36, 104),
    (5, 4): (23, 127, 49, 136),
    (5, 5): (39, 135, 61, 143),
    (5, 6): (21, 97, 49, 106),
    (5, 7): (19, 98, 44, 107),
}

DISPLAY_NAMES = {
    0.0: "current",
    1.0: "soft",
    1.6: "balanced",
    2.2: "strong",
}


def enhance_cell(cell: Image.Image, rect: tuple[int, int, int, int], gain: float) -> Image.Image:
    pixels = np.array(cell).copy()
    rgb = pixels[:, :, :3].astype(np.int32)
    alpha = pixels[:, :, 3]
    luminance = (
        299 * rgb[:, :, 0] + 587 * rgb[:, :, 1] + 114 * rgb[:, :, 2]
    ) // 1000
    local_background = np.array(
        Image.fromarray(luminance.astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.2))
    ).astype(np.int32)
    dark_detail = np.maximum(local_background - luminance - 1, 0)

    left, top, right, bottom = rect
    y_grid, x_grid = np.indices(luminance.shape)
    inside = (
        (x_grid >= left)
        & (x_grid < right)
        & (y_grid >= top)
        & (y_grid < bottom)
    )
    face_or_mouth = (
        (alpha > 230)
        & (rgb[:, :, 0] > 145)
        & (rgb[:, :, 1] > 105)
        & (rgb[:, :, 2] > 90)
        & (rgb[:, :, 0] >= rgb[:, :, 2] - 8)
    )
    mask = inside & face_or_mouth & (dark_detail > 0)

    # Multiply the existing local dark detail instead of painting a new line.
    # The capped, continuous adjustment preserves the source antialiasing and
    # avoids the dotted dark-brown pixels produced by the previous component
    # selection approach.
    adjustment = np.clip(np.rint(dark_detail * gain), 0, 52).astype(np.int32)
    for channel in range(3):
        channel_values = rgb[:, :, channel]
        channel_values[mask] = np.maximum(
            channel_values[mask] - adjustment[mask],
            0,
        )
        pixels[:, :, channel] = channel_values.astype(np.uint8)
    return Image.fromarray(pixels, "RGBA")


def build_candidate(source: Image.Image, gain: float) -> Image.Image:
    result = source.copy()
    for (row, column), rect in MARKED_MOUTH_RECTS.items():
        box = (
            column * CELL_WIDTH,
            row * CELL_HEIGHT,
            (column + 1) * CELL_WIDTH,
            (row + 1) * CELL_HEIGHT,
        )
        cell = source.crop(box)
        result.paste(enhance_cell(cell, rect, gain), (box[0], box[1]))
    return result


def make_comparison(candidates: dict[float, Image.Image], output: Path) -> None:
    marked = (
        ("jumping 4", 4, 4),
        ("failed 4", 5, 4),
        ("failed 5", 5, 5),
        ("failed 6", 5, 6),
        ("failed 7", 5, 7),
    )
    target_width = 144
    target_height = round(CELL_HEIGHT * target_width / CELL_WIDTH)
    label_height = 30
    row_height = target_height + label_height
    canvas = Image.new(
        "RGB",
        (len(marked) * target_width, len(candidates) * row_height),
        "#171717",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)

    for candidate_index, (gain, atlas) in enumerate(candidates.items()):
        for frame_index, (label, row, column) in enumerate(marked):
            box = (
                column * CELL_WIDTH,
                row * CELL_HEIGHT,
                (column + 1) * CELL_WIDTH,
                (row + 1) * CELL_HEIGHT,
            )
            cell = atlas.crop(box).resize(
                (target_width, target_height),
                Image.Resampling.LANCZOS,
            )
            card = Image.new("RGBA", cell.size, "#252525")
            card.alpha_composite(cell)
            x = frame_index * target_width
            y = candidate_index * row_height
            canvas.paste(card.convert("RGB"), (x, y + label_height))
            draw.text(
                (x + 5, y + 7),
                f"{label} · {DISPLAY_NAMES[gain]}",
                fill="white",
                font=font,
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--comparison", required=True, type=Path)
    args = parser.parse_args()

    with Image.open(args.input) as opened:
        source = opened.convert("RGBA")
    if source.size != ATLAS_SIZE:
        raise SystemExit(f"expected {ATLAS_SIZE}, got {source.size}")

    candidates: dict[float, Image.Image] = {0.0: source}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for gain in (1.0, 1.6, 2.2):
        candidate = build_candidate(source, gain)
        path = args.output_dir / f"spritesheet-mouth-gain-{gain:.1f}.png"
        candidate.save(path, format="PNG", optimize=True)
        candidates[gain] = candidate
    make_comparison(candidates, args.comparison)


if __name__ == "__main__":
    main()
