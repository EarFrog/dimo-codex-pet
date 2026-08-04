#!/usr/bin/env python3
"""Recompute three visually rejected transitions with exact-time RIFE pairs."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from prepare_rife_sequences import (
    FACTOR,
    INPUTS,
    KEYFRAMES,
    OUTPUT,
    QA,
    align_to_target_centroid,
    alpha_centroid,
    clear_hidden_rgb,
    clean_cell,
    fill_tiny_enclosed_holes,
    safe_fit,
)


ROOT = Path(__file__).resolve().parent
TARGET_RAW = ROOT / "frames" / "rife-targeted-raw"
TRANSITIONS = (
    ("waiting", 6, 7),
    ("waiting", 8, 9),
    ("review", 7, 8),
)


def render_pair(
    executable: Path,
    model: Path,
    state: str,
    start_key: int,
    end_key: int,
    fraction: float,
    layer: str,
) -> Path:
    destination = (
        TARGET_RAW
        / state
        / f"{start_key:02d}-{end_key:02d}"
        / layer
        / f"t-{fraction:.2f}.png"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(executable),
        "-0",
        str(INPUTS / state / layer / f"{start_key:08d}.png"),
        "-1",
        str(INPUTS / state / layer / f"{end_key:08d}.png"),
        "-o",
        str(destination),
        "-s",
        f"{fraction:.2f}",
        "-m",
        str(model),
        "-j",
        "1:1:1",
    ]
    subprocess.run(command, check=True)
    return destination


def combine_frame(color_path: Path, alpha_path: Path) -> Image.Image:
    with Image.open(color_path) as opened:
        rgb = np.asarray(opened.convert("RGB"), dtype=np.uint8)
    with Image.open(alpha_path) as opened:
        alpha_rgb = np.asarray(opened.convert("RGB"), dtype=np.float32)
    alpha = np.mean(alpha_rgb, axis=2)
    rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
    visible = alpha > 2
    rgba[:, :, 3] = np.rint(alpha).astype(np.uint8)
    rgba[visible, :3] = rgb[visible]
    return clear_hidden_rgb(clean_cell(Image.fromarray(rgba, "RGBA")))


def checkerboard(size: tuple[int, int], tile: int = 12) -> Image.Image:
    image = Image.new("RGBA", size, "#303030")
    draw = ImageDraw.Draw(image)
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            if (x // tile + y // tile) % 2:
                draw.rectangle((x, y, x + tile - 1, y + tile - 1), fill="#464646")
    return image


def make_before_after(rows: list[tuple[str, Image.Image, Image.Image]]) -> None:
    width, height = 192, 208
    label_height = 24
    sheet = Image.new("RGB", (width * 2, len(rows) * (height + label_height)), "#171717")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=12)
    for row, (label, before, after) in enumerate(rows):
        y = row * (height + label_height)
        draw.text((5, y + 5), f"{label} BEFORE", fill="white", font=font)
        draw.text((width + 5, y + 5), f"{label} AFTER", fill="white", font=font)
        for column, frame in enumerate((before, after)):
            card = checkerboard((width, height))
            card.alpha_composite(frame)
            sheet.paste(card.convert("RGB"), (column * width, y + label_height))
    sheet.save(QA / "targeted-transition-before-after.png", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    if TARGET_RAW.exists():
        shutil.rmtree(TARGET_RAW)
    report: dict[str, object] = {"ok": True, "method": "exact-time RIFE pair interpolation", "frames": []}
    comparison_rows: list[tuple[str, Image.Image, Image.Image]] = []
    for state, start_key, end_key in TRANSITIONS:
        with Image.open(KEYFRAMES / state / f"frame-{start_key:02d}.png") as opened:
            start_centroid = alpha_centroid(opened.convert("RGBA"))
        with Image.open(KEYFRAMES / state / f"frame-{end_key:02d}.png") as opened:
            end_centroid = alpha_centroid(opened.convert("RGBA"))
        for numerator in range(1, FACTOR):
            fraction = numerator / FACTOR
            output_index = start_key * FACTOR + numerator
            destination = OUTPUT / state / f"frame-{output_index:03d}.png"
            with Image.open(destination) as opened:
                before = opened.convert("RGBA")
            color_path = render_pair(
                args.executable, args.model, state, start_key, end_key, fraction, "color"
            )
            alpha_path = render_pair(
                args.executable, args.model, state, start_key, end_key, fraction, "alpha"
            )
            repaired = combine_frame(color_path, alpha_path)
            repaired, fit_report = safe_fit(repaired)
            target_centroid = (
                start_centroid[0] * (1 - fraction) + end_centroid[0] * fraction,
                start_centroid[1] * (1 - fraction) + end_centroid[1] * fraction,
            )
            repaired, alignment_report = align_to_target_centroid(repaired, target_centroid)
            repaired, hole_sizes = fill_tiny_enclosed_holes(repaired)
            repaired.save(destination, optimize=True)
            label = f"{state}-{output_index:03d}"
            comparison_rows.append((label, before, repaired))
            report["frames"].append(
                {
                    "frame": label,
                    "pair": [start_key, end_key],
                    "fraction": fraction,
                    "safeFit": fit_report,
                    "centroidAlignment": alignment_report,
                    "enclosedHolesFilled": hole_sizes,
                }
            )
    QA.mkdir(parents=True, exist_ok=True)
    make_before_after(comparison_rows)
    (QA / "targeted-transition-repairs.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"ok": True, "repairedFrames": len(comparison_rows)}, indent=2))


if __name__ == "__main__":
    main()
