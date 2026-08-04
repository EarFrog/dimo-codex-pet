#!/usr/bin/env python3
"""Extract and register three clean generated review turn in-betweens."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from prepare_rife_sequences import (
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

from extract_triptych_midpoints import normalize_face_scale, rough_normalize
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "generated" / "raw" / "review-07-08-triptych.png"
LOWERING_SOURCE = ROOT / "generated" / "raw" / "review-07-08-lowering-diptych.png"
ALPHA_DIR = ROOT / "generated" / "alpha" / "review-07-08-triptych"
REGISTERED_DIR = ROOT / "frames" / "generated-review-repair"
FRACTIONS = (0.25, 0.50, 0.75)
OUTPUT_INDICES = (29, 30, 31)
CELL_SIZE = (192, 208)


def remove_green_key(image: Image.Image) -> tuple[Image.Image, dict[str, object]]:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    height, width = rgb.shape[:2]
    corner = max(8, min(32, height // 8, width // 8))
    samples = np.concatenate(
        (
            rgb[:corner, :corner].reshape(-1, 3),
            rgb[:corner, -corner:].reshape(-1, 3),
            rgb[-corner:, :corner].reshape(-1, 3),
            rgb[-corner:, -corner:].reshape(-1, 3),
        )
    )
    key = np.median(samples, axis=0)
    red, green, blue = (rgb[:, :, index] for index in range(3))
    key_excess = float(key[1] - max(key[0], key[2]))
    if key_excess < 128:
        raise ValueError(f"corner matte is not green enough: {key.tolist()}")
    green_excess = np.clip(green - np.maximum(red, blue), 0, 255)
    alpha = 255.0 * (1.0 - np.clip(green_excess / key_excess, 0.0, 1.0))
    alpha_unit = np.maximum(alpha / 255.0, 1.0 / 255.0)
    foreground = np.empty_like(rgb)
    for channel in range(3):
        foreground[:, :, channel] = (
            rgb[:, :, channel] - (1.0 - alpha_unit) * key[channel]
        ) / alpha_unit
    foreground = np.clip(foreground, 0, 255)
    alpha = np.where(alpha <= 8, 0, alpha)
    rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.rint(foreground).astype(np.uint8)
    rgba[:, :, 3] = np.rint(alpha).astype(np.uint8)
    rgba[alpha == 0, :3] = 0
    result = clear_hidden_rgb(clean_cell(Image.fromarray(rgba, "RGBA")))
    return result, {
        "estimatedKeyRgb": [int(round(value)) for value in key],
        "estimatedKeyGreenExcess": key_excess,
    }


def checkerboard(size: tuple[int, int], tile: int = 12) -> Image.Image:
    image = Image.new("RGBA", size, "#303030")
    draw = ImageDraw.Draw(image)
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            if (x // tile + y // tile) % 2:
                draw.rectangle((x, y, x + tile - 1, y + tile - 1), fill="#464646")
    return image


def make_comparison(rows: list[tuple[str, Image.Image, Image.Image]]) -> None:
    label_height = 24
    sheet = Image.new(
        "RGB", (CELL_SIZE[0] * 2, len(rows) * (CELL_SIZE[1] + label_height)), "#171717"
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=12)
    for row, (label, before, after) in enumerate(rows):
        y = row * (CELL_SIZE[1] + label_height)
        draw.text((5, y + 5), f"{label} BEFORE", fill="white", font=font)
        draw.text((CELL_SIZE[0] + 5, y + 5), f"{label} AFTER", fill="white", font=font)
        for column, frame in enumerate((before, after)):
            card = checkerboard(CELL_SIZE)
            card.alpha_composite(frame)
            sheet.paste(card.convert("RGB"), (column * CELL_SIZE[0], y + label_height))
    sheet.save(QA / "review-generated-repair-before-after.png", optimize=True)


def main() -> None:
    with Image.open(SOURCE) as opened:
        triptych = opened.convert("RGB")
    with Image.open(LOWERING_SOURCE) as opened:
        lowering_diptych = opened.convert("RGB")
    with Image.open(KEYFRAMES / "review" / "frame-07.png") as opened:
        start = clear_hidden_rgb(opened)
    with Image.open(KEYFRAMES / "review" / "frame-08.png") as opened:
        end = clear_hidden_rgb(opened)
    start_centroid = alpha_centroid(start)
    end_centroid = alpha_centroid(end)
    ALPHA_DIR.mkdir(parents=True, exist_ok=True)
    REGISTERED_DIR.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, object]] = []
    comparisons: list[tuple[str, Image.Image, Image.Image]] = []
    for panel_index, (fraction, output_index) in enumerate(zip(FRACTIONS, OUTPUT_INDICES)):
        if output_index == 29:
            panel_source = triptych
            source_panel_index = 0
            source_panel_count = 3
            source_path = SOURCE
        else:
            panel_source = lowering_diptych
            source_panel_index = output_index - 30
            source_panel_count = 2
            source_path = LOWERING_SOURCE
        left = round(panel_source.width * source_panel_index / source_panel_count)
        right = round(panel_source.width * (source_panel_index + 1) / source_panel_count)
        panel = panel_source.crop((left, 0, right, panel_source.height))
        extracted, key_report = remove_green_key(panel)
        extracted_path = ALPHA_DIR / f"panel-{panel_index + 1}.png"
        extracted.save(extracted_path, optimize=True)
        source_method = "generated discrete pose with progressively lowered review paw"
        source_paths = [str(extracted_path)]
        normalized = rough_normalize(extracted, start, end)
        if output_index == 29:
            normalized, scale = normalize_face_scale(normalized, start, end)
        else:
            # rough_normalize already matches the neighboring silhouette size.
            # A second height normalization would over-enlarge these wider
            # frontal poses and leave no horizontal room for centroid alignment.
            scale = 1.0
        normalized, fit_report = safe_fit(normalized)
        target_centroid = (
            start_centroid[0] * (1 - fraction) + end_centroid[0] * fraction,
            start_centroid[1] * (1 - fraction) + end_centroid[1] * fraction,
        )
        normalized, alignment_report = align_to_target_centroid(normalized, target_centroid)
        normalized, holes = fill_tiny_enclosed_holes(normalized)
        generated_path = REGISTERED_DIR / f"review-{output_index:03d}.png"
        normalized.save(generated_path, optimize=True)
        destination = OUTPUT / "review" / f"frame-{output_index:03d}.png"
        with Image.open(destination) as opened:
            before = opened.convert("RGBA")
        normalized.save(destination, optimize=True)
        label = f"review-{output_index:03d}"
        comparisons.append((label, before, normalized))
        reports.append(
            {
                "frame": label,
                "fraction": fraction,
                "generatedSource": str(source_path),
                "sourcePanel": [left, 0, right, panel_source.height],
                "alphaSource": str(extracted_path),
                "registeredSource": str(generated_path),
                "selectedSourceMethod": source_method,
                "selectedSourcePaths": source_paths,
                "greenKey": key_report,
                "uniformScaleCorrection": scale,
                "safeFit": fit_report,
                "centroidAlignment": alignment_report,
                "enclosedHolesFilled": holes,
            }
        )
    make_comparison(comparisons)
    report = {
        "ok": True,
        "source": str(SOURCE),
        "loweringSource": str(LOWERING_SOURCE),
        "transition": ["review-07", "review-08"],
        "method": "three clean generated discrete poses with progressive review-paw lowering",
        "geometricWarp": False,
        "frames": reports,
    }
    (QA / "review-generated-repair.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"ok": True, "repairedFrames": len(reports)}, indent=2))


if __name__ == "__main__":
    main()
