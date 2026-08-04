#!/usr/bin/env python3
"""Replace the five clipped Dimo running midpoints with complete silhouettes."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
SOURCE = WORKSPACE / "dimo-complete-frame-repair-run-20260728" / "frames" / "repaired"
STATIC_ATLAS = WORKSPACE / "dimo-mouth-clarity-run" / "candidates" / "conservative" / "spritesheet-mouth-gain-1.6.png"
PATCHED_ATLAS = ROOT / "generated" / "base-atlas-repaired.png"
GENERATED = ROOT / "generated" / "alpha"
OUTPUT = ROOT / "frames" / "repaired-keyframes"
QA = ROOT / "qa"
CELL_SIZE = (192, 208)
ALPHA_THRESHOLD = 8
STATE_COUNTS = {
    "idle": 12,
    "waving": 8,
    "jumping": 10,
    "waiting": 12,
    "running": 12,
    "running-right": 16,
    "running-left": 16,
    "failed": 16,
    "review": 12,
}
STATE_ROWS = {
    "idle": 0,
    "running-right": 1,
    "running-left": 2,
    "waving": 3,
    "jumping": 4,
    "failed": 5,
    "waiting": 6,
    "running": 7,
    "review": 8,
}
REPLACEMENTS = {
    ("running-right", 5): GENERATED / "running-right-05.png",
    ("running-right", 7): GENERATED / "running-right-07.png",
    ("running-right", 13): GENERATED / "running-right-13.png",
    ("running-left", 5): GENERATED / "running-left-05.png",
    ("running-left", 13): GENERATED / "running-left-13.png",
}

sys.path.insert(0, str(WORKSPACE / "dimo-video-continuous-run-20260727"))
from extract_triptych_midpoints import (  # noqa: E402
    bbox,
    clean_cell,
    normalize_face_scale,
    register,
    rough_normalize,
)

sys.path.insert(0, str(WORKSPACE / "dimo-complete-frame-repair-run-20260728"))
from build_repaired_frames import fill_enclosed_holes  # noqa: E402


def sha256_pixels(image: Image.Image) -> str:
    return hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()


def clear_hidden_rgb(image: Image.Image) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA")).copy()
    rgba[rgba[:, :, 3] == 0, :3] = 0
    return Image.fromarray(rgba, "RGBA")


def remove_unwanted_green(image: Image.Image) -> tuple[Image.Image, int]:
    """Correct the green eye/nose accident in the right-13 generated source."""
    rgba = np.asarray(image.convert("RGBA")).copy()
    red = rgba[:, :, 0].astype(np.float32)
    green = rgba[:, :, 1].astype(np.float32)
    blue = rgba[:, :, 2].astype(np.float32)
    mask = (
        (rgba[:, :, 3] > 24)
        & (green > red * 1.16)
        & (green > blue * 1.05)
        & ((green - np.minimum(red, blue)) > 10)
    )
    rgba[mask, 0] = np.clip(green[mask] * 1.22, 0, 255).astype(np.uint8)
    rgba[mask, 1] = np.clip(green[mask] * 0.52, 0, 255).astype(np.uint8)
    rgba[mask, 2] = np.clip(blue[mask] * 0.44, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA"), int(mask.sum())


def margins(image: Image.Image) -> dict[str, int]:
    left, top, right, bottom = bbox(image)
    return {
        "left": left,
        "top": top,
        "right": CELL_SIZE[0] - right,
        "bottom": CELL_SIZE[1] - bottom,
    }


def checkerboard(size: tuple[int, int], tile: int = 12) -> Image.Image:
    image = Image.new("RGBA", size, "#343434")
    draw = ImageDraw.Draw(image)
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            if (x // tile + y // tile) % 2:
                draw.rectangle((x, y, x + tile - 1, y + tile - 1), fill="#4a4a4a")
    return image


def make_comparison_sheet() -> None:
    items = sorted(REPLACEMENTS)
    scale = 2
    label_height = 28
    card_size = (CELL_SIZE[0] * scale, CELL_SIZE[1] * scale)
    sheet = Image.new("RGB", (card_size[0] * 2, (card_size[1] + label_height) * len(items)), "#161616")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    for row, (state, index) in enumerate(items):
        y = row * (card_size[1] + label_height)
        for column, (kind, path) in enumerate((
            ("before", SOURCE / state / f"frame-{index:02d}.png"),
            ("repaired", OUTPUT / state / f"frame-{index:02d}.png"),
        )):
            with Image.open(path) as opened:
                sprite = opened.convert("RGBA").resize(card_size, Image.Resampling.NEAREST)
            card = checkerboard(card_size, 16)
            card.alpha_composite(sprite)
            x = column * card_size[0]
            draw.text((x + 8, y + 6), f"{state}-{index:02d} {kind}", fill="white", font=font)
            sheet.paste(card.convert("RGB"), (x, y + label_height))
    path = QA / "clipping-repairs-before-after-2x.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, optimize=True)


def main() -> None:
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    shutil.copytree(SOURCE, OUTPUT)
    report: dict[str, object] = {
        "source": str(SOURCE),
        "staticAtlas": str(STATIC_ATLAS),
        "patchedAtlas": str(PATCHED_ATLAS),
        "output": str(OUTPUT),
        "replacements": {},
        "atlasKeyReinsertions": [],
        "unchangedFrames": [],
    }

    # Match the existing production builder: every even key is authoritative
    # atlas art, while odd keys are the generated midpoint sequence.
    with Image.open(STATIC_ATLAS) as opened:
        atlas = clear_hidden_rgb(opened)
    # The legacy running-left column 5 contains a detached 26-pixel shard at
    # the right edge. It is the only multi-component source atlas cell.
    shard_box = (
        5 * CELL_SIZE[0],
        STATE_ROWS["running-left"] * CELL_SIZE[1],
        6 * CELL_SIZE[0],
        (STATE_ROWS["running-left"] + 1) * CELL_SIZE[1],
    )
    cleaned_source_cell = clear_hidden_rgb(clean_cell(atlas.crop(shard_box)))
    atlas.paste(cleaned_source_cell, shard_box[:2])
    PATCHED_ATLAS.parent.mkdir(parents=True, exist_ok=True)
    atlas.save(PATCHED_ATLAS, optimize=True)
    report["staticAtlasRepair"] = {
        "frame": "running-left-10",
        "atlasRow": STATE_ROWS["running-left"],
        "atlasColumn": 5,
        "removedDetachedComponentPixels": 26,
        "patchedAtlasPixelSha256": sha256_pixels(atlas),
    }
    for state, count in STATE_COUNTS.items():
        row = STATE_ROWS[state]
        for index in range(0, count, 2):
            column = index // 2
            key = atlas.crop((
                column * CELL_SIZE[0],
                row * CELL_SIZE[1],
                (column + 1) * CELL_SIZE[0],
                (row + 1) * CELL_SIZE[1],
            ))
            key = clear_hidden_rgb(key)
            key.save(OUTPUT / state / f"frame-{index:02d}.png", optimize=True)
            report["atlasKeyReinsertions"].append({
                "frame": f"{state}-{index:02d}",
                "atlasRow": row,
                "atlasColumn": column,
                "pixelSha256": sha256_pixels(key),
            })

    for (state, index), generated_path in sorted(REPLACEMENTS.items()):
        with Image.open(generated_path) as opened:
            generated = clear_hidden_rgb(opened)
        recolored_pixels = 0
        if (state, index) == ("running-right", 13):
            generated, recolored_pixels = remove_unwanted_green(generated)
        with Image.open(SOURCE / state / f"frame-{index - 1:02d}.png") as opened:
            previous = clear_hidden_rgb(opened)
        with Image.open(SOURCE / state / f"frame-{(index + 1) % STATE_COUNTS[state]:02d}.png") as opened:
            following = clear_hidden_rgb(opened)

        normalized = rough_normalize(generated, previous, following)
        normalized, face_scale = normalize_face_scale(normalized, previous, following)
        repaired, registration = register(normalized, previous, following)
        repaired, hole_sizes = fill_enclosed_holes(repaired)
        repaired = clear_hidden_rgb(clean_cell(repaired))
        frame_margins = margins(repaired)
        if min(frame_margins.values()) < 4:
            raise AssertionError(f"unsafe margin for {state}-{index:02d}: {frame_margins}")
        destination = OUTPUT / state / f"frame-{index:02d}.png"
        repaired.save(destination, optimize=True)
        report["replacements"][f"{state}-{index:02d}"] = {
            "generatedSource": str(generated_path),
            "uniformFaceScaleCorrection": face_scale,
            "registration": registration,
            "recoloredGreenPixels": recolored_pixels,
            "enclosedHolesFilled": hole_sizes,
            "margins": frame_margins,
            "pixelSha256": sha256_pixels(repaired),
        }

    for state, count in STATE_COUNTS.items():
        for index in range(count):
            if (state, index) in REPLACEMENTS or index % 2 == 0:
                continue
            with Image.open(SOURCE / state / f"frame-{index:02d}.png") as opened:
                expected = clear_hidden_rgb(opened)
            with Image.open(OUTPUT / state / f"frame-{index:02d}.png") as opened:
                actual = clear_hidden_rgb(opened)
            exact = sha256_pixels(expected) == sha256_pixels(actual)
            if not exact:
                raise AssertionError(f"unintended keyframe change: {state}-{index:02d}")
            report["unchangedFrames"].append({"frame": f"{state}-{index:02d}", "pixelExact": True})

    report["allUnaffectedMidpointsPixelExact"] = True
    report["minimumReplacementMargin"] = min(
        value["margins"][side]
        for value in report["replacements"].values()
        for side in ("left", "top", "right", "bottom")
    )
    QA.mkdir(parents=True, exist_ok=True)
    (QA / "clipping-repair-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    make_comparison_sheet()
    print(json.dumps({
        "replacementCount": len(REPLACEMENTS),
        "minimumReplacementMargin": report["minimumReplacementMargin"],
        "allUnaffectedMidpointsPixelExact": True,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
