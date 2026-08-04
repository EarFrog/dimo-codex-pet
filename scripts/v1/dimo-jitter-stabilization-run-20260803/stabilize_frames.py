#!/usr/bin/env python3
"""Stabilize Dimo in-betweens without changing any exact source keyframe."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
SOURCE = WORKSPACE / "dimo-high-frame-repair-run-20260802" / "frames" / "rife-interpolated"
OUTPUT = ROOT / "frames" / "stabilized"
QA = ROOT / "qa"
CELL_SIZE = (192, 208)
SAFE_MARGIN = 4
FACTOR = 4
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
# These three review poses were independently approved as a deliberately
# redrawn paw-lowering turn. Their silhouette-area change is semantic motion,
# not interpolation jitter, so preserve them exactly.
APPROVED_SYNTHESIZED = {("review", 29), ("review", 30), ("review", 31)}

sys.path.insert(0, str(WORKSPACE / "dimo-high-frame-repair-run-20260802"))
from prepare_rife_sequences import (  # noqa: E402
    bbox,
    clear_hidden_rgb,
    clean_cell,
    fill_tiny_enclosed_holes,
)


def pixel_sha(image: Image.Image) -> str:
    return hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()


def metrics(image: Image.Image) -> dict[str, float]:
    rgba = np.asarray(image.convert("RGBA"))
    alpha = rgba[:, :, 3]
    ys, xs = np.nonzero(alpha > 8)
    weights = alpha[ys, xs].astype(np.float64)
    left, top, right, bottom = bbox(image)
    return {
        "centroidX": float(np.average(xs, weights=weights)),
        "centroidY": float(np.average(ys, weights=weights)),
        "alphaMass": float(alpha.sum() / 255.0),
        "left": float(left),
        "top": float(top),
        "right": float(right),
        "bottom": float(bottom),
        "width": float(right - left),
        "height": float(bottom - top),
    }


def largest_component_size(mask: np.ndarray) -> tuple[int, int]:
    seen = np.zeros(mask.shape, dtype=bool)
    sizes: list[int] = []
    height, width = mask.shape
    for start_y, start_x in zip(*np.nonzero(mask)):
        if seen[start_y, start_x]:
            continue
        queue: deque[tuple[int, int]] = deque([(int(start_y), int(start_x))])
        seen[start_y, start_x] = True
        size = 0
        while queue:
            y, x = queue.popleft()
            size += 1
            for next_y, next_x in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and mask[next_y, next_x]
                    and not seen[next_y, next_x]
                ):
                    seen[next_y, next_x] = True
                    queue.append((next_y, next_x))
        sizes.append(size)
    sizes.sort(reverse=True)
    return (sizes[0] if sizes else 0, len(sizes))


def interpolate(start: float, end: float, fraction: float) -> float:
    return start * (1.0 - fraction) + end * fraction


def trim_visible(image: Image.Image) -> Image.Image:
    return image.crop(bbox(image))


def resize_visible(image: Image.Image, scale: float) -> tuple[Image.Image, float]:
    visible = trim_visible(clear_hidden_rgb(image))
    requested_scale = scale
    maximum = (CELL_SIZE[0] - SAFE_MARGIN * 2, CELL_SIZE[1] - SAFE_MARGIN * 2)
    scale = min(scale, maximum[0] / visible.width, maximum[1] / visible.height)
    resized = visible.resize(
        (
            max(1, round(visible.width * scale)),
            max(1, round(visible.height * scale)),
        ),
        Image.Resampling.LANCZOS,
    )
    resized = trim_visible(clear_hidden_rgb(clean_cell(resized)))
    return resized, scale / requested_scale if requested_scale else 1.0


def place_stabilized(
    image: Image.Image,
    scale: float,
    target_x: float,
    target_vertical: float,
    vertical_mode: str,
) -> tuple[Image.Image, dict[str, object]]:
    visible, fit_ratio = resize_visible(image, scale)
    visible_metrics = metrics(visible)
    x = round(target_x - visible_metrics["centroidX"])
    if vertical_mode == "centroid":
        y = round(target_vertical - visible_metrics["centroidY"])
    else:
        y = round(target_vertical - visible_metrics["bottom"])
    requested_position = [x, y]
    x = min(max(x, SAFE_MARGIN), CELL_SIZE[0] - SAFE_MARGIN - visible.width)
    y = min(max(y, SAFE_MARGIN), CELL_SIZE[1] - SAFE_MARGIN - visible.height)
    result = Image.new("RGBA", CELL_SIZE, (0, 0, 0, 0))
    result.alpha_composite(visible, (x, y))
    result = clear_hidden_rgb(clean_cell(result))
    result, hole_sizes = fill_tiny_enclosed_holes(result)
    return result, {
        "requestedScale": scale,
        "fitRatio": fit_ratio,
        "requestedPosition": requested_position,
        "appliedPosition": [x, y],
        "positionClamped": requested_position != [x, y],
        "enclosedHolesFilled": hole_sizes,
    }


def interpolation_residuals(items: list[dict[str, float]], state: str) -> dict[str, object]:
    mass_errors: list[float] = []
    x_errors: list[float] = []
    vertical_errors: list[float] = []
    vertical_key = "centroidY" if state == "jumping" else "bottom"
    count = len(items)
    worst: dict[str, tuple[float, int]] = {
        "alphaMassPercent": (0.0, -1),
        "centroidX": (0.0, -1),
        "verticalAnchor": (0.0, -1),
    }
    for index, item in enumerate(items):
        if index % FACTOR == 0:
            continue
        key_index = (index // FACTOR) * FACTOR
        next_index = (key_index + FACTOR) % count
        fraction = (index % FACTOR) / FACTOR
        start = items[key_index]
        end = items[next_index]
        target_mass = interpolate(start["alphaMass"], end["alphaMass"], fraction)
        mass_error = abs(item["alphaMass"] - target_mass) / target_mass * 100.0
        target_x = interpolate(start["centroidX"], end["centroidX"], fraction)
        x_error = abs(item["centroidX"] - target_x)
        target_vertical = interpolate(start[vertical_key], end[vertical_key], fraction)
        vertical_error = abs(item[vertical_key] - target_vertical)
        mass_errors.append(mass_error)
        x_errors.append(x_error)
        vertical_errors.append(vertical_error)
        for name, value in (
            ("alphaMassPercent", mass_error),
            ("centroidX", x_error),
            ("verticalAnchor", vertical_error),
        ):
            if value > worst[name][0]:
                worst[name] = (value, index)
    return {
        "verticalAnchor": vertical_key,
        "alphaMassPercent": {
            "rms": math.sqrt(sum(value * value for value in mass_errors) / len(mass_errors)),
            "maximum": worst["alphaMassPercent"][0],
            "worstFrame": worst["alphaMassPercent"][1],
        },
        "centroidXPixelError": {
            "rms": math.sqrt(sum(value * value for value in x_errors) / len(x_errors)),
            "maximum": worst["centroidX"][0],
            "worstFrame": worst["centroidX"][1],
        },
        "verticalAnchorPixelError": {
            "rms": math.sqrt(sum(value * value for value in vertical_errors) / len(vertical_errors)),
            "maximum": worst["verticalAnchor"][0],
            "worstFrame": worst["verticalAnchor"][1],
        },
    }


def checkerboard(size: tuple[int, int], tile: int = 12) -> Image.Image:
    image = Image.new("RGBA", size, "#303030")
    draw = ImageDraw.Draw(image)
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            if (x // tile + y // tile) % 2:
                draw.rectangle((x, y, x + tile - 1, y + tile - 1), fill="#464646")
    return image


def make_comparison_preview(
    state: str,
    before: list[Image.Image],
    after: list[Image.Image],
) -> None:
    label_height = 22
    frames: list[Image.Image] = []
    font = ImageFont.load_default(size=11)
    for index, (old, new) in enumerate(zip(before, after)):
        frame = Image.new("RGB", (CELL_SIZE[0] * 2, CELL_SIZE[1] + label_height), "#161616")
        draw = ImageDraw.Draw(frame)
        draw.text((5, 4), f"{state} {index:03d} BEFORE", fill="white", font=font)
        draw.text((CELL_SIZE[0] + 5, 4), f"{state} {index:03d} STABLE", fill="white", font=font)
        for column, sprite in enumerate((old, new)):
            card = checkerboard(CELL_SIZE)
            card.alpha_composite(sprite)
            frame.paste(card.convert("RGB"), (column * CELL_SIZE[0], label_height))
        frames.append(frame)
    output_dir = QA / "stability-comparisons"
    output_dir.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_dir / f"{state}.gif",
        save_all=True,
        append_images=frames[1:],
        duration=30,
        loop=0,
        disposal=2,
        optimize=False,
    )


def stabilize_state(state: str, key_count: int) -> dict[str, object]:
    source_paths = sorted((SOURCE / state).glob("frame-*.png"))
    expected = key_count * FACTOR
    if len(source_paths) != expected:
        raise AssertionError(f"{state}: expected {expected} frames, got {len(source_paths)}")
    before: list[Image.Image] = []
    for path in source_paths:
        with Image.open(path) as opened:
            before.append(clear_hidden_rgb(opened))
    before_metrics = [metrics(image) for image in before]
    destination_dir = OUTPUT / state
    if destination_dir.exists():
        shutil.rmtree(destination_dir)
    destination_dir.mkdir(parents=True)
    after: list[Image.Image] = []
    frame_reports: list[dict[str, object]] = []
    for index, image in enumerate(before):
        destination = destination_dir / f"frame-{index:03d}.png"
        if index % FACTOR == 0 or (state, index) in APPROVED_SYNTHESIZED:
            shutil.copy2(source_paths[index], destination)
            after.append(image)
            frame_reports.append({
                "frame": index,
                "kind": "exactKey" if index % FACTOR == 0 else "approvedDiscretePose",
                "pixelExact": True,
            })
            continue
        key_index = (index // FACTOR) * FACTOR
        next_index = (key_index + FACTOR) % expected
        fraction = (index % FACTOR) / FACTOR
        start = before_metrics[key_index]
        end = before_metrics[next_index]
        current = before_metrics[index]
        target_mass = interpolate(start["alphaMass"], end["alphaMass"], fraction)
        requested_scale = math.sqrt(target_mass / current["alphaMass"])
        requested_scale = min(1.06, max(0.94, requested_scale))
        target_x = interpolate(start["centroidX"], end["centroidX"], fraction)
        vertical_key = "centroidY" if state == "jumping" else "bottom"
        target_vertical = interpolate(start[vertical_key], end[vertical_key], fraction)
        stabilized, transform = place_stabilized(
            image,
            requested_scale,
            target_x,
            target_vertical,
            "centroid" if state == "jumping" else "bottom",
        )
        stabilized.save(destination, optimize=True)
        after.append(stabilized)
        frame_reports.append(
            {
                "frame": index,
                "kind": "stabilizedInbetween",
                "fraction": fraction,
                "targetAlphaMass": target_mass,
                "targetCentroidX": target_x,
                "targetVerticalAnchor": target_vertical,
                "verticalAnchor": vertical_key,
                **transform,
            }
        )
    after_metrics = [metrics(image) for image in after]
    minimum_margin = 10_000
    hidden_rgb = 0
    component_failures: list[dict[str, object]] = []
    key_exact = True
    for index, image in enumerate(after):
        rgba = np.asarray(image)
        alpha = rgba[:, :, 3]
        left, top, right, bottom = bbox(image)
        minimum_margin = min(
            minimum_margin,
            left,
            top,
            CELL_SIZE[0] - right,
            CELL_SIZE[1] - bottom,
        )
        hidden_rgb += int(np.count_nonzero(rgba[alpha == 0, :3]))
        largest, components = largest_component_size(alpha > 8)
        if components != 1:
            component_failures.append({"frame": index, "components": components, "largest": largest})
        if index % FACTOR == 0:
            key_exact &= pixel_sha(image) == pixel_sha(before[index])
    make_comparison_preview(state, before, after)
    return {
        "frameCount": expected,
        "exactKeyCount": key_count,
        "allExactKeysPixelExact": key_exact,
        "minimumMargin": minimum_margin,
        "hiddenRgbNonzero": hidden_rgb,
        "componentFailures": component_failures,
        "transforms": frame_reports,
        "before": interpolation_residuals(before_metrics, state),
        "after": interpolation_residuals(after_metrics, state),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    states: dict[str, object] = {}
    for state, key_count in STATE_COUNTS.items():
        states[state] = stabilize_state(state, key_count)
    report = {
        "ok": all(
            item["allExactKeysPixelExact"]
            and item["minimumMargin"] >= SAFE_MARGIN
            and item["hiddenRgbNonzero"] == 0
            and not item["componentFailures"]
            for item in states.values()
        ),
        "method": "exact keys plus alpha-mass, centroid-X, and grounded-baseline stabilization",
        "source": str(SOURCE),
        "output": str(OUTPUT),
        "factor": FACTOR,
        "verticalPolicy": {
            "jumping": "linear alpha centroid to preserve intended jump arc",
            "otherStates": "linear silhouette bottom to suppress baseline shake",
        },
        "states": states,
    }
    (QA / "stability-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "ok": report["ok"],
        "states": {
            state: {
                "massMaxBefore": round(item["before"]["alphaMassPercent"]["maximum"], 3),
                "massMaxAfter": round(item["after"]["alphaMassPercent"]["maximum"], 3),
                "centroidXMaxBefore": round(item["before"]["centroidXPixelError"]["maximum"], 3),
                "centroidXMaxAfter": round(item["after"]["centroidXPixelError"]["maximum"], 3),
                "verticalMaxBefore": round(item["before"]["verticalAnchorPixelError"]["maximum"], 3),
                "verticalMaxAfter": round(item["after"]["verticalAnchorPixelError"]["maximum"], 3),
            }
            for state, item in states.items()
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
