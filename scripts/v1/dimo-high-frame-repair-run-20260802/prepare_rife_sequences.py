#!/usr/bin/env python3
"""Prepare looped RIFE inputs and combine its RGB/alpha outputs."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
KEYFRAMES = ROOT / "frames" / "repaired-keyframes"
INPUTS = ROOT / "frames" / "rife-input"
RAW = ROOT / "frames" / "rife-raw"
OUTPUT = ROOT / "frames" / "rife-interpolated"
QA = ROOT / "qa"
FACTOR = 4
CELL_SIZE = (192, 208)
SAFE_MARGIN = 4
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

sys.path.insert(0, str(ROOT.parent / "dimo-video-continuous-run-20260727"))
from extract_triptych_midpoints import bbox, clean_cell  # noqa: E402

sys.path.insert(0, str(ROOT.parent / "dimo-complete-frame-repair-run-20260728"))
from build_repaired_frames import enclosed_hole_components  # noqa: E402


def clear_hidden_rgb(image: Image.Image) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA")).copy()
    rgba[rgba[:, :, 3] == 0, :3] = 0
    return Image.fromarray(rgba, "RGBA")


def extend_edge_rgb(rgba: np.ndarray) -> np.ndarray:
    """Fill transparent RGB with nearest visible color for matte-safe VFI."""
    height, width = rgba.shape[:2]
    visible = rgba[:, :, 3] > 8
    if not np.any(visible):
        raise ValueError("cannot extend RGB from an empty sprite")
    result = rgba[:, :, :3].copy()
    assigned = visible.copy()
    queue: deque[tuple[int, int]] = deque(
        (int(y), int(x)) for y, x in zip(*np.nonzero(visible))
    )
    while queue:
        y, x = queue.popleft()
        for next_y, next_x in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if (
                0 <= next_y < height
                and 0 <= next_x < width
                and not assigned[next_y, next_x]
            ):
                assigned[next_y, next_x] = True
                result[next_y, next_x] = result[y, x]
                queue.append((next_y, next_x))
    return result


def prepare_state(state: str, count: int) -> None:
    color_dir = INPUTS / state / "color"
    alpha_dir = INPUTS / state / "alpha"
    if color_dir.parent.exists():
        shutil.rmtree(color_dir.parent)
    raw_state = RAW / state
    if raw_state.exists():
        shutil.rmtree(raw_state)
    color_dir.mkdir(parents=True)
    alpha_dir.mkdir(parents=True)
    (raw_state / "color").mkdir(parents=True)
    (raw_state / "alpha").mkdir(parents=True)
    for sequence_index in range(count + 1):
        key_index = sequence_index % count
        with Image.open(KEYFRAMES / state / f"frame-{key_index:02d}.png") as opened:
            rgba = np.asarray(clear_hidden_rgb(opened), dtype=np.uint8)
        filename = f"{sequence_index:08d}.png"
        # Extend edge colors under the transparent matte before RIFE. This
        # prevents newly exposed limbs from inheriting a black background and
        # lets the separately interpolated alpha restore the exact silhouette.
        Image.fromarray(extend_edge_rgb(rgba), "RGB").save(color_dir / filename, optimize=True)
        alpha = rgba[:, :, 3]
        Image.fromarray(np.repeat(alpha[:, :, None], 3, axis=2), "RGB").save(
            alpha_dir / filename,
            optimize=True,
        )


def safe_fit(image: Image.Image) -> tuple[Image.Image, dict[str, object]]:
    image = clear_hidden_rgb(clean_cell(image))
    left, top, right, bottom = bbox(image)
    visible = image.crop((left, top, right, bottom))
    maximum = (CELL_SIZE[0] - SAFE_MARGIN * 2, CELL_SIZE[1] - SAFE_MARGIN * 2)
    scale = min(1.0, maximum[0] / visible.width, maximum[1] / visible.height)
    if scale < 1.0:
        visible = visible.resize(
            (max(1, round(visible.width * scale)), max(1, round(visible.height * scale))),
            Image.Resampling.LANCZOS,
        )
    original_center = ((left + right) / 2, (top + bottom) / 2)
    x = round(original_center[0] - visible.width / 2)
    y = round(original_center[1] - visible.height / 2)
    x = min(max(x, SAFE_MARGIN), CELL_SIZE[0] - SAFE_MARGIN - visible.width)
    y = min(max(y, SAFE_MARGIN), CELL_SIZE[1] - SAFE_MARGIN - visible.height)
    result = Image.new("RGBA", CELL_SIZE, (0, 0, 0, 0))
    result.alpha_composite(visible, (x, y))
    result = clear_hidden_rgb(clean_cell(result))
    return result, {
        "scale": scale,
        "translation": [x - left, y - top],
        "bbox": list(bbox(result)),
    }


def alpha_centroid(image: Image.Image) -> tuple[float, float]:
    rgba = np.asarray(image.convert("RGBA"))
    alpha = rgba[:, :, 3]
    ys, xs = np.nonzero(alpha > 8)
    weights = alpha[ys, xs].astype(np.float64)
    return float(np.average(xs, weights=weights)), float(np.average(ys, weights=weights))


def align_to_target_centroid(
    image: Image.Image,
    target: tuple[float, float],
) -> tuple[Image.Image, dict[str, object]]:
    current = alpha_centroid(image)
    desired_dx = round(target[0] - current[0])
    desired_dy = round(target[1] - current[1])
    left, top, right, bottom = bbox(image)
    dx = min(max(desired_dx, SAFE_MARGIN - left), CELL_SIZE[0] - SAFE_MARGIN - right)
    dy = min(max(desired_dy, SAFE_MARGIN - top), CELL_SIZE[1] - SAFE_MARGIN - bottom)
    result = Image.new("RGBA", CELL_SIZE, (0, 0, 0, 0))
    result.alpha_composite(image, (dx, dy))
    result = clear_hidden_rgb(clean_cell(result))
    return result, {
        "target": list(target),
        "before": list(current),
        "desiredTranslation": [desired_dx, desired_dy],
        "appliedTranslation": [dx, dy],
        "after": list(alpha_centroid(result)),
    }


def fill_tiny_enclosed_holes(image: Image.Image, maximum_size: int = 2) -> tuple[Image.Image, list[int]]:
    """Fill only pixel defects; preserve intentional gaps between limbs."""
    rgba = np.asarray(clear_hidden_rgb(image)).copy()
    repaired: list[int] = []
    height, width = rgba.shape[:2]
    for component in enclosed_hole_components(rgba[:, :, 3]):
        if len(component) > maximum_size:
            continue
        hole = set(component)
        boundary: list[tuple[int, int]] = []
        for y, x in component:
            for next_y, next_x in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and (next_y, next_x) not in hole
                    and rgba[next_y, next_x, 3] > 8
                ):
                    boundary.append((next_y, next_x))
        boundary = sorted(set(boundary))
        if not boundary:
            continue
        for y, x in component:
            nearest_y, nearest_x = min(
                boundary,
                key=lambda point: ((point[0] - y) ** 2 + (point[1] - x) ** 2, point[0], point[1]),
            )
            rgba[y, x] = rgba[nearest_y, nearest_x]
        repaired.append(len(component))
    return clear_hidden_rgb(Image.fromarray(rgba, "RGBA")), repaired


def combine_state(state: str, count: int) -> dict[str, object]:
    color_paths = sorted((RAW / state / "color").glob("*.png"))
    alpha_paths = sorted((RAW / state / "alpha").glob("*.png"))
    expected_raw = count * FACTOR + 1
    if len(color_paths) != expected_raw or len(alpha_paths) != expected_raw:
        raise AssertionError(
            f"{state}: expected {expected_raw} raw color/alpha frames, "
            f"got {len(color_paths)}/{len(alpha_paths)}"
        )
    output_dir = OUTPUT / state
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    frame_reports: list[dict[str, object]] = []
    key_images: list[Image.Image] = []
    for key_index in range(count):
        with Image.open(KEYFRAMES / state / f"frame-{key_index:02d}.png") as opened:
            key_images.append(clear_hidden_rgb(opened))
    key_centroids = [alpha_centroid(image) for image in key_images]
    for index in range(count * FACTOR):
        destination = output_dir / f"frame-{index:03d}.png"
        if index % FACTOR == 0:
            key_index = index // FACTOR
            shutil.copy2(KEYFRAMES / state / f"frame-{key_index:02d}.png", destination)
            frame_reports.append({"frame": index, "kind": "exactKey", "keyIndex": key_index})
            continue
        with Image.open(color_paths[index]) as opened:
            interpolated_rgb = np.asarray(opened.convert("RGB"), dtype=np.uint8)
        with Image.open(alpha_paths[index]) as opened:
            alpha_rgb = np.asarray(opened.convert("RGB"), dtype=np.float32)
        alpha = np.mean(alpha_rgb, axis=2)
        rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
        visible = alpha > 2
        rgba[:, :, 3] = np.rint(alpha).astype(np.uint8)
        rgba[visible, :3] = interpolated_rgb[visible]
        synthesized = clear_hidden_rgb(clean_cell(Image.fromarray(rgba, "RGBA")))
        synthesized, fit_report = safe_fit(synthesized)
        key_index = index // FACTOR
        fraction = (index % FACTOR) / FACTOR
        next_centroid = key_centroids[(key_index + 1) % count]
        target_centroid = (
            key_centroids[key_index][0] * (1 - fraction) + next_centroid[0] * fraction,
            key_centroids[key_index][1] * (1 - fraction) + next_centroid[1] * fraction,
        )
        synthesized, centroid_report = align_to_target_centroid(synthesized, target_centroid)
        synthesized, hole_sizes = fill_tiny_enclosed_holes(synthesized)
        synthesized.save(destination, optimize=True)
        frame_reports.append({
            "frame": index,
            "kind": "rife",
            "enclosedHolesFilled": hole_sizes,
            "safeFit": fit_report,
            "centroidAlignment": centroid_report,
        })
    return {
        "keyframes": count,
        "outputFrames": count * FACTOR,
        "rawFramesIncludingLoopEndpoint": expected_raw,
        "frames": frame_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "combine"))
    parser.add_argument("--state", choices=tuple(STATE_COUNTS))
    args = parser.parse_args()
    states = {args.state: STATE_COUNTS[args.state]} if args.state else STATE_COUNTS
    if args.mode == "prepare":
        for state, count in states.items():
            prepare_state(state, count)
        print(json.dumps({"prepared": list(states), "factor": FACTOR}, indent=2))
        return
    report = {
        "ok": True,
        "method": "RIFE v4.6 neural frame interpolation with separately interpolated alpha",
        "factor": FACTOR,
        "frameDurationMilliseconds": 30,
        "states": {},
    }
    for state, count in states.items():
        report["states"][state] = combine_state(state, count)
    QA.mkdir(parents=True, exist_ok=True)
    name = f"rife-combine-{args.state}.json" if args.state else "rife-combine.json"
    (QA / name).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"combined": list(states), "factor": FACTOR}, indent=2))


if __name__ == "__main__":
    main()
