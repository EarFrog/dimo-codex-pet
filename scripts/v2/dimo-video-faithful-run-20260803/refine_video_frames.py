#!/usr/bin/env python3
"""Extract DiMo from every reference-video frame and register it as pet cells.

The source video is authoritative.  Vision instance masks are used as a soft
prior only; a tracked royal-blue seed keeps the fountain and foliage from being
mistaken for the character.  The output uses one scale for all frames and only
removes world-space translation, preserving the source pose and vertical motion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage


CELL_SIZE = (192, 208)
TARGET_ANCHOR_X = 96
TARGET_BASELINE_Y = 200
SAFE_MARGIN = 4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_palette_lookup(atlas_path: Path, dilation: int = 1) -> np.ndarray:
    with Image.open(atlas_path) as opened:
        rgba = np.asarray(opened.convert("RGBA"))
    colors = rgba[:, :, :3][rgba[:, :, 3] > 128] >> 3
    occupied = np.zeros((32, 32, 32), dtype=bool)
    occupied[colors[:, 0], colors[:, 1], colors[:, 2]] = True
    allowed = ndimage.binary_dilation(
        occupied,
        structure=np.ones((3, 3, 3), dtype=bool),
        iterations=dilation,
    )
    return allowed


def strict_dimo_blue(rgb: np.ndarray) -> np.ndarray:
    values = rgb.astype(np.int16)
    red, green, blue = values[:, :, 0], values[:, :, 1], values[:, :, 2]
    return (
        (blue > 112)
        & (blue - red > 62)
        & (blue - green > 30)
        & (green < 190)
        & (red < 155)
    )


def component_records(mask: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    objects = ndimage.find_objects(labels)
    records: list[dict] = []
    for label_id, slices in enumerate(objects, start=1):
        if slices is None:
            continue
        ys, xs = slices
        area = int(np.count_nonzero(labels[slices] == label_id))
        records.append(
            {
                "label": label_id,
                "area": area,
                "bbox": (xs.start, ys.start, xs.stop, ys.stop),
                "center": ((xs.start + xs.stop) / 2.0, (ys.start + ys.stop) / 2.0),
            }
        )
    return labels, records


def choose_blue_seed(
    rgb: np.ndarray,
    previous_center: tuple[float, float] | None,
) -> tuple[np.ndarray, dict]:
    strict = strict_dimo_blue(rgb)
    strict = ndimage.binary_closing(strict, structure=np.ones((3, 3), dtype=bool))
    labels, records = component_records(strict)
    viable = []
    for record in records:
        x0, y0, x1, y1 = record["bbox"]
        width, height = x1 - x0, y1 - y0
        if record["area"] < 70 or width < 5 or height < 5:
            continue
        if width > 430 or height > 430:
            continue
        score = math.log1p(record["area"]) * 2.5
        if width > 300:
            score -= (width - 300) / 12.0
        if width / max(1, height) > 3.2:
            score -= 7.0
        if previous_center is not None:
            distance = math.dist(record["center"], previous_center)
            score -= distance / 75.0
        viable.append((score, record))
    if not viable:
        raise ValueError("no plausible DiMo-blue component")
    selected = max(viable, key=lambda item: item[0])[1]
    merged_labels = [selected["label"]]
    for record in records:
        x0, y0, x1, y1 = record["bbox"]
        width, height = x1 - x0, y1 - y0
        if (
            record["label"] != selected["label"]
            and record["area"] >= 55
            and width <= 300
            and height <= 350
            and math.dist(record["center"], selected["center"]) <= 210
        ):
            merged_labels.append(record["label"])
    seed = np.isin(labels, merged_labels)
    seed_box = bbox(seed)
    ys, xs = np.nonzero(seed)
    selected = {
        **selected,
        "area": int(len(xs)),
        "bbox": seed_box,
        "center": (float(np.median(xs)), float(np.median(ys))),
        "merged_labels": merged_labels,
    }
    return seed, selected


def expanded_roi(
    bbox: tuple[int, int, int, int],
    size: tuple[int, int],
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    width, height = size
    return (
        max(0, x0 - 95),
        max(0, y0 - 110),
        min(width, x1 + 95),
        min(height, y1 + 38),
    )


def select_vision_alpha(
    candidate_paths: list[Path],
    seed: np.ndarray,
) -> tuple[np.ndarray, str | None, int]:
    probe = ndimage.binary_dilation(seed, iterations=10)
    best_alpha = np.zeros(seed.shape, dtype=np.uint8)
    best_path: str | None = None
    best_overlap = 0
    for path in candidate_paths:
        with Image.open(path) as opened:
            alpha = np.asarray(opened.convert("RGBA"))[:, :, 3]
        overlap = int(np.count_nonzero((alpha > 24) & probe))
        if overlap > best_overlap:
            best_overlap = overlap
            best_alpha = alpha.copy()
            best_path = str(path)
    return best_alpha, best_path, best_overlap


def bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("empty foreground mask")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def choose_seeded_component(candidate: np.ndarray, seed: np.ndarray) -> np.ndarray:
    grown = ndimage.binary_closing(candidate, structure=np.ones((3, 3), dtype=bool))
    grown = ndimage.binary_dilation(grown, iterations=1)
    labels, count = ndimage.label(grown, structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        raise ValueError("no candidate foreground components")
    seed_probe = ndimage.binary_dilation(seed, iterations=10)
    overlaps = ndimage.sum(seed_probe, labels, index=np.arange(1, count + 1))
    selected_label = int(np.argmax(overlaps)) + 1
    if float(overlaps[selected_label - 1]) <= 0:
        raise ValueError("foreground candidate does not overlap tracked seed")
    region = labels == selected_label
    core = region & (candidate | ndimage.binary_erosion(region, iterations=2))
    return ndimage.binary_fill_holes(core)


def make_checkerboard(size: tuple[int, int]) -> Image.Image:
    canvas = Image.new("RGBA", size, "#eeeeee")
    draw = ImageDraw.Draw(canvas)
    tile = 12
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            if (x // tile + y // tile) % 2:
                draw.rectangle(
                    (x, y, min(size[0], x + tile) - 1, min(size[1], y + tile) - 1),
                    fill="#cfcfcf",
                )
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--instances-dir", required=True, type=Path)
    parser.add_argument("--reference-dir", required=True, type=Path)
    parser.add_argument("--palette-atlas", required=True, type=Path)
    parser.add_argument("--cutouts-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--preview", required=True, type=Path)
    parser.add_argument("--contact-sheet", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    source_paths = sorted(args.source_dir.glob("frame-*.png"))
    reference_paths = sorted(args.reference_dir.glob("frame-*.png"))
    if not source_paths or not reference_paths:
        raise SystemExit("source and reference frame directories must be populated")

    reference_frames = [
        np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        for path in reference_paths
    ]
    background = np.median(np.stack(reference_frames), axis=0).astype(np.uint8)
    palette_lookup = build_palette_lookup(args.palette_atlas)
    args.cutouts_dir.mkdir(parents=True, exist_ok=True)

    previous_center: tuple[float, float] | None = None
    prepared: list[dict] = []
    for frame_index, source_path in enumerate(source_paths):
        with Image.open(source_path) as opened:
            rgb = np.asarray(opened.convert("RGB"), dtype=np.uint8)
        seed, seed_record = choose_blue_seed(rgb, previous_center)
        previous_center = seed_record["center"]
        roi_box = expanded_roi(seed_record["bbox"], (rgb.shape[1], rgb.shape[0]))
        rx0, ry0, rx1, ry1 = roi_box
        roi = np.zeros(seed.shape, dtype=bool)
        roi[ry0:ry1, rx0:rx1] = True

        candidates = sorted(args.instances_dir.glob(f"{source_path.stem}-instance-*.png"))
        vision_alpha, vision_path, vision_overlap = select_vision_alpha(candidates, seed)
        values = rgb.astype(np.int16)
        red, green, blue = values[:, :, 0], values[:, :, 1], values[:, :, 2]
        quantized = rgb >> 3
        palette = palette_lookup[
            quantized[:, :, 0], quantized[:, :, 1], quantized[:, :, 2]
        ]
        delta = np.abs(values - background.astype(np.int16))
        difference = np.percentile(delta, 90, axis=2)
        foliage = (
            (green > red * 1.07)
            & (green > blue * 1.02)
            & ((green - red > 9) | (green - blue > 7))
        )
        coarse = vision_alpha > 12
        near_seed = ndimage.distance_transform_edt(~seed) <= 86
        candidate = (
            palette
            | (coarse & (difference > 11))
            | seed
        ) & roi & near_seed & ~ndimage.binary_dilation(foliage, iterations=1)

        body = choose_seeded_component(candidate, seed)
        body = ndimage.binary_fill_holes(body) & near_seed

        cyan_energy = (
            (blue > 145)
            & (green > 105)
            & (blue - red > 28)
            & (difference > 16)
        )
        white_energy = (
            (red > 205)
            & (green > 215)
            & (blue > 220)
            & (difference > 28)
        )
        near_body = ndimage.binary_dilation(body, iterations=18)
        attached_effect = (
            (cyan_energy | white_energy)
            & near_body
            & roi
            & (coarse | (difference > 34))
        )
        complete = ndimage.binary_fill_holes(body | attached_effect)
        complete = choose_seeded_component(complete, seed)

        body_box = bbox(body)
        complete_box = bbox(complete)
        bx0, by0, bx1, by1 = body_box
        body_ys, body_xs = np.nonzero(body)
        lower_limit = by0 + round((by1 - by0) * 0.72)
        lower_xs = body_xs[body_ys >= lower_limit]
        anchor_x = float(np.median(lower_xs if len(lower_xs) else body_xs))
        bottom_y = float(by1)

        x0, y0, x1, y1 = complete_box
        pad = 3
        crop_box = (
            max(0, x0 - pad),
            max(0, y0 - pad),
            min(rgb.shape[1], x1 + pad),
            min(rgb.shape[0], y1 + pad),
        )
        cx0, cy0, cx1, cy1 = crop_box
        soft_alpha = ndimage.gaussian_filter(complete.astype(np.float32), sigma=0.7)
        soft_alpha = np.clip(soft_alpha * 255.0, 0, 255).astype(np.uint8)
        rgba = np.dstack([rgb, soft_alpha])
        rgba[soft_alpha == 0, :3] = 0
        cutout = Image.fromarray(rgba[cy0:cy1, cx0:cx1], "RGBA")
        cutout_path = args.cutouts_dir / f"frame-{frame_index:04d}.png"
        cutout.save(cutout_path, optimize=True)
        prepared.append(
            {
                "index": frame_index,
                "source": str(source_path),
                "cutout": str(cutout_path),
                "seed_bbox": list(seed_record["bbox"]),
                "seed_area": seed_record["area"],
                "vision_instance": vision_path,
                "vision_overlap": vision_overlap,
                "roi": list(roi_box),
                "body_bbox": list(body_box),
                "complete_bbox": list(complete_box),
                "crop_box": list(crop_box),
                "anchor_x": anchor_x,
                "bottom_y": bottom_y,
            }
        )

    raw_bottoms = np.asarray([item["bottom_y"] for item in prepared], dtype=float)
    smooth_bottoms = ndimage.median_filter(raw_bottoms, size=5, mode="nearest")
    reference_bottom = float(np.percentile(smooth_bottoms, 75))

    maximum_left = 1.0
    maximum_right = 1.0
    maximum_up = 1.0
    maximum_down = 0.0
    for item, smooth_bottom in zip(prepared, smooth_bottoms):
        x0, y0, x1, y1 = item["complete_bbox"]
        vertical_adjustment = smooth_bottom - item["bottom_y"]
        maximum_left = max(maximum_left, item["anchor_x"] - x0)
        maximum_right = max(maximum_right, x1 - item["anchor_x"])
        maximum_up = max(maximum_up, reference_bottom - (y0 + vertical_adjustment))
        maximum_down = max(maximum_down, (y1 + vertical_adjustment) - reference_bottom)

    scale_limits = [
        (TARGET_ANCHOR_X - SAFE_MARGIN) / maximum_left,
        (CELL_SIZE[0] - SAFE_MARGIN - TARGET_ANCHOR_X) / maximum_right,
        (TARGET_BASELINE_Y - SAFE_MARGIN) / maximum_up,
    ]
    if maximum_down > 0:
        scale_limits.append(
            (CELL_SIZE[1] - SAFE_MARGIN - TARGET_BASELINE_Y) / maximum_down
        )
    shared_scale = min(scale_limits) * 0.985

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cells: list[Image.Image] = []
    minimum_margin = 999
    hidden_rgb_pixels = 0
    for item, smooth_bottom in zip(prepared, smooth_bottoms):
        cutout = Image.open(item["cutout"]).convert("RGBA")
        resized = cutout.resize(
            (
                max(1, round(cutout.width * shared_scale)),
                max(1, round(cutout.height * shared_scale)),
            ),
            Image.Resampling.LANCZOS,
        )
        cx0, cy0, _, _ = item["crop_box"]
        vertical_adjustment = smooth_bottom - item["bottom_y"]
        destination_x = round(
            TARGET_ANCHOR_X - (item["anchor_x"] - cx0) * shared_scale
        )
        corrected_crop_y = cy0 + vertical_adjustment
        destination_y = round(
            TARGET_BASELINE_Y
            - (reference_bottom - corrected_crop_y) * shared_scale
        )
        cell = Image.new("RGBA", CELL_SIZE, (0, 0, 0, 0))
        cell.alpha_composite(resized, (destination_x, destination_y))
        cell_array = np.asarray(cell).copy()
        cell_array[cell_array[:, :, 3] == 0, :3] = 0
        hidden_rgb_pixels += int(
            np.count_nonzero(
                (cell_array[:, :, 3] == 0)
                & np.any(cell_array[:, :, :3] != 0, axis=2)
            )
        )
        cell = Image.fromarray(cell_array, "RGBA")
        cell_box = cell.getbbox()
        if cell_box is None:
            raise ValueError(f"empty normalized frame {item['index']}")
        left, top, right, bottom = cell_box
        margin = min(left, top, CELL_SIZE[0] - right, CELL_SIZE[1] - bottom)
        minimum_margin = min(minimum_margin, margin)
        output_path = args.output_dir / f"frame-{item['index']:04d}.png"
        cell.save(output_path, optimize=True)
        cells.append(cell)
        item["smoothed_bottom_y"] = float(smooth_bottom)
        item["destination"] = [destination_x, destination_y]
        item["cell_bbox"] = list(cell_box)
        item["cell_margin"] = margin

    durations = [33 if index % 3 != 2 else 34 for index in range(len(cells))]
    durations[-1] += 24834 - sum(durations)
    preview_frames = []
    for cell in cells:
        panel = Image.new("RGBA", CELL_SIZE, "#202020")
        panel.alpha_composite(cell)
        preview_frames.append(panel.convert("RGB"))
    args.preview.parent.mkdir(parents=True, exist_ok=True)
    preview_frames[0].save(
        args.preview,
        format="PNG",
        save_all=True,
        append_images=preview_frames[1:],
        duration=durations,
        loop=0,
        disposal=[0] * len(preview_frames),
        blend=[0] * len(preview_frames),
        optimize=True,
    )

    sampled = list(range(0, len(cells), 30))
    columns = 5
    label_height = 20
    rows = math.ceil(len(sampled) / columns)
    sheet = Image.new(
        "RGB",
        (columns * CELL_SIZE[0], rows * (CELL_SIZE[1] + label_height)),
        "#151515",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for position, index in enumerate(sampled):
        row, column = divmod(position, columns)
        x = column * CELL_SIZE[0]
        y = row * (CELL_SIZE[1] + label_height)
        panel = make_checkerboard(CELL_SIZE)
        panel.alpha_composite(cells[index])
        sheet.paste(panel.convert("RGB"), (x, y + label_height))
        draw.text((x + 5, y + 4), f"{index:04d}  {index / 30:.1f}s", fill="white", font=font)
    args.contact_sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.contact_sheet, quality=95)

    report = {
        "ok": minimum_margin >= SAFE_MARGIN and hidden_rgb_pixels == 0,
        "method": "tracked video-frame extraction with Vision soft prior and palette/background refinement",
        "sourceVideo": os.environ.get("DIMO_SOURCE_VIDEO", "not-included"),
        "sourceFrameCount": len(source_paths),
        "fps": 30,
        "durationMs": sum(durations),
        "cellSize": list(CELL_SIZE),
        "sharedScale": shared_scale,
        "referenceBottom": reference_bottom,
        "minimumMargin": minimum_margin,
        "hiddenRgbPixels": hidden_rgb_pixels,
        "paletteAtlas": str(args.palette_atlas),
        "paletteAtlasSha256": sha256(args.palette_atlas),
        "frames": prepared,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "frames"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
