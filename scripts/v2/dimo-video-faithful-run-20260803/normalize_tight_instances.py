#!/usr/bin/env python3
"""Normalize second-pass Vision cutouts into stable 192x208 video-faithful cells."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage


CELL_SIZE = (192, 208)
ANCHOR_X = 96
BASELINE_Y = 200
SAFE_MARGIN = 4


def strict_blue(rgba: np.ndarray) -> np.ndarray:
    values = rgba[:, :, :3].astype(np.int16)
    red, green, blue = values[:, :, 0], values[:, :, 1], values[:, :, 2]
    return (
        (rgba[:, :, 3] > 40)
        & (blue > 112)
        & (blue - red > 62)
        & (blue - green > 30)
        & (green < 190)
        & (red < 155)
    )


def score_instance(path: Path) -> int:
    with Image.open(path) as opened:
        rgba = np.asarray(opened.convert("RGBA"))
    return int(np.count_nonzero(strict_blue(rgba)))


def select_subject_blue(
    seed: np.ndarray,
    expected_center: tuple[float, float],
) -> np.ndarray:
    """Keep blue parts belonging to tracked DiMo, not blue scenery/effects."""

    labels, count = ndimage.label(seed, structure=np.ones((3, 3), dtype=np.uint8))
    selected = np.zeros(seed.shape, dtype=bool)
    if count == 0:
        return selected
    expected_x, expected_y = expected_center
    components = []
    for label_id in range(1, count + 1):
        ys, xs = np.nonzero(labels == label_id)
        if len(xs) < 20:
            continue
        center_x = float(np.mean(xs))
        center_y = float(np.mean(ys))
        distance = math.hypot(center_x - expected_x, center_y - expected_y)
        components.append((label_id, len(xs), distance))
    if not components:
        return seed
    nearby = [component for component in components if component[2] <= 165.0]
    if not nearby:
        nearby = [min(components, key=lambda component: component[2])]
    for label_id, _, _ in nearby:
        selected |= labels == label_id
    return selected


def bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("empty mask")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def median_background(reference_dir: Path) -> np.ndarray:
    paths = sorted(reference_dir.glob("frame-*.png"))
    if not paths:
        raise ValueError(f"no background reference frames in {reference_dir}")
    frames = []
    expected_shape = None
    for path in paths:
        with Image.open(path) as opened:
            frame = np.asarray(opened.convert("RGB"), dtype=np.uint8)
        if expected_shape is None:
            expected_shape = frame.shape
        elif frame.shape != expected_shape:
            raise ValueError(f"background reference size mismatch: {path}")
        frames.append(frame)
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def build_character_palette(reference_dir: Path) -> np.ndarray:
    """Build a tight 6-bit lookup from clean, video-derived DiMo cutouts."""

    lookup = np.zeros((64, 64, 64), dtype=bool)
    paths = sorted(reference_dir.glob("*.png"))
    if not paths:
        raise ValueError(f"no character palette frames in {reference_dir}")
    for path in paths:
        with Image.open(path) as opened:
            rgba = np.asarray(opened.convert("RGBA"))
        colors = rgba[:, :, :3][rgba[:, :, 3] > 128] >> 2
        lookup[colors[:, 0], colors[:, 1], colors[:, 2]] = True
    return lookup


def remove_foreground_flower_fragments(
    rgba: np.ndarray,
    palette_lookup: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Reject dull flower-yellow clusters while retaining DiMo's bright marks."""

    colors = rgba[:, :, :3].astype(np.int16)
    red, green, blue = colors[:, :, 0], colors[:, :, 1], colors[:, :, 2]
    visible = rgba[:, :, 3] > 24
    yellow = (
        visible
        & (red > 150)
        & (green > 115)
        & (blue < 175)
        & (red > green * 0.88)
        & (green > blue * 1.08)
    )
    joined = ndimage.binary_dilation(yellow, iterations=1)
    labels, count = ndimage.label(joined, structure=np.ones((3, 3), dtype=np.uint8))
    quantized = rgba[:, :, :3] >> 2
    compatible = palette_lookup[
        quantized[:, :, 0], quantized[:, :, 1], quantized[:, :, 2]
    ]
    boundary_depth = ndimage.distance_transform_edt(visible)
    result = rgba.copy()
    removed = []
    for label_id in range(1, count + 1):
        component = labels == label_id
        sample = component & yellow
        area = int(np.count_nonzero(sample))
        if area < 60:
            continue
        compatibility = float(np.count_nonzero(sample & compatible)) / area
        ys, xs = np.nonzero(sample)
        component_width = int(xs.max()) - int(xs.min()) + 1
        large_shallow_cluster = area >= 700 or component_width >= 60
        if compatibility >= 0.70 and not (
            compatibility < 0.80 and large_shallow_cluster
        ):
            continue
        # A real forehead mark, cheek or ear patch is embedded well inside the
        # subject mask. Flower petals ride on Vision's shallow outer boundary.
        median_depth = float(np.median(boundary_depth[sample]))
        if median_depth > 8.0:
            continue
        # Remove the whole yellow cluster plus its one-pixel compressed fringe.
        removal = ndimage.binary_dilation(sample, iterations=1) & visible
        result[removal, 3] = 0
        removed.append(
            {
                "area": area,
                "compatibility": compatibility,
                "medianBoundaryDepth": median_depth,
                "bbox": [
                    int(xs.min()),
                    int(ys.min()),
                    int(xs.max()) + 1,
                    int(ys.max()) + 1,
                ],
            }
        )
    result[result[:, :, 3] == 0, :3] = 0
    return result, removed


def refine_against_background(
    rgba: np.ndarray,
    background: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Use the static scene to reject flowers attached to Vision's main mask."""

    coarse_alpha = rgba[:, :, 3].copy()
    source_rgb = rgba[:, :, :3].astype(np.int16)
    delta = np.abs(source_rgb - background.astype(np.int16))
    difference = np.percentile(delta, 90, axis=2)
    low, high = 7.0, 25.0
    strength = np.clip((difference - low) * 255.0 / (high - low), 0, 255).astype(
        np.uint8
    )

    traced = (strength > 54) & (coarse_alpha > 12)
    labels, count = ndimage.label(traced, structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        return rgba, {"differenceLow": low, "differenceHigh": high, "fallback": 1.0}
    blue_probe = ndimage.binary_dilation(strict_blue(rgba), iterations=5)
    overlaps = ndimage.sum(blue_probe, labels, index=np.arange(1, count + 1))
    areas = ndimage.sum(traced, labels, index=np.arange(1, count + 1))
    scores = overlaps * 100000.0 + areas
    main_label = int(np.argmax(scores)) + 1
    traced_main = labels == main_label

    silhouette = ndimage.binary_closing(
        traced_main,
        structure=np.ones((5, 5), dtype=bool),
        iterations=1,
    )
    silhouette = ndimage.binary_fill_holes(silhouette)

    # The video's cyan/white magic can be detached by a few pixels. Retain only
    # difference-supported energy pieces close to the character.
    colors = rgba[:, :, :3].astype(np.int16)
    red, green, blue = colors[:, :, 0], colors[:, :, 1], colors[:, :, 2]
    energy_color = (
        ((blue > 145) & (green > 105) & (blue - red > 28))
        | ((red > 205) & (green > 215) & (blue > 220))
    )
    nearby = ndimage.binary_dilation(silhouette, iterations=28)
    energy_candidates = energy_color & (coarse_alpha > 12) & (strength > 38) & nearby
    energy_labels, energy_count = ndimage.label(
        energy_candidates, structure=np.ones((3, 3), dtype=np.uint8)
    )
    for label_id in range(1, energy_count + 1):
        component = energy_labels == label_id
        if np.count_nonzero(component) >= 6:
            silhouette |= component

    interior = ndimage.binary_erosion(
        silhouette,
        structure=np.ones((5, 5), dtype=bool),
        iterations=1,
        border_value=0,
    )
    refined_alpha = np.where(interior, coarse_alpha, np.minimum(coarse_alpha, strength))
    refined_alpha = np.where(silhouette, refined_alpha, 0).astype(np.uint8)
    result = rgba.copy()
    result[:, :, 3] = refined_alpha
    result[refined_alpha == 0, :3] = 0
    return result, {
        "differenceLow": low,
        "differenceHigh": high,
        "fallback": 0.0,
        "silhouetteArea": float(np.count_nonzero(silhouette)),
    }


def keep_subject_components(
    rgba: np.ndarray,
    alpha: np.ndarray,
    seed: np.ndarray,
) -> np.ndarray:
    visible = alpha > 8
    labels, count = ndimage.label(visible, structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        raise ValueError("empty Vision alpha")
    seed_probe = ndimage.binary_dilation(seed, iterations=6)
    overlaps = ndimage.sum(seed_probe, labels, index=np.arange(1, count + 1))
    main_label = int(np.argmax(overlaps)) + 1
    if overlaps[main_label - 1] <= 0:
        raise ValueError("Vision alpha does not overlap DiMo-blue seed")
    keep = labels == main_label

    # Retain only small nearby detached pieces such as the source video's
    # attached energy sparkle.  Distant flowers and fountain fragments stay out.
    nearby = ndimage.binary_dilation(keep, iterations=22)
    objects = ndimage.find_objects(labels)
    for label_id, slices in enumerate(objects, start=1):
        if label_id == main_label or slices is None:
            continue
        component = labels == label_id
        area = int(np.count_nonzero(component))
        colors = rgba[:, :, :3].astype(np.int16)
        red, green, blue = colors[:, :, 0], colors[:, :, 1], colors[:, :, 2]
        energy = (
            ((blue > 145) & (green > 105) & (blue - red > 28))
            | ((red > 205) & (green > 215) & (blue > 220))
        )
        energy_fraction = float(np.count_nonzero(component & energy)) / max(1, area)
        if area >= 8 and np.any(component & nearby) and energy_fraction >= 0.20:
            keep |= component
    return keep


def keep_tracked_subject(
    rgba: np.ndarray,
    alpha: np.ndarray,
    subject_seed: np.ndarray,
) -> np.ndarray:
    """Retain tracked DiMo plus its bright magic, excluding connected scenery."""

    visible = alpha > 8
    envelope = ndimage.binary_dilation(subject_seed, iterations=72)
    character = visible & envelope
    labels, count = ndimage.label(character, structure=np.ones((3, 3), dtype=np.uint8))
    if count:
        overlaps = ndimage.sum(subject_seed, labels, index=np.arange(1, count + 1))
        valid_labels = np.nonzero(overlaps > 0)[0] + 1
        character = np.isin(labels, valid_labels)

    colors = rgba[:, :, :3].astype(np.int16)
    red, green, blue = colors[:, :, 0], colors[:, :, 1], colors[:, :, 2]
    energy = visible & (
        ((blue > 185) & (green > 145) & (blue - red > 48))
        | ((red > 215) & (green > 220) & (blue > 225))
    )
    energy_bridge = ndimage.binary_dilation(energy, iterations=2)
    energy_labels, energy_count = ndimage.label(
        energy_bridge, structure=np.ones((3, 3), dtype=np.uint8)
    )
    if energy_count:
        probe = ndimage.binary_dilation(character, iterations=12)
        overlaps = ndimage.sum(
            probe, energy_labels, index=np.arange(1, energy_count + 1)
        )
        attached_labels = np.nonzero(overlaps > 0)[0] + 1
        attached_energy = energy & np.isin(energy_labels, attached_labels)
        character |= attached_energy
    return character


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkerboard() -> Image.Image:
    canvas = Image.new("RGBA", CELL_SIZE, "#efefef")
    draw = ImageDraw.Draw(canvas)
    tile = 12
    for y in range(0, CELL_SIZE[1], tile):
        for x in range(0, CELL_SIZE[0], tile):
            if (x // tile + y // tile) % 2:
                draw.rectangle(
                    (x, y, min(CELL_SIZE[0], x + tile) - 1, min(CELL_SIZE[1], y + tile) - 1),
                    fill="#cfcfcf",
                )
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instances_dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cutouts-dir", required=True, type=Path)
    parser.add_argument("--preview", required=True, type=Path)
    parser.add_argument("--contact-sheet", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--background-reference-dir", type=Path)
    parser.add_argument("--crop-report", type=Path)
    parser.add_argument("--character-palette-dir", type=Path)
    args = parser.parse_args()

    groups: dict[str, list[Path]] = {}
    for path in sorted(args.instances_dir.glob("frame-*-instance-*.png")):
        groups.setdefault(path.name.split("-instance-", 1)[0], []).append(path)
    if not groups:
        raise SystemExit("no second-pass Vision instances")

    background = None
    crop_boxes: dict[str, list[int]] = {}
    if args.background_reference_dir and not args.crop_report:
        raise SystemExit("--background-reference-dir requires --crop-report")
    if args.crop_report:
        crop_data = json.loads(args.crop_report.read_text(encoding="utf-8"))
        crop_boxes = {
            str(item["file"]): list(item["crop_box"])
            for item in crop_data["frames"]
        }
        crop_tracking = {
            str(item["file"]): item
            for item in crop_data["frames"]
        }
    else:
        crop_tracking = {}
    if args.background_reference_dir:
        background = median_background(args.background_reference_dir)

    palette_lookup = (
        build_character_palette(args.character_palette_dir)
        if args.character_palette_dir
        else None
    )

    args.cutouts_dir.mkdir(parents=True, exist_ok=True)
    prepared = []
    for index, (stem, candidates) in enumerate(sorted(groups.items())):
        selected = max(candidates, key=score_instance)
        with Image.open(selected) as opened:
            rgba = np.asarray(opened.convert("RGBA")).copy()
        colors = rgba[:, :, :3].astype(np.int16)
        red, green, blue = colors[:, :, 0], colors[:, :, 1], colors[:, :, 2]
        foliage = (
            (green > red * 1.08)
            & (green > blue * 1.03)
            & ((green - red > 10) | (green - blue > 8))
        )
        foliage = ndimage.binary_dilation(foliage, iterations=1)
        rgba[foliage, 3] = 0
        removed_flower_fragments = []
        if palette_lookup is not None:
            rgba, removed_flower_fragments = remove_foreground_flower_fragments(
                rgba, palette_lookup
            )
        background_report = None
        if background is not None:
            source_name = f"{stem}.png"
            if source_name not in crop_boxes:
                raise ValueError(f"missing crop box for {source_name}")
            left, top, right, bottom = crop_boxes[source_name]
            background_crop = background[top:bottom, left:right]
            if background_crop.shape[:2] != rgba.shape[:2]:
                raise ValueError(f"background crop size mismatch for {source_name}")
            rgba, background_report = refine_against_background(rgba, background_crop)
        raw_seed = strict_blue(rgba)
        source_name = f"{stem}.png"
        tracking = crop_tracking.get(source_name)
        if tracking:
            crop_left, crop_top, _, _ = tracking["crop_box"]
            tracked_x, tracked_y = tracking["seed_center"]
            expected_center = (tracked_x - crop_left, tracked_y - crop_top)
        else:
            ys, xs = np.nonzero(raw_seed)
            expected_center = (
                rgba.shape[1] / 2,
                float(np.median(ys)) if len(ys) else rgba.shape[0] / 2,
            )
        seed = select_subject_blue(raw_seed, expected_center)
        if np.count_nonzero(seed) < 50:
            raise ValueError(f"{stem}: insufficient DiMo-blue seed")
        keep = keep_tracked_subject(rgba, rgba[:, :, 3], seed)
        rgba[:, :, 3] = np.where(keep, rgba[:, :, 3], 0).astype(np.uint8)
        rgba[rgba[:, :, 3] == 0, :3] = 0

        body_mask = keep & ndimage.binary_dilation(seed, iterations=72)
        body_box = bbox(body_mask)
        complete_box = bbox(keep)
        bx0, by0, bx1, by1 = body_box
        ys, xs = np.nonzero(body_mask)
        lower_xs = xs[ys >= by0 + round((by1 - by0) * 0.72)]
        anchor_x = float(np.median(lower_xs if len(lower_xs) else xs))
        bottom_y = float(by1)

        x0, y0, x1, y1 = complete_box
        pad = 3
        crop_box = (
            max(0, x0 - pad),
            max(0, y0 - pad),
            min(rgba.shape[1], x1 + pad),
            min(rgba.shape[0], y1 + pad),
        )
        cx0, cy0, cx1, cy1 = crop_box
        cutout_path = args.cutouts_dir / f"frame-{index:04d}.png"
        Image.fromarray(rgba[cy0:cy1, cx0:cx1], "RGBA").save(cutout_path, optimize=True)
        prepared.append(
            {
                "index": index,
                "sourceStem": stem,
                "selectedInstance": str(selected),
                "selectedBlueScore": score_instance(selected),
                "removedFlowerFragments": removed_flower_fragments,
                "backgroundRefinement": background_report,
                "bodyBBox": list(body_box),
                "completeBBox": list(complete_box),
                "cropBox": list(crop_box),
                "cutout": str(cutout_path),
                "anchorX": anchor_x,
                "bottomY": bottom_y,
            }
        )

    bottoms = np.asarray([item["bottomY"] for item in prepared], dtype=float)
    smoothed_bottoms = ndimage.median_filter(bottoms, size=5, mode="nearest")
    reference_bottom = float(np.percentile(smoothed_bottoms, 75))

    maximum_left = maximum_right = maximum_up = 1.0
    maximum_down = 0.0
    for item, smooth_bottom in zip(prepared, smoothed_bottoms):
        x0, y0, x1, y1 = item["completeBBox"]
        adjustment = smooth_bottom - item["bottomY"]
        maximum_left = max(maximum_left, item["anchorX"] - x0)
        maximum_right = max(maximum_right, x1 - item["anchorX"])
        maximum_up = max(maximum_up, reference_bottom - (y0 + adjustment))
        maximum_down = max(maximum_down, (y1 + adjustment) - reference_bottom)

    layout_margin = SAFE_MARGIN + 3
    horizontal_span = maximum_left + maximum_right
    vertical_span = maximum_up + maximum_down
    shared_scale = min(
        (CELL_SIZE[0] - layout_margin * 2) / horizontal_span,
        (CELL_SIZE[1] - layout_margin * 2) / vertical_span,
    ) * 0.985
    output_anchor_x = layout_margin + maximum_left * shared_scale
    output_baseline_y = layout_margin + maximum_up * shared_scale

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cells = []
    minimum_margin = 999
    hidden_rgb = 0
    for item, smooth_bottom in zip(prepared, smoothed_bottoms):
        with Image.open(item["cutout"]) as opened:
            cutout = opened.convert("RGBA")
        resized = cutout.resize(
            (
                max(1, round(cutout.width * shared_scale)),
                max(1, round(cutout.height * shared_scale)),
            ),
            Image.Resampling.LANCZOS,
        )
        cx0, cy0, _, _ = item["cropBox"]
        adjustment = smooth_bottom - item["bottomY"]
        destination_x = round(
            output_anchor_x - (item["anchorX"] - cx0) * shared_scale
        )
        destination_y = round(
            output_baseline_y
            - (reference_bottom - (cy0 + adjustment)) * shared_scale
        )
        cell = Image.new("RGBA", CELL_SIZE, (0, 0, 0, 0))
        cell.alpha_composite(resized, (destination_x, destination_y))
        pixels = np.asarray(cell).copy()
        pixels[pixels[:, :, 3] == 0, :3] = 0
        hidden_rgb += int(
            np.count_nonzero(
                (pixels[:, :, 3] == 0) & np.any(pixels[:, :, :3] != 0, axis=2)
            )
        )
        cell = Image.fromarray(pixels, "RGBA")
        box = cell.getbbox()
        if box is None:
            raise ValueError(f"empty normalized frame {item['index']}")
        left, top, right, bottom = box
        margin = min(left, top, CELL_SIZE[0] - right, CELL_SIZE[1] - bottom)
        minimum_margin = min(minimum_margin, margin)
        output_path = args.output_dir / f"frame-{item['index']:04d}.png"
        cell.save(output_path, optimize=True)
        cells.append(cell)
        item["smoothedBottomY"] = float(smooth_bottom)
        item["destination"] = [destination_x, destination_y]
        item["cellBBox"] = list(box)
        item["cellMargin"] = margin

    durations = [33 if index % 3 != 2 else 34 for index in range(len(cells))]
    target_duration = 24834 if len(cells) == 745 else round(len(cells) * 1000 / 30)
    durations[-1] += target_duration - sum(durations)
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
        disposal=[0] * len(cells),
        blend=[0] * len(cells),
        optimize=True,
    )

    sample_step = 1 if len(cells) <= 60 else 30
    sampled = list(range(0, len(cells), sample_step))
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
        panel = checkerboard()
        panel.alpha_composite(cells[index])
        sheet.paste(panel.convert("RGB"), (x, y + label_height))
        draw.text((x + 5, y + 4), f"{index:04d}", fill="white", font=font)
    args.contact_sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.contact_sheet, quality=95)

    report = {
        "ok": minimum_margin >= SAFE_MARGIN and hidden_rgb == 0,
        "method": "tracked tight crop plus second-pass Vision instance segmentation",
        "frameCount": len(cells),
        "fps": 30,
        "durationMs": sum(durations),
        "cellSize": list(CELL_SIZE),
        "sharedScale": shared_scale,
        "outputAnchorX": output_anchor_x,
        "outputBaselineY": output_baseline_y,
        "referenceBottom": reference_bottom,
        "minimumMargin": minimum_margin,
        "hiddenRgbPixels": hidden_rgb,
        "backgroundRefinementEnabled": background is not None,
        "characterPaletteEnabled": palette_lookup is not None,
        "frames": prepared,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in report.items() if key != "frames"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
