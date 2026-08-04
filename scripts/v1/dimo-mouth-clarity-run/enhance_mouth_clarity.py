#!/usr/bin/env python3
"""Increase Dimo's existing mouth-line contrast without changing mouth geometry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

COLUMNS = 8
ROWS = 9
CELL_WIDTH = 192
CELL_HEIGHT = 208
USED_COUNTS = [6, 8, 8, 4, 5, 8, 6, 6, 6]

# These regions were visually registered against the approved atlas. They keep
# the correction away from Dimo's eyes, orange eye corners, nose, and face edge.
MOUTH_ROIS: dict[int, list[tuple[int, int, int, int]]] = {
    0: [
        (14, 86, 38, 96),
        (14, 86, 38, 96),
        (14, 85, 40, 96),
        (14, 85, 40, 96),
        (14, 86, 40, 96),
        (20, 86, 44, 96),
    ],
    1: [
        (154, 102, 180, 118),
        (154, 106, 181, 121),
        (155, 103, 181, 116),
        (155, 103, 181, 116),
        (155, 101, 181, 114),
        (155, 107, 181, 121),
        (153, 102, 179, 115),
        (155, 102, 181, 117),
    ],
    2: [
        (12, 102, 38, 118),
        (11, 106, 38, 121),
        (11, 103, 37, 116),
        (11, 103, 37, 116),
        (11, 101, 37, 114),
        (11, 107, 38, 121),
        (13, 102, 39, 115),
        (11, 102, 37, 117),
    ],
    3: [
        (12, 88, 38, 98),
        (12, 86, 38, 96),
        (22, 88, 46, 98),
        (12, 88, 38, 98),
    ],
    4: [
        (12, 102, 35, 112),
        (12, 83, 36, 92),
        (12, 91, 38, 100),
        (12, 94, 36, 104),
        (12, 94, 36, 104),
    ],
    5: [
        (25, 102, 55, 114),
        (36, 128, 62, 140),
        (42, 135, 62, 146),
        (55, 153, 82, 163),
        (20, 125, 48, 136),
        (34, 133, 60, 144),
        (20, 96, 48, 108),
        (20, 96, 50, 108),
    ],
    6: [
        (14, 86, 40, 96),
        (0, 0, 0, 0),
        (28, 84, 54, 94),
        (0, 0, 0, 0),
        (20, 150, 44, 160),
        (0, 0, 0, 0),
    ],
    7: [
        (16, 88, 42, 98),
        (18, 96, 42, 106),
        (26, 111, 50, 121),
        (16, 84, 40, 94),
        (30, 121, 54, 131),
        (22, 83, 46, 94),
    ],
    8: [
        (18, 82, 42, 94),
        (16, 100, 40, 112),
        (35, 120, 62, 132),
        (20, 82, 42, 94),
        (98, 91, 122, 103),
        (32, 94, 55, 104),
    ],
}

# Open-mouth frames already read clearly. Two highly foreshortened frames do
# not contain a reliable closed-mouth stroke, so they are intentionally left
# untouched instead of inventing new geometry.
SKIP_FRAMES = {(5, 3), (6, 1), (6, 3), (6, 5), (8, 5)}

# In these mirrored profile frames, the strongest local edge is not the mouth;
# the second candidate is the registered mouth line.
CANDIDATE_INDEX_OVERRIDES = {(1, 1): 1, (2, 1): 1}

TARGET_RGB = np.array([102, 59, 54], dtype=np.float32)


def connected_components(mask: np.ndarray) -> list[dict[str, object]]:
    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    components: list[dict[str, object]] = []

    for y_value, x_value in zip(*np.nonzero(mask)):
        y = int(y_value)
        x = int(x_value)
        if seen[y, x]:
            continue
        stack = [(y, x)]
        seen[y, x] = True
        points: list[tuple[int, int]] = []
        while stack:
            current_y, current_x = stack.pop()
            points.append((current_y, current_x))
            for delta_y, delta_x in (
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            ):
                next_y = current_y + delta_y
                next_x = current_x + delta_x
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and mask[next_y, next_x]
                    and not seen[next_y, next_x]
                ):
                    seen[next_y, next_x] = True
                    stack.append((next_y, next_x))
        y_values = [point[0] for point in points]
        x_values = [point[1] for point in points]
        components.append(
            {
                "points": points,
                "area": len(points),
                "bbox": (
                    min(x_values),
                    min(y_values),
                    max(x_values) + 1,
                    max(y_values) + 1,
                ),
            }
        )
    return components


def component_gap(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> int:
    first_left, _, first_right, _ = first
    second_left, _, second_right, _ = second
    if first_right < second_left:
        return second_left - first_right
    if second_right < first_left:
        return first_left - second_right
    return 0


def select_mouth_components(
    cell: Image.Image,
    roi: tuple[int, int, int, int],
    candidate_index: int,
) -> tuple[list[dict[str, object]], np.ndarray]:
    pixels = np.array(cell)
    red, green, blue = [
        pixels[:, :, channel].astype(np.int32) for channel in range(3)
    ]
    alpha = pixels[:, :, 3]
    luminance = (299 * red + 587 * green + 114 * blue) // 1000
    y_grid, x_grid = np.indices(luminance.shape)

    face = (
        (alpha > 220)
        & (red > 155)
        & (green > 140)
        & (blue > 120)
        & (red >= blue - 10)
        & (green >= blue - 20)
    )
    face_density = (
        np.array(
            Image.fromarray((face * 255).astype("uint8")).filter(
                ImageFilter.BoxBlur(8)
            )
        ).astype(np.float32)
        / 255
    )
    blurred = np.array(
        Image.fromarray(luminance.astype("uint8")).filter(
            ImageFilter.GaussianBlur(2)
        )
    ).astype(np.int32)
    high_pass = blurred - luminance

    left, top, right, bottom = roi
    inside = (
        (x_grid >= left)
        & (x_grid < right)
        & (y_grid >= top)
        & (y_grid < bottom)
    )
    candidates = (
        inside
        & (alpha > 220)
        & (face_density > 0.28)
        & (high_pass >= 1)
        & (luminance < 252)
        & ~(blue > red + 15)
        & ~(red - green > 95)
    )

    center_x = (left + right) / 2
    center_y = (top + bottom) / 2
    ranked: list[tuple[float, dict[str, object], float]] = []
    for component in connected_components(candidates):
        component_left, component_top, component_right, component_bottom = (
            component["bbox"]
        )
        width = component_right - component_left
        height = component_bottom - component_top
        area = int(component["area"])
        if not (2 <= area <= 180 and 2 <= width <= 32 and height <= 9):
            continue
        component_center_x = (component_left + component_right) / 2
        component_center_y = (component_top + component_bottom) / 2
        mean_high_pass = sum(
            int(high_pass[y, x]) for y, x in component["points"]
        ) / area
        score = (
            width * 3
            + area * 0.5
            + mean_high_pass * 1.5
            - height * 2
            - abs(component_center_x - center_x) * 0.35
            - abs(component_center_y - center_y) * 1.3
        )
        ranked.append((score, component, mean_high_pass))

    ranked.sort(key=lambda item: item[0], reverse=True)
    if len(ranked) <= candidate_index:
        return [], high_pass

    selected_score, selected, _ = ranked[candidate_index]
    selected_bbox = selected["bbox"]
    selected_center_y = (selected_bbox[1] + selected_bbox[3]) / 2
    chosen = [selected]

    # Sad/curved mouths occasionally split into several horizontal pieces.
    # Join only nearby pieces on the same registered mouth line.
    for score, component, _ in ranked:
        if component is selected or score <= 0:
            continue
        bbox = component["bbox"]
        center_y = (bbox[1] + bbox[3]) / 2
        if (
            abs(center_y - selected_center_y) <= 3.5
            and component_gap(selected_bbox, bbox) <= 8
        ):
            chosen.append(component)

    # Keep the override frames limited to the intended profile-mouth candidate.
    if candidate_index:
        chosen = [selected]
    return chosen, high_pass


def apply_mouth_contrast(
    cell: Image.Image,
    components: list[dict[str, object]],
    high_pass: np.ndarray,
) -> tuple[Image.Image, int]:
    pixels = np.array(cell).copy()
    changed = 0
    for component in components:
        for y, x in component["points"]:
            strength = min(0.86, 0.52 + max(0, int(high_pass[y, x])) / 40)
            original = pixels[y, x, :3].astype(np.float32)
            pixels[y, x, :3] = np.rint(
                original * (1 - strength) + TARGET_RGB * strength
            ).astype(np.uint8)
            changed += 1
    return Image.fromarray(pixels, "RGBA"), changed


def make_target_scale_comparison(
    before: Image.Image,
    after: Image.Image,
    output_path: Path,
) -> None:
    examples = [
        ("idle", 0, 0),
        ("idle blink", 0, 2),
        ("run right", 1, 2),
        ("run left", 2, 2),
        ("failed", 5, 1),
        ("waiting", 6, 0),
        ("running", 7, 1),
        ("review", 8, 1),
    ]
    target_width = 110
    target_height = round(CELL_HEIGHT * target_width / CELL_WIDTH)
    scale = 2
    card_width = target_width * 2
    label_height = 34
    card_height = target_height + label_height
    comparison = Image.new(
        "RGB",
        (len(examples) * card_width * scale, card_height * scale),
        "#171717",
    )
    draw = ImageDraw.Draw(comparison)
    font = ImageFont.load_default()

    for index, (label, row, column) in enumerate(examples):
        box = (
            column * CELL_WIDTH,
            row * CELL_HEIGHT,
            (column + 1) * CELL_WIDTH,
            (row + 1) * CELL_HEIGHT,
        )
        before_cell = before.crop(box).resize(
            (target_width, target_height), Image.Resampling.LANCZOS
        )
        after_cell = after.crop(box).resize(
            (target_width, target_height), Image.Resampling.LANCZOS
        )
        card = Image.new("RGBA", (card_width, card_height), "#202020")
        card.alpha_composite(before_cell, (0, label_height))
        card.alpha_composite(after_cell, (target_width, label_height))
        card_draw = ImageDraw.Draw(card)
        card_draw.text((4, 4), f"{label}: before", fill="white", font=font)
        card_draw.text(
            (target_width + 4, 4), "after", fill="white", font=font
        )
        card = card.resize(
            (card_width * scale, card_height * scale), Image.Resampling.NEAREST
        )
        comparison.paste(card.convert("RGB"), (index * card_width * scale, 0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.save(output_path, format="PNG", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--comparison", required=True)
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    report_path = Path(args.report).expanduser().resolve()
    comparison_path = Path(args.comparison).expanduser().resolve()

    with Image.open(input_path) as opened:
        source = opened.convert("RGBA")
    if source.size != (COLUMNS * CELL_WIDTH, ROWS * CELL_HEIGHT):
        raise SystemExit(
            f"expected 1536x1872 atlas, got {source.width}x{source.height}"
        )

    result = source.copy()
    frame_reports: list[dict[str, object]] = []
    total_changed = 0

    for row, used_count in enumerate(USED_COUNTS):
        for column in range(used_count):
            frame_key = (row, column)
            if frame_key in SKIP_FRAMES:
                frame_reports.append(
                    {
                        "row": row,
                        "column": column,
                        "skipped": True,
                        "reason": (
                            "open mouth already clear"
                            if row == 6
                            else "no reliable closed-mouth stroke to preserve"
                        ),
                        "changed_pixels": 0,
                    }
                )
                continue

            box = (
                column * CELL_WIDTH,
                row * CELL_HEIGHT,
                (column + 1) * CELL_WIDTH,
                (row + 1) * CELL_HEIGHT,
            )
            cell = source.crop(box)
            roi = MOUTH_ROIS[row][column]
            candidate_index = CANDIDATE_INDEX_OVERRIDES.get(frame_key, 0)
            components, high_pass = select_mouth_components(
                cell,
                roi,
                candidate_index,
            )
            repaired, changed = apply_mouth_contrast(
                cell,
                components,
                high_pass,
            )
            # Replace the cell instead of compositing it over itself. This keeps
            # every alpha value byte-for-byte identical to the approved atlas.
            result.paste(repaired, (box[0], box[1]))
            total_changed += changed
            frame_reports.append(
                {
                    "row": row,
                    "column": column,
                    "skipped": False,
                    "roi": list(roi),
                    "candidate_index": candidate_index,
                    "component_bboxes": [
                        list(component["bbox"]) for component in components
                    ],
                    "changed_pixels": changed,
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path, format="PNG", optimize=True)
    make_target_scale_comparison(source, result, comparison_path)

    report = {
        "ok": True,
        "algorithm": "registered-mouth-roi-local-contrast",
        "input": str(input_path),
        "output": str(output_path),
        "dimensions": list(result.size),
        "target_color": "#663B36",
        "geometry_preserved": True,
        "alpha_preserved": True,
        "total_changed_pixels": total_changed,
        "frames": frame_reports,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "frames"}, indent=2))


if __name__ == "__main__":
    main()
