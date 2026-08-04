#!/usr/bin/env python3
"""Extract transition-triptych midpoints and register them to exact key cells."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CELL_SIZE = (192, 208)
ATLAS_SIZE = (1536, 1872)
GENERATED_SAFE_MARGIN = 4
STATE_ROWS = {
    "idle": (0, 6),
    "running-right": (1, 8),
    "running-left": (2, 8),
    "waving": (3, 4),
    "jumping": (4, 5),
    "failed": (5, 8),
    "waiting": (6, 6),
    "running": (7, 6),
    "review": (8, 6),
}


def crop_cell(atlas: Image.Image, row: int, column: int) -> Image.Image:
    return atlas.crop(
        (
            column * CELL_SIZE[0],
            row * CELL_SIZE[1],
            (column + 1) * CELL_SIZE[0],
            (row + 1) * CELL_SIZE[1],
        )
    )


def largest_component(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    seen = np.zeros(mask.shape, dtype=bool)
    best: list[tuple[int, int]] = []
    for start_y, start_x in zip(*np.nonzero(mask)):
        if seen[start_y, start_x]:
            continue
        queue = deque([(int(start_y), int(start_x))])
        seen[start_y, start_x] = True
        component: list[tuple[int, int]] = []
        while queue:
            y, x = queue.popleft()
            component.append((y, x))
            for next_y, next_x in (
                (y - 1, x),
                (y + 1, x),
                (y, x - 1),
                (y, x + 1),
            ):
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and mask[next_y, next_x]
                    and not seen[next_y, next_x]
                ):
                    seen[next_y, next_x] = True
                    queue.append((next_y, next_x))
        if len(component) > len(best):
            best = component
    result = np.zeros(mask.shape, dtype=bool)
    for y, x in best:
        result[y, x] = True
    return result


def clean_cell(cell: Image.Image) -> Image.Image:
    rgba = np.asarray(cell.convert("RGBA")).copy()
    keep = largest_component(rgba[:, :, 3] > 8)
    rgba[~keep, 3] = 0
    rgba[rgba[:, :, 3] == 0, :3] = 0
    return Image.fromarray(rgba, "RGBA")


def bbox(cell: Image.Image) -> tuple[int, int, int, int]:
    alpha = np.asarray(cell.getchannel("A"))
    ys, xs = np.nonzero(alpha > 8)
    if len(xs) == 0:
        raise ValueError("empty cell")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def forehead_mark(cell: Image.Image) -> tuple[float, float]:
    rgba = np.asarray(cell.convert("RGBA"))
    red = rgba[:, :, 0].astype(np.int16)
    green = rgba[:, :, 1].astype(np.int16)
    blue = rgba[:, :, 2].astype(np.int16)
    alpha = rgba[:, :, 3]
    y_grid, x_grid = np.indices(red.shape)
    yellow = (
        (red > 200)
        & (green > 125)
        & (blue < 140)
        & (alpha > 80)
        & (x_grid < 130)
        & (y_grid < 145)
    )
    ys, xs = np.nonzero(yellow)
    if len(xs) < 5:
        raise ValueError("forehead mark not found")
    distance = ((xs - 58) / 60) ** 2 + ((ys - 78) / 58) ** 2
    threshold = np.percentile(distance, min(55, 100 * 80 / len(xs)))
    keep = distance <= threshold
    return float(np.median(xs[keep])), float(np.median(ys[keep]))


def face_bbox(cell: Image.Image) -> tuple[int, int, int, int]:
    rgba = np.asarray(cell.convert("RGBA"))
    red = rgba[:, :, 0].astype(np.int16)
    green = rgba[:, :, 1].astype(np.int16)
    blue = rgba[:, :, 2].astype(np.int16)
    alpha = rgba[:, :, 3]
    mark_x, mark_y = forehead_mark(cell)
    y_grid, x_grid = np.indices(red.shape)
    white = (
        (red > 135)
        & (green > 125)
        & (blue > 105)
        & ((np.maximum.reduce((red, green, blue)) - np.minimum.reduce((red, green, blue))) < 88)
        & (alpha > 80)
        & (x_grid >= mark_x - 68)
        & (x_grid <= mark_x + 68)
        & (y_grid >= mark_y - 35)
        & (y_grid <= mark_y + 68)
    )
    face = largest_component(white)
    if int(face.sum()) < 30:
        raise ValueError("face region not found")
    ys, xs = np.nonzero(face)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def translate(cell: Image.Image, dx: int, dy: int) -> Image.Image:
    result = Image.new("RGBA", CELL_SIZE, (0, 0, 0, 0))
    result.alpha_composite(cell, (dx, dy))
    return clean_cell(result)


def rough_normalize(
    panel: Image.Image,
    source: Image.Image,
    next_source: Image.Image,
) -> Image.Image:
    panel = clean_cell(panel)
    panel_box = bbox(panel)
    source_box = bbox(source)
    next_box = bbox(next_source)
    target_width = statistics.mean(
        (source_box[2] - source_box[0], next_box[2] - next_box[0])
    )
    target_height = statistics.mean(
        (source_box[3] - source_box[1], next_box[3] - next_box[1])
    )
    crop = panel.crop(panel_box)
    shared_scale = min(target_width / crop.width, target_height / crop.height)
    resized = crop.resize(
        (
            max(1, round(crop.width * shared_scale)),
            max(1, round(crop.height * shared_scale)),
        ),
        Image.Resampling.LANCZOS,
    )
    result = Image.new("RGBA", CELL_SIZE, (0, 0, 0, 0))
    target_bottom = round(statistics.mean((source_box[3], next_box[3])))
    result.alpha_composite(
        resized,
        ((CELL_SIZE[0] - resized.width) // 2, target_bottom - resized.height),
    )
    return clean_cell(result)


def normalize_face_scale(
    cell: Image.Image,
    source: Image.Image,
    next_source: Image.Image,
) -> tuple[Image.Image, float]:
    current_box = bbox(cell)
    source_box = bbox(source)
    next_box = bbox(next_source)
    target_height = statistics.mean(
        (source_box[3] - source_box[1], next_box[3] - next_box[1])
    )
    scale = target_height / (current_box[3] - current_box[1])
    scale = min(1.35, max(0.70, scale))
    return resize_visible(cell, scale), scale


def resize_visible(cell: Image.Image, scale: float) -> Image.Image:
    current_box = bbox(cell)
    crop = cell.crop(current_box)
    resized = crop.resize(
        (
            max(1, round(crop.width * scale)),
            max(1, round(crop.height * scale)),
        ),
        Image.Resampling.LANCZOS,
    )
    result = Image.new("RGBA", CELL_SIZE, (0, 0, 0, 0))
    result.alpha_composite(
        resized,
        ((CELL_SIZE[0] - resized.width) // 2, (CELL_SIZE[1] - resized.height) // 2),
    )
    return clean_cell(result)


def center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def register(
    cell: Image.Image,
    source: Image.Image,
    next_source: Image.Image,
) -> tuple[Image.Image, dict[str, object]]:
    source_face = face_bbox(source)
    next_face = face_bbox(next_source)
    source_face_center = center(source_face)
    next_face_center = center(next_face)
    target_face_center = (
        statistics.mean((source_face_center[0], next_face_center[0])),
        statistics.mean((source_face_center[1], next_face_center[1])),
    )
    source_box = bbox(source)
    next_box = bbox(next_source)
    target_body_center_x = statistics.mean(
        (
            (source_box[0] + source_box[2]) / 2,
            (next_box[0] + next_box[2]) / 2,
        )
    )
    target_bottom = round(statistics.mean((source_box[3], next_box[3])))
    working = cell
    fit_scale = 1.0
    for _ in range(18):
        working_box = bbox(working)
        working_body_center_x = (working_box[0] + working_box[2]) / 2
        desired_dx = round(target_body_center_x - working_body_center_x)
        minimum_dx = GENERATED_SAFE_MARGIN - working_box[0]
        maximum_dx = (
            CELL_SIZE[0] - GENERATED_SAFE_MARGIN - working_box[2]
        )
        # When the sprite already fits, clamp the horizontal translation
        # instead of shrinking the whole character merely to preserve an
        # exact body-center X coordinate.  A few pixels of anchor compromise
        # are far less visible than a one-frame scale pulse.
        dx = min(max(desired_dx, minimum_dx), maximum_dx)
        # Ground the generated pose at the interpolated body baseline.  The
        # previous face-Y anchor could push tall poses above the cell, forcing
        # an unnecessary scale-down and creating the visible "shrinks and
        # floats" pop.  Body X is interpolated to prevent lateral wobble.
        dy = target_bottom - working_box[3]
        projected = (
            working_box[0] + dx,
            working_box[1] + dy,
            working_box[2] + dx,
            working_box[3] + dy,
        )
        if (
            projected[0] >= GENERATED_SAFE_MARGIN
            and projected[1] >= GENERATED_SAFE_MARGIN
            and projected[2] <= CELL_SIZE[0] - GENERATED_SAFE_MARGIN
            and projected[3] <= CELL_SIZE[1] - GENERATED_SAFE_MARGIN
        ):
            break
        working = resize_visible(working, 0.97)
        fit_scale *= 0.97
    else:
        raise ValueError("midpoint cannot fit while preserving face-X and baseline anchors")
    registered = translate(working, dx, dy)

    return registered, {
        "anchorPolicy": "body-x-and-body-baseline",
        "desiredTranslationX": desired_dx,
        "translation": [dx, dy],
        "targetBodyCenterX": target_body_center_x,
        "registeredBodyCenterX": (
            bbox(registered)[0] + bbox(registered)[2]
        ) / 2,
        "targetFaceCenter": list(target_face_center),
        "registeredFaceCenter": list(center(face_bbox(registered))),
        "targetBottom": target_bottom,
        "registeredBottom": bbox(registered)[3],
        "anchorFitScale": fit_scale,
        "registeredBox": list(bbox(registered)),
        "registeredFaceBox": list(face_bbox(registered)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", choices=STATE_ROWS, required=True)
    parser.add_argument("--source-atlas", type=Path, required=True)
    parser.add_argument(
        "--batch",
        action="append",
        required=True,
        help="generated-alpha.png,triptych-report.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--contact-sheet", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    row, frame_count = STATE_ROWS[args.state]
    with Image.open(args.source_atlas) as opened:
        atlas = opened.convert("RGBA")
    if atlas.size != ATLAS_SIZE:
        raise SystemExit(f"expected atlas {ATLAS_SIZE}, got {atlas.size}")
    source_frames = [
        clean_cell(crop_cell(atlas, row, column))
        for column in range(frame_count)
    ]

    midpoint_panels: dict[int, Image.Image] = {}
    source_reports: list[dict[str, object]] = []
    for value in args.batch:
        alpha_text, report_text = value.split(",", 1)
        alpha_path = Path(alpha_text)
        report_path = Path(report_text)
        with Image.open(alpha_path) as opened:
            generated = opened.convert("RGBA")
        triptych = json.loads(report_path.read_text(encoding="utf-8"))
        if triptych["state"] != args.state:
            raise ValueError(f"wrong state in {report_path}")
        placements = triptych["placements"]
        for transition_index in triptych["transitionIndices"]:
            matches = [
                item
                for item in placements
                if item["transitionIndex"] == transition_index
                and item["kind"] == "midpoint"
            ]
            if len(matches) != 1:
                raise ValueError(f"missing midpoint panel for {transition_index}")
            midpoint_panels[transition_index] = generated.crop(
                tuple(matches[0]["panelBox"])
            )
        source_reports.append(
            {
                "generatedAlpha": str(alpha_path.resolve()),
                "triptychReport": str(report_path.resolve()),
                "transitions": triptych["transitionIndices"],
            }
        )

    if sorted(midpoint_panels) != list(range(frame_count)):
        raise ValueError(
            f"expected midpoint transitions 0..{frame_count - 1}, "
            f"got {sorted(midpoint_panels)}"
        )

    sequence: list[Image.Image] = []
    transition_reports: list[dict[str, object]] = []
    for transition_index in range(frame_count):
        next_index = (transition_index + 1) % frame_count
        source = source_frames[transition_index]
        next_source = source_frames[next_index]
        sequence.append(source)
        rough = rough_normalize(
            midpoint_panels[transition_index],
            source,
            next_source,
        )
        face_scaled, face_scale = normalize_face_scale(
            rough,
            source,
            next_source,
        )
        midpoint, registration = register(
            face_scaled,
            source,
            next_source,
        )
        sequence.append(midpoint)
        transition_reports.append(
            {
                "transition": [transition_index, next_index],
                "uniformFaceScaleCorrection": face_scale,
                **registration,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(sequence):
        frame.save(args.output_dir / f"frame-{index:02d}.png", optimize=True)

    columns = 4
    rows = (len(sequence) + columns - 1) // columns
    label_height = 24
    contact = Image.new(
        "RGB",
        (columns * CELL_SIZE[0], rows * (CELL_SIZE[1] + label_height)),
        "#1d1d1d",
    )
    draw = ImageDraw.Draw(contact)
    font = ImageFont.load_default()
    preview_frames: list[Image.Image] = []
    for index, frame in enumerate(sequence):
        card = Image.new("RGBA", CELL_SIZE, "#202020")
        card.alpha_composite(frame)
        x = (index % columns) * CELL_SIZE[0]
        y = (index // columns) * (CELL_SIZE[1] + label_height)
        contact.paste(card.convert("RGB"), (x, y + label_height))
        draw.text(
            (x + 5, y + 5),
            f"{index:02d} {'source' if index % 2 == 0 else 'midpoint'}",
            fill="white",
            font=font,
        )
        preview_frames.append(card.convert("RGB"))
    args.contact_sheet.parent.mkdir(parents=True, exist_ok=True)
    contact.save(args.contact_sheet)
    args.preview.parent.mkdir(parents=True, exist_ok=True)
    preview_frames[0].save(
        args.preview,
        save_all=True,
        append_images=preview_frames[1:],
        duration=83,
        loop=0,
        disposal=2,
        optimize=False,
    )
    report = {
        "ok": True,
        "state": args.state,
        "sourceFrameCount": frame_count,
        "outputFrameCount": len(sequence),
        "generatedMidpointCount": frame_count,
        "frameDurationMilliseconds": 83,
        "sourceKeysReinsertedExactly": True,
        "geometricWarp": False,
        "uniformScaleAndTranslationOnly": True,
        "batches": source_reports,
        "transitions": transition_reports,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({**report, "transitions": None}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
