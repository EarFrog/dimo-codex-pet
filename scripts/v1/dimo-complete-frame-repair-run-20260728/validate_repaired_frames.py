#!/usr/bin/env python3
"""Validate repaired Dimo cells and render a focused before/after QA sheet."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
BEFORE = WORKSPACE / "dimo-frame-review-20260728" / "assets"
AFTER = ROOT / "frames" / "repaired"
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
REPAIRED_IDS = {
    f"{state}-{index:02d}"
    for state, count in STATE_COUNTS.items()
    for index in range(1, count, 2)
}
CUT_REPAIRS = {
    "jumping-01": "left",
    "jumping-05": "left",
    "waiting-07": "left",
    "waiting-09": "left",
}


def before_path(state: str, index: int) -> Path:
    return BEFORE / state / f"{state}-{index:02d}.png"


def after_path(state: str, index: int) -> Path:
    return AFTER / state / f"frame-{index:02d}.png"


def pixel_sha256(image: Image.Image) -> str:
    return hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()


def longest_constant_run(
    values: list[int | None],
) -> tuple[int, int | None, int, int]:
    best = (0, None, 0, -1)
    start = 0
    for index in range(1, len(values) + 1):
        if index == len(values) or values[index] != values[start]:
            value = values[start]
            if value is not None and index - start > best[0]:
                best = (index - start, value, start, index - 1)
            start = index
    return best


def enclosed_components(alpha: np.ndarray) -> list[dict[str, object]]:
    transparent = alpha == 0
    height, width = transparent.shape
    outside = np.zeros_like(transparent, dtype=bool)
    seen = np.zeros_like(transparent, dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    for x in range(width):
        for y in (0, height - 1):
            if transparent[y, x] and not outside[y, x]:
                outside[y, x] = True
                queue.append((y, x))
    for y in range(height):
        for x in (0, width - 1):
            if transparent[y, x] and not outside[y, x]:
                outside[y, x] = True
                queue.append((y, x))
    while queue:
        y, x = queue.popleft()
        for next_y, next_x in (
            (y - 1, x),
            (y + 1, x),
            (y, x - 1),
            (y, x + 1),
        ):
            if (
                0 <= next_y < height
                and 0 <= next_x < width
                and transparent[next_y, next_x]
                and not outside[next_y, next_x]
            ):
                outside[next_y, next_x] = True
                queue.append((next_y, next_x))

    holes = transparent & ~outside
    components: list[dict[str, object]] = []
    for start_y, start_x in zip(*np.nonzero(holes)):
        if seen[start_y, start_x]:
            continue
        seen[start_y, start_x] = True
        queue.append((int(start_y), int(start_x)))
        points: list[tuple[int, int]] = []
        while queue:
            y, x = queue.popleft()
            points.append((y, x))
            for next_y, next_x in (
                (y - 1, x),
                (y + 1, x),
                (y, x - 1),
                (y, x + 1),
            ):
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and holes[next_y, next_x]
                    and not seen[next_y, next_x]
                ):
                    seen[next_y, next_x] = True
                    queue.append((next_y, next_x))
        xs = [point[1] for point in points]
        ys = [point[0] for point in points]
        components.append(
            {
                "pixels": len(points),
                "bbox": [min(xs), min(ys), max(xs) + 1, max(ys) + 1],
            }
        )
    return sorted(
        components,
        key=lambda item: int(item["pixels"]),
        reverse=True,
    )


def scan(image: Image.Image) -> dict[str, object]:
    rgba = np.asarray(image.convert("RGBA"))
    alpha = rgba[:, :, 3]
    occupied = alpha > ALPHA_THRESHOLD
    ys, xs = np.nonzero(occupied)
    if len(xs) == 0:
        raise ValueError("empty frame")
    left_values: list[int | None] = []
    right_values: list[int | None] = []
    for y in range(CELL_SIZE[1]):
        row_xs = np.nonzero(occupied[y])[0]
        left_values.append(int(row_xs.min()) if len(row_xs) else None)
        right_values.append(int(row_xs.max()) if len(row_xs) else None)
    bbox = [
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1,
    ]
    hidden_rgb = int(
        (
            (alpha == 0)
            & np.any(rgba[:, :, :3] != 0, axis=2)
        ).sum()
    )
    return {
        "bbox": bbox,
        "marginsLTRB": [
            bbox[0],
            bbox[1],
            CELL_SIZE[0] - bbox[2],
            CELL_SIZE[1] - bbox[3],
        ],
        "longestLeftBoundaryRun": list(longest_constant_run(left_values)),
        "longestRightBoundaryRun": list(longest_constant_run(right_values)),
        "enclosedTransparentComponents": enclosed_components(alpha),
        "hiddenRgbPixels": hidden_rgb,
    }


def checkerboard(size: tuple[int, int], tile: int = 12) -> Image.Image:
    image = Image.new("RGBA", size, "#343434")
    draw = ImageDraw.Draw(image)
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            if (x // tile + y // tile) % 2:
                draw.rectangle(
                    (x, y, x + tile - 1, y + tile - 1),
                    fill="#4a4a4a",
                )
    return image


def make_before_after_sheet() -> Path:
    scale = 2
    card_size = (CELL_SIZE[0] * scale, CELL_SIZE[1] * scale)
    label_height = 40
    columns = 2
    rows = len(REPAIRED_IDS)
    sheet = Image.new(
        "RGB",
        (columns * card_size[0], rows * (card_size[1] + label_height)),
        "#151515",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    for row, frame_id in enumerate(sorted(REPAIRED_IDS)):
        state, index_text = frame_id.rsplit("-", 1)
        index = int(index_text)
        for column, (label, path) in enumerate(
            (
                ("before", before_path(state, index)),
                ("after", after_path(state, index)),
            )
        ):
            with Image.open(path) as opened:
                sprite = opened.convert("RGBA").resize(
                    card_size,
                    Image.Resampling.NEAREST,
                )
            card = checkerboard(card_size, tile=16)
            card.alpha_composite(sprite)
            x = column * card_size[0]
            y = row * (card_size[1] + label_height)
            draw.text(
                (x + 10, y + 8),
                f"{frame_id} {label}",
                fill="white",
                font=font,
            )
            sheet.paste(card.convert("RGB"), (x, y + label_height))
    output = QA / "repaired-before-after.png"
    sheet.save(output, optimize=True)
    return output


def main() -> None:
    frame_results: list[dict[str, object]] = []
    changed_ids: set[str] = set()
    failures: list[str] = []

    for state, count in STATE_COUNTS.items():
        for index in range(count):
            frame_id = f"{state}-{index:02d}"
            with Image.open(before_path(state, index)) as opened:
                before = opened.convert("RGBA")
            with Image.open(after_path(state, index)) as opened:
                after = opened.convert("RGBA")
            before_hash = pixel_sha256(before)
            after_hash = pixel_sha256(after)
            changed = before_hash != after_hash
            if changed:
                changed_ids.add(frame_id)
            result = {
                "id": frame_id,
                "kind": "source" if index % 2 == 0 else "midpoint",
                "changed": changed,
                "beforePixelSha256": before_hash,
                "afterPixelSha256": after_hash,
                "before": scan(before),
                "after": scan(after),
            }
            frame_results.append(result)

            if index % 2 == 0 and changed:
                failures.append(f"{frame_id}: exact source key changed")
            before_holes = result["before"]["enclosedTransparentComponents"]
            after_holes = result["after"]["enclosedTransparentComponents"]
            if index % 2 == 1 and after_holes:
                failures.append(f"{frame_id}: midpoint transparent defect remains")
            if index % 2 == 0 and after_holes != before_holes:
                failures.append(f"{frame_id}: exact source transparency changed")
            if result["after"]["hiddenRgbPixels"]:
                failures.append(f"{frame_id}: hidden RGB remains")
            if min(result["after"]["marginsLTRB"]) < 2:
                failures.append(f"{frame_id}: visible pixels too close to cell edge")

            cut_side = CUT_REPAIRS.get(frame_id)
            if cut_side is not None:
                run_key = (
                    "longestLeftBoundaryRun"
                    if cut_side == "left"
                    else "longestRightBoundaryRun"
                )
                before_run = int(result["before"][run_key][0])
                after_run = int(result["after"][run_key][0])
                if after_run >= 30 or after_run >= before_run:
                    failures.append(
                        f"{frame_id}: hard {cut_side} silhouette cut remains "
                        f"({before_run}px -> {after_run}px)"
                    )

    missing_changes = sorted(REPAIRED_IDS - changed_ids)
    unexpected_changes = sorted(changed_ids - REPAIRED_IDS)
    if missing_changes:
        failures.append(f"expected repairs unchanged: {missing_changes}")
    if unexpected_changes:
        failures.append(f"unexpected frame changes: {unexpected_changes}")

    duplicate_midpoints: list[dict[str, object]] = []
    for state, count in STATE_COUNTS.items():
        hashes: dict[str, list[int]] = {}
        for index in range(1, count, 2):
            with Image.open(after_path(state, index)) as opened:
                digest = pixel_sha256(opened)
            hashes.setdefault(digest, []).append(index)
        for indices in hashes.values():
            if len(indices) > 1:
                duplicate_midpoints.append(
                    {"state": state, "indices": indices}
                )

    sheet = make_before_after_sheet()
    report = {
        "status": "pass" if not failures else "fail",
        "cellSize": list(CELL_SIZE),
        "frameCount": len(frame_results),
        "sourceFrameCount": sum(
            (count + 1) // 2 for count in STATE_COUNTS.values()
        ),
        "midpointFrameCount": sum(
            count // 2 for count in STATE_COUNTS.values()
        ),
        "reviewedRepairCount": len(REPAIRED_IDS),
        "changedFrameCount": len(changed_ids),
        "changedFrames": sorted(changed_ids),
        "missingChanges": missing_changes,
        "unexpectedChanges": unexpected_changes,
        "duplicateMidpoints": duplicate_midpoints,
        "failures": failures,
        "beforeAfterSheet": str(sheet),
        "frames": frame_results,
    }
    output = QA / "frame-validation.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in report.items() if key != "frames"}, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
