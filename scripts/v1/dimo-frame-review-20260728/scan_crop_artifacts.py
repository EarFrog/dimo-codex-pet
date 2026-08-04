#!/usr/bin/env python3
"""Scan Dimo review frames for straight alpha-edge crop artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
QA = ROOT / "qa"
ALPHA_THRESHOLD = 8
CELL_SIZE = (192, 208)
INSTALLED_APNG = Path(
    os.environ.get(
        "DIMO_INSTALLED_APNG",
        str(
            Path.home()
            / ".codex/pets/dimo-retina-sharp/spritesheet-complete-row.png"
        ),
    )
)

# These verdicts combine the straight-edge scan with visual comparison against
# the source frames immediately before and after each generated midpoint.
CONFIRMED_FAILURES = {
    "jumping-01": "left",
    "jumping-05": "left",
    "waiting-07": "left",
    "waiting-09": "left",
    "running-right-05": "right",
    "running-right-07": "right",
    "running-right-13": "right",
    "running-left-13": "left",
}

CONFIRMED_HOLE_FAILURES = {
    "failed-09",
    "failed-15",
    "idle-05",
    "review-07",
    "running-07",
    "running-left-05",
    "running-left-07",
    "running-left-11",
    "running-left-13",
    "running-right-09",
    "waiting-09",
    "waiting-11",
}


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


def enclosed_transparent_components(
    alpha: Image.Image,
) -> list[dict[str, object]]:
    values = np.asarray(alpha)
    transparent = values == 0
    height, width = transparent.shape
    outside = np.zeros_like(transparent, dtype=bool)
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
    seen = np.zeros_like(holes, dtype=bool)
    components: list[dict[str, object]] = []
    for start_y, start_x in zip(*np.nonzero(holes)):
        if seen[start_y, start_x]:
            continue
        seen[start_y, start_x] = True
        queue = deque([(int(start_y), int(start_x))])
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
                "bbox": [
                    min(xs),
                    min(ys),
                    max(xs) + 1,
                    max(ys) + 1,
                ],
            }
        )
    return sorted(
        components,
        key=lambda item: int(item["pixels"]),
        reverse=True,
    )


def scan_frame(path: Path) -> dict[str, object]:
    with Image.open(path) as opened:
        alpha = opened.convert("RGBA").getchannel("A")
    width, height = alpha.size
    pixels = alpha.load()
    left_boundary: list[int | None] = []
    right_boundary: list[int | None] = []
    for y in range(height):
        occupied = [x for x in range(width) if pixels[x, y] > ALPHA_THRESHOLD]
        left_boundary.append(min(occupied) if occupied else None)
        right_boundary.append(max(occupied) if occupied else None)

    binary = alpha.point(
        lambda value: 255 if value > ALPHA_THRESHOLD else 0
    )
    bbox = binary.getbbox()
    if bbox is None:
        raise ValueError(f"empty frame: {path}")
    left, top, right, bottom = bbox
    frame_id = path.stem
    index = int(frame_id.rsplit("-", 1)[1])
    return {
        "id": frame_id,
        "state": path.parent.name,
        "index": index,
        "kind": "source" if index % 2 == 0 else "midpoint",
        "path": str(path.resolve()),
        "bbox": [left, top, right, bottom],
        "marginsLTRB": [left, top, width - right, height - bottom],
        "longestLeftBoundaryRun": list(
            longest_constant_run(left_boundary)
        ),
        "longestRightBoundaryRun": list(
            longest_constant_run(right_boundary)
        ),
        "enclosedTransparentComponents": enclosed_transparent_components(
            alpha
        ),
    }


def digest_cell(image: Image.Image) -> str:
    return hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()


def locate_failures_in_installed_apng(
    scans_by_id: dict[str, dict[str, object]],
) -> dict[str, list[int]]:
    failure_digests = {}
    all_failure_ids = set(CONFIRMED_FAILURES) | CONFIRMED_HOLE_FAILURES
    for frame_id in all_failure_ids:
        with Image.open(str(scans_by_id[frame_id]["path"])) as opened:
            failure_digests[digest_cell(opened)] = frame_id
    found = {frame_id: [] for frame_id in sorted(all_failure_ids)}
    with Image.open(INSTALLED_APNG) as animation:
        for frame_index in range(int(getattr(animation, "n_frames", 1))):
            animation.seek(frame_index)
            active_cell = animation.convert("RGBA").crop(
                (0, 0, CELL_SIZE[0], CELL_SIZE[1])
            )
            frame_id = failure_digests.get(digest_cell(active_cell))
            if frame_id is not None:
                found[frame_id].append(frame_index)
    return found


def checkerboard(size: tuple[int, int], tile: int = 12) -> Image.Image:
    image = Image.new("RGBA", size, "#333333")
    draw = ImageDraw.Draw(image)
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            if (x // tile + y // tile) % 2:
                draw.rectangle(
                    (x, y, x + tile - 1, y + tile - 1),
                    fill="#4a4a4a",
                )
    return image


def make_failure_sheet(
    scans_by_id: dict[str, dict[str, object]],
    output: Path,
) -> None:
    scale = 2
    label_height = 40
    card_size = (CELL_SIZE[0] * scale, CELL_SIZE[1] * scale)
    columns = 4
    rows = 2
    sheet = Image.new(
        "RGB",
        (
            columns * card_size[0],
            rows * (label_height + card_size[1]),
        ),
        "#151515",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)

    for item_index, (frame_id, side) in enumerate(CONFIRMED_FAILURES.items()):
        scan = scans_by_id[frame_id]
        path = Path(str(scan["path"]))
        with Image.open(path) as opened:
            sprite = opened.convert("RGBA").resize(
                card_size,
                Image.Resampling.NEAREST,
            )
        card = checkerboard(card_size, tile=16)
        card.alpha_composite(sprite)

        run_key = (
            "longestLeftBoundaryRun"
            if side == "left"
            else "longestRightBoundaryRun"
        )
        run_length, x, y0, y1 = scan[run_key]
        card_draw = ImageDraw.Draw(card)
        line_x = int(x) * scale
        card_draw.line(
            (
                line_x,
                int(y0) * scale,
                line_x,
                (int(y1) + 1) * scale,
            ),
            fill="#ff2d2d",
            width=5,
        )

        x_offset = (item_index % columns) * card_size[0]
        y_offset = (item_index // columns) * (
            label_height + card_size[1]
        )
        draw.text(
            (x_offset + 8, y_offset + 8),
            f"{frame_id}  midpoint  {side} hard cut {run_length}px",
            fill="white",
            font=font,
        )
        sheet.paste(
            card.convert("RGB"),
            (x_offset, y_offset + label_height),
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, optimize=True)


def make_hole_review_sheet(
    scans: list[dict[str, object]],
    output: Path,
) -> None:
    candidates = []
    for scan in scans:
        if scan["kind"] != "midpoint":
            continue
        visible_holes = [
            component
            for component in scan["enclosedTransparentComponents"]
            if 2 <= int(component["pixels"]) <= 20
        ]
        if visible_holes:
            candidates.append((scan, visible_holes))

    scale = 3
    label_height = 36
    card_size = (CELL_SIZE[0] * scale, CELL_SIZE[1] * scale)
    columns = 4
    rows = (len(candidates) + columns - 1) // columns
    sheet = Image.new(
        "RGB",
        (
            columns * card_size[0],
            rows * (label_height + card_size[1]),
        ),
        "#151515",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)

    for item_index, (scan, holes) in enumerate(candidates):
        with Image.open(str(scan["path"])) as opened:
            sprite = opened.convert("RGBA").resize(
                card_size,
                Image.Resampling.NEAREST,
            )
        card = checkerboard(card_size, tile=18)
        card.alpha_composite(sprite)
        card_draw = ImageDraw.Draw(card)
        for component in holes:
            left, top, right, bottom = component["bbox"]
            card_draw.rectangle(
                (
                    max(0, int(left) * scale - 8),
                    max(0, int(top) * scale - 8),
                    min(card_size[0] - 1, int(right) * scale + 8),
                    min(card_size[1] - 1, int(bottom) * scale + 8),
                ),
                outline="#ff2d2d",
                width=4,
            )
        x_offset = (item_index % columns) * card_size[0]
        y_offset = (item_index // columns) * (
            label_height + card_size[1]
        )
        counts = ",".join(str(item["pixels"]) for item in holes)
        draw.text(
            (x_offset + 8, y_offset + 7),
            f'{scan["id"]} midpoint | enclosed alpha holes: {counts}px',
            fill="white",
            font=font,
        )
        sheet.paste(
            card.convert("RGB"),
            (x_offset, y_offset + label_height),
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, optimize=True)


def main() -> None:
    scans = [
        scan_frame(path)
        for path in sorted(ASSETS.glob("*/*.png"))
    ]
    scans_by_id = {str(item["id"]): item for item in scans}
    midpoint_scans = [
        item for item in scans if item["kind"] == "midpoint"
    ]
    automatic_candidates = []
    for item in midpoint_scans:
        left_run = int(item["longestLeftBoundaryRun"][0])
        right_run = int(item["longestRightBoundaryRun"][0])
        if max(left_run, right_run) >= 35:
            automatic_candidates.append(str(item["id"]))

    dismissed_candidates = sorted(
        set(automatic_candidates) - set(CONFIRMED_FAILURES)
    )
    installed_frame_indices = locate_failures_in_installed_apng(scans_by_id)
    all_confirmed_failure_ids = sorted(
        set(CONFIRMED_FAILURES) | CONFIRMED_HOLE_FAILURES
    )
    report = {
        "ok": False,
        "installedPetChanged": False,
        "installedSpritesheet": str(INSTALLED_APNG),
        "installedFrameIndices": installed_frame_indices,
        "totalFrames": len(scans),
        "sourceFrames": len(scans) - len(midpoint_scans),
        "midpointFrames": len(midpoint_scans),
        "automaticCandidates": automatic_candidates,
        "confirmedFailures": [
            {
                "id": frame_id,
                "kind": "midpoint",
                "side": side,
                "metric": scans_by_id[frame_id][
                    "longestLeftBoundaryRun"
                    if side == "left"
                    else "longestRightBoundaryRun"
                ],
            }
            for frame_id, side in CONFIRMED_FAILURES.items()
        ],
        "dismissedAfterVisualReview": dismissed_candidates,
        "cropFailureCount": len(CONFIRMED_FAILURES),
        "confirmedEnclosedAlphaHoleFailures": [
            {
                "id": frame_id,
                "kind": "midpoint",
                "components": [
                    component
                    for component in scans_by_id[frame_id][
                        "enclosedTransparentComponents"
                    ]
                    if 2 <= int(component["pixels"]) <= 20
                ],
            }
            for frame_id in sorted(CONFIRMED_HOLE_FAILURES)
        ],
        "enclosedAlphaHoleFailureCount": len(
            CONFIRMED_HOLE_FAILURES
        ),
        "allConfirmedFailureIds": all_confirmed_failure_ids,
        "allConfirmedFailureCount": len(all_confirmed_failure_ids),
        "rootCause": (
            "The generated midpoint silhouettes already contain straight "
            "truncation artifacts. The prior validator only checked whether "
            "nontransparent pixels touched the final 192x208 cell boundary; "
            "normalization added padding around the already-truncated art, "
            "so those incomplete silhouettes passed. Full-row APNG encoding "
            "cannot reconstruct pixels missing from the source midpoint. "
            "The midpoint alpha cleanup also retained small fully transparent "
            "components enclosed by opaque body pixels; the previous checks "
            "did not flood-fill and reject enclosed alpha holes."
        ),
        "frames": scans,
    }
    QA.mkdir(parents=True, exist_ok=True)
    (QA / "crop-artifact-scan.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    make_failure_sheet(
        scans_by_id,
        QA / "confirmed-crop-failures.png",
    )
    make_hole_review_sheet(
        scans,
        QA / "enclosed-hole-candidates.png",
    )
    print(
        json.dumps(
            {
                "totalFrames": report["totalFrames"],
                "automaticCandidates": report["automaticCandidates"],
                "confirmedFailures": [
                    item["id"] for item in report["confirmedFailures"]
                ],
                "dismissedAfterVisualReview": dismissed_candidates,
                "installedFrameIndices": installed_frame_indices,
                "confirmedEnclosedAlphaHoleFailures": sorted(
                    CONFIRMED_HOLE_FAILURES
                ),
                "allConfirmedFailureCount": len(
                    all_confirmed_failure_ids
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
