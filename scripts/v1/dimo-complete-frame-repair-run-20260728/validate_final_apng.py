#!/usr/bin/env python3
"""Verify the final full-row APNG against the repaired 114-cell timeline."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
FRAMES = ROOT / "frames" / "repaired"
FINAL = ROOT / "final" / "spritesheet-complete-row.png"
SOURCE_ATLAS = (
    WORKSPACE
    / "dimo-mouth-clarity-run"
    / "candidates"
    / "conservative"
    / "spritesheet-mouth-gain-1.6.png"
)
QA = ROOT / "qa"
CELL_SIZE = (192, 208)
ATLAS_SIZE = (1536, 1872)
DISPLAY_ROW_SIZE = (1152, 208)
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
TIMELINE = (
    ("rest", 2300),
    ("idle", 1440),
    ("waving", 960),
    ("rest", 2200),
    ("jumping", 1200),
    ("waiting", 1440),
    ("rest", 2200),
    ("running", 1440),
    ("running-right", 1920),
    ("running-left", 1920),
    ("rest", 2200),
    ("failed", 1920),
    ("review", 1440),
    ("rest", 2254),
)
REPAIRED_IDS = {
    f"{state}-{index:02d}"
    for state, count in STATE_COUNTS.items()
    for index in range(1, count, 2)
}

sys.path.insert(
    0,
    str(WORKSPACE / "dimo-head-repair-run-20260728"),
)
from reencode_full_row_apng import read_frame_rectangles  # noqa: E402


def digest(image: Image.Image) -> str:
    return hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()


def clear_hidden_rgb(image: Image.Image) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA")).copy()
    rgba[rgba[:, :, 3] == 0, :3] = 0
    return Image.fromarray(rgba, "RGBA")


def evenly_split(total_ms: int, frame_count: int) -> list[int]:
    base, remainder = divmod(total_ms, frame_count)
    return [
        base + (1 if index < remainder else 0)
        for index in range(frame_count)
    ]


def load_cell(state: str, index: int) -> Image.Image:
    path = FRAMES / state / f"frame-{index:02d}.png"
    with Image.open(path) as opened:
        return clear_hidden_rgb(opened)


def crop_cell(
    atlas: Image.Image,
    row: int,
    column: int,
) -> Image.Image:
    return atlas.crop(
        (
            column * CELL_SIZE[0],
            row * CELL_SIZE[1],
            (column + 1) * CELL_SIZE[0],
            (row + 1) * CELL_SIZE[1],
        )
    )


def main() -> None:
    with Image.open(SOURCE_ATLAS) as opened:
        source = clear_hidden_rgb(opened)
    neutral = crop_cell(source, 0, 0)
    expected_cells: list[Image.Image] = []
    expected_durations: list[int] = []
    expected_labels: list[str] = []
    for state, duration in TIMELINE:
        if state == "rest":
            cells = [neutral]
            labels = ["rest"]
        else:
            cells = []
            for index in range(STATE_COUNTS[state]):
                if index % 2 == 0:
                    cells.append(
                        crop_cell(
                            source,
                            STATE_ROWS[state],
                            index // 2,
                        )
                    )
                else:
                    cells.append(load_cell(state, index))
            labels = [
                f"{state}-{index:02d}"
                for index in range(STATE_COUNTS[state])
            ]
        durations = evenly_split(duration, len(cells))
        expected_cells.extend(cells)
        expected_labels.extend(labels)
        expected_durations.extend(durations)

    coalesced_cells: list[Image.Image] = []
    coalesced_labels: list[list[str]] = []
    coalesced_durations: list[int] = []
    previous_digest: str | None = None
    for cell, label, duration in zip(
        expected_cells,
        expected_labels,
        expected_durations,
    ):
        cell_digest = digest(cell)
        if cell_digest == previous_digest:
            coalesced_labels[-1].append(label)
            coalesced_durations[-1] += duration
        else:
            coalesced_cells.append(cell)
            coalesced_labels.append([label])
            coalesced_durations.append(duration)
            previous_digest = cell_digest

    errors: list[str] = []
    decoded_digests: list[str] = []
    decoded_durations: list[int] = []
    repaired_occurrences = {frame_id: [] for frame_id in sorted(REPAIRED_IDS)}
    repaired_digest_to_id = {}
    for frame_id in REPAIRED_IDS:
        state, index_text = frame_id.rsplit("-", 1)
        repaired_digest_to_id[digest(load_cell(state, int(index_text)))] = frame_id

    with Image.open(FINAL) as animation:
        if animation.size != ATLAS_SIZE:
            errors.append(f"wrong dimensions: {animation.size}")
        if not animation.is_animated:
            errors.append("final PNG is not animated")
        if animation.n_frames != len(coalesced_cells):
            errors.append(
                f"frame count {animation.n_frames} != {len(coalesced_cells)}"
            )
        for index in range(animation.n_frames):
            animation.seek(index)
            decoded = animation.convert("RGBA")
            active = crop_cell(decoded, 0, 0)
            active_digest = digest(active)
            decoded_digests.append(active_digest)
            decoded_durations.append(int(animation.info.get("duration", 0)))
            if index < len(coalesced_cells):
                expected_digest = digest(coalesced_cells[index])
                if active_digest != expected_digest:
                    errors.append(
                        f"frame {index}: active cell differs from repaired timeline"
                    )
            for column in range(1, 6):
                if digest(crop_cell(decoded, 0, column)) != active_digest:
                    errors.append(
                        f"frame {index}: idle display slot {column} differs"
                    )
            if not np.array_equal(
                np.asarray(
                    decoded.crop(
                        (
                            0,
                            CELL_SIZE[1],
                            ATLAS_SIZE[0],
                            ATLAS_SIZE[1],
                        )
                    )
                ),
                np.asarray(
                    source.crop(
                        (
                            0,
                            CELL_SIZE[1],
                            ATLAS_SIZE[0],
                            ATLAS_SIZE[1],
                        )
                    )
                ),
            ):
                errors.append(f"frame {index}: non-idle atlas rows changed")
            repaired_id = repaired_digest_to_id.get(active_digest)
            if repaired_id is not None:
                repaired_occurrences[repaired_id].append(index)

    expected_digests = [digest(cell) for cell in coalesced_cells]
    if decoded_digests != expected_digests:
        errors.append("decoded active-cell digest sequence mismatch")
    if decoded_durations != coalesced_durations:
        errors.append("decoded duration sequence mismatch")
    if sum(decoded_durations) != 24_834:
        errors.append(
            f"duration {sum(decoded_durations)}ms != 24834ms"
        )
    missing_repaired = sorted(
        frame_id
        for frame_id, occurrences in repaired_occurrences.items()
        if not occurrences
    )
    if missing_repaired:
        errors.append(f"repaired frames absent from APNG: {missing_repaired}")

    rectangles = read_frame_rectangles(FINAL)
    expected_rectangles = [
        [ATLAS_SIZE[0], ATLAS_SIZE[1], 0, 0],
        *[
            [DISPLAY_ROW_SIZE[0], DISPLAY_ROW_SIZE[1], 0, 0]
            for _ in range(len(coalesced_cells) - 1)
        ],
    ]
    if rectangles != expected_rectangles:
        errors.append("APNG update rectangles are not complete display rows")

    report = {
        "status": "pass" if not errors else "fail",
        "file": str(FINAL),
        "dimensions": list(ATLAS_SIZE),
        "frameCount": len(decoded_digests),
        "durationMs": sum(decoded_durations),
        "plannedFrameCount": len(expected_cells),
        "coalescedFrameCount": len(coalesced_cells),
        "decodedTimelineExact": decoded_digests == expected_digests,
        "decodedDurationsExact": decoded_durations == coalesced_durations,
        "allSubsequentFramesUseCompleteDisplayRow": (
            rectangles == expected_rectangles
        ),
        "repairedFrameOccurrences": repaired_occurrences,
        "missingRepairedFrames": missing_repaired,
        "runtimeScript": False,
        "extraJavascriptTimer": False,
        "errors": errors,
    }
    output = QA / "final-apng-validation.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
