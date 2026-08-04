#!/usr/bin/env python3
"""Build the 33.3 FPS Dimo showcase APNG from audited RIFE cells."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
sys.path.insert(0, str(WORKSPACE / "dimo-video-continuous-run-20260727"))
from build_video_cadence_apng import (  # noqa: E402
    ATLAS_SIZE,
    CELL_SIZE,
    REFERENCE_DURATION_MS,
    STATE_SPECS,
    TIMELINE,
    clear_hidden_rgb,
    crop_cell,
    evenly_split,
    hidden_rgb_pixels,
    preview_frame,
    showcase_atlas,
)


FACTOR_FROM_REPAIRED_KEYS = 4
FACTOR_FROM_ATLAS_KEYS = 8
ACTION_FRAME_DURATION_MS = 30


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_sequence(
    state: str,
    directory: Path,
    source: Image.Image,
) -> tuple[list[Image.Image], list[dict[str, object]]]:
    row, atlas_key_count, _ = STATE_SPECS[state]
    expected_count = atlas_key_count * FACTOR_FROM_ATLAS_KEYS
    paths = sorted(directory.glob("frame-*.png"))
    if len(paths) != expected_count:
        raise ValueError(f"{state}: expected {expected_count} frames, got {len(paths)}")
    frames: list[Image.Image] = []
    for path in paths:
        with Image.open(path) as opened:
            frame = clear_hidden_rgb(opened)
        if frame.size != CELL_SIZE:
            raise ValueError(f"{path}: expected {CELL_SIZE}, got {frame.size}")
        frames.append(frame)

    atlas_key_validation: list[dict[str, object]] = []
    for source_column in range(atlas_key_count):
        expected = clear_hidden_rgb(crop_cell(source, row, source_column))
        actual = frames[source_column * FACTOR_FROM_ATLAS_KEYS]
        exact = np.array_equal(np.asarray(expected), np.asarray(actual))
        atlas_key_validation.append({
            "sourceColumn": source_column,
            "outputFrameIndex": source_column * FACTOR_FROM_ATLAS_KEYS,
            "pixelExact": exact,
        })
        if not exact:
            raise AssertionError(f"{state} atlas key {source_column} changed")
    return frames, atlas_key_validation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_atlas", type=Path)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--contact-sheet", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    with Image.open(args.source_atlas) as opened:
        source = clear_hidden_rgb(opened)
    if source.size != ATLAS_SIZE:
        raise SystemExit(f"expected source {ATLAS_SIZE}, got {source.size}")

    sequences: dict[str, list[Image.Image]] = {}
    source_validation: dict[str, list[dict[str, object]]] = {}
    for state in STATE_SPECS:
        sequences[state], source_validation[state] = load_sequence(
            state,
            args.frames_root / state,
            source,
        )

    neutral = clear_hidden_rgb(crop_cell(source, 0, 0))
    atlas_frames: list[Image.Image] = []
    preview_frames: list[Image.Image] = []
    active_cells: list[Image.Image] = []
    durations: list[int] = []
    timeline: list[dict[str, object]] = []
    for segment_index, (state, segment_duration) in enumerate(TIMELINE):
        cells = [neutral] if state == "rest" else sequences[state]
        cell_durations = evenly_split(segment_duration, len(cells))
        if state != "rest" and any(duration != ACTION_FRAME_DURATION_MS for duration in cell_durations):
            raise AssertionError(f"{state}: action cadence is not {ACTION_FRAME_DURATION_MS}ms")
        for cell_index, (cell, duration) in enumerate(zip(cells, cell_durations)):
            start = sum(durations)
            atlas_frames.append(showcase_atlas(source, cell))
            preview_frames.append(preview_frame(cell))
            active_cells.append(cell)
            durations.append(duration)
            timeline.append({
                "plannedFrameIndex": len(active_cells) - 1,
                "segmentIndex": segment_index,
                "state": state,
                "cellIndex": cell_index,
                "durationMs": duration,
                "startMs": start,
                "endMs": start + duration,
            })
    if sum(durations) != REFERENCE_DURATION_MS:
        raise AssertionError(f"duration {sum(durations)} != {REFERENCE_DURATION_MS}")

    planned_frame_count = len(atlas_frames)
    encoded_atlas: list[Image.Image] = []
    encoded_preview: list[Image.Image] = []
    encoded_durations: list[int] = []
    previous: bytes | None = None
    for atlas, preview, active, duration in zip(atlas_frames, preview_frames, active_cells, durations):
        pixels = active.tobytes()
        if pixels == previous:
            encoded_durations[-1] += duration
            continue
        encoded_atlas.append(atlas)
        encoded_preview.append(preview)
        encoded_durations.append(duration)
        previous = pixels

    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoded_atlas[0].save(
        args.output,
        format="PNG",
        save_all=True,
        append_images=encoded_atlas[1:],
        duration=encoded_durations,
        loop=0,
        disposal=[0] * len(encoded_atlas),
        blend=[0] * len(encoded_atlas),
        default_image=False,
        optimize=True,
        compress_level=9,
    )
    args.preview.parent.mkdir(parents=True, exist_ok=True)
    encoded_preview[0].save(
        args.preview,
        format="GIF",
        save_all=True,
        append_images=encoded_preview[1:],
        duration=encoded_durations,
        loop=0,
        disposal=2,
        optimize=False,
    )

    # The state sheets cover every action cell. This timeline sheet samples
    # every fourth action frame and retains every rest segment.
    sampled = [
        (index, cell, item)
        for index, (cell, item) in enumerate(zip(active_cells, timeline))
        if item["state"] == "rest" or int(item["cellIndex"]) % FACTOR_FROM_REPAIRED_KEYS == 0
    ]
    columns = 8
    rows = (len(sampled) + columns - 1) // columns
    label_height = 20
    contact = Image.new("RGB", (columns * CELL_SIZE[0], rows * (CELL_SIZE[1] + label_height)), "#1d1d1d")
    draw = ImageDraw.Draw(contact)
    font = ImageFont.load_default(size=11)
    for position, (index, cell, item) in enumerate(sampled):
        x = (position % columns) * CELL_SIZE[0]
        y = (position // columns) * (CELL_SIZE[1] + label_height)
        card = Image.new("RGBA", CELL_SIZE, "#202020")
        card.alpha_composite(cell)
        contact.paste(card.convert("RGB"), (x, y + label_height))
        draw.text((x + 4, y + 3), f'{index:03d} {item["state"]}', fill="white", font=font)
    args.contact_sheet.parent.mkdir(parents=True, exist_ok=True)
    contact.save(args.contact_sheet, optimize=True)

    decoded_durations: list[int] = []
    hidden_rgb = 0
    idle_slots_synchronized = True
    non_idle_rows_exact = True
    with Image.open(args.output) as animated:
        decoded_frame_count = int(getattr(animated, "n_frames", 1))
        decoded_is_animated = bool(getattr(animated, "is_animated", False))
        for index in range(decoded_frame_count):
            animated.seek(index)
            decoded = animated.convert("RGBA")
            decoded_durations.append(int(animated.info.get("duration", 0)))
            hidden_rgb += hidden_rgb_pixels(decoded)
            first = crop_cell(decoded, 0, 0)
            idle_slots_synchronized &= all(
                np.array_equal(np.asarray(first), np.asarray(crop_cell(decoded, 0, column)))
                for column in range(1, 6)
            )
            non_idle_rows_exact &= np.array_equal(
                np.asarray(decoded.crop((0, CELL_SIZE[1], ATLAS_SIZE[0], ATLAS_SIZE[1]))),
                np.asarray(source.crop((0, CELL_SIZE[1], ATLAS_SIZE[0], ATLAS_SIZE[1]))),
            )

    report = {
        "ok": (
            decoded_is_animated
            and decoded_frame_count == len(encoded_atlas)
            and decoded_durations == encoded_durations
            and hidden_rgb == 0
            and idle_slots_synchronized
            and non_idle_rows_exact
        ),
        "sourceAtlas": str(args.source_atlas.resolve()),
        "sourceSha256": sha256(args.source_atlas),
        "output": str(args.output.resolve()),
        "outputSha256": sha256(args.output),
        "format": "APNG",
        "dimensions": list(ATLAS_SIZE),
        "plannedFrameCount": planned_frame_count,
        "encodedFrameCount": len(encoded_atlas),
        "coalescedIdenticalFrames": planned_frame_count - len(encoded_atlas),
        "actionFrameCount": sum(len(sequence) for sequence in sequences.values()),
        "generatedInbetweenCount": 342,
        "durationMs": sum(encoded_durations),
        "referenceVideoDurationMs": REFERENCE_DURATION_MS,
        "actionFrameDurationMs": ACTION_FRAME_DURATION_MS,
        "actionCadenceFps": round(1000 / ACTION_FRAME_DURATION_MS, 3),
        "stateFrameCounts": {state: len(sequence) for state, sequence in sequences.items()},
        "decodedIsAnimated": decoded_is_animated,
        "decodedFrameCount": decoded_frame_count,
        "decodedDurationsMatch": decoded_durations == encoded_durations,
        "decodedHiddenRgbPixels": hidden_rgb,
        "allIdleSlotsSynchronized": idle_slots_synchronized,
        "nonIdleRowsExact": non_idle_rows_exact,
        "sourceAtlasKeyValidation": source_validation,
        "timeline": timeline,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in {"timeline", "sourceAtlasKeyValidation"}}, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise SystemExit("APNG validation failed")


if __name__ == "__main__":
    main()
