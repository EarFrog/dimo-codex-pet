#!/usr/bin/env python3
"""Build one video-paced showcase loop with every action family exactly once."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CELL_SIZE = (192, 208)
ATLAS_SIZE = (1536, 1872)
REFERENCE_DURATION_MS = 24_834
ACTION_FRAME_DURATION_MS = 120
STATE_SPECS = {
    "idle": (0, 6, 1440),
    "running-right": (1, 8, 1920),
    "running-left": (2, 8, 1920),
    "waving": (3, 4, 960),
    "jumping": (4, 5, 1200),
    "failed": (5, 8, 1920),
    "waiting": (6, 6, 1440),
    "running": (7, 6, 1440),
    "review": (8, 6, 1440),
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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def crop_cell(atlas: Image.Image, row: int, column: int) -> Image.Image:
    return atlas.crop(
        (
            column * CELL_SIZE[0],
            row * CELL_SIZE[1],
            (column + 1) * CELL_SIZE[0],
            (row + 1) * CELL_SIZE[1],
        )
    )


def clear_hidden_rgb(image: Image.Image) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA")).copy()
    rgba[rgba[:, :, 3] == 0, :3] = 0
    return Image.fromarray(rgba, "RGBA")


def hidden_rgb_pixels(image: Image.Image) -> int:
    rgba = np.asarray(image.convert("RGBA"))
    return int(
        (
            (rgba[:, :, 3] == 0)
            & np.any(rgba[:, :, :3] != 0, axis=2)
        ).sum()
    )


def evenly_split(total_ms: int, frame_count: int) -> list[int]:
    base, remainder = divmod(total_ms, frame_count)
    return [
        base + (1 if index < remainder else 0)
        for index in range(frame_count)
    ]


def load_sequence(
    state: str,
    directory: Path,
    source: Image.Image,
) -> tuple[list[Image.Image], list[dict[str, int]]]:
    row, source_frame_count, _ = STATE_SPECS[state]
    paths = sorted(directory.glob("frame-*.png"))
    expected_count = source_frame_count * 2
    if len(paths) != expected_count:
        raise ValueError(
            f"{state}: expected {expected_count} frames in {directory}, "
            f"found {len(paths)}"
        )
    frames: list[Image.Image] = []
    for path in paths:
        with Image.open(path) as opened:
            frame = clear_hidden_rgb(opened)
        if frame.size != CELL_SIZE:
            raise ValueError(f"{path}: expected {CELL_SIZE}, got {frame.size}")
        frames.append(frame)

    key_diffs: list[dict[str, int]] = []
    for source_column in range(source_frame_count):
        exact = clear_hidden_rgb(crop_cell(source, row, source_column))
        generated_copy = frames[source_column * 2]
        different_pixels = int(
            np.any(
                np.asarray(exact) != np.asarray(generated_copy),
                axis=2,
            ).sum()
        )
        key_diffs.append(
            {
                "sourceColumn": source_column,
                "differentPixelsBeforeReinsertion": different_pixels,
            }
        )
        frames[source_column * 2] = exact
    return frames, key_diffs


def showcase_atlas(source: Image.Image, active: Image.Image) -> Image.Image:
    frame = source.copy()
    for column in range(6):
        frame.paste(active, (column * CELL_SIZE[0], 0))
    return frame


def preview_frame(active: Image.Image) -> Image.Image:
    background = Image.new("RGBA", CELL_SIZE, "#202020")
    background.alpha_composite(active)
    return background.convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_atlas", type=Path)
    parser.add_argument(
        "--state",
        action="append",
        required=True,
        help="STATE=FRAME_DIRECTORY; all nine states are required",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--contact-sheet", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    state_dirs: dict[str, Path] = {}
    for value in args.state:
        state, path = value.split("=", 1)
        state_dirs[state] = Path(path)
    if set(state_dirs) != set(STATE_SPECS):
        missing = sorted(set(STATE_SPECS) - set(state_dirs))
        extra = sorted(set(state_dirs) - set(STATE_SPECS))
        raise SystemExit(f"state directories mismatch; missing={missing}, extra={extra}")

    with Image.open(args.source_atlas) as opened:
        source = clear_hidden_rgb(opened)
    if source.size != ATLAS_SIZE:
        raise SystemExit(f"expected source {ATLAS_SIZE}, got {source.size}")

    sequences: dict[str, list[Image.Image]] = {}
    key_diffs: dict[str, list[dict[str, int]]] = {}
    for state, directory in state_dirs.items():
        sequences[state], key_diffs[state] = load_sequence(
            state,
            directory,
            source,
        )

    timeline_actions = [
        (state, duration)
        for state, duration in TIMELINE
        if state != "rest"
    ]
    if [state for state, _ in timeline_actions] != [
        "idle",
        "waving",
        "jumping",
        "waiting",
        "running",
        "running-right",
        "running-left",
        "failed",
        "review",
    ]:
        raise AssertionError("the showcase action order changed unexpectedly")
    for state, duration in timeline_actions:
        expected_duration = STATE_SPECS[state][2]
        if duration != expected_duration:
            raise AssertionError(
                f"{state} timeline duration is {duration}ms, "
                f"expected {expected_duration}ms"
            )
        expected_frames = STATE_SPECS[state][1] * 2
        if duration != expected_frames * ACTION_FRAME_DURATION_MS:
            raise AssertionError(
                f"{state} cadence is not {ACTION_FRAME_DURATION_MS}ms per frame"
            )

    neutral = clear_hidden_rgb(crop_cell(source, 0, 0))
    atlas_frames: list[Image.Image] = []
    preview_frames: list[Image.Image] = []
    durations: list[int] = []
    timeline_report: list[dict[str, object]] = []
    active_cells: list[Image.Image] = []
    for segment_index, (state, segment_duration) in enumerate(TIMELINE):
        cells = [neutral] if state == "rest" else sequences[state]
        cell_durations = evenly_split(segment_duration, len(cells))
        segment_start = sum(durations)
        for cell_index, (cell, duration) in enumerate(zip(cells, cell_durations)):
            atlas_frames.append(showcase_atlas(source, cell))
            preview_frames.append(preview_frame(cell))
            active_cells.append(cell)
            durations.append(duration)
            timeline_report.append(
                {
                    "frameIndex": len(atlas_frames) - 1,
                    "segmentIndex": segment_index,
                    "state": state,
                    "cellIndex": cell_index,
                    "durationMs": duration,
                    "startMs": sum(durations) - duration,
                    "endMs": sum(durations),
                }
            )
        if sum(durations) - segment_start != segment_duration:
            raise AssertionError(f"duration split failed for {state}")

    if sum(durations) != REFERENCE_DURATION_MS:
        raise AssertionError(
            f"timeline is {sum(durations)}ms, expected {REFERENCE_DURATION_MS}ms"
        )

    planned_frame_count = len(atlas_frames)
    encoded_atlas_frames: list[Image.Image] = []
    encoded_preview_frames: list[Image.Image] = []
    encoded_durations: list[int] = []
    previous_active_bytes: bytes | None = None
    for atlas_frame, preview, active, duration in zip(
        atlas_frames,
        preview_frames,
        active_cells,
        durations,
    ):
        active_bytes = active.tobytes()
        if active_bytes == previous_active_bytes:
            encoded_durations[-1] += duration
            continue
        encoded_atlas_frames.append(atlas_frame)
        encoded_preview_frames.append(preview)
        encoded_durations.append(duration)
        previous_active_bytes = active_bytes
    atlas_frames = encoded_atlas_frames
    preview_frames = encoded_preview_frames
    durations = encoded_durations

    args.output.parent.mkdir(parents=True, exist_ok=True)
    atlas_frames[0].save(
        args.output,
        format="PNG",
        save_all=True,
        append_images=atlas_frames[1:],
        duration=durations,
        loop=0,
        disposal=[0] * len(atlas_frames),
        blend=[0] * len(atlas_frames),
        default_image=False,
        optimize=True,
        compress_level=9,
    )
    args.preview.parent.mkdir(parents=True, exist_ok=True)
    preview_frames[0].save(
        args.preview,
        format="GIF",
        save_all=True,
        append_images=preview_frames[1:],
        duration=durations,
        loop=0,
        disposal=2,
        optimize=False,
    )

    columns = 8
    rows = (len(active_cells) + columns - 1) // columns
    label_height = 20
    contact = Image.new(
        "RGB",
        (columns * CELL_SIZE[0], rows * (CELL_SIZE[1] + label_height)),
        "#1d1d1d",
    )
    draw = ImageDraw.Draw(contact)
    font = ImageFont.load_default()
    for index, (cell, item) in enumerate(zip(active_cells, timeline_report)):
        x = (index % columns) * CELL_SIZE[0]
        y = (index // columns) * (CELL_SIZE[1] + label_height)
        card = Image.new("RGBA", CELL_SIZE, "#202020")
        card.alpha_composite(cell)
        contact.paste(card.convert("RGB"), (x, y + label_height))
        draw.text(
            (x + 4, y + 3),
            f'{index:03d} {item["state"]}',
            fill="white",
            font=font,
        )
    args.contact_sheet.parent.mkdir(parents=True, exist_ok=True)
    contact.save(args.contact_sheet, optimize=True)

    decoded_durations: list[int] = []
    decoded_hidden_rgb = 0
    idle_slots_synchronized = True
    non_idle_rows_exact = True
    with Image.open(args.output) as animated:
        decoded_frame_count = int(getattr(animated, "n_frames", 1))
        decoded_is_animated = bool(getattr(animated, "is_animated", False))
        for index in range(decoded_frame_count):
            animated.seek(index)
            decoded = animated.convert("RGBA")
            decoded_durations.append(int(animated.info.get("duration", 0)))
            decoded_hidden_rgb += hidden_rgb_pixels(decoded)
            first = crop_cell(decoded, 0, 0)
            idle_slots_synchronized &= all(
                np.array_equal(
                    np.asarray(first),
                    np.asarray(crop_cell(decoded, 0, column)),
                )
                for column in range(1, 6)
            )
            non_idle_rows_exact &= np.array_equal(
                np.asarray(
                    decoded.crop((0, CELL_SIZE[1], ATLAS_SIZE[0], ATLAS_SIZE[1]))
                ),
                np.asarray(
                    source.crop((0, CELL_SIZE[1], ATLAS_SIZE[0], ATLAS_SIZE[1]))
                ),
            )

    report = {
        "ok": (
            decoded_is_animated
            and decoded_frame_count == len(atlas_frames)
            and decoded_durations == durations
            and decoded_hidden_rgb == 0
            and idle_slots_synchronized
            and non_idle_rows_exact
        ),
        "sourceAtlas": str(args.source_atlas.resolve()),
        "sourceSha256": sha256(args.source_atlas),
        "output": str(args.output.resolve()),
        "outputSha256": sha256(args.output),
        "format": "APNG",
        "dimensions": list(ATLAS_SIZE),
        "frameCount": len(atlas_frames),
        "plannedFrameCount": planned_frame_count,
        "coalescedIdenticalFrames": planned_frame_count - len(atlas_frames),
        "actionFrameCount": sum(len(sequence) for sequence in sequences.values()),
        "restFrameCount": sum(1 for state, _ in TIMELINE if state == "rest"),
        "durationMs": sum(durations),
        "referenceVideoDurationMs": REFERENCE_DURATION_MS,
        "actionFrameDurationMs": ACTION_FRAME_DURATION_MS,
        "actionCadenceFps": round(1000 / ACTION_FRAME_DURATION_MS, 3),
        "actionRepeatPolicy": "each state exactly once",
        "activeActionDurationMs": sum(
            duration for state, duration in TIMELINE if state != "rest"
        ),
        "neutralRestDurationMs": sum(
            duration for state, duration in TIMELINE if state == "rest"
        ),
        "stateFrameCounts": {
            state: len(sequence)
            for state, sequence in sequences.items()
        },
        "sourceKeyValidation": key_diffs,
        "decodedIsAnimated": decoded_is_animated,
        "decodedFrameCount": decoded_frame_count,
        "decodedDurationsMatch": decoded_durations == durations,
        "decodedHiddenRgbPixels": decoded_hidden_rgb,
        "allIdleSlotsSynchronized": idle_slots_synchronized,
        "nonIdleRowsExact": non_idle_rows_exact,
        "runtimeScript": False,
        "extraJavascriptTimer": False,
        "timeline": timeline_report,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {**report, "timeline": None, "sourceKeyValidation": None},
            ensure_ascii=False,
            indent=2,
        )
    )
    if not report["ok"]:
        raise SystemExit("APNG validation failed")


if __name__ == "__main__":
    main()
