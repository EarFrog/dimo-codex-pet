#!/usr/bin/env python3
"""Build the 30 FPS cadence-corrected, knot-smoothed DiMo showcase APNG."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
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
    clear_hidden_rgb,
    crop_cell,
    hidden_rgb_pixels,
    preview_frame,
    showcase_atlas,
)


STATE_FRAME_COUNTS = {
    "idle": 48,
    "running-right": 64,
    "running-left": 64,
    "waving": 32,
    "jumping": 40,
    "failed": 64,
    "waiting": 48,
    "running": 48,
    "review": 48,
}

# Actions retain all 456 frames but follow the reference video's 30 FPS
# cadence.  The rests are proportionally shortened so the complete loop is
# still exactly 24.834 seconds.
TIMELINE = (
    ("rest", 1987),
    ("idle", None),
    ("waving", None),
    ("rest", 1900),
    ("jumping", None),
    ("waiting", None),
    ("rest", 1900),
    ("running", None),
    ("running-right", None),
    ("running-left", None),
    ("rest", 1899),
    ("failed", None),
    ("review", None),
    ("rest", 1948),
)
ACTION_DURATION_PATTERN = (33, 33, 34)
SAFE_MARGIN = 4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bbox(image: Image.Image) -> tuple[int, int, int, int]:
    alpha = np.asarray(image.getchannel("A"))
    ys, xs = np.where(alpha > 8)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def load_sequences(root: Path) -> tuple[dict[str, list[Image.Image]], dict[str, dict]]:
    sequences = {}
    validation = {}
    for state, expected in STATE_FRAME_COUNTS.items():
        paths = sorted((root / state).glob("frame-*.png"))
        if len(paths) != expected:
            raise ValueError(f"{state}: expected {expected} frames, found {len(paths)}")
        frames = []
        minimum_margin = 999
        hidden = 0
        for path in paths:
            with Image.open(path) as opened:
                frame = clear_hidden_rgb(opened)
            if frame.size != CELL_SIZE:
                raise ValueError(f"{path}: expected {CELL_SIZE}, got {frame.size}")
            left, top, right, bottom = bbox(frame)
            margin = min(left, top, CELL_SIZE[0] - right, CELL_SIZE[1] - bottom)
            minimum_margin = min(minimum_margin, margin)
            hidden += hidden_rgb_pixels(frame)
            frames.append(frame)
        if minimum_margin < SAFE_MARGIN or hidden:
            raise AssertionError(f"{state}: margin={minimum_margin}, hiddenRgb={hidden}")
        sequences[state] = frames
        validation[state] = {
            "frameCount": len(frames),
            "minimumMargin": minimum_margin,
            "hiddenRgbPixels": hidden,
        }
    return sequences, validation


def display_refresh_counts(timeline: list[dict], refresh_hz: float = 60.0) -> dict:
    """Count idealized 60 Hz refreshes falling inside each action frame."""
    refresh_ms = 1000.0 / refresh_hz
    output = []
    for item in timeline:
        if item["state"] == "rest":
            continue
        start = float(item["startMs"])
        end = float(item["endMs"])
        first = math.ceil((start - 1e-9) / refresh_ms)
        last = math.ceil((end - 1e-9) / refresh_ms)
        output.append(max(0, last - first))
    return {
        "refreshRateHz": refresh_hz,
        "counts": dict(sorted(Counter(output).items())),
        "minimum": min(output),
        "maximum": max(output),
        "singleRefreshFrames": output.count(1),
        "tripleRefreshFrames": output.count(3),
    }


def make_contact_sheet(active_cells: list[Image.Image], timeline: list[dict], output: Path) -> None:
    sampled = [
        (index, cell, item)
        for index, (cell, item) in enumerate(zip(active_cells, timeline))
        if item["state"] == "rest" or int(item["cellIndex"]) % 4 == 0
    ]
    columns = 8
    rows = math.ceil(len(sampled) / columns)
    label_height = 20
    sheet = Image.new("RGB", (columns * CELL_SIZE[0], rows * (CELL_SIZE[1] + label_height)), "#1d1d1d")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for position, (index, cell, item) in enumerate(sampled):
        x = (position % columns) * CELL_SIZE[0]
        y = (position // columns) * (CELL_SIZE[1] + label_height)
        card = Image.new("RGBA", CELL_SIZE, "#202020")
        card.alpha_composite(cell)
        sheet.paste(card.convert("RGB"), (x, y + label_height))
        draw.text((x + 4, y + 3), f'{index:03d} {item["state"]}', fill="white", font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, optimize=True)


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
        raise ValueError(f"expected source atlas {ATLAS_SIZE}, got {source.size}")
    sequences, sequence_validation = load_sequences(args.frames_root)
    neutral = clear_hidden_rgb(crop_cell(source, 0, 0))

    atlas_frames = []
    preview_frames = []
    active_cells = []
    durations = []
    timeline = []
    action_counter = 0
    for segment_index, (state, rest_duration) in enumerate(TIMELINE):
        cells = [neutral] if state == "rest" else sequences[state]
        for cell_index, cell in enumerate(cells):
            duration = int(rest_duration) if state == "rest" else ACTION_DURATION_PATTERN[action_counter % 3]
            if state != "rest":
                action_counter += 1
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
    if action_counter != 456:
        raise AssertionError(f"expected 456 action frames, got {action_counter}")
    if sum(durations) != REFERENCE_DURATION_MS:
        raise AssertionError(f"duration {sum(durations)} != {REFERENCE_DURATION_MS}")

    encoded_atlas = []
    encoded_preview = []
    encoded_durations = []
    previous = None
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
    make_contact_sheet(active_cells, timeline, args.contact_sheet)

    decoded_durations = []
    decoded_hidden = 0
    idle_slots_synchronized = True
    non_idle_rows_exact = True
    with Image.open(args.output) as animated:
        decoded_frames = int(animated.n_frames)
        for index in range(decoded_frames):
            animated.seek(index)
            decoded = animated.convert("RGBA")
            decoded_durations.append(int(animated.info.get("duration", 0)))
            decoded_hidden += hidden_rgb_pixels(decoded)
            first = crop_cell(decoded, 0, 0)
            idle_slots_synchronized &= all(
                np.array_equal(np.asarray(first), np.asarray(crop_cell(decoded, 0, column)))
                for column in range(1, 6)
            )
            non_idle_rows_exact &= np.array_equal(
                np.asarray(decoded.crop((0, CELL_SIZE[1], ATLAS_SIZE[0], ATLAS_SIZE[1]))),
                np.asarray(source.crop((0, CELL_SIZE[1], ATLAS_SIZE[0], ATLAS_SIZE[1]))),
            )

    display = display_refresh_counts(timeline)
    report = {
        "ok": (
            decoded_frames == len(encoded_atlas)
            and decoded_durations == encoded_durations
            and sum(decoded_durations) == REFERENCE_DURATION_MS
            and decoded_hidden == 0
            and idle_slots_synchronized
            and non_idle_rows_exact
        ),
        "sourceAtlas": str(args.source_atlas.resolve()),
        "framesRoot": str(args.frames_root.resolve()),
        "output": str(args.output.resolve()),
        "outputSha256": sha256(args.output),
        "dimensions": list(ATLAS_SIZE),
        "plannedFrameCount": len(atlas_frames),
        "encodedFrameCount": decoded_frames,
        "coalescedIdenticalFrames": len(atlas_frames) - decoded_frames,
        "actionFrameCount": action_counter,
        "actionFrameDurations": dict(sorted(Counter(
            item["durationMs"] for item in timeline if item["state"] != "rest"
        ).items())),
        "actionCadenceFps": 30.0,
        "durationMs": sum(decoded_durations),
        "referenceVideoDurationMs": REFERENCE_DURATION_MS,
        "restDurationMs": sum(item[1] for item in TIMELINE if item[0] == "rest"),
        "decodedHiddenRgbPixels": decoded_hidden,
        "allIdleSlotsSynchronized": idle_slots_synchronized,
        "nonIdleRowsExact": non_idle_rows_exact,
        "sequenceValidation": sequence_validation,
        "idealizedDisplayCadence": display,
        "timeline": timeline,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "timeline"}, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise SystemExit("APNG validation failed")


if __name__ == "__main__":
    main()
