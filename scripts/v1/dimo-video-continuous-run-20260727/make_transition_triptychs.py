#!/usr/bin/env python3
"""Create 3-panel transition guides: source A, blank midpoint, source B."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image

CELL_SIZE = (192, 208)
ATLAS_SIZE = (1536, 1872)
CANVAS_SIZE = (1536, 1024)
CHROMA = (255, 0, 255, 255)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--state", choices=STATE_ROWS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()

    row, frame_count = STATE_ROWS[args.state]
    with Image.open(args.atlas) as opened:
        atlas = opened.convert("RGBA")
    if atlas.size != ATLAS_SIZE:
        raise SystemExit(f"expected atlas {ATLAS_SIZE}, got {atlas.size}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    source_frames = [crop_cell(atlas, row, column) for column in range(frame_count)]
    batch_count = math.ceil(frame_count / 4)
    reports: list[dict[str, object]] = []

    for batch_index in range(batch_count):
        transition_start = batch_index * 4
        transition_end = min(frame_count, transition_start + 4)
        transition_indices = list(range(transition_start, transition_end))
        canvas = Image.new("RGBA", CANVAS_SIZE, CHROMA)
        placements: list[dict[str, object]] = []
        for local_row, transition_index in enumerate(transition_indices):
            next_index = (transition_index + 1) % frame_count
            panel_height = CANVAS_SIZE[1] // 4
            panel_width = CANVAS_SIZE[0] // 3
            scale = min(
                (panel_width - 64) / CELL_SIZE[0],
                (panel_height - 24) / CELL_SIZE[1],
                1.1,
            )
            sprite_size = (
                round(CELL_SIZE[0] * scale),
                round(CELL_SIZE[1] * scale),
            )
            for panel_column, source_index, kind in (
                (0, transition_index, "source-a"),
                (1, None, "midpoint"),
                (2, next_index, "source-b"),
            ):
                panel_box = (
                    panel_column * panel_width,
                    local_row * panel_height,
                    (panel_column + 1) * panel_width,
                    (local_row + 1) * panel_height,
                )
                if source_index is not None:
                    resized = source_frames[source_index].resize(
                        sprite_size,
                        Image.Resampling.LANCZOS,
                    )
                    x = panel_box[0] + (panel_width - sprite_size[0]) // 2
                    y = panel_box[1] + (panel_height - sprite_size[1]) // 2
                    canvas.alpha_composite(resized, (x, y))
                placements.append(
                    {
                        "transitionIndex": transition_index,
                        "nextSourceIndex": next_index,
                        "kind": kind,
                        "panelColumn": panel_column,
                        "panelRow": local_row,
                        "panelBox": list(panel_box),
                    }
                )

        target_path = args.output_dir / (
            f"{args.state}-triptych-{batch_index + 1:02d}.png"
        )
        report_path = args.report_dir / (
            f"{args.state}-triptych-{batch_index + 1:02d}.json"
        )
        canvas.convert("RGB").save(target_path, quality=100)
        report = {
            "ok": True,
            "state": args.state,
            "sourceAtlas": str(args.atlas.resolve()),
            "sourceRow": row,
            "sourceFrameCount": frame_count,
            "batchIndex": batch_index,
            "batchCount": batch_count,
            "transitionIndices": transition_indices,
            "canvasSize": list(CANVAS_SIZE),
            "layout": "3 columns x 4 rows; A, generated midpoint, B",
            "chromaKey": "#FF00FF",
            "placements": placements,
        }
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        reports.append(
            {
                "target": str(target_path.resolve()),
                "report": str(report_path.resolve()),
                "transitions": transition_indices,
            }
        )

    index_path = args.report_dir / f"{args.state}-triptychs-index.json"
    index_path.write_text(
        json.dumps(
            {
                "ok": True,
                "state": args.state,
                "frameCount": frame_count,
                "batchCount": batch_count,
                "batches": reports,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(index_path)


if __name__ == "__main__":
    main()
