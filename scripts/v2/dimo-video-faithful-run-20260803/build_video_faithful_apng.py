#!/usr/bin/env python3
"""Build a 745-frame, source-video-faithful DiMo v2 pet APNG."""

from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import math
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
ATLAS_SIZE = (1536, 1872)
CELL_SIZE = (192, 208)
DISPLAY_ROW_SIZE = (1152, 208)
FRAME_COUNT = 745
DURATION_MS = 24834
CHUNK_PAYLOAD_LIMIT = 1024 * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clear_hidden_rgb(image: Image.Image) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA")).copy()
    rgba[rgba[:, :, 3] == 0, :3] = 0
    return Image.fromarray(rgba, "RGBA")


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    checksum = binascii.crc32(kind)
    checksum = binascii.crc32(payload, checksum) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)


def rgba_scanlines(image: Image.Image) -> bytes:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    hidden = (rgba[:, :, 3] == 0) & np.any(rgba[:, :, :3] != 0, axis=2)
    if np.any(hidden):
        raise ValueError("hidden RGB found")
    rows = []
    for row in rgba:
        rows.append(b"\x00")
        rows.append(row.tobytes())
    return b"".join(rows)


def delay_fraction(duration_ms: int) -> tuple[int, int]:
    divisor = math.gcd(duration_ms, 1000)
    return duration_ms // divisor, 1000 // divisor


def frame_control(
    sequence: int,
    width: int,
    height: int,
    duration_ms: int,
) -> bytes:
    numerator, denominator = delay_fraction(duration_ms)
    return struct.pack(
        ">IIIIIHHBB",
        sequence,
        width,
        height,
        0,
        0,
        numerator,
        denominator,
        0,
        0,
    )


def split_payload(payload: bytes) -> list[bytes]:
    return [
        payload[offset : offset + CHUNK_PAYLOAD_LIMIT]
        for offset in range(0, len(payload), CHUNK_PAYLOAD_LIMIT)
    ]


def durations() -> list[int]:
    values = [33 if index % 3 != 2 else 34 for index in range(FRAME_COUNT)]
    values[-1] += DURATION_MS - sum(values)
    if sum(values) != DURATION_MS:
        raise AssertionError("duration construction failed")
    return values


def display_row(cell: Image.Image) -> Image.Image:
    row = Image.new("RGBA", DISPLAY_ROW_SIZE, (0, 0, 0, 0))
    for column in range(6):
        row.alpha_composite(cell, (column * CELL_SIZE[0], 0))
    return clear_hidden_rgb(row)


def read_rectangles(path: Path) -> list[list[int]]:
    data = path.read_bytes()
    rectangles = []
    offset = len(PNG_SIGNATURE)
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        kind = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + length]
        offset += 12 + length
        if kind == b"fcTL":
            _, width, height, x, y = struct.unpack(">IIIII", payload[:20])
            rectangles.append([width, height, x, y])
    return rectangles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_atlas", type=Path)
    parser.add_argument("--cells-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    cell_paths = sorted(args.cells_dir.glob("frame-*.png"))
    if len(cell_paths) != FRAME_COUNT:
        raise ValueError(f"expected {FRAME_COUNT} cells, found {len(cell_paths)}")
    with Image.open(args.base_atlas) as opened:
        opened.seek(0)
        base = clear_hidden_rgb(opened)
    if base.size != ATLAS_SIZE:
        raise ValueError(f"wrong atlas size: {base.size}")
    frame_durations = durations()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sequence = 0
    with args.output.open("wb") as output:
        output.write(PNG_SIGNATURE)
        output.write(
            png_chunk(
                b"IHDR",
                struct.pack(">IIBBBBB", ATLAS_SIZE[0], ATLAS_SIZE[1], 8, 6, 0, 0, 0),
            )
        )
        output.write(png_chunk(b"sRGB", b"\x00"))
        output.write(png_chunk(b"acTL", struct.pack(">II", FRAME_COUNT, 0)))

        for index, (cell_path, duration) in enumerate(zip(cell_paths, frame_durations)):
            with Image.open(cell_path) as opened:
                cell = clear_hidden_rgb(opened)
            if cell.size != CELL_SIZE:
                raise ValueError(f"{cell_path}: wrong cell size {cell.size}")
            row = display_row(cell)
            if index == 0:
                frame = base.copy()
                frame.paste(row, (0, 0))
                width, height = ATLAS_SIZE
            else:
                frame = row
                width, height = DISPLAY_ROW_SIZE
            output.write(
                png_chunk(b"fcTL", frame_control(sequence, width, height, duration))
            )
            sequence += 1
            compressed = zlib.compress(rgba_scanlines(frame), level=9)
            if index == 0:
                for payload in split_payload(compressed):
                    output.write(png_chunk(b"IDAT", payload))
            else:
                for payload in split_payload(compressed):
                    output.write(png_chunk(b"fdAT", struct.pack(">I", sequence) + payload))
                    sequence += 1
        output.write(png_chunk(b"IEND", b""))

    decoded_durations = []
    decoded_hidden = 0
    idle_slots_synchronized = True
    non_idle_rows_exact = True
    cells_exact = True
    base_lower = np.asarray(base.crop((0, CELL_SIZE[1], ATLAS_SIZE[0], ATLAS_SIZE[1])))
    with Image.open(args.output) as animated:
        decoded_frames = animated.n_frames
        for index, cell_path in enumerate(cell_paths):
            animated.seek(index)
            decoded = animated.convert("RGBA")
            decoded_durations.append(int(animated.info.get("duration", 0)))
            pixels = np.asarray(decoded)
            decoded_hidden += int(
                np.count_nonzero(
                    (pixels[:, :, 3] == 0) & np.any(pixels[:, :, :3] != 0, axis=2)
                )
            )
            first = decoded.crop((0, 0, CELL_SIZE[0], CELL_SIZE[1]))
            with Image.open(cell_path) as opened:
                expected_cell = clear_hidden_rgb(opened)
            cells_exact &= np.array_equal(np.asarray(first), np.asarray(expected_cell))
            idle_slots_synchronized &= all(
                np.array_equal(
                    np.asarray(first),
                    np.asarray(
                        decoded.crop(
                            (
                                column * CELL_SIZE[0],
                                0,
                                (column + 1) * CELL_SIZE[0],
                                CELL_SIZE[1],
                            )
                        )
                    ),
                )
                for column in range(1, 6)
            )
            non_idle_rows_exact &= np.array_equal(
                np.asarray(decoded.crop((0, CELL_SIZE[1], ATLAS_SIZE[0], ATLAS_SIZE[1]))),
                base_lower,
            )

    rectangles = read_rectangles(args.output)
    rectangles_exact = rectangles == [
        [ATLAS_SIZE[0], ATLAS_SIZE[1], 0, 0],
        *[[DISPLAY_ROW_SIZE[0], DISPLAY_ROW_SIZE[1], 0, 0] for _ in range(FRAME_COUNT - 1)],
    ]
    report = {
        "ok": (
            decoded_frames == FRAME_COUNT
            and decoded_durations == frame_durations
            and sum(decoded_durations) == DURATION_MS
            and decoded_hidden == 0
            and idle_slots_synchronized
            and non_idle_rows_exact
            and cells_exact
            and rectangles_exact
        ),
        "output": str(args.output.resolve()),
        "outputSha256": sha256(args.output),
        "outputBytes": args.output.stat().st_size,
        "dimensions": list(ATLAS_SIZE),
        "frameCount": decoded_frames,
        "fps": 30,
        "durationMs": sum(decoded_durations),
        "durationCounts": {
            str(value): decoded_durations.count(value) for value in sorted(set(decoded_durations))
        },
        "decodedHiddenRgbPixels": decoded_hidden,
        "allIdleSlotsSynchronized": idle_slots_synchronized,
        "nonIdleRowsExact": non_idle_rows_exact,
        "decodedCellsExact": cells_exact,
        "firstFrameRectangle": rectangles[0],
        "subsequentFrameRectangle": rectangles[1],
        "allSubsequentFramesUseCompleteDisplayRow": rectangles_exact,
        "runtimeScript": False,
        "extraJavascriptTimer": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise SystemExit("APNG validation failed")


if __name__ == "__main__":
    main()
