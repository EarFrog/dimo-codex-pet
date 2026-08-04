#!/usr/bin/env python3
"""Re-encode Dimo APNG updates as complete 1152x208 display rows.

The source APNG stores most frames as tight delta rectangles around the
visible pet pixels. Some clients can briefly expose those rectangles as if
they were complete frames, which looks like a cropped head. This encoder
keeps the exact decoded pixels and timing but makes every animated update
cover the complete six-slot pet display row.
"""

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
CANVAS_SIZE = (1536, 1872)
DISPLAY_ROW_SIZE = (1152, 208)
CHUNK_PAYLOAD_LIMIT = 1024 * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    checksum = binascii.crc32(kind)
    checksum = binascii.crc32(payload, checksum) & 0xFFFFFFFF
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", checksum)
    )


def rgba_scanlines(image: Image.Image) -> bytes:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    if np.any(
        (rgba[:, :, 3] == 0)
        & np.any(rgba[:, :, :3] != 0, axis=2)
    ):
        raise ValueError("hidden RGB found under fully transparent pixels")
    height, width, channels = rgba.shape
    if channels != 4:
        raise AssertionError("RGBA conversion failed")
    rows = []
    for y in range(height):
        rows.append(b"\x00")
        rows.append(rgba[y].tobytes())
    expected = height * (1 + width * 4)
    output = b"".join(rows)
    if len(output) != expected:
        raise AssertionError("scanline byte count mismatch")
    return output


def delay_fraction(duration_ms: int) -> tuple[int, int]:
    divisor = math.gcd(duration_ms, 1000)
    numerator = duration_ms // divisor
    denominator = 1000 // divisor
    if numerator > 65535 or denominator > 65535:
        raise ValueError(f"duration cannot fit APNG delay fields: {duration_ms}")
    return numerator, denominator


def frame_control(
    sequence: int,
    width: int,
    height: int,
    x: int,
    y: int,
    duration_ms: int,
) -> bytes:
    numerator, denominator = delay_fraction(duration_ms)
    return struct.pack(
        ">IIIIIHHBB",
        sequence,
        width,
        height,
        x,
        y,
        numerator,
        denominator,
        0,  # dispose_op: APNG_DISPOSE_OP_NONE
        0,  # blend_op: APNG_BLEND_OP_SOURCE
    )


def split_payload(payload: bytes) -> list[bytes]:
    return [
        payload[offset : offset + CHUNK_PAYLOAD_LIMIT]
        for offset in range(0, len(payload), CHUNK_PAYLOAD_LIMIT)
    ]


def decoded_frame_digests(path: Path) -> tuple[list[str], list[int]]:
    digests: list[str] = []
    durations: list[int] = []
    with Image.open(path) as animated:
        for index in range(animated.n_frames):
            animated.seek(index)
            rgba = animated.convert("RGBA")
            digests.append(hashlib.sha256(rgba.tobytes()).hexdigest())
            durations.append(int(animated.info.get("duration", 0)))
    return digests, durations


def read_frame_rectangles(path: Path) -> list[list[int]]:
    data = path.read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f"{path}: not a PNG")
    rectangles: list[list[int]] = []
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
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    frames: list[Image.Image] = []
    durations: list[int] = []
    with Image.open(args.source) as animated:
        if animated.size != CANVAS_SIZE:
            raise SystemExit(
                f"expected source size {CANVAS_SIZE}, got {animated.size}"
            )
        if not animated.is_animated:
            raise SystemExit("source is not animated")
        for index in range(animated.n_frames):
            animated.seek(index)
            frame = animated.convert("RGBA")
            durations.append(int(animated.info.get("duration", 0)))
            if index == 0:
                frames.append(frame.copy())
            else:
                frames.append(
                    frame.crop(
                        (
                            0,
                            0,
                            DISPLAY_ROW_SIZE[0],
                            DISPLAY_ROW_SIZE[1],
                        )
                    )
                )

    encoded = bytearray(PNG_SIGNATURE)
    encoded.extend(
        png_chunk(
            b"IHDR",
            struct.pack(
                ">IIBBBBB",
                CANVAS_SIZE[0],
                CANVAS_SIZE[1],
                8,
                6,
                0,
                0,
                0,
            ),
        )
    )
    encoded.extend(png_chunk(b"sRGB", b"\x00"))
    encoded.extend(png_chunk(b"acTL", struct.pack(">II", len(frames), 0)))

    sequence = 0
    for index, (frame, duration) in enumerate(zip(frames, durations)):
        if index == 0:
            width, height = CANVAS_SIZE
        else:
            width, height = DISPLAY_ROW_SIZE
        encoded.extend(
            png_chunk(
                b"fcTL",
                frame_control(
                    sequence,
                    width,
                    height,
                    0,
                    0,
                    duration,
                ),
            )
        )
        sequence += 1
        compressed = zlib.compress(rgba_scanlines(frame), level=9)
        if index == 0:
            for payload in split_payload(compressed):
                encoded.extend(png_chunk(b"IDAT", payload))
        else:
            for payload in split_payload(compressed):
                encoded.extend(
                    png_chunk(
                        b"fdAT",
                        struct.pack(">I", sequence) + payload,
                    )
                )
                sequence += 1

    encoded.extend(png_chunk(b"IEND", b""))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encoded)

    source_digests, source_durations = decoded_frame_digests(args.source)
    output_digests, output_durations = decoded_frame_digests(args.output)
    rectangles = read_frame_rectangles(args.output)
    expected_rectangles = [
        [CANVAS_SIZE[0], CANVAS_SIZE[1], 0, 0],
        *[
            [DISPLAY_ROW_SIZE[0], DISPLAY_ROW_SIZE[1], 0, 0]
            for _ in range(len(frames) - 1)
        ],
    ]
    report = {
        "ok": (
            output_digests == source_digests
            and output_durations == source_durations
            and rectangles == expected_rectangles
        ),
        "source": str(args.source.resolve()),
        "sourceSha256": sha256(args.source),
        "output": str(args.output.resolve()),
        "outputSha256": sha256(args.output),
        "sourceBytes": args.source.stat().st_size,
        "outputBytes": args.output.stat().st_size,
        "decodedPixelsExact": output_digests == source_digests,
        "decodedDurationsExact": output_durations == source_durations,
        "frameCount": len(frames),
        "durationMs": sum(output_durations),
        "firstFrameRectangle": rectangles[0],
        "subsequentFrameRectangle": rectangles[1],
        "allSubsequentFramesUseCompleteDisplayRow": all(
            rectangle
            == [DISPLAY_ROW_SIZE[0], DISPLAY_ROW_SIZE[1], 0, 0]
            for rectangle in rectangles[1:]
        ),
        "runtimeScript": False,
        "extraJavascriptTimer": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise SystemExit("full-row APNG verification failed")


if __name__ == "__main__":
    main()
