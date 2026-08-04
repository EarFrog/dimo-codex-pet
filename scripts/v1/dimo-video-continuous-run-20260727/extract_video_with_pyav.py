#!/usr/bin/env python3
"""Decode the reference video and save deterministic timeline samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--width", type=int, default=960)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.fps <= 0 or args.width <= 0:
        raise ValueError("fps and width must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    container = av.open(str(args.video))
    stream = container.streams.video[0]
    source_fps = float(stream.average_rate)
    sample_step_seconds = 1.0 / args.fps
    next_sample_seconds = 0.0
    decoded_frames = 0
    samples: list[dict[str, object]] = []

    for frame in container.decode(stream):
        decoded_frames += 1
        if frame.pts is None:
            continue
        presentation_seconds = float(frame.pts * frame.time_base)
        if presentation_seconds + 0.000_001 < next_sample_seconds:
            continue

        height = round(args.width * frame.height / frame.width)
        image = frame.to_image(width=args.width, height=height)
        filename = f"frame-{len(samples):04d}.png"
        image.save(args.output_dir / filename, optimize=True)
        samples.append(
            {
                "index": len(samples),
                "sourceFrameIndex": decoded_frames - 1,
                "presentationTimeSeconds": presentation_seconds,
                "file": filename,
            }
        )
        next_sample_seconds += sample_step_seconds

    duration_seconds = (
        float(stream.duration * stream.time_base)
        if stream.duration is not None
        else float(container.duration / av.time_base)
    )
    report = {
        "ok": True,
        "video": str(args.video.resolve()),
        "codec": stream.codec_context.name,
        "sourceFps": source_fps,
        "requestedSampleFps": args.fps,
        "durationSeconds": duration_seconds,
        "decodedFrameCount": decoded_frames,
        "savedFrameCount": len(samples),
        "sourceSize": [stream.codec_context.width, stream.codec_context.height],
        "workingSize": [
            args.width,
            round(args.width * stream.codec_context.height / stream.codec_context.width),
        ],
        "samples": samples,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({**report, "samples": None}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
