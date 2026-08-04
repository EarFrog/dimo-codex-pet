#!/usr/bin/env python3
"""Interpolate a loop of transparent cells with FFmpeg motion compensation."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image


CELL_SIZE = (192, 208)
FACTOR = 3
TIME_BASE = Fraction(1, 25)
CHROMA = np.array([255, 0, 255], dtype=np.uint8)


def composite_magenta(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        rgba = np.asarray(opened.convert("RGBA"), dtype=np.uint8)
    if (rgba.shape[1], rgba.shape[0]) != CELL_SIZE:
        raise ValueError(f"{path}: expected {CELL_SIZE}, got {(rgba.shape[1], rgba.shape[0])}")
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3].astype(np.float32)
    return np.rint(rgb * alpha + CHROMA.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)


def drain(graph: av.filter.Graph, outputs: dict[int, np.ndarray]) -> None:
    while True:
        try:
            frame = graph.pull()
        except (av.error.BlockingIOError, av.error.EOFError):
            return
        if frame.pts is None:
            continue
        pts = int(frame.pts * frame.time_base / TIME_BASE)
        if 0 <= pts:
            outputs[pts] = frame.to_ndarray(format="rgb24")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()

    input_paths = sorted(args.input_dir.glob("frame-*.png"))
    if len(input_paths) < 2:
        raise SystemExit(f"need at least two frames in {args.input_dir}")
    rgb_frames = [composite_magenta(path) for path in input_paths]

    graph = av.filter.Graph()
    source = graph.add_buffer(
        width=CELL_SIZE[0],
        height=CELL_SIZE[1],
        format="rgb24",
        time_base=TIME_BASE,
    )
    interpolation = graph.add(
        "minterpolate",
        args="fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:me=umh:vsbmc=1:scd=none",
    )
    sink = graph.add("buffersink")
    source.link_to(interpolation)
    interpolation.link_to(sink)
    graph.configure()

    outputs: dict[int, np.ndarray] = {}
    # Three looped look-ahead keys let minterpolate flush the final transition.
    sequence = rgb_frames + rgb_frames[:3]
    for index, array in enumerate(sequence):
        frame = av.VideoFrame.from_ndarray(array, format="rgb24")
        frame.pts = index * FACTOR
        frame.time_base = TIME_BASE
        graph.push(frame)
        drain(graph, outputs)
    graph.push(None)
    drain(graph, outputs)

    expected = len(input_paths) * FACTOR
    missing = [index for index in range(expected) if index not in outputs]
    if missing:
        raise AssertionError(f"missing output PTS: {missing}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(expected):
        Image.fromarray(outputs[index], "RGB").save(
            args.output_dir / f"frame-{index:03d}-magenta.png",
            optimize=True,
        )
    report = {
        "ok": True,
        "method": "FFmpeg minterpolate motion-compensated interpolation",
        "settings": {
            "fps": 25,
            "miMode": "mci",
            "mcMode": "aobmc",
            "meMode": "bidir",
            "motionEstimation": "umh",
            "variableSizeBlockMotionCompensation": True,
            "sceneChangeDetection": "none",
        },
        "inputFrameCount": len(input_paths),
        "outputFrameCount": expected,
        "frameDurationMilliseconds": 40,
        "loopClosureInterpolated": True,
        "outputDirectory": str(args.output_dir),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
