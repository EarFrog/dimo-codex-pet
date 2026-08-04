#!/usr/bin/env python3
"""Remove the periodic velocity cusp at every fourth high-frame cell.

Each exact key is replaced by the RIFE midpoint of its immediate stabilized
neighbors.  This is a temporal reconstruction, not a spatial warp: color and
alpha are interpolated independently, and every non-knot frame stays pixel
exact.  The loop endpoint is treated cyclically.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "dimo-jitter-stabilization-run-20260803" / "frames" / "stabilized"
OUTPUT = ROOT / "frames" / "knot-smoothed"
WORK = ROOT / "work" / "rife-knot-smoothing"
QA = ROOT / "qa"
RIFE_HOME = Path(
    os.environ.get(
        "RIFE_HOME",
        str(ROOT.parent / "vendor" / "rife-ncnn-vulkan"),
    )
)
RIFE = RIFE_HOME / "rife-ncnn-vulkan"
MODEL = RIFE_HOME / "rife-v4.6"
STATES = (
    "idle",
    "running-right",
    "running-left",
    "running",
    "jumping",
    "waving",
    "review",
    "waiting",
    "failed",
)
SAFE_MARGIN = 4


def clear_hidden_rgb(image: Image.Image) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA")).copy()
    rgba[rgba[:, :, 3] == 0, :3] = 0
    return Image.fromarray(rgba, "RGBA")


def extend_edge_rgb(rgba: np.ndarray) -> np.ndarray:
    visible = rgba[:, :, 3] > 8
    result = rgba[:, :, :3].copy()
    assigned = visible.copy()
    queue: deque[tuple[int, int]] = deque(
        (int(y), int(x)) for y, x in zip(*np.nonzero(visible))
    )
    while queue:
        y, x = queue.popleft()
        for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= yy < rgba.shape[0] and 0 <= xx < rgba.shape[1] and not assigned[yy, xx]:
                assigned[yy, xx] = True
                result[yy, xx] = result[y, x]
                queue.append((yy, xx))
    return result


def largest_component(mask: np.ndarray) -> np.ndarray:
    seen = np.zeros_like(mask, dtype=bool)
    best: list[tuple[int, int]] = []
    height, width = mask.shape
    for y0, x0 in np.argwhere(mask):
        if seen[y0, x0]:
            continue
        stack = [(int(y0), int(x0))]
        seen[y0, x0] = True
        current: list[tuple[int, int]] = []
        while stack:
            y, x = stack.pop()
            current.append((y, x))
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= yy < height and 0 <= xx < width and mask[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
        if len(current) > len(best):
            best = current
    keep = np.zeros_like(mask, dtype=bool)
    for y, x in best:
        keep[y, x] = True
    return keep


def bbox(image: Image.Image) -> tuple[int, int, int, int]:
    alpha = np.asarray(image.getchannel("A"))
    ys, xs = np.where(alpha > 8)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def combine(color_path: Path, alpha_path: Path) -> Image.Image:
    color = np.asarray(Image.open(color_path).convert("RGB"), dtype=np.uint8)
    alpha_rgb = np.asarray(Image.open(alpha_path).convert("RGB"), dtype=np.float32)
    alpha = np.rint(alpha_rgb.mean(axis=2)).astype(np.uint8)
    rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
    rgba[:, :, 3] = alpha
    rgba[alpha > 2, :3] = color[alpha > 2]
    keep = largest_component(alpha > 8)
    rgba[~keep, 3] = 0
    rgba[rgba[:, :, 3] == 0, :3] = 0
    return Image.fromarray(rgba, "RGBA")


def safe_fit(image: Image.Image) -> tuple[Image.Image, dict[str, object]]:
    """Fit a midpoint without cropping when RIFE grows an edge by one pixel."""
    left, top, right, bottom = bbox(image)
    visible = image.crop((left, top, right, bottom))
    maximum_width = image.width - 2 * SAFE_MARGIN
    maximum_height = image.height - 2 * SAFE_MARGIN
    scale = min(1.0, maximum_width / visible.width, maximum_height / visible.height)
    if scale < 1.0:
        visible = visible.resize(
            (max(1, round(visible.width * scale)), max(1, round(visible.height * scale))),
            Image.Resampling.LANCZOS,
        )
    center_x = (left + right) / 2
    center_y = (top + bottom) / 2
    x = min(max(round(center_x - visible.width / 2), SAFE_MARGIN), image.width - SAFE_MARGIN - visible.width)
    y = min(max(round(center_y - visible.height / 2), SAFE_MARGIN), image.height - SAFE_MARGIN - visible.height)
    fitted = Image.new("RGBA", image.size, (0, 0, 0, 0))
    fitted.alpha_composite(visible, (x, y))
    fitted = clear_hidden_rgb(fitted)
    left, top, right, bottom = bbox(fitted)
    margins = {
        "left": left,
        "top": top,
        "right": fitted.width - right,
        "bottom": fitted.height - bottom,
    }
    if min(margins.values()) < SAFE_MARGIN:
        raise ValueError(f"unsafe interpolated margin: {margins}")
    return fitted, {"scale": scale, "placement": [x, y], "margins": margins}


def prepare_inputs(state: str, paths: list[Path], knots: list[int]) -> tuple[Path, Path]:
    color_dir = WORK / state / "input-color"
    alpha_dir = WORK / state / "input-alpha"
    color_dir.mkdir(parents=True, exist_ok=True)
    alpha_dir.mkdir(parents=True, exist_ok=True)
    for path in list(color_dir.glob("*.png")) + list(alpha_dir.glob("*.png")):
        path.unlink()
    sequence_index = 0
    for knot in knots:
        for source_index in ((knot - 1) % len(paths), (knot + 1) % len(paths)):
            rgba = np.asarray(clear_hidden_rgb(Image.open(paths[source_index])), dtype=np.uint8)
            name = f"{sequence_index:08d}.png"
            Image.fromarray(extend_edge_rgb(rgba), "RGB").save(color_dir / name, optimize=True)
            alpha = rgba[:, :, 3]
            Image.fromarray(np.repeat(alpha[:, :, None], 3, axis=2), "RGB").save(
                alpha_dir / name,
                optimize=True,
            )
            sequence_index += 1
    return color_dir, alpha_dir


def run_rife(input_dir: Path, output_dir: Path, target_count: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in output_dir.glob("*.png"):
        path.unlink()
    subprocess.run(
        [
            str(RIFE),
            "-i", str(input_dir),
            "-o", str(output_dir),
            "-n", str(target_count),
            "-m", str(MODEL),
            "-j", "1:2:1",
        ],
        cwd=RIFE_HOME,
        check=True,
    )


def process_state(state: str) -> dict:
    paths = sorted((SOURCE / state).glob("frame-*.png"))
    if not paths or len(paths) % 4:
        raise ValueError(f"{state}: invalid stabilized frame count {len(paths)}")
    knots = list(range(0, len(paths), 4))
    destination = OUTPUT / state
    destination.mkdir(parents=True, exist_ok=True)
    for path in destination.glob("*.png"):
        path.unlink()
    for path in paths:
        shutil.copy2(path, destination / path.name)

    color_input, alpha_input = prepare_inputs(state, paths, knots)
    raw_color = WORK / state / "raw-color"
    raw_alpha = WORK / state / "raw-alpha"
    # With 2K alternating inputs, 4K-1 outputs contain desired pair midpoints
    # at one-based file indices 2, 6, 10, ... .
    target_count = 4 * len(knots) - 1
    run_rife(color_input, raw_color, target_count)
    run_rife(alpha_input, raw_alpha, target_count)

    replacements = []
    for pair_index, knot in enumerate(knots):
        raw_index = 4 * pair_index + 2
        color_path = raw_color / f"{raw_index:08d}.png"
        alpha_path = raw_alpha / f"{raw_index:08d}.png"
        smoothed = clear_hidden_rgb(combine(color_path, alpha_path))
        smoothed, fit = safe_fit(smoothed)
        output_path = destination / paths[knot].name
        smoothed.save(output_path, optimize=True)
        replacements.append({
            "frame": knot,
            "neighbors": [(knot - 1) % len(paths), (knot + 1) % len(paths)],
            "safeFit": fit,
        })
    return {
        "frameCount": len(paths),
        "smoothedKnots": len(knots),
        "unchangedFrames": len(paths) - len(knots),
        "replacements": replacements,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", choices=STATES, action="append")
    args = parser.parse_args()
    if not RIFE.exists() or not MODEL.exists():
        raise SystemExit(f"RIFE runtime is missing from {RIFE_HOME}")
    states = tuple(args.state) if args.state else STATES
    report = {
        "ok": True,
        "source": str(SOURCE),
        "output": str(OUTPUT),
        "method": "RIFE v4.6 midpoint of immediate stabilized neighbors, separate RGB/alpha",
        "states": {},
    }
    for state in states:
        report["states"][state] = process_state(state)
    QA.mkdir(parents=True, exist_ok=True)
    report_path = QA / "keyframe-knot-smoothing-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "states": {
            state: {
                "frames": result["frameCount"],
                "smoothedKnots": result["smoothedKnots"],
                "unchangedFrames": result["unchangedFrames"],
            }
            for state, result in report["states"].items()
        },
        "report": str(report_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
