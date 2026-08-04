#!/usr/bin/env python3
"""Audit every RIFE-interpolated Dimo cell and build visual QA artifacts."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
KEYFRAMES = ROOT / "frames" / "repaired-keyframes"
FRAMES = ROOT / "frames" / "rife-interpolated"
QA = ROOT / "qa"
CELL_SIZE = (192, 208)
FACTOR = 4
ALPHA_THRESHOLD = 8
SAFE_MARGIN = 4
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
TARGETED_STEP_LIMITS = {
    ("waiting", 24, 25): 10.0,
    ("waiting", 32, 33): 10.0,
    ("review", 28, 29): 8.0,
    ("review", 29, 30): 8.0,
    ("review", 30, 31): 8.0,
    ("review", 31, 32): 8.0,
}

sys.path.insert(0, str(ROOT.parent / "dimo-video-continuous-run-20260727"))
from extract_triptych_midpoints import bbox  # noqa: E402

sys.path.insert(0, str(ROOT.parent / "dimo-complete-frame-repair-run-20260728"))
from build_repaired_frames import enclosed_hole_components  # noqa: E402


def sha256_pixels(image: Image.Image) -> str:
    return hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()


def component_sizes(mask: np.ndarray) -> list[int]:
    height, width = mask.shape
    seen = np.zeros(mask.shape, dtype=bool)
    sizes: list[int] = []
    for start_y, start_x in zip(*np.nonzero(mask)):
        if seen[start_y, start_x]:
            continue
        queue: deque[tuple[int, int]] = deque([(int(start_y), int(start_x))])
        seen[start_y, start_x] = True
        size = 0
        while queue:
            y, x = queue.popleft()
            size += 1
            for next_y, next_x in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and mask[next_y, next_x]
                    and not seen[next_y, next_x]
                ):
                    seen[next_y, next_x] = True
                    queue.append((next_y, next_x))
        sizes.append(size)
    return sorted(sizes, reverse=True)


def checkerboard(size: tuple[int, int], tile: int = 12) -> Image.Image:
    image = Image.new("RGBA", size, "#303030")
    draw = ImageDraw.Draw(image)
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            if (x // tile + y // tile) % 2:
                draw.rectangle((x, y, x + tile - 1, y + tile - 1), fill="#464646")
    return image


def make_sheet_and_preview(state: str, frames: list[Image.Image]) -> None:
    columns = 6
    label_height = 20
    rows = (len(frames) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * CELL_SIZE[0], rows * (CELL_SIZE[1] + label_height)), "#151515")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=12)
    preview: list[Image.Image] = []
    for index, frame in enumerate(frames):
        card = checkerboard(CELL_SIZE)
        card.alpha_composite(frame)
        x = (index % columns) * CELL_SIZE[0]
        y = (index // columns) * (CELL_SIZE[1] + label_height)
        draw.text(
            (x + 5, y + 3),
            f"{index:03d} {'key' if index % FACTOR == 0 else 'RIFE'}",
            fill="white",
            font=font,
        )
        sheet.paste(card.convert("RGB"), (x, y + label_height))
        preview.append(card.convert("RGB"))
    sheets = QA / "rife-state-sheets"
    previews = QA / "rife-previews"
    sheets.mkdir(parents=True, exist_ok=True)
    previews.mkdir(parents=True, exist_ok=True)
    sheet.save(sheets / f"{state}.png", optimize=True)
    preview[0].save(
        previews / f"{state}.gif",
        save_all=True,
        append_images=preview[1:],
        duration=30,
        loop=0,
        disposal=2,
        optimize=False,
    )


def main() -> None:
    report: dict[str, object] = {
        "factor": FACTOR,
        "frameDurationMilliseconds": 30,
        "actionFramesPerSecond": 1000 / 30,
        "states": {},
        "sourceKeyExactness": [],
        "targetedTransitionChecks": [],
        "frames": [],
        "failures": [],
    }
    minimum_margin = 10_000
    total_frames = 0
    for state, key_count in STATE_COUNTS.items():
        expected = key_count * FACTOR
        paths = sorted((FRAMES / state).glob("frame-*.png"))
        if len(paths) != expected:
            report["failures"].append({"state": state, "reason": "wrongFrameCount", "actual": len(paths), "expected": expected})
            continue
        images: list[Image.Image] = []
        centroids: list[tuple[float, float]] = []
        for index, path in enumerate(paths):
            with Image.open(path) as opened:
                image = opened.convert("RGBA")
            images.append(image)
            rgba = np.asarray(image)
            alpha = rgba[:, :, 3]
            left, top, right, bottom = bbox(image)
            margins = {
                "left": left,
                "top": top,
                "right": CELL_SIZE[0] - right,
                "bottom": CELL_SIZE[1] - bottom,
            }
            frame_minimum = min(margins.values())
            minimum_margin = min(minimum_margin, frame_minimum)
            components = component_sizes(alpha > ALPHA_THRESHOLD)
            holes = [len(component) for component in enclosed_hole_components(alpha)]
            hidden_rgb = int(np.count_nonzero(rgba[alpha == 0, :3]))
            ys, xs = np.nonzero(alpha > ALPHA_THRESHOLD)
            weights = alpha[ys, xs].astype(np.float64)
            centroid = (float(np.average(xs, weights=weights)), float(np.average(ys, weights=weights)))
            centroids.append(centroid)
            frame_report = {
                "frame": f"{state}-{index:03d}",
                "kind": "key" if index % FACTOR == 0 else "rife",
                "bbox": [left, top, right, bottom],
                "margins": margins,
                "visibleComponents": components,
                "enclosedTransparentHoles": holes,
                "hiddenRgbNonzero": hidden_rgb,
                "alphaCentroid": list(centroid),
            }
            report["frames"].append(frame_report)
            if frame_minimum < SAFE_MARGIN:
                report["failures"].append({"frame": frame_report["frame"], "reason": "unsafeMargin", "margins": margins})
            if len(components) != 1:
                report["failures"].append({"frame": frame_report["frame"], "reason": "multipleComponents", "components": components})
            # Large enclosed regions can be intentional gaps between limbs,
            # and exact keys may carry approved source geometry. Only tiny
            # holes in synthesized frames are pixel defects.
            tiny_holes = [size for size in holes if size <= 2]
            if index % FACTOR and tiny_holes:
                report["failures"].append({"frame": frame_report["frame"], "reason": "tinyEnclosedTransparentHoles", "sizes": tiny_holes})
            if hidden_rgb:
                report["failures"].append({"frame": frame_report["frame"], "reason": "hiddenRgb", "count": hidden_rgb})
            if index % FACTOR == 0:
                key_index = index // FACTOR
                with Image.open(KEYFRAMES / state / f"frame-{key_index:02d}.png") as opened:
                    source = opened.convert("RGBA")
                exact = sha256_pixels(source) == sha256_pixels(image)
                report["sourceKeyExactness"].append({
                    "frame": f"{state}-{key_index:02d}",
                    "exact": exact,
                    "pixelSha256": sha256_pixels(image),
                })
                if not exact:
                    report["failures"].append({"frame": f"{state}-{key_index:02d}", "reason": "sourceKeyChanged"})
        maximum_centroid_step = max(
            ((centroids[(index + 1) % len(centroids)][0] - centroid[0]) ** 2 + (centroids[(index + 1) % len(centroids)][1] - centroid[1]) ** 2) ** 0.5
            for index, centroid in enumerate(centroids)
        )
        for (check_state, start, end), limit in TARGETED_STEP_LIMITS.items():
            if check_state != state:
                continue
            distance = (
                (centroids[end][0] - centroids[start][0]) ** 2
                + (centroids[end][1] - centroids[start][1]) ** 2
            ) ** 0.5
            passed = distance <= limit
            report["targetedTransitionChecks"].append({
                "transition": [f"{state}-{start:03d}", f"{state}-{end:03d}"],
                "alphaCentroidStepPixels": distance,
                "maximumAllowedPixels": limit,
                "passed": passed,
            })
            if not passed:
                report["failures"].append({
                    "transition": [f"{state}-{start:03d}", f"{state}-{end:03d}"],
                    "reason": "targetedCentroidStepTooLarge",
                    "actual": distance,
                    "maximum": limit,
                })
        report["states"][state] = {
            "keyframes": key_count,
            "outputFrames": expected,
            "maximumCyclicCentroidStepPixels": maximum_centroid_step,
        }
        total_frames += expected
        make_sheet_and_preview(state, images)

    report["totalFrames"] = total_frames
    report["minimumMarginAcrossAllFrames"] = minimum_margin
    report["allSourceKeysPixelExact"] = all(item["exact"] for item in report["sourceKeyExactness"])
    report["ok"] = not report["failures"] and report["allSourceKeysPixelExact"] and total_frames == 456
    (QA / "rife-frame-audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "ok": report["ok"],
        "totalFrames": total_frames,
        "minimumMarginAcrossAllFrames": minimum_margin,
        "sourceKeysChecked": len(report["sourceKeyExactness"]),
        "failures": len(report["failures"]),
    }, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
