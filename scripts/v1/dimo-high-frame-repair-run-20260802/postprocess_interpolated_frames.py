#!/usr/bin/env python3
"""Clean optical-flow in-betweens and perform per-cell integrity checks."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
KEYFRAMES = ROOT / "frames" / "repaired-keyframes"
INTERPOLATED = ROOT / "frames" / "interpolated"
QA = ROOT / "qa"
CELL_SIZE = (192, 208)
FACTOR = 3
ALPHA_THRESHOLD = 8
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

sys.path.insert(0, str(ROOT.parent / "dimo-video-continuous-run-20260727"))
from extract_triptych_midpoints import bbox, clean_cell  # noqa: E402

sys.path.insert(0, str(ROOT.parent / "dimo-complete-frame-repair-run-20260728"))
from build_repaired_frames import fill_enclosed_holes  # noqa: E402


def sha256_pixels(image: Image.Image) -> str:
    return hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()


def clear_hidden_rgb(image: Image.Image) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA")).copy()
    rgba[rgba[:, :, 3] == 0, :3] = 0
    return Image.fromarray(rgba, "RGBA")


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


def metrics(image: Image.Image) -> dict[str, object]:
    rgba = np.asarray(image.convert("RGBA"))
    alpha = rgba[:, :, 3]
    left, top, right, bottom = bbox(image)
    ys, xs = np.nonzero(alpha > ALPHA_THRESHOLD)
    weights = alpha[ys, xs].astype(np.float64)
    return {
        "bbox": [left, top, right, bottom],
        "margins": {
            "left": left,
            "top": top,
            "right": CELL_SIZE[0] - right,
            "bottom": CELL_SIZE[1] - bottom,
        },
        "visiblePixelCount": int(len(xs)),
        "alphaCentroid": [float(np.average(xs, weights=weights)), float(np.average(ys, weights=weights))],
        "componentSizes": component_sizes(alpha > ALPHA_THRESHOLD),
        "hiddenRgbNonzero": int(np.count_nonzero(rgba[alpha == 0, :3])),
    }


def checkerboard(size: tuple[int, int], tile: int = 12) -> Image.Image:
    image = Image.new("RGBA", size, "#303030")
    draw = ImageDraw.Draw(image)
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            if (x // tile + y // tile) % 2:
                draw.rectangle((x, y, x + tile - 1, y + tile - 1), fill="#454545")
    return image


def make_sheet_and_preview(state: str, count: int) -> None:
    columns = 6
    label_height = 20
    rows = (count + columns - 1) // columns
    sheet = Image.new("RGB", (columns * CELL_SIZE[0], rows * (CELL_SIZE[1] + label_height)), "#151515")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=12)
    preview: list[Image.Image] = []
    for index in range(count):
        path = INTERPOLATED / state / f"frame-{index:03d}.png"
        with Image.open(path) as opened:
            sprite = opened.convert("RGBA")
        card = checkerboard(CELL_SIZE)
        card.alpha_composite(sprite)
        x = (index % columns) * CELL_SIZE[0]
        y = (index // columns) * (CELL_SIZE[1] + label_height)
        kind = "key" if index % FACTOR == 0 else "flow"
        draw.text((x + 5, y + 3), f"{index:03d} {kind}", fill="white", font=font)
        sheet.paste(card.convert("RGB"), (x, y + label_height))
        preview.append(card.convert("RGB"))
    sheets = QA / "interpolated-state-sheets"
    previews = QA / "interpolated-previews"
    sheets.mkdir(parents=True, exist_ok=True)
    previews.mkdir(parents=True, exist_ok=True)
    sheet.save(sheets / f"{state}.png", optimize=True)
    preview[0].save(
        previews / f"{state}.gif",
        save_all=True,
        append_images=preview[1:],
        duration=40,
        loop=0,
        disposal=2,
        optimize=False,
    )


def main() -> None:
    report: dict[str, object] = {
        "factor": FACTOR,
        "frameDurationMilliseconds": 40,
        "states": {},
        "cleanedInbetweens": [],
        "sourceKeyExactness": [],
        "failures": [],
    }
    global_minimum_margin = 10_000
    for state, key_count in STATE_COUNTS.items():
        output_count = key_count * FACTOR
        paths = sorted((INTERPOLATED / state).glob("frame-*.png"))
        if len(paths) != output_count:
            raise AssertionError(f"{state}: expected {output_count} frames, got {len(paths)}")

        # Reinsert exact approved keys; only synthesized frames are cleaned.
        for key_index in range(key_count):
            shutil.copy2(
                KEYFRAMES / state / f"frame-{key_index:02d}.png",
                INTERPOLATED / state / f"frame-{key_index * FACTOR:03d}.png",
            )
        for index in range(output_count):
            path = INTERPOLATED / state / f"frame-{index:03d}.png"
            if index % FACTOR:
                with Image.open(path) as opened:
                    before = clear_hidden_rgb(opened)
                before_components = component_sizes(np.asarray(before.getchannel("A")) > ALPHA_THRESHOLD)
                cleaned = clear_hidden_rgb(clean_cell(before))
                cleaned, hole_sizes = fill_enclosed_holes(cleaned)
                cleaned = clear_hidden_rgb(cleaned)
                cleaned.save(path, optimize=True)
                after_components = component_sizes(np.asarray(cleaned.getchannel("A")) > ALPHA_THRESHOLD)
                report["cleanedInbetweens"].append({
                    "frame": f"{state}-{index:03d}",
                    "componentsBefore": before_components,
                    "componentsAfter": after_components,
                    "enclosedHolesFilled": hole_sizes,
                })

            with Image.open(path) as opened:
                frame = clear_hidden_rgb(opened)
            frame_metrics = metrics(frame)
            minimum_margin = min(frame_metrics["margins"].values())
            global_minimum_margin = min(global_minimum_margin, minimum_margin)
            if minimum_margin < 4:
                report["failures"].append({
                    "frame": f"{state}-{index:03d}",
                    "reason": "unsafeMargin",
                    "metrics": frame_metrics,
                })
            if len(frame_metrics["componentSizes"]) != 1:
                report["failures"].append({
                    "frame": f"{state}-{index:03d}",
                    "reason": "multipleVisibleComponents",
                    "metrics": frame_metrics,
                })
            if frame_metrics["hiddenRgbNonzero"]:
                report["failures"].append({
                    "frame": f"{state}-{index:03d}",
                    "reason": "hiddenRgb",
                    "metrics": frame_metrics,
                })

        for key_index in range(key_count):
            with Image.open(KEYFRAMES / state / f"frame-{key_index:02d}.png") as opened:
                source = clear_hidden_rgb(opened)
            with Image.open(INTERPOLATED / state / f"frame-{key_index * FACTOR:03d}.png") as opened:
                actual = clear_hidden_rgb(opened)
            exact = sha256_pixels(source) == sha256_pixels(actual)
            report["sourceKeyExactness"].append({
                "frame": f"{state}-{key_index:02d}",
                "exact": exact,
                "pixelSha256": sha256_pixels(actual),
            })
            if not exact:
                report["failures"].append({"frame": f"{state}-{key_index:02d}", "reason": "sourceKeyChanged"})
        report["states"][state] = {"keyframes": key_count, "outputFrames": output_count}
        make_sheet_and_preview(state, output_count)

    report["minimumMarginAcrossAllFrames"] = global_minimum_margin
    report["allSourceKeysPixelExact"] = all(item["exact"] for item in report["sourceKeyExactness"])
    report["ok"] = not report["failures"] and report["allSourceKeysPixelExact"]
    (QA / "interpolated-frame-audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "ok": report["ok"],
        "minimumMarginAcrossAllFrames": global_minimum_margin,
        "sourceKeysChecked": len(report["sourceKeyExactness"]),
        "inbetweensCleaned": len(report["cleanedInbetweens"]),
        "failures": len(report["failures"]),
    }, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
