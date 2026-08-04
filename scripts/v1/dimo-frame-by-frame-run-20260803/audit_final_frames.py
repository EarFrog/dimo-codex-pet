#!/usr/bin/env python3
"""Audit every final DiMo action frame after knot and cadence repair."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
BEFORE = ROOT.parent / "dimo-jitter-stabilization-run-20260803" / "frames" / "stabilized"
AFTER = ROOT / "frames" / "knot-smoothed"
QA = ROOT / "qa"
STATES = {
    "idle": 48,
    "running-right": 64,
    "running-left": 64,
    "running": 48,
    "jumping": 40,
    "waving": 32,
    "review": 48,
    "waiting": 48,
    "failed": 64,
}
CELL_SIZE = (192, 208)
SAFE_MARGIN = 4


def digest_pixels(image: Image.Image) -> str:
    return hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()


def component_sizes(mask: np.ndarray) -> list[int]:
    seen = np.zeros_like(mask, dtype=bool)
    sizes = []
    height, width = mask.shape
    for y0, x0 in np.argwhere(mask):
        if seen[y0, x0]:
            continue
        stack = [(int(y0), int(x0))]
        seen[y0, x0] = True
        size = 0
        while stack:
            y, x = stack.pop()
            size += 1
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= yy < height and 0 <= xx < width and mask[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
        sizes.append(size)
    return sorted(sizes, reverse=True)


def enclosed_holes(mask: np.ndarray) -> list[int]:
    transparent = ~mask
    height, width = mask.shape
    outside = np.zeros_like(mask, dtype=bool)
    queue: deque[tuple[int, int]] = deque()
    for x in range(width):
        for y in (0, height - 1):
            if transparent[y, x] and not outside[y, x]:
                outside[y, x] = True
                queue.append((y, x))
    for y in range(height):
        for x in (0, width - 1):
            if transparent[y, x] and not outside[y, x]:
                outside[y, x] = True
                queue.append((y, x))
    while queue:
        y, x = queue.popleft()
        for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= yy < height and 0 <= xx < width and transparent[yy, xx] and not outside[yy, xx]:
                outside[yy, xx] = True
                queue.append((yy, xx))
    return component_sizes(transparent & ~outside)


def make_preview(state: str, frames: list[Image.Image]) -> Path:
    preview = []
    for frame in frames:
        card = Image.new("RGBA", CELL_SIZE, "#202020")
        card.alpha_composite(frame)
        preview.append(card.convert("RGB"))
    durations = [(33, 33, 34)[index % 3] for index in range(len(preview))]
    output = QA / "state-previews" / f"{state}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    preview[0].save(
        output,
        format="PNG",
        save_all=True,
        append_images=preview[1:],
        duration=durations,
        loop=0,
        disposal=[0] * len(preview),
        blend=[0] * len(preview),
        optimize=True,
    )
    return output


def main() -> None:
    failures = []
    records = []
    state_reports = {}
    total = 0
    unchanged_verified = 0
    knots_changed = 0
    minimum_margin = 999
    for state, expected in STATES.items():
        after_paths = sorted((AFTER / state).glob("frame-*.png"))
        before_paths = sorted((BEFORE / state).glob("frame-*.png"))
        if len(after_paths) != expected or len(before_paths) != expected:
            failures.append({"state": state, "reason": "wrongFrameCount"})
            continue
        images = []
        for index, (after_path, before_path) in enumerate(zip(after_paths, before_paths)):
            after = Image.open(after_path).convert("RGBA")
            before = Image.open(before_path).convert("RGBA")
            images.append(after)
            rgba = np.asarray(after)
            alpha = rgba[:, :, 3]
            ys, xs = np.where(alpha > 8)
            margins = {
                "left": int(xs.min()),
                "top": int(ys.min()),
                "right": CELL_SIZE[0] - int(xs.max()) - 1,
                "bottom": CELL_SIZE[1] - int(ys.max()) - 1,
            }
            minimum_margin = min(minimum_margin, *margins.values())
            components = component_sizes(alpha > 8)
            holes = enclosed_holes(alpha > 8)
            hidden = int(np.count_nonzero(rgba[alpha == 0, :3]))
            changed = digest_pixels(after) != digest_pixels(before)
            if index % 4 == 0:
                knots_changed += int(changed)
                if not changed:
                    failures.append({"frame": f"{state}-{index:03d}", "reason": "knotWasNotRebuilt"})
            else:
                unchanged_verified += int(not changed)
                if changed:
                    failures.append({"frame": f"{state}-{index:03d}", "reason": "nonKnotFrameChanged"})
            if min(margins.values()) < SAFE_MARGIN:
                failures.append({"frame": f"{state}-{index:03d}", "reason": "unsafeMargin", "margins": margins})
            if len(components) != 1:
                failures.append({"frame": f"{state}-{index:03d}", "reason": "multipleComponents", "components": components})
            if hidden:
                failures.append({"frame": f"{state}-{index:03d}", "reason": "hiddenRgb", "count": hidden})
            records.append({
                "frame": f"{state}-{index:03d}",
                "kind": "rebuiltKnot" if index % 4 == 0 else "pixelExactStableFrame",
                "margins": margins,
                "components": components,
                "enclosedTransparentHoles": holes,
                "hiddenRgbPixels": hidden,
            })
        preview = make_preview(state, images)
        state_reports[state] = {
            "frameCount": len(images),
            "rebuiltKnots": expected // 4,
            "unchangedFrames": expected - expected // 4,
            "preview": str(preview),
        }
        total += len(images)

    report = {
        "ok": not failures and total == 456 and knots_changed == 114 and unchanged_verified == 342,
        "source": str(BEFORE),
        "output": str(AFTER),
        "totalFrames": total,
        "rebuiltKnotsChanged": knots_changed,
        "nonKnotFramesPixelExact": unchanged_verified,
        "minimumMargin": minimum_margin,
        "states": state_reports,
        "frames": records,
        "failures": failures,
    }
    path = QA / "final-frame-audit.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in {"frames", "states"}}, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise SystemExit("final frame audit failed")


if __name__ == "__main__":
    main()
