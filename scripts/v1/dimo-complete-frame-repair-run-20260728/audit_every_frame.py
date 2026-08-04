#!/usr/bin/env python3
"""Audit every Dimo action cell for chroma spill and temporal pose anomalies."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parent
FRAMES = ROOT / "frames" / "repaired"
QA = ROOT / "qa" / "frame-by-frame-audit"
CELL_SIZE = (192, 208)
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


def load_cell(state: str, index: int) -> Image.Image:
    with Image.open(FRAMES / state / f"frame-{index:02d}.png") as opened:
        return opened.convert("RGBA")


def alpha_edge_band(alpha: np.ndarray, radius: int = 4) -> np.ndarray:
    visible = alpha > 0
    transparent = Image.fromarray((~visible).astype(np.uint8) * 255, "L")
    expanded = np.asarray(transparent.filter(ImageFilter.MaxFilter(radius * 2 + 1)))
    return visible & (expanded > 0)


def magenta_spill_mask(rgba: np.ndarray) -> np.ndarray:
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    alpha = rgba[:, :, 3]
    mean = rgb.mean(axis=2, keepdims=True)
    chroma = rgb - mean
    key = np.asarray([1.0, 0.0, 1.0], dtype=np.float32)
    key -= key.mean()
    numerator = (chroma * key).sum(axis=2)
    denominator = np.linalg.norm(chroma, axis=2) * np.linalg.norm(key)
    similarity = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, -1),
        where=denominator > 1e-8,
    )
    saturation = (rgb.max(axis=2) - rgb.min(axis=2)) / np.maximum(
        rgb.max(axis=2),
        1e-8,
    )
    return (
        alpha_edge_band(alpha)
        & (similarity >= 0.82)
        & (saturation >= 0.12)
        & (rgb[:, :, 0] >= 0.20)
        & (rgb[:, :, 2] >= 0.20)
    )


def trimmed_digest(image: Image.Image) -> str:
    rgba = np.asarray(image)
    ys, xs = np.nonzero(rgba[:, :, 3] > 0)
    if len(xs) == 0:
        return "empty"
    trimmed = rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return hashlib.sha256(trimmed.tobytes()).hexdigest()


def metrics(image: Image.Image) -> dict[str, object]:
    rgba = np.asarray(image)
    alpha = rgba[:, :, 3]
    occupied = alpha > 8
    ys, xs = np.nonzero(occupied)
    if not len(xs):
        raise ValueError("empty frame")
    spill = magenta_spill_mask(rgba)
    return {
        "bbox": [
            int(xs.min()),
            int(ys.min()),
            int(xs.max()) + 1,
            int(ys.max()) + 1,
        ],
        "visiblePixels": int(occupied.sum()),
        "centroid": [round(float(xs.mean()), 3), round(float(ys.mean()), 3)],
        "magentaSpillPixels": int(spill.sum()),
        "trimmedDigest": trimmed_digest(image),
    }


def checkerboard(size: tuple[int, int], tile: int = 12) -> Image.Image:
    image = Image.new("RGBA", size, "#353535")
    draw = ImageDraw.Draw(image)
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            if (x // tile + y // tile) % 2:
                draw.rectangle((x, y, x + tile - 1, y + tile - 1), fill="#4a4a4a")
    return image


def render_sheet(state: str, records: list[dict[str, object]]) -> Path:
    scale = 2
    columns = 4
    label_height = 52
    card_size = (CELL_SIZE[0] * scale, CELL_SIZE[1] * scale)
    rows = math.ceil(len(records) / columns)
    sheet = Image.new(
        "RGB",
        (columns * card_size[0], rows * (label_height + card_size[1])),
        "#151515",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    for record in records:
        index = int(record["index"])
        image = load_cell(state, index)
        rgba = np.asarray(image)
        spill = magenta_spill_mask(rgba)
        marked = rgba.copy()
        marked[spill, :3] = np.asarray([0, 255, 70], dtype=np.uint8)
        marked[spill, 3] = 255
        sprite = Image.fromarray(marked, "RGBA").resize(
            card_size,
            Image.Resampling.NEAREST,
        )
        card = checkerboard(card_size, 16)
        card.alpha_composite(sprite)
        column = index % columns
        row = index // columns
        x = column * card_size[0]
        y = row * (label_height + card_size[1])
        kind = "source" if index % 2 == 0 else "midpoint"
        draw.text(
            (x + 8, y + 5),
            f"{state}-{index:02d} {kind}",
            fill="white",
            font=font,
        )
        draw.text(
            (x + 8, y + 27),
            f"spill={record['magentaSpillPixels']}  "
            f"areaΔ={record['areaDeltaPctFromPrevious']:+.1f}%",
            fill="#76ff9b" if not record["magentaSpillPixels"] else "#ffacac",
            font=font,
        )
        sheet.paste(card.convert("RGB"), (x, y + label_height))
    output = QA / f"{state}-annotated.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, optimize=True)
    return output


def main() -> None:
    QA.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "cellSize": list(CELL_SIZE),
        "frameCount": sum(STATE_COUNTS.values()),
        "states": {},
        "summary": {},
    }
    all_records: list[dict[str, object]] = []
    duplicate_groups: list[dict[str, object]] = []
    for state, count in STATE_COUNTS.items():
        records: list[dict[str, object]] = []
        digest_groups: dict[str, list[int]] = {}
        previous: dict[str, object] | None = None
        for index in range(count):
            record = {
                "id": f"{state}-{index:02d}",
                "state": state,
                "index": index,
                "kind": "source" if index % 2 == 0 else "midpoint",
                **metrics(load_cell(state, index)),
            }
            if previous is None:
                record["areaDeltaPctFromPrevious"] = 0.0
                record["centroidDeltaFromPrevious"] = [0.0, 0.0]
            else:
                record["areaDeltaPctFromPrevious"] = round(
                    (
                        int(record["visiblePixels"])
                        / int(previous["visiblePixels"])
                        - 1
                    )
                    * 100,
                    3,
                )
                record["centroidDeltaFromPrevious"] = [
                    round(
                        float(record["centroid"][axis])
                        - float(previous["centroid"][axis]),
                        3,
                    )
                    for axis in range(2)
                ]
            previous = record
            records.append(record)
            all_records.append(record)
            digest_groups.setdefault(str(record["trimmedDigest"]), []).append(index)
        for indices in digest_groups.values():
            if len(indices) > 1:
                duplicate_groups.append({"state": state, "indices": indices})
        sheet = render_sheet(state, records)
        report["states"][state] = {
            "count": count,
            "spillFrameCount": sum(
                int(record["magentaSpillPixels"]) > 0 for record in records
            ),
            "spillPixelCount": sum(
                int(record["magentaSpillPixels"]) for record in records
            ),
            "annotatedSheet": str(sheet),
            "frames": records,
        }

    report["summary"] = {
        "sourceSpillFrameCount": sum(
            record["kind"] == "source" and int(record["magentaSpillPixels"]) > 0
            for record in all_records
        ),
        "midpointSpillFrameCount": sum(
            record["kind"] == "midpoint" and int(record["magentaSpillPixels"]) > 0
            for record in all_records
        ),
        "sourceSpillPixelCount": sum(
            int(record["magentaSpillPixels"])
            for record in all_records
            if record["kind"] == "source"
        ),
        "midpointSpillPixelCount": sum(
            int(record["magentaSpillPixels"])
            for record in all_records
            if record["kind"] == "midpoint"
        ),
        "translationInvariantDuplicateGroups": duplicate_groups,
        "largestAreaJumps": sorted(
            (
                {
                    "id": record["id"],
                    "deltaPct": record["areaDeltaPctFromPrevious"],
                }
                for record in all_records
                if record["index"] > 0
            ),
            key=lambda item: abs(float(item["deltaPct"])),
            reverse=True,
        )[:20],
    }
    output = QA / "audit.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
