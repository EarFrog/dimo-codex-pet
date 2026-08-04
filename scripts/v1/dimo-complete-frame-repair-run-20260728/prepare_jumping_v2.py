#!/usr/bin/env python3
"""Extract and register the second generated jumping-row candidate set."""

from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
GENERATED = ROOT / "generated" / "jumping-v2" / "alpha.png"
OUTPUT = ROOT / "generated" / "jumping-v2" / "registered"
QA = ROOT / "qa" / "jumping-v2"
CURRENT = ROOT / "frames" / "repaired" / "jumping"
CELL_SIZE = (192, 208)

sys.path.insert(0, str(WORKSPACE / "dimo-video-continuous-run-20260727"))
from extract_triptych_midpoints import register  # noqa: E402


def connected_components(alpha: np.ndarray) -> list[dict[str, object]]:
    mask = alpha > 8
    seen = np.zeros_like(mask, dtype=bool)
    height, width = mask.shape
    components: list[dict[str, object]] = []
    for start_y, start_x in zip(*np.nonzero(mask)):
        if seen[start_y, start_x]:
            continue
        queue = deque([(int(start_y), int(start_x))])
        seen[start_y, start_x] = True
        points: list[tuple[int, int]] = []
        while queue:
            y, x = queue.popleft()
            points.append((y, x))
            for next_y, next_x in (
                (y - 1, x),
                (y + 1, x),
                (y, x - 1),
                (y, x + 1),
            ):
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and mask[next_y, next_x]
                    and not seen[next_y, next_x]
                ):
                    seen[next_y, next_x] = True
                    queue.append((next_y, next_x))
        if len(points) < 200:
            continue
        ys = [point[0] for point in points]
        xs = [point[1] for point in points]
        components.append(
            {
                "pixels": len(points),
                "bbox": [min(xs), min(ys), max(xs) + 1, max(ys) + 1],
            }
        )
    return sorted(
        components,
        key=lambda item: (int(item["bbox"][1] >= 500), item["bbox"][0]),
    )


def extract_component(image: Image.Image, box: list[int]) -> Image.Image:
    crop = image.crop(tuple(box))
    rgba = np.asarray(crop).copy()
    visible = rgba[:, :, 3] > 8
    rgba[~visible] = 0
    return Image.fromarray(rgba, "RGBA")


def fit_to_cell(image: Image.Image) -> Image.Image:
    margin = 4
    scale = min(
        (CELL_SIZE[0] - margin * 2) / image.width,
        (CELL_SIZE[1] - margin * 2) / image.height,
        1,
    )
    resized = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    result = Image.new("RGBA", CELL_SIZE, (0, 0, 0, 0))
    result.alpha_composite(
        resized,
        ((CELL_SIZE[0] - resized.width) // 2, (CELL_SIZE[1] - resized.height) // 2),
    )
    return result


def checkerboard() -> Image.Image:
    image = Image.new("RGBA", CELL_SIZE, "#353535")
    draw = ImageDraw.Draw(image)
    for y in range(0, CELL_SIZE[1], 12):
        for x in range(0, CELL_SIZE[0], 12):
            if (x // 12 + y // 12) % 2:
                draw.rectangle((x, y, x + 11, y + 11), fill="#4a4a4a")
    return image


def render_contact(
    images: list[Image.Image],
    labels: list[str],
    output: Path,
) -> None:
    scale = 2
    columns = 5
    rows = (len(images) + columns - 1) // columns
    label_height = 36
    sheet = Image.new(
        "RGB",
        (
            columns * CELL_SIZE[0] * scale,
            rows * (CELL_SIZE[1] * scale + label_height),
        ),
        "#151515",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    for index, (image, label) in enumerate(zip(images, labels)):
        card = checkerboard()
        card.alpha_composite(image)
        card = card.resize(
            (CELL_SIZE[0] * scale, CELL_SIZE[1] * scale),
            Image.Resampling.NEAREST,
        )
        column = index % columns
        row = index // columns
        x = column * CELL_SIZE[0] * scale
        y = row * (CELL_SIZE[1] * scale + label_height)
        draw.text((x + 8, y + 8), label, fill="white", font=font)
        sheet.paste(card.convert("RGB"), (x, y + label_height))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, optimize=True)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    with Image.open(GENERATED) as opened:
        generated = opened.convert("RGBA")
    components = connected_components(np.asarray(generated)[:, :, 3])
    if len(components) != 10:
        raise SystemExit(f"expected 10 generated poses, got {len(components)}")

    extracted: list[Image.Image] = []
    for index, component in enumerate(components):
        image = extract_component(generated, component["bbox"])
        extracted.append(fit_to_cell(image))
        image.save(OUTPUT / f"component-{index:02d}.png")
    render_contact(
        extracted,
        [f"component-{index:02d}" for index in range(len(extracted))],
        QA / "components.png",
    )

    # The model retained the intended alternating visual order within each
    # row, while adding a repeated loop pose at bottom-right.  These positions
    # are the five unique in-betweens selected after visual review.
    component_for_midpoint = {
        1: 1,
        3: 3,
        5: 5,
        7: 6,
        9: 8,
    }
    registered_images: list[Image.Image] = []
    report: dict[str, object] = {
        "generated": str(GENERATED),
        "components": components,
        "selected": {},
    }
    for midpoint, component_index in component_for_midpoint.items():
        with Image.open(CURRENT / f"frame-{midpoint - 1:02d}.png") as opened:
            previous = opened.convert("RGBA")
        next_index = (midpoint + 1) % 10
        with Image.open(CURRENT / f"frame-{next_index:02d}.png") as opened:
            following = opened.convert("RGBA")
        registered, registration = register(
            extracted[component_index],
            previous,
            following,
        )
        output = OUTPUT / f"frame-{midpoint:02d}.png"
        registered.save(output)
        registered_images.append(registered)
        report["selected"][f"jumping-{midpoint:02d}"] = {
            "component": component_index,
            "output": str(output),
            "registration": registration,
        }
    render_contact(
        registered_images,
        [f"jumping-{index:02d}" for index in component_for_midpoint],
        QA / "registered-midpoints.png",
    )
    (QA / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["selected"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
