#!/usr/bin/env python3
"""Build a conservative Dimo midpoint repair set from approved local art."""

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
WORKSPACE = ROOT.parent
CURRENT = WORKSPACE / "dimo-frame-review-20260728" / "assets"
TRIPTYCH = WORKSPACE / "dimo-video-continuous-run-20260727" / "frames"
EXTRACTOR_DIR = WORKSPACE / "dimo-video-continuous-run-20260727"
FRAMES = ROOT / "frames" / "repaired"
QA = ROOT / "qa"
CELL_SIZE = (192, 208)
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

# These cells contain fully enclosed transparent pixels inside opaque body art.
# Only these reviewed cells are filled; natural open spaces between limbs stay
# transparent.
HOLE_REPAIRS = {
    "failed": {5, 9, 11, 15},
    "idle": {1, 5},
    "jumping": {3},
    "review": {5, 7, 9},
    "running": {7},
    "running-left": {5, 7, 11, 13, 15},
    "running-right": {3, 9, 13, 15},
    "waiting": {7, 9, 11},
}

# The current waiting midpoints were taken from a later extraction whose left
# head silhouette was already clipped.  v2 retains complete silhouettes.
ALTERNATE_REPLACEMENTS = {
    ("waiting", 7): TRIPTYCH / "waiting-triptych-v2" / "frame-07.png",
    ("waiting", 9): TRIPTYCH / "waiting-triptych-v2" / "frame-09.png",
}
ANISOTROPIC_REPAIRS = {
    # v2 is the only complete waiting-09 silhouette.  Match the taller
    # neighboring poses without widening it past the 192px cell.
    ("waiting", 9): (1.02, 1.22),
}

# The original jumping midpoints repeated low donor poses and made the jump
# visibly snap.  This regenerated row supplies five distinct, complete
# in-betweens; the even source keys remain untouched.
JUMPING_REPLACEMENTS = {
    index: ROOT / "generated" / "jumping-v2" / "registered" / f"frame-{index:02d}.png"
    for index in range(1, STATE_COUNTS["jumping"], 2)
}

sys.path.insert(0, str(EXTRACTOR_DIR))
from extract_triptych_midpoints import register, rough_normalize  # noqa: E402

sys.path.insert(
    0,
    str(Path.home() / ".codex" / "skills" / "hatch-pet" / "scripts"),
)
from despill_chroma_edges import decontaminate_image  # noqa: E402


def sha256_pixels(image: Image.Image) -> str:
    return hashlib.sha256(image.convert("RGBA").tobytes()).hexdigest()


def clear_hidden_rgb(image: Image.Image) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA")).copy()
    rgba[rgba[:, :, 3] == 0, :3] = 0
    return Image.fromarray(rgba, "RGBA")


def resize_visible_xy(
    image: Image.Image,
    scale_x: float,
    scale_y: float,
) -> Image.Image:
    alpha = np.asarray(image.getchannel("A"))
    ys, xs = np.nonzero(alpha > ALPHA_THRESHOLD)
    if not len(xs):
        raise ValueError("cannot resize an empty sprite")
    box = (
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1,
    )
    crop = image.crop(box)
    resized = crop.resize(
        (
            max(1, round(crop.width * scale_x)),
            max(1, round(crop.height * scale_y)),
        ),
        Image.Resampling.LANCZOS,
    )
    if resized.width > CELL_SIZE[0] - 8 or resized.height > CELL_SIZE[1] - 8:
        raise ValueError("anisotropic repair exceeds the safe cell margin")
    result = Image.new("RGBA", CELL_SIZE, (0, 0, 0, 0))
    result.alpha_composite(
        resized,
        (
            (CELL_SIZE[0] - resized.width) // 2,
            (CELL_SIZE[1] - resized.height) // 2,
        ),
    )
    return clear_hidden_rgb(result)


def source_path(state: str, index: int) -> Path:
    return CURRENT / state / f"{state}-{index:02d}.png"


def output_path(state: str, index: int) -> Path:
    return FRAMES / state / f"frame-{index:02d}.png"


def enclosed_hole_components(alpha: np.ndarray) -> list[list[tuple[int, int]]]:
    transparent = alpha == 0
    height, width = transparent.shape
    outside = np.zeros_like(transparent, dtype=bool)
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
        for next_y, next_x in (
            (y - 1, x),
            (y + 1, x),
            (y, x - 1),
            (y, x + 1),
        ):
            if (
                0 <= next_y < height
                and 0 <= next_x < width
                and transparent[next_y, next_x]
                and not outside[next_y, next_x]
            ):
                outside[next_y, next_x] = True
                queue.append((next_y, next_x))

    holes = transparent & ~outside
    seen = np.zeros_like(holes, dtype=bool)
    components: list[list[tuple[int, int]]] = []
    for start_y, start_x in zip(*np.nonzero(holes)):
        if seen[start_y, start_x]:
            continue
        component: list[tuple[int, int]] = []
        seen[start_y, start_x] = True
        queue.append((int(start_y), int(start_x)))
        while queue:
            y, x = queue.popleft()
            component.append((y, x))
            for next_y, next_x in (
                (y - 1, x),
                (y + 1, x),
                (y, x - 1),
                (y, x + 1),
            ):
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and holes[next_y, next_x]
                    and not seen[next_y, next_x]
                ):
                    seen[next_y, next_x] = True
                    queue.append((next_y, next_x))
        components.append(component)
    return components


def fill_enclosed_holes(image: Image.Image) -> tuple[Image.Image, list[int]]:
    rgba = np.asarray(clear_hidden_rgb(image)).copy()
    components = enclosed_hole_components(rgba[:, :, 3])
    height, width = rgba.shape[:2]
    repaired_sizes: list[int] = []

    for component in components:
        hole = set(component)
        boundary: list[tuple[int, int]] = []
        for y, x in component:
            for next_y, next_x in (
                (y - 1, x),
                (y + 1, x),
                (y, x - 1),
                (y, x + 1),
            ):
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and (next_y, next_x) not in hole
                    and rgba[next_y, next_x, 3] > ALPHA_THRESHOLD
                ):
                    boundary.append((next_y, next_x))
        boundary = sorted(set(boundary))
        if not boundary:
            raise ValueError("enclosed transparent component has no opaque boundary")
        for y, x in component:
            nearest_y, nearest_x = min(
                boundary,
                key=lambda point: (
                    (point[0] - y) ** 2 + (point[1] - x) ** 2,
                    point[0],
                    point[1],
                ),
            )
            rgba[y, x] = rgba[nearest_y, nearest_x]
        repaired_sizes.append(len(component))

    return Image.fromarray(rgba, "RGBA"), repaired_sizes


def checkerboard(size: tuple[int, int], tile: int = 12) -> Image.Image:
    image = Image.new("RGBA", size, "#343434")
    draw = ImageDraw.Draw(image)
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            if (x // tile + y // tile) % 2:
                draw.rectangle(
                    (x, y, x + tile - 1, y + tile - 1),
                    fill="#4a4a4a",
                )
    return image


def make_state_sheet(state: str) -> None:
    count = STATE_COUNTS[state]
    scale = 2
    columns = 4
    rows = (count + columns - 1) // columns
    label_height = 36
    card_width = CELL_SIZE[0] * scale
    card_height = CELL_SIZE[1] * scale
    sheet = Image.new(
        "RGB",
        (columns * card_width, rows * (label_height + card_height)),
        "#151515",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    for index in range(count):
        with Image.open(output_path(state, index)) as opened:
            sprite = opened.convert("RGBA").resize(
                (card_width, card_height),
                Image.Resampling.NEAREST,
            )
        card = checkerboard((card_width, card_height), tile=16)
        card.alpha_composite(sprite)
        x = (index % columns) * card_width
        y = (index // columns) * (label_height + card_height)
        kind = "source" if index % 2 == 0 else "midpoint"
        draw.text(
            (x + 10, y + 8),
            f"{state}-{index:02d} {kind}",
            fill="white",
            font=font,
        )
        sheet.paste(card.convert("RGB"), (x, y + label_height))
    output = QA / "state-sheets" / f"{state}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, optimize=True)


def main() -> None:
    if FRAMES.exists():
        shutil.rmtree(FRAMES)
    QA.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "currentSource": str(CURRENT),
        "outputFrames": str(FRAMES),
        "states": STATE_COUNTS,
        "alternateReplacements": {},
        "jumpingRowReplacements": {},
        "holeRepairs": {},
        "spillSuppression": {},
        "sourceFrameExactness": [],
    }

    for state, count in STATE_COUNTS.items():
        (FRAMES / state).mkdir(parents=True, exist_ok=True)
        for index in range(count):
            source = source_path(state, index)
            destination = output_path(state, index)
            shutil.copy2(source, destination)

    for (state, index), alternate in ALTERNATE_REPLACEMENTS.items():
        with Image.open(alternate) as opened:
            replacement = clear_hidden_rgb(opened)
        with Image.open(source_path(state, index - 1)) as opened:
            previous = clear_hidden_rgb(opened)
        with Image.open(
            source_path(state, (index + 1) % STATE_COUNTS[state])
        ) as opened:
            following = clear_hidden_rgb(opened)
        stretch = ANISOTROPIC_REPAIRS.get((state, index))
        if stretch is None:
            replacement = rough_normalize(replacement, previous, following)
        else:
            replacement = resize_visible_xy(replacement, *stretch)
        replacement, registration = register(
            replacement,
            previous,
            following,
        )
        replacement = clear_hidden_rgb(replacement)
        replacement.save(output_path(state, index), optimize=True)
        report["alternateReplacements"][f"{state}-{index:02d}"] = {
            "source": str(alternate),
            "registration": registration,
            "outputPixelSha256": sha256_pixels(replacement),
        }

    for target_index, replacement_path in JUMPING_REPLACEMENTS.items():
        with Image.open(replacement_path) as opened:
            repaired = clear_hidden_rgb(opened)
        repaired.save(output_path("jumping", target_index), optimize=True)
        report["jumpingRowReplacements"][f"jumping-{target_index:02d}"] = {
            "source": str(replacement_path),
            "outputPixelSha256": sha256_pixels(repaired),
        }

    for state, indices in HOLE_REPAIRS.items():
        for index in sorted(indices):
            path = output_path(state, index)
            with Image.open(path) as opened:
                before = clear_hidden_rgb(opened)
            after, sizes = fill_enclosed_holes(before)
            after = clear_hidden_rgb(after)
            after.save(path, optimize=True)
            report["holeRepairs"][f"{state}-{index:02d}"] = {
                "componentSizes": sizes,
                "beforePixelSha256": sha256_pixels(before),
                "afterPixelSha256": sha256_pixels(after),
            }

    # This is the authoritative, single edge-local chroma suppression pass.
    # It applies only to generated midpoint cells so every exact source key
    # remains byte-for-byte unchanged.
    for state, count in STATE_COUNTS.items():
        for index in range(1, count, 2):
            path = output_path(state, index)
            with Image.open(path) as opened:
                before = clear_hidden_rgb(opened)
            after, spill_report = decontaminate_image(
                before,
                chroma_key=(255, 0, 255),
                strength=1,
                edge_radius=5,
                spill_tolerance=0.15,
                minimum_saturation=0.1,
            )
            after = clear_hidden_rgb(after)
            after.save(path, optimize=True)
            report["spillSuppression"][f"{state}-{index:02d}"] = {
                **spill_report,
                "beforePixelSha256": sha256_pixels(before),
                "afterPixelSha256": sha256_pixels(after),
            }

    for state, count in STATE_COUNTS.items():
        for index in range(0, count, 2):
            with Image.open(source_path(state, index)) as opened:
                expected = clear_hidden_rgb(opened)
            with Image.open(output_path(state, index)) as opened:
                actual = clear_hidden_rgb(opened)
            exact = sha256_pixels(expected) == sha256_pixels(actual)
            report["sourceFrameExactness"].append(
                {
                    "frame": f"{state}-{index:02d}",
                    "exact": exact,
                    "pixelSha256": sha256_pixels(actual),
                }
            )
            if not exact:
                raise AssertionError(f"source frame changed: {state}-{index:02d}")
        make_state_sheet(state)

    report["allSourceFramesExact"] = all(
        bool(item["exact"]) for item in report["sourceFrameExactness"]
    )
    (QA / "repair-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
