#!/usr/bin/env python3
"""Make a labeled contact sheet for decoded video timeline samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--thumb-width", type=int, default=320)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = json.loads(args.metadata.read_text(encoding="utf-8"))
    samples = report["samples"]
    source_dir = args.metadata.parent
    with Image.open(source_dir / samples[0]["file"]) as first:
        thumb_height = round(args.thumb_width * first.height / first.width)
    label_height = 26
    rows = (len(samples) + args.columns - 1) // args.columns
    sheet = Image.new(
        "RGB",
        (args.columns * args.thumb_width, rows * (thumb_height + label_height)),
        (18, 18, 18),
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)

    for index, sample in enumerate(samples):
        with Image.open(source_dir / sample["file"]) as source:
            thumb = source.convert("RGB").resize(
                (args.thumb_width, thumb_height),
                Image.Resampling.LANCZOS,
            )
        x = (index % args.columns) * args.thumb_width
        y = (index // args.columns) * (thumb_height + label_height)
        sheet.paste(thumb, (x, y))
        label = (
            f'{sample["presentationTimeSeconds"]:05.2f}s '
            f'video#{sample["sourceFrameIndex"]}'
        )
        draw.text((x + 7, y + thumb_height + 4), label, fill="white", font=font)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, optimize=True)
    print(
        json.dumps(
            {
                "ok": True,
                "output": str(args.output.resolve()),
                "samples": len(samples),
                "size": list(sheet.size),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
