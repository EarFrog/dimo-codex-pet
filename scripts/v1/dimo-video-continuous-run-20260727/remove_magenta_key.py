#!/usr/bin/env python3
"""Remove an exact magenta generation matte and decontaminate edge RGB."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alpha-cutoff", type=int, default=8)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.alpha_cutoff < 255:
        raise ValueError("alpha cutoff must be between 0 and 254")
    with Image.open(args.input) as opened:
        rgb = np.asarray(opened.convert("RGB"), dtype=np.float32)

    height, width, _ = rgb.shape
    corner_size = max(8, min(32, height // 8, width // 8))
    corner_samples = np.concatenate(
        (
            rgb[:corner_size, :corner_size].reshape(-1, 3),
            rgb[:corner_size, -corner_size:].reshape(-1, 3),
            rgb[-corner_size:, :corner_size].reshape(-1, 3),
            rgb[-corner_size:, -corner_size:].reshape(-1, 3),
        ),
        axis=0,
    )
    key = np.median(corner_samples, axis=0)
    key_magenta_amount = float(min(key[0], key[2]) - key[1])
    if key_magenta_amount < 128:
        raise ValueError(f"corner matte is not magenta enough: {key.tolist()}")

    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]
    magenta_amount = np.clip(np.minimum(red, blue) - green, 0, 255)
    alpha = 255.0 * (
        1.0 - np.clip(magenta_amount / key_magenta_amount, 0.0, 1.0)
    )

    # Remove the matte from antialiased pixels.  Exact background becomes
    # transparent black; white, black, blue and yellow character pixels retain
    # their intended edge color instead of a pink fringe.
    alpha_unit = np.maximum(alpha / 255.0, 1.0 / 255.0)
    foreground = rgb.copy()
    foreground[:, :, 0] = (
        red - (1.0 - alpha_unit) * key[0]
    ) / alpha_unit
    foreground[:, :, 1] = (
        green - (1.0 - alpha_unit) * key[1]
    ) / alpha_unit
    foreground[:, :, 2] = (
        blue - (1.0 - alpha_unit) * key[2]
    ) / alpha_unit
    foreground = np.clip(foreground, 0, 255)

    alpha_before_cutoff = alpha.copy()
    alpha = np.where(alpha <= args.alpha_cutoff, 0, alpha)
    visible = alpha > 0
    rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.rint(foreground).astype(np.uint8)
    rgba[:, :, 3] = np.rint(alpha).astype(np.uint8)
    rgba[~visible, :3] = 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(args.output, optimize=True)
    report = {
        "ok": True,
        "input": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "dimensions": [rgba.shape[1], rgba.shape[0]],
        "method": "magenta-matte alpha recovery with RGB decontamination",
        "estimatedKeyRgb": [int(round(value)) for value in key],
        "estimatedKeyMagentaAmount": key_magenta_amount,
        "alphaCutoff": args.alpha_cutoff,
        "transparentPixels": int((alpha == 0).sum()),
        "partiallyTransparentPixels": int(((alpha > 0) & (alpha < 255)).sum()),
        "cutoffPixels": int(
            ((alpha_before_cutoff > 0) & (alpha_before_cutoff <= args.alpha_cutoff)).sum()
        ),
        "hiddenRgbPixels": int(
            ((rgba[:, :, 3] == 0) & np.any(rgba[:, :, :3] != 0, axis=2)).sum()
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
