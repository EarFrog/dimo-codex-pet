#!/usr/bin/env python3
"""Prepare and recombine the small RIFE alpha-handling test."""

from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
FRAMES = ROOT / "frames"
KEYS = FRAMES / "repaired-keyframes" / "waiting"


def prepare() -> None:
    for index in (6, 7, 8, 9):
        with Image.open(KEYS / f"frame-{index:02d}.png") as opened:
            alpha = np.asarray(opened.convert("RGBA"))[:, :, 3]
        Image.fromarray(np.repeat(alpha[:, :, None], 3, axis=2), "RGB").save(
            FRAMES / f"rife-alpha-key-{index:02d}.png"
        )


def combine() -> None:
    for pair in ("06-07", "08-09"):
        for step in (1, 2):
            with Image.open(FRAMES / f"rife-waiting-{pair}-t{step}.png") as opened:
                premultiplied = np.asarray(opened.convert("RGB"), dtype=np.float32)
            with Image.open(FRAMES / f"rife-alpha-{pair}-t{step}.png") as opened:
                alpha = np.asarray(opened.convert("RGB"), dtype=np.float32)[:, :, 0]
            rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
            visible = alpha > 2
            rgba[:, :, 3] = np.rint(alpha).astype(np.uint8)
            rgba[visible, :3] = np.clip(
                np.rint(premultiplied[visible] * 255.0 / alpha[visible, None]),
                0,
                255,
            ).astype(np.uint8)
            Image.fromarray(rgba, "RGBA").save(
                FRAMES / f"rife-rgba-{pair}-t{step}.png",
                optimize=True,
            )


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2 or sys.argv[1] not in {"prepare", "combine"}:
        raise SystemExit("usage: prepare_rife_alpha_test.py prepare|combine")
    if sys.argv[1] == "prepare":
        prepare()
    else:
        combine()
