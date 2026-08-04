#!/usr/bin/env python3
"""Track DiMo's internal landmarks in every high-frame animation cell.

The previous pass stabilized the outer silhouette.  This audit deliberately
measures head/face motion relative to the lower body so that a stable alpha
bbox cannot hide one-frame facial or ear jumps.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "dimo-jitter-stabilization-run-20260803" / "frames" / "stabilized"
QA = ROOT / "qa"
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

# The forehead chevron is left of center in front-facing poses and near the
# center in side-facing runs.  Coordinates are normalized to the alpha bbox.
FOREHEAD_TARGET = {
    "running-right": (0.53, 0.23, 195.0),
    "running-left": (0.47, 0.23, 195.0),
    "running": (0.22, 0.28, 120.0),
}


@dataclass
class Component:
    area: int
    x: float
    y: float
    bbox: tuple[int, int, int, int]


def components(mask: np.ndarray, min_area: int = 1) -> list[Component]:
    """Small dependency-free 8-connected component finder."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    output: list[Component] = []
    for y0, x0 in np.argwhere(mask):
        if seen[y0, x0]:
            continue
        stack = [(int(y0), int(x0))]
        seen[y0, x0] = True
        count = 0
        sx = sy = 0.0
        min_x = max_x = int(x0)
        min_y = max_y = int(y0)
        while stack:
            y, x = stack.pop()
            count += 1
            sx += x
            sy += y
            min_x = min(min_x, x)
            max_x = max(max_x, x)
            min_y = min(min_y, y)
            max_y = max(max_y, y)
            for yy in range(max(0, y - 1), min(h, y + 2)):
                for xx in range(max(0, x - 1), min(w, x + 2)):
                    if mask[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
        if count >= min_area:
            output.append(Component(count, sx / count, sy / count, (min_x, min_y, max_x, max_y)))
    return output


def weighted_centroid(mask: np.ndarray, weights: np.ndarray) -> tuple[float, float] | None:
    selected = weights * mask
    mass = float(selected.sum())
    if mass <= 0:
        return None
    ys, xs = np.indices(mask.shape)
    return (float((xs * selected).sum() / mass), float((ys * selected).sum() / mass))


def alpha_bbox(alpha: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(alpha > 8)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def select_forehead(
    state: str,
    comps: list[Component],
    bbox: tuple[int, int, int, int],
) -> Component | None:
    left, top, right, bottom = bbox
    bw = max(1, right - left + 1)
    bh = max(1, bottom - top + 1)
    target_x, target_y, target_area = FOREHEAD_TARGET.get(state, (0.20, 0.29, 120.0))
    candidates: list[tuple[float, Component]] = []
    for comp in comps:
        nx = (comp.x - left) / bw
        ny = (comp.y - top) / bh
        if not (35 <= comp.area <= 330 and 0.08 <= ny <= 0.62):
            continue
        if state not in ("running-right", "running-left") and nx > 0.50:
            continue
        score = (
            6.0 * abs(nx - target_x)
            + 5.0 * abs(ny - target_y)
            + 0.70 * abs(math.log(max(comp.area, 1) / target_area))
        )
        candidates.append((score, comp))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def select_face(
    comps: list[Component],
    forehead: Component | None,
    state: str,
) -> Component | None:
    if not comps:
        return None
    if forehead is None:
        return max(comps, key=lambda comp: comp.area)
    direction = 0
    if state == "running-right":
        direction = 1
    elif state == "running-left":
        direction = -1
    target_x = forehead.x + direction * 13 + (20 if direction == 0 else 0)
    target_y = forehead.y + 32
    viable = [comp for comp in comps if comp.area >= 35 and comp.y >= forehead.y - 12]
    if not viable:
        return None
    return min(
        viable,
        key=lambda comp: math.hypot(comp.x - target_x, comp.y - target_y)
        + 0.012 * abs(comp.area - 280),
    )


def inspect_frame(path: Path, state: str, index: int) -> tuple[dict, Image.Image]:
    image = Image.open(path).convert("RGBA")
    rgba = np.asarray(image, dtype=np.uint8)
    rgb = rgba[:, :, :3].astype(np.int16)
    alpha = rgba[:, :, 3].astype(np.float64)
    visible = alpha > 8
    bbox = alpha_bbox(alpha)
    left, top, right, bottom = bbox
    bw = right - left + 1
    bh = bottom - top + 1

    # Saturated yellow is present on the forehead, ear tips and eyes.  Spatial
    # scoring above distinguishes the central forehead chevron from those.
    yellow = (
        (alpha > 64)
        & (rgb[:, :, 0] > 175)
        & (rgb[:, :, 1] > 105)
        & (rgb[:, :, 2] < 165)
        & (rgb[:, :, 0] > rgb[:, :, 2] + 35)
        & (rgb[:, :, 1] > rgb[:, :, 2] + 8)
    )
    yellow_comps = components(yellow, min_area=12)
    forehead = select_forehead(state, yellow_comps, bbox)

    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    pale = (
        (alpha > 72)
        & (rgb[:, :, 0] > 100)
        & (rgb[:, :, 1] > 92)
        & (rgb[:, :, 2] > 78)
        & (chroma < 72)
    )
    pale &= np.indices(pale.shape)[0] <= top + int(0.72 * bh)
    pale_comps = components(pale, min_area=25)
    face = select_face(pale_comps, forehead, state)

    ys, xs = np.indices(visible.shape)
    lower_mask = visible & (ys >= top + 0.61 * bh)
    body = weighted_centroid(lower_mask, alpha)
    upper_mask = visible & (ys <= top + 0.56 * bh)
    if forehead is not None:
        upper_mask &= (
            (xs >= forehead.x - 72)
            & (xs <= forehead.x + 78)
            & (ys >= forehead.y - 55)
            & (ys <= forehead.y + 78)
        )
    upper = weighted_centroid(upper_mask, alpha)
    full = weighted_centroid(visible, alpha)

    bottom_band = visible & (ys >= bottom - 5)
    bottom_x = weighted_centroid(bottom_band, alpha)
    alpha_mass = float(alpha.sum() / 255.0)
    record = {
        "state": state,
        "frame": index,
        "file": str(path),
        "bbox": list(bbox),
        "bbox_width": bw,
        "bbox_height": bh,
        "alpha_area": int(visible.sum()),
        "alpha_mass": alpha_mass,
        "centroid": list(full) if full else None,
        "body": list(body) if body else None,
        "upper": list(upper) if upper else None,
        "bottom_x": bottom_x[0] if bottom_x else None,
        "bottom": bottom,
        "forehead": [forehead.x, forehead.y] if forehead else None,
        "forehead_area": forehead.area if forehead else None,
        "face": [face.x, face.y] if face else None,
        "face_area": face.area if face else None,
        "yellow_candidates": [
            {"area": c.area, "center": [c.x, c.y], "bbox": list(c.bbox)} for c in yellow_comps
        ],
    }
    for prefix, point in (("forehead", record["forehead"]), ("face", record["face"]), ("upper", record["upper"])):
        if point is not None and body is not None:
            record[f"{prefix}_body_x"] = point[0] - body[0]
            record[f"{prefix}_body_y"] = point[1] - body[1]
        else:
            record[f"{prefix}_body_x"] = None
            record[f"{prefix}_body_y"] = None
    return record, image


def robust_stats(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    median = float(np.median(array))
    mad = float(np.median(np.abs(array - median)))
    return median, max(1.4826 * mad, 0.18)


def add_temporal_scores(records: list[dict]) -> dict:
    n = len(records)
    metric_groups = {
        "forehead_body_jerk": ("forehead_body_x", "forehead_body_y"),
        "face_body_jerk": ("face_body_x", "face_body_y"),
        "upper_body_jerk": ("upper_body_x", "upper_body_y"),
    }
    raw: dict[str, list[float]] = {name: [] for name in metric_groups}
    raw.update({"bbox_size_jerk": [], "mass_jerk_pct": [], "bottom_jerk": []})

    def scalar(i: int, key: str) -> float:
        value = records[i][key]
        return float(value) if value is not None else float("nan")

    for i, record in enumerate(records):
        prev_i = (i - 1) % n
        next_i = (i + 1) % n
        for output, (x_key, y_key) in metric_groups.items():
            coords = []
            for key in (x_key, y_key):
                coords.append(scalar(prev_i, key) - 2 * scalar(i, key) + scalar(next_i, key))
            value = float(math.hypot(*coords)) if all(math.isfinite(v) for v in coords) else 999.0
            raw[output].append(value)
        width_jerk = scalar(prev_i, "bbox_width") - 2 * scalar(i, "bbox_width") + scalar(next_i, "bbox_width")
        height_jerk = scalar(prev_i, "bbox_height") - 2 * scalar(i, "bbox_height") + scalar(next_i, "bbox_height")
        raw["bbox_size_jerk"].append(float(math.hypot(width_jerk, height_jerk)))
        mass_jerk = scalar(prev_i, "alpha_mass") - 2 * scalar(i, "alpha_mass") + scalar(next_i, "alpha_mass")
        raw["mass_jerk_pct"].append(abs(mass_jerk) / max(1.0, scalar(i, "alpha_mass")) * 100)
        bottom_jerk = scalar(prev_i, "bottom") - 2 * scalar(i, "bottom") + scalar(next_i, "bottom")
        raw["bottom_jerk"].append(abs(bottom_jerk))

    stats = {}
    # Local head/face position dominates perceived jitter.  Silhouette metrics
    # remain useful, but receive a lower weight because they change legitimately
    # during jumping and review gestures.
    weights = {
        "forehead_body_jerk": 1.00,
        "face_body_jerk": 0.90,
        "upper_body_jerk": 0.85,
        "bbox_size_jerk": 0.45,
        "mass_jerk_pct": 0.45,
        "bottom_jerk": 0.35,
    }
    for name, values in raw.items():
        finite = [v for v in values if math.isfinite(v) and v < 900]
        median, scale = robust_stats(finite)
        stats[name] = {"median": median, "robust_scale": scale}
        for record, value in zip(records, values):
            z = max(0.0, (value - median) / scale) if value < 900 else 99.0
            record[name] = value
            record[f"{name}_z"] = z
            record.setdefault("score_components", {})[name] = weights[name] * z

    for record in records:
        components_score = record["score_components"]
        ranked = sorted(components_score.items(), key=lambda item: item[1], reverse=True)
        record["jitter_score"] = ranked[0][1]
        record["secondary_score"] = ranked[1][1]
        record["primary_cause"] = ranked[0][0]
        # Require either one strong measurement or two independent moderate
        # measurements.  This avoids calling a deliberate fast gesture jitter.
        record["flagged"] = record["jitter_score"] >= 4.2 or (
            record["jitter_score"] >= 2.8 and record["secondary_score"] >= 2.2
        )
    return stats


def draw_marker(draw: ImageDraw.ImageDraw, point: list[float] | None, color: tuple[int, int, int, int]) -> None:
    if point is None:
        return
    x, y = point
    draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline=(0, 0, 0, 255), width=1)


def make_state_sheet(state: str, records: list[dict], images: list[Image.Image]) -> Path:
    cols = 8
    thumb_w, thumb_h = 192, 208
    label_h = 27
    rows = math.ceil(len(records) / cols)
    sheet = Image.new("RGBA", (cols * thumb_w, rows * (thumb_h + label_h)), (22, 25, 32, 255))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, (record, source) in enumerate(zip(records, images)):
        col = index % cols
        row = index // cols
        x0 = col * thumb_w
        y0 = row * (thumb_h + label_h)
        annotated = source.copy()
        local = ImageDraw.Draw(annotated)
        draw_marker(local, record["forehead"], (255, 221, 50, 255))
        draw_marker(local, record["face"], (75, 230, 126, 255))
        draw_marker(local, record["body"], (50, 220, 245, 255))
        border = (255, 72, 72, 255) if record["flagged"] else (72, 88, 110, 255)
        local.rectangle((1, 1, thumb_w - 2, thumb_h - 2), outline=border, width=3 if record["flagged"] else 1)
        sheet.alpha_composite(annotated, (x0, y0))
        label = f"{state} {index:02d}  J={record['jitter_score']:.1f}"
        draw.text((x0 + 5, y0 + thumb_h + 5), label, fill=border, font=font)
    out = QA / f"all-frames-{state}.png"
    sheet.convert("RGB").save(out, quality=96)
    return out


def make_outlier_sheet(all_records: list[dict], image_map: dict[tuple[str, int], Image.Image]) -> Path:
    chosen = sorted(all_records, key=lambda record: record["jitter_score"], reverse=True)[:48]
    cols = 6
    cell_w, cell_h = 192, 244
    rows = math.ceil(len(chosen) / cols)
    sheet = Image.new("RGBA", (cols * cell_w, rows * cell_h), (18, 21, 28, 255))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, record in enumerate(chosen):
        x0 = (index % cols) * cell_w
        y0 = (index // cols) * cell_h
        image = image_map[(record["state"], record["frame"])].copy()
        local = ImageDraw.Draw(image)
        draw_marker(local, record["forehead"], (255, 221, 50, 255))
        draw_marker(local, record["face"], (75, 230, 126, 255))
        draw_marker(local, record["body"], (50, 220, 245, 255))
        local.rectangle((1, 1, 190, 206), outline=(255, 72, 72, 255), width=3)
        sheet.alpha_composite(image, (x0, y0))
        label1 = f"{record['state']} {record['frame']:02d}  J={record['jitter_score']:.1f}"
        label2 = record["primary_cause"].replace("_jerk", "")[:25]
        draw.text((x0 + 4, y0 + 211), label1, fill=(255, 196, 196, 255), font=font)
        draw.text((x0 + 4, y0 + 226), label2, fill=(190, 200, 215, 255), font=font)
    out = QA / "top-48-structural-outliers.png"
    sheet.convert("RGB").save(out, quality=96)
    return out


def main() -> None:
    global SOURCE, QA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--qa-dir", type=Path, default=QA)
    parser.add_argument("--state", choices=STATES, action="append")
    args = parser.parse_args()
    SOURCE = args.source
    QA = args.qa_dir
    states = tuple(args.state) if args.state else STATES
    QA.mkdir(parents=True, exist_ok=True)
    all_records: list[dict] = []
    state_summaries = {}
    image_map: dict[tuple[str, int], Image.Image] = {}
    for state in states:
        paths = sorted((SOURCE / state).glob("frame-*.png"))
        records = []
        images = []
        for index, path in enumerate(paths):
            record, image = inspect_frame(path, state, index)
            records.append(record)
            images.append(image)
            image_map[(state, index)] = image
        stats = add_temporal_scores(records)
        make_state_sheet(state, records, images)
        flagged = [record for record in records if record["flagged"]]
        state_summaries[state] = {
            "frame_count": len(records),
            "flagged_count": len(flagged),
            "flagged_frames": [record["frame"] for record in flagged],
            "top_frames": [
                {
                    "frame": record["frame"],
                    "score": round(record["jitter_score"], 3),
                    "cause": record["primary_cause"],
                }
                for record in sorted(records, key=lambda item: item["jitter_score"], reverse=True)[:10]
            ],
            "robust_stats": stats,
        }
        all_records.extend(records)

    make_outlier_sheet(all_records, image_map)
    report = {
        "source": str(SOURCE),
        "frame_count": len(all_records),
        "states": state_summaries,
        "flagged_total": sum(1 for record in all_records if record["flagged"]),
        "records": all_records,
    }
    report_path = QA / "frame-by-frame-structural-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(report_path),
        "frame_count": report["frame_count"],
        "flagged_total": report["flagged_total"],
        "states": {
            state: {
                "flagged": summary["flagged_frames"],
                "top": summary["top_frames"][:5],
            }
            for state, summary in state_summaries.items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
