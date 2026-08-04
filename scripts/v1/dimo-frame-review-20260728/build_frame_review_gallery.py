#!/usr/bin/env python3
"""Build a local, numbered review gallery for every Dimo action frame."""

from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CELL_SIZE = (192, 208)
STATE_META = {
    "idle": ("待机", "12 帧"),
    "waving": ("挥手", "8 帧"),
    "jumping": ("跳跃", "10 帧"),
    "waiting": ("等待 / 需要输入", "12 帧"),
    "running": ("工作中", "12 帧"),
    "running-right": ("向右移动", "16 帧"),
    "running-left": ("向左移动", "16 帧"),
    "failed": ("失败", "16 帧"),
    "review": ("检查 / 审阅", "12 帧"),
}


def checker(size: tuple[int, int], tile: int = 12) -> Image.Image:
    image = Image.new("RGBA", size)
    draw = ImageDraw.Draw(image)
    colors = ("#252525", "#414141")
    for y in range(0, size[1], tile):
        for x in range(0, size[0], tile):
            draw.rectangle(
                (x, y, x + tile - 1, y + tile - 1),
                fill=colors[(x // tile + y // tile) % 2],
            )
    return image


def make_contact_sheet(
    state: str,
    paths: list[Path],
    output: Path,
) -> None:
    columns = 4
    rows = (len(paths) + columns - 1) // columns
    label_height = 30
    sheet = Image.new(
        "RGB",
        (columns * CELL_SIZE[0], rows * (CELL_SIZE[1] + label_height)),
        "#171717",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=14)
    for index, path in enumerate(paths):
        with Image.open(path) as opened:
            frame = opened.convert("RGBA")
        card = checker(CELL_SIZE)
        card.alpha_composite(frame)
        x = (index % columns) * CELL_SIZE[0]
        y = (index // columns) * (CELL_SIZE[1] + label_height)
        sheet.paste(card.convert("RGB"), (x, y + label_height))
        kind = "source" if index % 2 == 0 else "midpoint"
        draw.text(
            (x + 6, y + 7),
            f"{state}-{index:02d}  {kind}",
            fill="white",
            font=font,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state",
        action="append",
        required=True,
        help="STATE=FRAME_DIRECTORY",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    state_dirs: dict[str, Path] = {}
    for value in args.state:
        state, directory = value.split("=", 1)
        state_dirs[state] = Path(directory)
    if list(state_dirs) != list(STATE_META):
        raise SystemExit(
            f"state order mismatch: expected {list(STATE_META)}, "
            f"got {list(state_dirs)}"
        )

    assets_root = args.output_dir / "assets"
    contacts_root = args.output_dir / "contact-sheets"
    manifest: dict[str, object] = {
        "ok": True,
        "cellSize": list(CELL_SIZE),
        "totalFrames": 0,
        "states": {},
    }
    sections: list[str] = []
    nav_items: list[str] = []

    for state, directory in state_dirs.items():
        paths = sorted(directory.glob("frame-*.png"))
        if not paths:
            raise SystemExit(f"{directory}: no frames")
        expected_text = STATE_META[state][1]
        expected_count = int(expected_text.split()[0])
        if len(paths) != expected_count:
            raise SystemExit(
                f"{state}: expected {expected_count}, found {len(paths)}"
            )

        state_assets = assets_root / state
        state_assets.mkdir(parents=True, exist_ok=True)
        copied_paths: list[Path] = []
        cards: list[str] = []
        frame_records: list[dict[str, object]] = []
        for index, source in enumerate(paths):
            destination = state_assets / f"{state}-{index:02d}.png"
            shutil.copy2(source, destination)
            with Image.open(destination) as opened:
                if opened.size != CELL_SIZE:
                    raise SystemExit(
                        f"{destination}: expected {CELL_SIZE}, got {opened.size}"
                    )
            copied_paths.append(destination)
            kind = "source" if index % 2 == 0 else "midpoint"
            frame_id = f"{state}-{index:02d}"
            relative_image = f"assets/{state}/{destination.name}"
            cards.append(
                f"""
                <article class="frame-card" data-frame="{frame_id}"
                         data-kind="{kind}" tabindex="0"
                         aria-label="{frame_id}">
                  <div class="frame-id">{frame_id}</div>
                  <div class="frame-kind">{kind}</div>
                  <div class="frame-image">
                    <img src="{relative_image}" width="192" height="208"
                         alt="{frame_id}">
                  </div>
                  <a class="open-original" href="{relative_image}"
                     target="_blank">查看原图</a>
                </article>
                """
            )
            frame_records.append(
                {
                    "id": frame_id,
                    "index": index,
                    "kind": kind,
                    "source": str(source.resolve()),
                    "reviewImage": str(destination.resolve()),
                }
            )

        contact = contacts_root / f"{state}.png"
        make_contact_sheet(state, copied_paths, contact)
        chinese_name, count_text = STATE_META[state]
        nav_items.append(
            f'<a href="#{state}">{html.escape(chinese_name)}</a>'
        )
        sections.append(
            f"""
            <section class="state-section" id="{state}">
              <header class="state-header">
                <div>
                  <h2>{html.escape(chinese_name)}</h2>
                  <p>{state} · {count_text}</p>
                </div>
                <a href="contact-sheets/{state}.png" target="_blank">
                  打开本组总览图
                </a>
              </header>
              <div class="frame-grid">
                {''.join(cards)}
              </div>
            </section>
            """
        )
        manifest["states"][state] = {
            "displayName": chinese_name,
            "frameCount": len(paths),
            "contactSheet": str(contact.resolve()),
            "frames": frame_records,
        }
        manifest["totalFrames"] += len(paths)

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>迪莫逐帧问题标注</title>
  <style>
    :root {{
      color-scheme: dark;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #111;
      color: #f5f5f5;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: #111; }}
    .topbar {{
      position: sticky; top: 0; z-index: 20;
      padding: 16px 20px; background: rgba(17,17,17,.96);
      border-bottom: 1px solid #333; backdrop-filter: blur(12px);
    }}
    h1 {{ margin: 0 0 6px; font-size: 24px; }}
    .help {{ margin: 0; color: #bbb; }}
    nav {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }}
    nav a, .state-header a, .open-original {{
      color: #8ac7ff; text-decoration: none;
    }}
    nav a {{
      padding: 6px 10px; border-radius: 999px; background: #222;
    }}
    main {{ padding: 18px 20px 110px; }}
    .state-section {{
      scroll-margin-top: 130px; margin: 0 auto 34px; max-width: 1560px;
    }}
    .state-header {{
      display: flex; justify-content: space-between; align-items: end;
      gap: 20px; margin-bottom: 12px;
    }}
    .state-header h2 {{ margin: 0; font-size: 22px; }}
    .state-header p {{ margin: 4px 0 0; color: #999; }}
    .frame-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
      gap: 12px;
    }}
    .frame-card {{
      position: relative; padding: 10px; border: 2px solid #303030;
      border-radius: 14px; background: #1b1b1b; cursor: pointer;
      outline: none; transition: border-color .15s, transform .15s;
    }}
    .frame-card:hover, .frame-card:focus {{
      border-color: #777; transform: translateY(-1px);
    }}
    .frame-card.selected {{
      border-color: #ff5757; box-shadow: 0 0 0 2px rgba(255,87,87,.2);
    }}
    .frame-id {{ font-weight: 750; font-size: 18px; }}
    .frame-kind {{
      position: absolute; right: 10px; top: 11px;
      color: #aaa; font-size: 13px;
    }}
    .frame-image {{
      display: grid; place-items: center; margin: 9px 0;
      min-height: 312px; border-radius: 10px;
      background-color: #333;
      background-image:
        linear-gradient(45deg, #444 25%, transparent 25%),
        linear-gradient(-45deg, #444 25%, transparent 25%),
        linear-gradient(45deg, transparent 75%, #444 75%),
        linear-gradient(-45deg, transparent 75%, #444 75%);
      background-size: 24px 24px;
      background-position: 0 0, 0 12px, 12px -12px, -12px 0;
      overflow: hidden;
    }}
    .frame-image img {{
      width: 288px; height: 312px; object-fit: contain;
      image-rendering: auto;
    }}
    .open-original {{
      display: inline-block; padding: 5px 2px;
    }}
    .selection-bar {{
      position: fixed; left: 50%; bottom: 18px; z-index: 30;
      transform: translateX(-50%); display: flex; align-items: center;
      gap: 12px; width: min(920px, calc(100% - 30px));
      padding: 12px 14px; border: 1px solid #444; border-radius: 14px;
      background: rgba(28,28,28,.97); box-shadow: 0 12px 40px #000;
    }}
    #selection {{ flex: 1; color: #ddd; overflow-wrap: anywhere; }}
    button {{
      border: 0; border-radius: 10px; padding: 9px 13px;
      background: #4aa3ff; color: #07111b; font-weight: 700; cursor: pointer;
    }}
    button.secondary {{ background: #333; color: #ddd; }}
  </style>
</head>
<body>
  <header class="topbar">
    <h1>迪莫逐帧问题标注 · {manifest["totalFrames"]} 张</h1>
    <p class="help">
      点击有问题的图片，底部会汇总帧号；然后点“复制帧号”发给我。
      source 是原关键帧，midpoint 是补间帧。
    </p>
    <nav>{''.join(nav_items)}</nav>
  </header>
  <main>{''.join(sections)}</main>
  <aside class="selection-bar">
    <div id="selection">尚未选择问题帧</div>
    <button class="secondary" id="clear">清空</button>
    <button id="copy">复制帧号</button>
  </aside>
  <script>
    const selected = new Set();
    const selection = document.querySelector("#selection");
    function updateSelection() {{
      const ids = [...selected].sort();
      selection.textContent = ids.length
        ? `已选择 ${{ids.length}} 张：${{ids.join("、")}}`
        : "尚未选择问题帧";
    }}
    function toggleCard(card) {{
      const id = card.dataset.frame;
      if (selected.has(id)) selected.delete(id);
      else selected.add(id);
      card.classList.toggle("selected", selected.has(id));
      updateSelection();
    }}
    document.querySelectorAll(".frame-card").forEach((card) => {{
      card.addEventListener("click", (event) => {{
        if (event.target.closest("a")) return;
        toggleCard(card);
      }});
      card.addEventListener("keydown", (event) => {{
        if (event.key === " " || event.key === "Enter") {{
          event.preventDefault();
          toggleCard(card);
        }}
      }});
    }});
    document.querySelector("#clear").addEventListener("click", () => {{
      selected.clear();
      document.querySelectorAll(".frame-card.selected")
        .forEach((card) => card.classList.remove("selected"));
      updateSelection();
    }});
    document.querySelector("#copy").addEventListener("click", async () => {{
      const ids = [...selected].sort();
      const text = ids.length
        ? `有问题的帧：${{ids.join("、")}}`
        : "尚未选择问题帧";
      await navigator.clipboard.writeText(text);
      const button = document.querySelector("#copy");
      button.textContent = "已复制";
      setTimeout(() => button.textContent = "复制帧号", 1200);
    }});
  </script>
</body>
</html>
"""

    args.output_dir.mkdir(parents=True, exist_ok=True)
    index = args.output_dir / "index.html"
    index.write_text(page, encoding="utf-8")
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "ok": True,
                "index": str(index.resolve()),
                "manifest": str(manifest_path.resolve()),
                "totalFrames": manifest["totalFrames"],
                "stateCount": len(manifest["states"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
