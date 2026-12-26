# -*- coding: utf-8 -*-
"""Create 4 overview sheets of all 101 input frames with bbox overlays + cluster labels."""
import os, sys, json, math
from PIL import Image, ImageDraw, ImageFont, ImageOps

OUT_DIR = r"C:\Users\tzh03\Downloads\复现结果\实验室媒体批量建模"
IN_DIR = r"C:\Users\tzh03\Downloads\实验室视频"
FRAME_DIR = os.path.join(OUT_DIR, "frames")
PREV_DIR = os.path.join(OUT_DIR, "previews")
FONT = r"C:\Windows\Fonts\simhei.ttf"

index = json.load(open(os.path.join(OUT_DIR, "file_index.json"), encoding="utf-8"))
items = index["items"]

COLS, ROWS = 5, 6
TW, TH = 480, 270
PAD = 6
LABEL_H = 26
PER_SHEET = 25  # 5x5 per sheet -> 5 sheets for 101? we force 4 sheets of 26 with 5x6 grid
PER_SHEET = 26

ROLE_COLORS = {
    "held": (255, 80, 80),
    "goal_container": (80, 180, 255),
    "target": (255, 220, 60),
    "other": (120, 255, 120),
}
ROLE_MAP_ZH = {"held_object": "held", "goal_container": "goal_container", "target": "target", "support": "other", "tool": "other", "obstacle_or_other": "other"}


def sheet(items_chunk, si, total_sheets):
    rows = math.ceil(len(items_chunk) / COLS)
    W = COLS * (TW + PAD) + PAD
    H = 40 + rows * (TH + LABEL_H + PAD) + PAD
    sh = Image.new("RGB", (W, H), (20, 20, 20))
    dr = ImageDraw.Draw(sh)
    ft = ImageFont.truetype(FONT, 22)
    fl = ImageFont.truetype(FONT, 16)
    fs = ImageFont.truetype(FONT, 12)
    title = f"全部 101 张输入图识别框总览 {si+1}/{total_sheets}（第 {si*PER_SHEET+1}-{si*PER_SHEET+len(items_chunk)} 项）  框色: 红=手持/held  蓝=目标容器  黄=目标物  绿=其他"
    dr.text((8, 8), title, font=ft, fill=(255, 255, 120))
    for i, it in enumerate(items_chunk):
        r, c = divmod(i, COLS)
        x = PAD + c * (TW + PAD)
        y = 40 + PAD + r * (TH + LABEL_H + PAD)
        if it["media_type"] == "photo":
            p = os.path.join(IN_DIR, it["input_file"])
        else:
            p = os.path.join(FRAME_DIR, it["input_file"])
        im = Image.open(p).convert("RGB")
        im = im.resize((TW, TH), Image.Resampling.LANCZOS)
        sh.paste(im, (x, y))
        # draw boxes
        for o in it.get("objects") or []:
            bb = o.get("bbox_1000")
            if not bb or len(bb) != 4:
                continue
            if o.get("held"):
                rk = "held"
            else:
                rk = ROLE_MAP_ZH.get(str(o.get("role", "other")), "other")
                if rk not in ROLE_COLORS:
                    rk = "other"
            col = ROLE_COLORS[rk]
            x1, y1, x2, y2 = [float(v) / 1000.0 for v in bb]
            # clamp
            x1, x2 = sorted((max(0, min(1, x1)), max(0, min(1, x2))))
            y1, y2 = sorted((max(0, min(1, y1)), max(0, min(1, y2))))
            rect = [x + x1 * TW, y + y1 * TH, x + x2 * TW, y + y2 * TH]
            dr.rectangle(rect, outline=col, width=2)
            oid = str(o.get("id") or "")[:18]
            tw = dr.textlength(oid, font=fs)
            ty = max(y, rect[1] - 14)
            dr.rectangle([rect[0], ty, rect[0] + tw + 4, ty + 14], fill=(0, 0, 0))
            dr.text((rect[0] + 2, ty), oid, font=fs, fill=col)
        cid = it.get("cluster_id") or "?"
        star = "★" if it.get("is_scene_representative") else ""
        lab = f"#{it['index']+1:03d} {it['key']} [{cid}]{star} {it['scene_summary_zh'] or ''}"
        dr.text((x + 2, y + TH + 4), lab[:46], font=fl, fill=(255, 255, 255) if not star else (255, 235, 130))
    out = os.path.join(PREV_DIR, f"输入总览_带框_{si+1}.jpg")
    sh.save(out, quality=88)
    print("saved", out, sh.size, "items", len(items_chunk))


def main():
    # remove old plain input overview sheets? keep them (they are input-only). New bbox sheets numbered separately.
    chunks = [items[i:i + PER_SHEET] for i in range(0, len(items), PER_SHEET)]
    for si, ch in enumerate(chunks):
        sheet(ch, si, len(chunks))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
