# -*- coding: utf-8 -*-
"""Build labelled contact sheets (overview) of all input photos so we can inspect them."""
import os, re, math
from PIL import Image, ImageDraw, ImageFont, ImageOps

IN_DIR = r"C:\Users\tzh03\Downloads\实验室视频"
OUT_DIR = r"C:\Users\tzh03\Downloads\复现结果\实验室媒体批量建模\previews"
FONT = r"C:\Windows\Fonts\simhei.ttf"
os.makedirs(OUT_DIR, exist_ok=True)


def photo_num(fn):
    m = re.search(r"_(\d+)_2\.jpg$", fn)
    return int(m.group(1)) if m else 10**9


photos = sorted([f for f in os.listdir(IN_DIR) if f.lower().endswith(".jpg")], key=photo_num)
print("photos:", len(photos))

COLS, ROWS = 5, 5
TW, TH = 480, 270
PAD = 6
LABEL_H = 30


def make_sheet(items, out_path, title):
    rows = math.ceil(len(items) / COLS)
    W = COLS * (TW + PAD) + PAD
    H = rows * (TH + LABEL_H + PAD) + PAD + 34
    sheet = Image.new("RGB", (W, H), (24, 24, 24))
    dr = ImageDraw.Draw(sheet)
    f_title = ImageFont.truetype(FONT, 20)
    f_lab = ImageFont.truetype(FONT, 18)
    dr.text((PAD, 6), title, font=f_title, fill=(255, 255, 120))
    for i, (fn, label, path) in enumerate(items):
        r, c = divmod(i, COLS)
        x = PAD + c * (TW + PAD)
        y = 34 + PAD + r * (TH + LABEL_H + PAD)
        im = Image.open(path).convert("RGB")
        im = ImageOps.fit(im, (TW, TH), method=Image.Resampling.LANCZOS)
        sheet.paste(im, (x, y))
        dr.text((x + 2, y + TH + 4), label, font=f_lab, fill=(255, 255, 255))
    sheet.save(out_path, quality=88)
    print("saved", out_path, sheet.size)


PER = 25
items = []
for i, fn in enumerate(photos):
    items.append((fn, f"#{i+1:02d}  {fn}", os.path.join(IN_DIR, fn)))

for si in range(0, len(items), PER):
    chunk = items[si:si + PER]
    make_sheet(chunk, os.path.join(OUT_DIR, f"输入总览_照片_{si//PER+1}.jpg"),
               f"输入照片总览 {si//PER+1}：第 {si+1}-{si+len(chunk)} 张（共 {len(items)} 张）")
