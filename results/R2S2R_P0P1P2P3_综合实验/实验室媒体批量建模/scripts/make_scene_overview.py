# -*- coding: utf-8 -*-
"""Contact sheet of all 20 scene comparison images."""
import os, glob, math
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = r"C:\Users\tzh03\Downloads\复现结果\实验室媒体批量建模"
PREV = os.path.join(OUT_DIR, "previews")
FONT = r"C:\Windows\Fonts\simhei.ttf"

files = sorted(glob.glob(os.path.join(PREV, "compare_C*.jpg")))
COLS = 2
PW, PH = 960, 218
ROWS = math.ceil(len(files) / COLS)
sheet = Image.new("RGB", (COLS * PW + (COLS - 1) * 8, ROWS * (PH + 8) + 44), (16, 16, 16))
dr = ImageDraw.Draw(sheet)
ft = ImageFont.truetype(FONT, 22)
dr.text((10, 8), f"全部生成场景对比图总览（{len(files)} 个代表场景：左=原图，中/右=MuJoCo 重建渲染）", font=ft, fill=(255, 255, 120))
for i, f in enumerate(files):
    im = Image.open(f).convert("RGB").resize((PW, PH), Image.Resampling.LANCZOS)
    r, c = divmod(i, COLS)
    sheet.paste(im, (c * (PW + 8), 44 + r * (PH + 8)))
out = os.path.join(PREV, "全部场景对比总览.jpg")
sheet.save(out, quality=88)
print("saved", out, sheet.size, "n", len(files))
