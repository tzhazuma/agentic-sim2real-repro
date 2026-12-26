# -*- coding: utf-8 -*-
"""Contact sheet for the 16 extracted video frames."""
import os, math
from PIL import Image, ImageDraw, ImageFont, ImageOps

F_DIR = r"C:\Users\tzh03\Downloads\复现结果\实验室媒体批量建模\frames"
OUT = r"C:\Users\tzh03\Downloads\复现结果\实验室媒体批量建模\previews\输入总览_视频帧.jpg"
FONT = r"C:\Windows\Fonts\simhei.ttf"

frames = sorted(f for f in os.listdir(F_DIR) if f.endswith(".jpg"))
COLS, TW, TH, PAD, LH = 4, 480, 270, 6, 28
rows = math.ceil(len(frames) / COLS)
sheet = Image.new("RGB", (COLS * (TW + PAD) + PAD, rows * (TH + LH + PAD) + PAD + 32), (24, 24, 24))
dr = ImageDraw.Draw(sheet)
ft = ImageFont.truetype(FONT, 20)
fl = ImageFont.truetype(FONT, 17)
dr.text((PAD, 5), f"视频抽帧总览（4 视频 × 4 帧 = {len(frames)} 帧）", font=ft, fill=(255, 255, 120))
for i, fn in enumerate(frames):
    r, c = divmod(i, COLS)
    x = PAD + c * (TW + PAD)
    y = 32 + PAD + r * (TH + LH + PAD)
    im = ImageOps.fit(Image.open(os.path.join(F_DIR, fn)).convert("RGB"), (TW, TH), method=Image.Resampling.LANCZOS)
    sheet.paste(im, (x, y))
    dr.text((x + 2, y + TH + 3), fn.replace(".jpg", ""), font=fl, fill=(255, 255, 255))
sheet.save(OUT, quality=88)
print("saved", OUT, sheet.size)
