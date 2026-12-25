# -*- coding: utf-8 -*-
import json, os, xml.etree.ElementTree as ET
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

BASE_LOCAL = r"C:\Users\tzh03\piper_extract_local"
FONT = ImageFont.truetype(r"C:\Windows\Fonts\simhei.ttf", 15)
FONT_BIG = ImageFont.truetype(r"C:\Windows\Fonts\simhei.ttf", 18)

def render_clean_from_xml(xml_path, tmap=None, key=None, s0_states=None):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    wb = root.find("worldbody")
    for b in list(wb.findall("body")):
        if b.attrib.get("name") in ("baseL", "baseR"):
            wb.remove(b)
    act = root.find("actuator")
    if act is not None:
        root.remove(act)
    # drop sites left? none outside arms
    clean_dir = os.path.dirname(xml_path)
    tmp_path = os.path.join(clean_dir, "_clean_preview_tmp.xml")
    tree.write(tmp_path, encoding="utf-8", xml_declaration=True)
    m = mujoco.MjModel.from_xml_path(tmp_path)
    os.remove(tmp_path)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, width=640, height=480)
    r.update_scene(d, camera="topcam"); top_im = r.render()
    r.update_scene(d, camera="persp"); persp_im = r.render()
    return Image.fromarray(top_im), Image.fromarray(persp_im)

out_root = os.path.join(BASE_LOCAL, "..", "Downloads", "复现结果", "PiPER_PiPER数据集建模", "导出场景_待确认")
out_root = os.path.normpath(out_root)
tmap = {"towel":"fold_the_towel","tshirt":"fold_tshirt","handbox":"hand_blue_box","movebasket":"move_basket_together","bag":"put_block_in_bag","box":"put_block_in_box","basket2":"put_block_inside_basket","bread":"put_bread_inside_the_basket_new"}

fids = sorted([f for f in os.listdir(out_root) if f.endswith(".xml") and f[:2].isdigit()])
rows = []
for fid in fids:
    xml_path = os.path.join(out_root, fid)
    top_im, persp_im = render_clean_from_xml(xml_path)
    # find key from xml filename or manifest
    man = json.load(open(os.path.join(out_root, "scenes_manifest.json"), encoding="utf-8"))
    key = man["tasks"][fid[:-4]]["key"]
    tdir = tmap[key]
    real_top = Image.open(os.path.join(BASE_LOCAL, f"{tdir}_episode_000000", "top_s0.jpg")).convert("RGB")
    # save clean 3-panel
    comp = Image.new("RGB", (1920, 480))
    comp.paste(real_top, (0,0)); comp.paste(top_im, (640,0)); comp.paste(persp_im, (1280,0))
    dr = ImageDraw.Draw(comp)
    dr.rectangle([0,0,1919,26], fill=(0,0,0))
    dr.text((8, 4), f"{fid[:-4]}  真实视频顶视 s0", font=FONT, fill=(0,255,255))
    dr.text((648, 4), "MuJoCo 重建物体布局 顶视（隐藏机械臂以便核对）", font=FONT, fill=(0,255,255))
    dr.text((1288, 4), "MuJoCo 重建物体 三维斜视（空心容器/独立盒盖可见）", font=FONT, fill=(0,255,255))
    pdir = os.path.join(out_root, "预览对比图")
    comp.save(os.path.join(pdir, f"{fid[:-4]}_纯物体布局对比.jpg"), quality=92)
    rows.append((fid[:-4], real_top, top_im, persp_im))

for half in range(2):
    sh = Image.new("RGB", (1440, 1440), (15,15,15))
    dr = ImageDraw.Draw(sh)
    for r_i in range(4):
        fid, rt, mt, pt = rows[half*4 + r_i]
        for c_i, im in enumerate((rt, mt, pt)):
            th = im.resize((480, 360))
            x, y = c_i*480, r_i*360
            sh.paste(th, (x, y))
            dr.rectangle([x, y, x+479, y+20], fill=(0,0,0))
            tag = ["真实视频 s0", "重建物体顶视（无机械臂遮挡）", "重建物体三维斜视"][c_i]
            dr.text((x+5, y+2), f"{fid} | {tag}", font=FONT, fill=(255,255,0))
    sh.save(os.path.join(out_root, f"纯物体布局确认总览_{half+1}.jpg"), quality=92)

# Also regenerate generic ep1 preview images cleanly from existing XMLs (4-panel: real | clean top | full top with arms | clean persp)
gen_dir = r"C:\Users\tzh03\Downloads\复现结果\PiPER_PiPER数据集建模\通用工具_新图测试_ep1"
for i in range(2):
    xml_path = os.path.join(gen_dir, f"scene_{i:02d}.xml")
    top_clean, persp_clean = render_clean_from_xml(xml_path)
    real_im = Image.open(os.path.join(gen_dir, "_extracted_frames", f"input_{i:02d}.jpg")).convert("RGB")
    comp = Image.new("RGB", (1920, 480))
    comp.paste(real_im, (0,0)); comp.paste(top_clean, (640,0)); comp.paste(persp_clean, (1280,0))
    dr = ImageDraw.Draw(comp)
    dr.rectangle([0,0,1919,26], fill=(0,0,0))
    dr.text((8, 4), "输入真实图像（episode 1 未建模过的帧）", font=FONT, fill=(0,255,255))
    dr.text((648, 4), "通用工具自动建模 物体顶视（无机械臂遮挡）", font=FONT, fill=(0,255,255))
    dr.text((1288, 4), "MuJoCo 三维斜视（容器空心/尺寸来自 Gemini size_est_cm）", font=FONT, fill=(0,255,255))
    comp.save(os.path.join(gen_dir, f"scene_{i:02d}_纯物体布局对比.jpg"), quality=92)

print("Clean previews saved.")
