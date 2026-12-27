# -*- coding: utf-8 -*-
"""Render representative disturbed-condition comparisons:
B1 open-loop (fails) vs H_full closed-loop (succeeds) on the same instruction."""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from hierarchical_agent import HierarchicalAgent

FIG = os.path.join(ROOT, "figs")


def font(sz=22):
    for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def compose(pairs, out_name, title):
    ims = [(im, cap, ok) for im, cap, ok in pairs]
    w, h = ims[0][0].size
    banner = 64
    cap_h = 46
    canvas = Image.new("RGB", (w * len(ims), h + banner + cap_h), (245, 245, 245))
    dr = ImageDraw.Draw(canvas)
    dr.rectangle([0, 0, canvas.width, banner], fill=(30, 35, 45))
    dr.text((18, 14), title, fill=(255, 255, 255), font=font(26))
    for i, (im, cap, ok) in enumerate(ims):
        canvas.paste(im, (i * w, banner))
        color = (20, 120, 40) if ok else (190, 30, 30)
        dr.rectangle([i * w, banner + h, (i + 1) * w, banner + h + cap_h], fill=color)
        dr.text((i * w + 14, banner + h + 8), cap, fill=(255, 255, 255), font=font(22))
    out = os.path.join(FIG, out_name)
    canvas.save(out)
    return out


def main():
    tasks = {t["id"]: t for t in json.load(open(os.path.join(ROOT, "testset.json"), encoding="utf-8"))}
    vlm = json.load(open(os.path.join(ROOT, "dsl_outputs", "vlm_outputs_148.json"), encoding="utf-8"))
    lora_raw = {r["id"]: r["raw"] for r in vlm["lora"]["results"]}
    agent = HierarchicalAgent()
    tmp = os.path.join(ROOT, "data", "snaps")
    os.makedirs(tmp, exist_ok=True)
    report = {}
    for tid, out_name, title in (
        ("ht_03", "compare_inside_disturbed.png",
         "Disturbed condition | inside_single (ht_03): put orange_block into white_basket"),
        ("ht_44", "compare_handoff_disturbed.png",
         "Disturbed condition | handoff (ht_44): L picks blue_box -> HANDOFF_TO_R -> R places at ABS target"),
    ):
        t = tasks[tid]
        raw = lora_raw[tid]
        seed = int(tid.split("_")[1])
        r_open = agent.run_instruction(t["instruction"], t, use_closed_loop=False,
                                       raw_dsl=raw, teacher_dsl=t["teacher_dsl"],
                                       condition="disturbed", episode_seed=seed,
                                       snapshot_prefix=os.path.join(tmp, tid + "_open"))
        r_closed = agent.run_instruction(t["instruction"], t, use_closed_loop=True,
                                         raw_dsl=raw, teacher_dsl=t["teacher_dsl"],
                                         condition="disturbed", episode_seed=seed,
                                         snapshot_prefix=os.path.join(tmp, tid + "_closed"))
        pairs = []
        for r, tag in ((r_open, "B1 VLM+open-loop"), (r_closed, "H_full VLM+closed-loop")):
            im = Image.open(r["snapshots"]["topcam"]).convert("RGB")
            if tag.startswith("B1"):
                cap = "%s: FAIL (%s) | goal achieved: %s" % (tag, r["stage"], [g["achieved"] for g in r["goals"]])
            else:
                cap = "%s: SUCCESS | goal achieved: %s" % (tag, [g["achieved"] for g in r["goals"]])
            pairs.append((im, cap, bool(r["success"])))
        out = compose(pairs, out_name, title)
        report[tid] = dict(out=out, open_success=r_open["success"], closed_success=r_closed["success"],
                           open_goals=r_open["goals"], closed_goals=r_closed["goals"],
                           lora_raw=raw, instruction=t["instruction"])
        print(tid, "open", r_open["success"], "closed", r_closed["success"], "->", out)
    json.dump(report, open(os.path.join(ROOT, "data", "representative_snapshots.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
