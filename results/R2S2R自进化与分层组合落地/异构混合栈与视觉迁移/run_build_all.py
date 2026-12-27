# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, r"C:\Users\tzh03\piper_hier_bridge")
from build_deliverables import collect, make_extra_figs, BR
from deliverables_md1 import build_md_part1
from deliverables_md2 import build_md_part2
from deliverables_ppt3 import build_full_ppt

if __name__ == "__main__":
    D = collect()
    figs = make_extra_figs(D)
    md = "\n".join(build_md_part1(D, figs) + build_md_part2(D, figs))
    md_path = r"C:\Users\tzh03\Downloads\复现结果\R2S2R自进化与分层组合落地综合报告.md"
    open(md_path, "w", encoding="utf-8").write(md)
    ppt_path = r"C:\Users\tzh03\Downloads\R2S2R自进化与分层组合落地汇报.pptx"
    n = build_full_ppt(D, figs, ppt_path)
    from pptx import Presentation
    chk = Presentation(ppt_path)
    print(f"MD saved ({len(md)} chars): {md_path}")
    print(f"PPT saved slides={len(chk.slides)}: {ppt_path}")
