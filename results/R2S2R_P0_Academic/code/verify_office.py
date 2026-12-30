# -*- coding: utf-8 -*-
"""Verify docx and pptx via real Microsoft Office COM: export PDF and slide PNGs.
Usage (Python314): python verify_office.py <pptx_path_or_-> <docx_path_or_-> <out_dir>
"""
import os, sys, subprocess, json


def verify(pptx, docx, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    ps_lines = [
        "$ErrorActionPreference = 'Stop'",
        "$res = @{ ppt_slides = 0; doc_pages = 0; errors = @() }",
    ]
    if pptx and pptx != "-" and os.path.exists(pptx):
        p_abs = os.path.abspath(pptx).replace("/", "\\")
        png_dir = os.path.join(out_dir, "ppt_png").replace("/", "\\")
        pdf_p = os.path.join(out_dir, "slides.pdf").replace("/", "\\")
        os.makedirs(png_dir, exist_ok=True)
        ps_lines += [
            "$pp = New-Object -ComObject PowerPoint.Application",
            f"$pres = $pp.Presentations.Open('{p_abs}', $true, $false, $false)",
            "$res.ppt_slides = $pres.Slides.Count",
            f"$pres.Export('{png_dir}', 'PNG')",
            f"$pres.SaveAs('{pdf_p}', 32)",
            "$pres.Close()",
            "$pp.Quit()",
        ]
    if docx and docx != "-" and os.path.exists(docx):
        d_abs = os.path.abspath(docx).replace("/", "\\")
        pdf_d = os.path.join(out_dir, "doc.pdf").replace("/", "\\")
        ps_lines += [
            "$wd = New-Object -ComObject Word.Application",
            "$wd.Visible = $false",
            f"$doc = $wd.Documents.Open('{d_abs}', $false, $true)",
            f"$doc.ExportAsFixedFormat('{pdf_d}', 17)",
            "$res.doc_pages = $doc.ComputeStatistics(2)",
            "$doc.Close()",
            "$wd.Quit()",
        ]
    ps_lines.append("Write-Output (ConvertTo-Json $res)")
    ps_file = os.path.join(out_dir, "verify_office.ps1")
    open(ps_file, "w", encoding="utf-8-sig").write("\n".join(ps_lines) + "\n")
    proc = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps_file],
                          capture_output=True, text=True, timeout=240)
    out = proc.stdout.strip()
    print("PowerShell returncode:", proc.returncode)
    if proc.stderr.strip():
        print("PowerShell stderr:", proc.stderr[-800:])
    print("PowerShell stdout tail:", out[-1000:])
    if "{" in out and "}" in out:
        d = json.loads(out[out.index("{"):out.rindex("}") + 1])
        json.dump(d, open(os.path.join(out_dir, "verify_summary.json"), "w"), indent=2)
        return d
    return {"raw": out, "rc": proc.returncode}


if __name__ == "__main__":
    pptx = sys.argv[1] if len(sys.argv) > 1 else "-"
    docx = sys.argv[2] if len(sys.argv) > 2 else "-"
    out_dir = sys.argv[3] if len(sys.argv) > 3 else r"C:\Users\tzh03\piper_hier_bridge\verify_test"
    print("RESULT:", verify(pptx, docx, out_dir))
