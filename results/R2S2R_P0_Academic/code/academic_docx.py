# -*- coding: utf-8 -*-
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx_helpers import h1, h2, para, bullets, table, add_fig, set_run_font, shade_cell, new_doc


def h3(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    set_run_font(r, size=11.5, bold=True, color=(0x24, 0x40, 0x6A))
    return p


def rich_para(doc, parts, size=10.5, space_after=5):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.22
    p.paragraph_format.first_line_indent = Inches(0.28)
    if isinstance(parts, str):
        parts = [parts]
    for part in parts:
        if isinstance(part, tuple):
            txt, bold = part[0], part[1]
            col = part[2] if len(part) > 2 else None
        else:
            txt, bold, col = part, False, None
        r = p.add_run(txt)
        set_run_font(r, size=size, bold=bold, color=col)
    return p


def formula_p(doc, formula, eq_no=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(6)
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "F5F8FC")
    pPr.append(shd)
    r = p.add_run(formula + (f"        （{eq_no}）" if eq_no else ""))
    set_run_font(r, name="Cambria Math", size=11.0, bold=False, color=(0x1B, 0x2A, 0x4A))
    return p


def tcap(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    set_run_font(r, size=9.5, bold=True, color=(0x1B, 0x2A, 0x4A))
    return p


def ctable(doc, caption, headers, rows, font_size=8.8):
    tcap(doc, caption)
    return table(doc, headers, rows, font_size=font_size)
