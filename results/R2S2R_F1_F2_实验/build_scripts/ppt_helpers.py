# -*- coding: utf-8 -*-
"""Clean 16:9 PPT helpers (python-pptx), Microsoft YaHei typography."""
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

NAVY = RGBColor(0x1B, 0x2A, 0x4A)
BLUE = RGBColor(0x2E, 0x6F, 0xC9)
DARK = RGBColor(0x22, 0x2B, 0x38)
GRAY = RGBColor(0x5A, 0x66, 0x76)
LIGHT_BG = RGBColor(0xF4, 0xF7, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ACCENT = RGBColor(0xD3, 0x54, 0x00)


def new_prs():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def blank_slide(prs, title=None, subtitle=None, page_no=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid(); bg.fore_color.rgb = WHITE
    # top accent bar
    bar = slide.shapes.add_shape(1, Inches(0), Inches(0), prs.slide_width, Inches(0.10))
    bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
    if title:
        tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.24), Inches(12.4), Inches(0.65))
        p = tb.text_frame.paragraphs[0]
        r = p.add_run(); r.text = title
        r.font.name = "Microsoft YaHei"; r.font.size = Pt(26); r.font.bold = True; r.font.color.rgb = NAVY
    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.48), Inches(0.86), Inches(12.3), Inches(0.35))
        p = sb.text_frame.paragraphs[0]
        r = p.add_run(); r.text = subtitle
        r.font.name = "Microsoft YaHei"; r.font.size = Pt(12.5); r.font.color.rgb = GRAY
    if page_no is not None:
        pn = slide.shapes.add_textbox(Inches(12.3), Inches(7.08), Inches(0.8), Inches(0.3))
        p = pn.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.RIGHT
        r = p.add_run(); r.text = str(page_no)
        r.font.name = "Microsoft YaHei"; r.font.size = Pt(11); r.font.color.rgb = GRAY
    return slide


def add_bullets(slide, items, x=0.55, y=1.3, w=12.2, h=5.5, font_size=18, line_space=1.18):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if isinstance(it, tuple):
            text, level, bold, color = it
        else:
            text, level, bold, color = it, 0, False, DARK
        p.level = level
        p.space_after = Pt(8 if level == 0 else 5)
        p.line_spacing = line_space
        r = p.add_run(); r.text = ("• " if level == 0 else "– ") + text
        r.font.name = "Microsoft YaHei"
        r.font.size = Pt(font_size if level == 0 else font_size - 2)
        r.font.bold = bold
        r.font.color.rgb = color if color is not None else DARK
    return tb


def add_box(slide, x, y, w, h, title, body_lines, fill_rgb=LIGHT_BG, border_rgb=BLUE, title_color=NAVY, fs_t=17, fs_b=14):
    sh = slide.shapes.add_shape(5, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill_rgb
    sh.line.color.rgb = border_rgb; sh.line.width = Pt(1.4)
    tf = sh.text_frame; tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.16); tf.margin_right = Inches(0.16); tf.margin_top = Inches(0.12)
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = title
    r.font.name = "Microsoft YaHei"; r.font.size = Pt(fs_t); r.font.bold = True; r.font.color.rgb = title_color
    for ln in body_lines:
        p2 = tf.add_paragraph(); p2.space_before = Pt(5)
        r2 = p2.add_run(); r2.text = ln
        r2.font.name = "Microsoft YaHei"; r2.font.size = Pt(fs_b); r2.font.color.rgb = DARK


def add_pic_fit(slide, path, x, y, w, h):
    im = Image.open(path)
    iw, ih = im.size
    box_ratio = w / h; im_ratio = iw / ih
    if im_ratio > box_ratio:
        nw = w; nh = w / im_ratio
    else:
        nh = h; nw = h * im_ratio
    nx = x + (w - nw) / 2.0; ny = y + (h - nh) / 2.0
    return slide.shapes.add_picture(path, Inches(nx), Inches(ny), Inches(nw), Inches(nh))


def add_table(slide, headers, rows, x=0.55, y=1.35, w=12.2, h=4.6, col_widths=None, font_size=13, header_fs=13):
    nr = len(rows) + 1; nc = len(headers)
    shape = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_widths:
        total = sum(col_widths)
        for j, cw in enumerate(col_widths):
            tbl.columns[j].width = Inches(w * cw / total)
    for j, hd in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
        cell.margin_left = Inches(0.06); cell.margin_right = Inches(0.06)
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = str(hd)
        r.font.name = "Microsoft YaHei"; r.font.size = Pt(header_fs); r.font.bold = True; r.font.color.rgb = WHITE
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(0xF2, 0xF6, 0xFC) if i % 2 == 0 else WHITE
            cell.margin_left = Inches(0.06); cell.margin_right = Inches(0.06)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val)
            r.font.name = "Microsoft YaHei"; r.font.size = Pt(font_size)
            r.font.bold = (j == 0)
            r.font.color.rgb = DARK
    return tbl
