from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
import copy

COL = {
    'navy': RGBColor(0x14, 0x21, 0x3D),
    'navy2': RGBColor(0x1F, 0x2E, 0x4E),
    'teal': RGBColor(0x00, 0xA6, 0xA6),
    'teal_l': RGBColor(0xE0, 0xF7, 0xF5),
    'orange': RGBColor(0xF4, 0x8C, 0x3E),
    'orange_l': RGBColor(0xFF, 0xF1, 0xE4),
    'purple': RGBColor(0x6C, 0x5C, 0xE7),
    'purple_l': RGBColor(0xEF, 0xEC, 0xFF),
    'green': RGBColor(0x2A, 0x9D, 0x8F),
    'green_l': RGBColor(0xE6, 0xF6, 0xF3),
    'red': RGBColor(0xD6, 0x3A, 0x49),
    'red_l': RGBColor(0xFD, 0xEC, 0xEE),
    'gray': RGBColor(0x5B, 0x67, 0x7A),
    'gray_l': RGBColor(0xF1, 0xF5, 0xF9),
    'line': RGBColor(0xD8, 0xE0, 0xEA),
    'white': RGBColor(0xFF, 0xFF, 0xFF),
    'black': RGBColor(0x1B, 0x1F, 0x2A),
    'bg': RGBColor(0xF8, 0xFA, 0xFC),
}

FONT_CN = 'Microsoft YaHei'
FONT_EN = 'Calibri'


def new_prs():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def _set_font(run, size=14, bold=False, color=None, italic=False, font=None):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = font or FONT_CN
    if color is not None:
        run.font.color.rgb = color
    # set east asian font
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn('a:ea'))
    if ea is None:
        ea = rPr.makeelement(qn('a:ea'), {})
        rPr.append(ea)
    ea.set('typeface', FONT_CN)


def add_text(slide, x, y, w, h, text, size=14, bold=False, color=None,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False, line_spacing=1.0):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = anchor
    lines = str(text).split('\n')
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        _set_font(r, size, bold, color or COL['black'], italic)
    return tb


def add_rect(slide, x, y, w, h, fill=None, line=None, radius=False, shadow=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(0.75)
    if radius:
        try:
            shp.adjustments[0] = 0.08
        except Exception:
            pass
    if not shadow:
        shp.shadow.inherit = False
    return shp


def add_line(slide, x1, y1, x2, y2, color=None, width=1.2):
    from pptx.enum.shapes import MSO_CONNECTOR
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    ln.line.color.rgb = color or COL['line']
    ln.line.width = Pt(width)
    return ln


def add_base(prs, title, kicker=None, page=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = COL['bg']
    # top accent bar
    add_rect(slide, 0, 0, 13.333, 0.10, fill=COL['teal'])
    add_text(slide, 0.55, 0.30, 11.9, 0.62, title, size=25, bold=True, color=COL['navy'])
    if kicker:
        add_text(slide, 0.57, 0.92, 12.0, 0.34, kicker, size=11.5, color=COL['gray'])
    # footer
    add_line(slide, 0.55, 7.10, 12.78, 7.10, color=COL['line'], width=0.8)
    add_text(slide, 0.55, 7.15, 8.0, 0.25, 'Agentic Sim2Real 论文精读 · 仿真复现 · 改进实验  |  2026-12-15',
             size=9, color=COL['gray'])
    if page is not None:
        add_text(slide, 12.0, 7.15, 0.8, 0.25, f'{page:02d}', size=9, color=COL['gray'], align=PP_ALIGN.RIGHT)
    return slide


def add_bullets(slide, x, y, w, h, items, size=14, color=None, space_after=4, line_spacing=1.02):
    """items: list of dicts or tuples. dict keys: text, level, bold, color, size."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.01)
    first = True
    for it in items:
        if isinstance(it, str):
            it = {'text': it}
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        lvl = it.get('level', 0)
        p.level = lvl
        p.space_after = Pt(it.get('space_after', space_after))
        p.line_spacing = it.get('line_spacing', line_spacing)
        bullet = it.get('bullet', '•' if lvl == 0 else '–')
        txt = (bullet + ' ') if bullet else ''
        txt += it['text']
        r = p.add_run()
        r.text = txt
        _set_font(r, it.get('size', size - (1.5 if lvl else 0)), it.get('bold', False),
                  it.get('color', color or COL['black']))
    return tb


def add_card(slide, x, y, w, h, title=None, body=None, accent=None, fill=None,
             title_size=14, body_size=11.5, title_color=None, body_color=None):
    accent = accent or COL['teal']
    fill = fill or COL['white']
    add_rect(slide, x, y, w, h, fill=fill, line=COL['line'], radius=True)
    add_rect(slide, x, y + 0.12, 0.07, h - 0.24, fill=accent, radius=True)
    cx = x + 0.22
    cy = y + 0.14
    cw = w - 0.36
    if title:
        add_text(slide, cx, cy, cw, 0.34, title, size=title_size, bold=True,
                 color=title_color or COL['navy'])
        cy += 0.36
    if body:
        add_bullets(slide, cx, cy, cw, h - (cy - y) - 0.08, body if isinstance(body, list) else [body],
                    size=body_size, color=body_color or COL['gray'], space_after=2)


def add_metric(slide, x, y, w, h, value, label, color=None, sub=None, fill=None):
    color = color or COL['teal']
    add_rect(slide, x, y, w, h, fill=fill or COL['white'], line=COL['line'], radius=True)
    add_rect(slide, x, y, w, 0.07, fill=color)
    add_text(slide, x + 0.12, y + 0.16, w - 0.24, 0.48, value, size=24, bold=True, color=color, align=PP_ALIGN.CENTER)
    add_text(slide, x + 0.1, y + 0.64, w - 0.2, 0.32, label, size=10.5, color=COL['gray'], align=PP_ALIGN.CENTER)
    if sub:
        add_text(slide, x + 0.1, y + h - 0.32, w - 0.2, 0.25, sub, size=8.5, color=COL['gray'], align=PP_ALIGN.CENTER)


def add_table(slide, x, y, w, h, headers, rows, col_widths=None, font_size=9.5,
              header_fill=None, header_color=None, row_height=0.32, zebra=True, first_col_bold=False):
    nrows = len(rows) + 1
    ncols = len(headers)
    table_shape = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(w), Inches(h))
    table = table_shape.table
    if col_widths:
        total = sum(col_widths)
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(w * cw / total)
    table.rows[0].height = Inches(row_height)
    for i in range(1, nrows):
        table.rows[i].height = Inches(row_height)
    for c, htxt in enumerate(headers):
        cell = table.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_fill or COL['navy']
        cell.margin_left = cell.margin_right = Inches(0.04)
        cell.margin_top = cell.margin_bottom = Inches(0.02)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = str(htxt)
        _set_font(r, font_size, True, header_color or COL['white'])
    for ri, row in enumerate(rows):
        for c in range(ncols):
            cell = table.cell(ri + 1, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = (COL['white'] if (ri % 2 == 0 or not zebra) else COL['gray_l'])
            cell.margin_left = cell.margin_right = Inches(0.04)
            cell.margin_top = cell.margin_bottom = Inches(0.015)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT
            r = p.add_run(); r.text = str(row[c]) if c < len(row) else ''
            _set_font(r, font_size, (first_col_bold and c == 0), COL['black'])
    return table_shape


def add_pill(slide, x, y, w, h, text, color=None, fill=None, size=10):
    color = color or COL['teal']
    add_rect(slide, x, y, w, h, fill=fill or COL['teal_l'], line=None, radius=True)
    add_text(slide, x + 0.05, y + 0.04, w - 0.1, h - 0.08, text, size=size, bold=True,
             color=color, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def add_section(prs, num, title, subtitle, page=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill; bg.solid(); bg.fore_color.rgb = COL['navy']
    add_rect(slide, 0, 0, 0.18, 7.5, fill=COL['teal'])
    add_text(slide, 0.8, 2.0, 2.0, 1.0, num, size=68, bold=True, color=COL['teal'])
    add_text(slide, 0.85, 3.25, 11.5, 1.0, title, size=40, bold=True, color=COL['white'])
    add_text(slide, 0.88, 4.35, 11.5, 0.7, subtitle, size=17, color=RGBColor(0xC9, 0xD4, 0xE3))
    if page:
        add_text(slide, 12.1, 7.0, 0.7, 0.3, f'{page:02d}', size=10, color=RGBColor(0x9A, 0xA8, 0xBD), align=PP_ALIGN.RIGHT)
    return slide
