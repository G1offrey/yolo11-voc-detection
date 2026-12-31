# -*- coding: utf-8 -*-
"""把 实验报告_源.md 转成 Word（实验八，版式对齐实验七的交付件）。

版式：
  标题 黑体 22pt 居中；一级 黑体 15pt；二级 黑体 12pt
  正文 宋体 12pt / 行距 1.5 / 首行缩进 2 字符
  表格 三线表 10.5pt，居中铺满；图题 10.5pt 居中；公式为图片、编号右对齐（无边框两列表格）
"""
import io
import os
import re

from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = os.path.dirname(os.path.abspath(__file__))       # 实验八_YOLO目标识别/_构建
BASE = os.path.dirname(HERE)                            # 实验八_YOLO目标识别
SRC = os.path.join(BASE, "实验报告_源.md")
DST = os.path.join(HERE, "build_docx", "实验八_YOLO目标识别_实验报告.docx")
FIGDIR = os.path.join(BASE, "report_figs")
EQDIR = os.path.join(HERE, "eq_png")

# 公式图片按 300dpi 原生尺寸插入，保证全文公式字号一致（见 make_eq.py）
EQ_DPI = 300
EQ_MAX_W = 13.2      # 单元格可用宽度 13.46cm，留一点余量

# 图片宽度（cm）：数据图为统一栏宽，检测四宫格用满栏宽保证标签尽量大
FIG_W_DATA = 12.4
FIG_W_DET = 13.2
FIG_W_DET_NAMES = ("fig5_det1.png", "fig6_det2.png")


def eq_width_cm(eq_no):
    from PIL import Image
    im = Image.open(os.path.join(EQDIR, "eq%d.png" % eq_no))
    return min(im.size[0] / EQ_DPI * 2.54, EQ_MAX_W)

# 各表列宽合计均为14.66cm，与正文可用宽度一致，保证表格居中铺满
COLSPEC_W = {
    1: [2.0, 3.6, 1.9, 2.1, 5.06],                              # 表1 五列
    2: [1.15, 1.62, 1.62, 1.62, 1.62, 1.62, 1.62, 1.9, 1.89],   # 表2 九列
    3: [7.33, 7.33],                                            # 表3 两列
    4: [2.6, 2.4, 2.4, 3.63, 3.63],                             # 表4 五列
    5: [1.36, 4.15, 3.9, 5.25],                                  # 表5 四列
    6: [4.2, 2.2, 8.26],                                         # 表6 三列
}

CELL_MARGIN_TWIPS = 60   # 单元格左右内边距 60 twips ≈ 0.106cm，给长文本多留字宽


def set_cell_border(cell, edge, val, sz=0, color="000000"):
    """设置单元格某条边的边框，edge取top/bottom/left/right。"""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tag = "w:tcBorders"
    borders = tcPr.find(qn(tag))
    if borders is None:
        borders = OxmlElement(tag)
        tcPr.append(borders)
    element = borders.find(qn("w:" + edge))
    if element is None:
        element = OxmlElement("w:" + edge)
        borders.append(element)
    element.set(qn("w:val"), val)
    if val != "nil":
        element.set(qn("w:sz"), str(sz))
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)
    else:
        for k in ("w:sz", "w:space", "w:color"):
            if element.get(qn(k)) is not None:
                del element.attrib[qn(k)]


def clear_all_borders(cell):
    for edge in ("top", "bottom", "left", "right", "insideH", "insideV"):
        set_cell_border(cell, edge, "nil")


def apply_three_line_table(t):
    """手动三线表：顶线1.5pt(12)、表头下线0.75pt(6)、底线1.5pt(12)。"""
    nr = len(t.rows)
    for ri, row in enumerate(t.rows):
        for cell in row.cells:
            clear_all_borders(cell)
            if ri == 0:
                set_cell_border(cell, "top", "single", 12)
                set_cell_border(cell, "bottom", "single", 6)
            elif ri == nr - 1:
                set_cell_border(cell, "bottom", "single", 12)


def set_table_cell_margins(t, twips=CELL_MARGIN_TWIPS):
    tblPr = t._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        el = OxmlElement("w:" + side)
        el.set(qn("w:w"), str(twips))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)


def set_cell_valign(cell):
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def FONT(run, size=12, bold=False, heiti=False):
    run.font.name = "Times New Roman"
    run.font.east_asia_name = "黑体" if heiti else "宋体"
    run.font.size = Pt(size)
    run.font.bold = bold


SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def inline_math(s):
    """把行内 $...$ 的 LaTeX 转成可读 Unicode 文本（Word 里不排公式）。"""
    def conv(m):
        t = m.group(1)
        t = re.sub(r"\\sqrt\{([^{}]*)\}", r"√\1", t)
        t = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", t)
        for a, b in ((r"\beta", "β"), (r"\varepsilon", "ε"), (r"\alpha", "α"),
                     (r"\lambda", "λ"), (r"\approx", "≈"), (r"\times", "×"),
                     (r"\cdot", "·"), (r"\ln", "ln"), (r"\min", "min"),
                     (r"\left", ""), (r"\right", ""), (r"\mathrm", ""),
                     (r"\," , " "), (r"\;", " "), (r"\!", "")):
            t = t.replace(a, b)
        t = re.sub(r"\^\{([^{}]*)\}", lambda mm: mm.group(1).translate(SUP), t)
        t = re.sub(r"\^(\w)", lambda mm: mm.group(1).translate(SUP), t)
        t = re.sub(r"_\{(\d+)\}", lambda mm: mm.group(1).translate(SUB), t)
        t = re.sub(r"_(\d)", lambda mm: mm.group(1).translate(SUB), t)
        t = re.sub(r"_\{([^{}]*)\}", r"_\1", t)
        return t.replace("{", "").replace("}", "")
    return re.sub(r"\$([^$]+)\$", conv, s)


def esc_md(s):
    """去掉 md 的行内标记，并把行内公式转成可读文本。"""
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = s.replace("`", "")
    return inline_math(s)


def main():
    raw = io.open(SRC, encoding="utf-8").read()
    lines = raw.split("\n")

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.54)
    sec.left_margin = sec.right_margin = Cm(3.17)

    body = doc.paragraphs
    for p in list(body):
        try:
            p.delete()
        except Exception:
            pass

    TEXT_W = 14.66

    def P(text="", size=12, bold=False, heiti=False, align="left",
          before=0, after=0, indent=None, line=1.5, left=None, first=None,
          keep_next=False, keep_together=False):
        p = doc.add_paragraph()
        if text:
            FONT(p.add_run(text), size, bold, heiti)
        pf = p.paragraph_format
        pf.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT,
                        "center": WD_ALIGN_PARAGRAPH.CENTER,
                        "justify": WD_ALIGN_PARAGRAPH.JUSTIFY}[align]
        pf.space_before = Pt(before)
        pf.space_after = Pt(after)
        pf.line_spacing = line
        pf.keep_with_next = keep_next
        pf.keep_together = keep_together
        if first is not None:
            pf.first_line_indent = Pt(first)
        elif indent is not None:
            pf.first_line_indent = Pt(indent)
        if left is not None:
            pf.left_indent = Pt(left)
        return p

    def caption(text, keep_next=False):
        return P(text, size=10.5, heiti=True, align="center", before=4, after=4,
                 line=1.0, keep_next=keep_next)

    h1_no = h2_no = eq_no = tab_no = fig_no = 0
    title_done = False

    i, n = 0, len(lines)
    pending_cap = None
    in_refs = False

    while i < n:
        raw_line = lines[i]
        line = raw_line.rstrip()
        s = line.strip()

        if not s:
            i += 1
            continue

        # 一级标题
        if s.startswith("# "):
            text = s[2:].strip()
            if not title_done:
                title_done = True
                P(text, size=22, bold=False, heiti=True, align="center",
                  before=0, after=14, line=1.2)
            elif text == "参考文献":
                P("参考文献", size=15, heiti=True, align="left", before=14,
                  after=6, line=1.2, keep_next=True)
                in_refs = True
            else:
                h1_no += 1
                h2_no = 0
                P("%d%s" % (h1_no, text), size=15, heiti=True, align="left",
                  before=12, after=6, line=1.2, keep_next=True)
            i += 1
            continue

        # 二级标题
        if s.startswith("## "):
            text = s[3:].strip()
            h2_no += 1
            P("%d.%d%s" % (h1_no, h2_no, text), size=12, heiti=True,
              align="left", before=8, after=4, line=1.3, keep_next=True)
            i += 1
            continue

        # 图表题注（暂存）
        if re.match(r"^\*\*表\s*\d+\*\*", s):
            pending_cap = re.sub(r"^\*\*表\s*\d+\*\*\s*", "", s).strip()
            i += 1
            continue

        # 图片
        m = re.match(r"^!\[(.*?)\]\((.+?)\)$", s)
        if m:
            cap, fn = m.group(1), m.group(2)
            cap = re.sub(r"^图\s*\d+[　\s]*", "", cap).strip()
            fig_no += 1
            p = doc.add_paragraph()
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            fw = FIG_W_DET if fn in FIG_W_DET_NAMES else FIG_W_DATA
            p.add_run().add_picture(os.path.join(FIGDIR, fn), width=Cm(fw))
            caption("图%d%s" % (fig_no, cap))
            i += 1
            continue

        # 独立公式：无边框两列表格承载，公式居中、编号右对齐，兼容WPS
        if s.startswith("$$"):
            buf = [s[2:]]
            while not buf[-1].rstrip().endswith("$$"):
                i += 1
                buf.append(lines[i].strip())
            eq_no += 1
            w = eq_width_cm(eq_no)
            num_w = 1.2
            eq_t = doc.add_table(rows=1, cols=2)
            eq_t.alignment = WD_TABLE_ALIGNMENT.CENTER
            eq_t.autofit = False
            eq_t.columns[0].width = Cm(TEXT_W - num_w)
            eq_t.columns[1].width = Cm(num_w)
            c0, c1 = eq_t.cell(0, 0), eq_t.cell(0, 1)
            c0.width, c1.width = Cm(TEXT_W - num_w), Cm(num_w)
            clear_all_borders(c0)
            clear_all_borders(c1)
            set_table_cell_margins(eq_t, 0)
            set_cell_valign(c0)
            set_cell_valign(c1)
            p0 = c0.paragraphs[0]
            p0.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p0.paragraph_format.space_before = Pt(4)
            p0.paragraph_format.space_after = Pt(4)
            p0.add_run().add_picture(os.path.join(EQDIR, "eq%d.png" % eq_no), width=Cm(w))
            p1 = c1.paragraphs[0]
            p1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            p1.paragraph_format.space_before = Pt(4)
            p1.paragraph_format.space_after = Pt(4)
            FONT(p1.add_run("(%d)" % eq_no), 12)
            P("", size=4, line=1.0, after=2)
            i += 1
            continue

        # 表格
        if s.startswith("|") and i + 1 < n and re.match(r"^\|[\s\-:|]+\|$", lines[i + 1].strip()):
            tab_no += 1
            header = [c.strip() for c in s.strip("|").split("|")]
            rows, j = [], i + 2
            while j < n and lines[j].strip().startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1

            if pending_cap:
                caption("表%d%s" % (tab_no, pending_cap), keep_next=True)
                pending_cap = None

            t = doc.add_table(rows=len(rows) + 1, cols=len(header))
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            t.autofit = False
            set_table_cell_margins(t)
            widths = COLSPEC_W.get(tab_no, [TEXT_W / len(header)] * len(header))
            for col, w in zip(t.columns, widths):
                col.width = Cm(w)
            for row in t.rows:
                for cell, w in zip(row.cells, widths):
                    cell.width = Cm(w)
                    set_cell_valign(cell)
            apply_three_line_table(t)

            # 行不拆分；短表整表随行不跨页
            for tr in t.rows:
                trPr = tr._tr.get_or_add_trPr()
                if trPr.find(qn("w:cantSplit")) is None:
                    trPr.append(OxmlElement("w:cantSplit"))
            for c, h in enumerate(header):
                cell = t.cell(0, c)
                cell.text = ""
                pp = cell.paragraphs[0]
                pp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pp.paragraph_format.space_before = Pt(2)
                pp.paragraph_format.space_after = Pt(2)
                FONT(pp.add_run(esc_md(h)), 10.5)
            for r_i, row in enumerate(rows, start=1):
                for c_i, v in enumerate(row):
                    cell = t.cell(r_i, c_i)
                    cell.text = ""
                    pp = cell.paragraphs[0]
                    pp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    pp.paragraph_format.space_before = Pt(2)
                    pp.paragraph_format.space_after = Pt(2)
                    FONT(pp.add_run(esc_md(v)), 10.5)
            # 仅对行数不超过12的表做整表绑定；长表允许跨页，避免半页空白
            if len(t.rows) <= 12:
                for r_i, tr in enumerate(t.rows):
                    if r_i < len(t.rows) - 1:
                        for cell in tr.cells:
                            cell.paragraphs[0].paragraph_format.keep_with_next = True
            else:
                for cell in t.rows[0].cells:
                    cell.paragraphs[0].paragraph_format.keep_with_next = True
                for cell in t.rows[1].cells:
                    cell.paragraphs[0].paragraph_format.keep_with_next = True
                # 长表跨页时在续页重复表头
                trPr0 = t.rows[0]._tr.get_or_add_trPr()
                if trPr0.find(qn("w:tblHeader")) is None:
                    th = OxmlElement("w:tblHeader")
                    th.set(qn("w:val"), "true")
                    trPr0.append(th)
            P("", size=6, line=1.0, after=6)
            i = j
            continue

        # 编号条目
        m = re.match(r"^(\d+)\.\s+(.*)$", s)
        if m:
            if in_refs:
                P("[%s] %s" % (m.group(1), esc_md(m.group(2))), size=10.5,
                  align="left", before=1, after=1, line=1.25,
                  left=24, first=-24)
            else:
                P("%s.%s" % (m.group(1), esc_md(m.group(2))), size=12,
                  align="justify", before=1, after=1, line=1.5,
                  left=24, first=-24)
            i += 1
            continue

        # 普通段落
        P(esc_md(s), size=12, align="justify", before=3, after=3,
          indent=24, line=1.5)
        i += 1

    os.makedirs(os.path.dirname(DST), exist_ok=True)
    doc.save(DST)
    print("写出", DST, os.path.getsize(DST), "字节")
    print("标题 %d 个一级 / %d 个二级｜表 %d｜公式 %d｜图 %d" % (h1_no, h2_no, tab_no, eq_no, fig_no))


if __name__ == "__main__":
    main()
