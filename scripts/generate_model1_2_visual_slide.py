#!/usr/bin/env python3
"""Generate 1 ultra-clean, minimal-text, visual transparent-background slide for Model 1 & Model 2."""

from pathlib import Path
from xml.sax.saxutils import escape
import shutil
import subprocess

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "Docs" / "figures" / "model1_2_slide"

CANVAS_W = 1600.0
CANVAS_H = 900.0
SLIDE_W_IN = 13.333333
SLIDE_H_IN = 7.5

FONT_SANS = "'Inter', 'DejaVu Sans', sans-serif"
FONT_MONO = "'Liberation Mono', 'DejaVu Sans Mono', monospace"

PALETTE = {
    "navy": {"fill": "#EFF6FF", "stroke": "#1E3A8A", "header": "#1E3A8A", "badge": "#DBEAFE", "badge_text": "#1E3A8A"},
    "teal": {"fill": "#F0FDFA", "stroke": "#0F766E", "header": "#0F766E", "badge": "#CCFBF1", "badge_text": "#115E59"},
    "amber": {"fill": "#FFFBEB", "stroke": "#B45309", "header": "#B45309", "badge": "#FEF3C7", "badge_text": "#92400E"},
    "red": {"fill": "#FEF2F2", "stroke": "#B91C1C", "header": "#B91C1C", "badge": "#FEE2E2", "badge_text": "#991B1B"},
    "green": {"fill": "#F0FDF4", "stroke": "#15803D", "header": "#15803D", "badge": "#DCFCE7", "badge_text": "#166534"},
    "purple": {"fill": "#F5F3FF", "stroke": "#6D28D9", "header": "#6D28D9", "badge": "#EDE9FE", "badge_text": "#5B21B6"},
    "slate": {"fill": "#F8FAFC", "stroke": "#475569", "header": "#334155", "badge": "#E2E8F0", "badge_text": "#1E293B"},
}


def _rgb(hex_color: str) -> RGBColor:
    h = hex_color.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _px_x(px: float):
    return Inches(px * SLIDE_W_IN / CANVAS_W)


def _px_y(px: float):
    return Inches(px * SLIDE_H_IN / CANVAS_H)


def _px_pt(px: float):
    return Pt(max(6.0, px * 0.6))


def _set_pptx_dash(shape, dashed: bool):
    if not dashed:
        return
    ln = shape.line._get_or_add_ln()
    for child in list(ln):
        if child.tag.endswith("prstDash"):
            ln.remove(child)
    ln.append(parse_xml(f'<a:prstDash {nsdecls("a")} val="dash"/>'))


def _set_pptx_arrow_end(connector, end_arrow: bool = True):
    ln = connector.line._get_or_add_ln()
    for tag in ("headEnd", "tailEnd"):
        for child in list(ln):
            if child.tag.endswith(tag):
                ln.remove(child)
    if end_arrow:
        ln.append(parse_xml(f'<a:tailEnd {nsdecls("a")} type="triangle" w="med" len="med"/>'))


class SlideCanvas:
    """Transparent-background SVG + native PPTX slide builder."""

    def __init__(self, slide, title: str, subtitle: str):
        self.slide = slide
        self.svg_defs = [
            f'<marker id="arrow-{name}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
            f'<path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{PALETTE[name]["stroke"]}"/></marker>'
            for name in PALETTE
        ]
        self.layers = {"regions": [], "cards": [], "edges": [], "gfx": [], "text": [], "header": []}
        self._draw_header(title, subtitle)

    def _svg_rect(self, layer, x, y, w, h, rx, fill, stroke, stroke_w=2.0, dashed=False, opacity=1.0):
        dash_attr = ' stroke-dasharray="7 5"' if dashed else ""
        op_attr = f' fill-opacity="{opacity}"' if opacity < 1.0 else ""
        stroke_attr = f'stroke="{stroke}" stroke-width="{stroke_w:.1f}"' if stroke != "none" and stroke_w > 0 else 'stroke="none"'
        self.layers[layer].append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
            f'fill="{fill}"{op_attr} {stroke_attr}{dash_attr}/>'
        )

    def _pptx_rect(self, x, y, w, h, rx, fill, stroke, stroke_w=2.0, dashed=False):
        shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rx > 0 else MSO_SHAPE.RECTANGLE
        sh = self.slide.shapes.add_shape(shape_type, _px_x(x), _px_y(y), _px_x(w), _px_y(h))
        if rx > 0 and len(sh.adjustments) > 0:
            sh.adjustments[0] = min(0.35, max(0.02, rx / max(min(w, h), 1.0)))
        if fill and fill != "none":
            sh.fill.solid()
            sh.fill.fore_color.rgb = _rgb(fill)
        else:
            sh.fill.background()
        if stroke and stroke != "none" and stroke_w > 0:
            sh.line.color.rgb = _rgb(stroke)
            sh.line.width = Pt(max(0.75, stroke_w * 0.6))
            _set_pptx_dash(sh, dashed)
        else:
            sh.line.fill.background()
        return sh

    def _svg_text(self, layer, x, y, text, size=14, color="#0F172A", weight="normal", anchor="start", mono=False):
        ff = FONT_MONO if mono else FONT_SANS
        self.layers[layer].append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{ff}" font-size="{size:.1f}" '
            f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(text)}</text>'
        )

    def _pptx_textbox(self, x, y, w, h, lines, align="left", valign="top"):
        tb = self.slide.shapes.add_textbox(_px_x(x), _px_y(y), _px_x(w), _px_y(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.02)
        tf.margin_right = Inches(0.02)
        tf.margin_top = Inches(0.01)
        tf.margin_bottom = Inches(0.01)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE if valign == "middle" else MSO_ANCHOR.TOP
        align_map = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align_map.get(align, PP_ALIGN.LEFT)
            r = p.add_run()
            r.text = line["text"]
            r.font.name = "Liberation Mono" if line.get("mono") else "Inter"
            r.font.size = _px_pt(line.get("size", 14))
            r.font.bold = line.get("weight", "normal") in ("bold", "700", "600")
            r.font.color.rgb = _rgb(line.get("color", "#0F172A"))
        return tb

    def text_block(self, x, y, w, h, lines, align="left", valign="top", layer="text"):
        if not lines:
            return
        total_h = sum(line.get("lh", line.get("size", 14) * 1.35) for line in lines)
        cur_y = y + (h - total_h) / 2.0 if valign == "middle" else y
        tx = x if align == "left" else (x + w / 2.0 if align == "center" else x + w)
        anchor = "start" if align == "left" else ("middle" if align == "center" else "end")
        for line in lines:
            sz = line.get("size", 14)
            lh = line.get("lh", sz * 1.35)
            self._svg_text(
                layer, tx, cur_y + sz * 0.85, line["text"],
                size=sz, color=line.get("color", "#0F172A"),
                weight=line.get("weight", "normal"), anchor=anchor,
                mono=line.get("mono", False),
            )
            cur_y += lh
        self._pptx_textbox(x, y, w, h, lines, align=align, valign=valign)

    def box(self, x, y, w, h, rx=12, fill="#FFFFFF", stroke="#CBD5E1", stroke_w=2.0, dashed=False, opacity=1.0, layer="cards"):
        self._svg_rect(layer, x, y, w, h, rx, fill, stroke, stroke_w, dashed, opacity)
        self._pptx_rect(x, y, w, h, rx, fill, stroke, stroke_w, dashed)

    def pill(self, x, y, w, h, text, role="teal", size=12.0, mono=False, solid=False, layer="text"):
        p = PALETTE[role]
        fill = p["header"] if solid else p["badge"]
        fg = "#FFFFFF" if solid else p["badge_text"]
        self.box(x, y, w, h, rx=8, fill=fill, stroke=p["stroke"], stroke_w=1.4, opacity=1.0, layer="cards")
        self.text_block(
            x + 8, y + 2, w - 16, h - 4,
            [{"text": text, "size": size, "weight": "bold", "mono": mono, "color": fg, "lh": size * 1.25}],
            align="center", valign="middle", layer=layer,
        )

    def circle(self, cx, cy, r, fill, stroke="#FFFFFF", sw=2.0, dashed=False, layer="gfx"):
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        stroke_attr = f'stroke="{stroke}" stroke-width="{sw:.1f}"' if stroke and stroke != "none" else 'stroke="none"'
        self.layers[layer].append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" {stroke_attr}{dash}/>'
        )
        sh = self.slide.shapes.add_shape(MSO_SHAPE.OVAL, _px_x(cx - r), _px_y(cy - r), _px_x(2 * r), _px_y(2 * r))
        if fill and fill != "none":
            sh.fill.solid()
            sh.fill.fore_color.rgb = _rgb(fill)
        else:
            sh.fill.background()
        if stroke and stroke != "none":
            sh.line.color.rgb = _rgb(stroke)
            sh.line.width = Pt(max(0.75, sw * 0.6))
            _set_pptx_dash(sh, dashed)
        else:
            sh.line.fill.background()

    def line(self, x1, y1, x2, y2, stroke="#0F172A", sw=2.5, dashed=False, opacity=1.0, layer="gfx"):
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        op = f' stroke-opacity="{opacity}"' if opacity < 1.0 else ""
        self.layers[layer].append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw:.1f}" stroke-linecap="round"{dash}{op}/>'
        )
        conn = self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, _px_x(x1), _px_y(y1), _px_x(x2), _px_y(y2))
        conn.line.color.rgb = _rgb(stroke)
        conn.line.width = Pt(max(0.75, sw * 0.6))
        _set_pptx_dash(conn, dashed)

    def arrow(self, pts, role="green", width=3.2, dashed=False, halo=True, layer="edges"):
        col = PALETTE[role]["stroke"]
        dash_attr = ' stroke-dasharray="7 5"' if dashed else ""
        d = "M " + " L ".join(f"{px:.1f} {py:.1f}" for px, py in pts)
        if halo:
            self.layers[layer].append(
                f'<path d="{d}" fill="none" stroke="#FFFFFF" stroke-opacity="0.92" stroke-width="{width + 4.0:.1f}" '
                f'stroke-linejoin="round" stroke-linecap="round"/>'
            )
        self.layers[layer].append(
            f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{width:.1f}" '
            f'stroke-linejoin="round" stroke-linecap="round"{dash_attr} marker-end="url(#arrow-{role})"/>'
        )
        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            conn = self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, _px_x(x1), _px_y(y1), _px_x(x2), _px_y(y2))
            conn.line.color.rgb = _rgb(col)
            conn.line.width = Pt(max(1.0, width * 0.6))
            _set_pptx_dash(conn, dashed)
            if i == len(pts) - 2:
                _set_pptx_arrow_end(conn, end_arrow=True)

    def _draw_header(self, title: str, subtitle: str):
        self.box(28, 20, 1060, 68, rx=13, fill="#FFFFFF", stroke="#CBD5E1", stroke_w=2.0, opacity=1.0, layer="header")
        self.text_block(
            48, 24, 1020, 60,
            [
                {"text": title, "size": 22.0, "weight": "bold", "color": "#0F172A", "lh": 29},
                {"text": subtitle, "size": 12.8, "color": "#475569", "lh": 18},
            ],
            valign="middle", layer="header",
        )
        self.box(1106, 20, 466, 68, rx=13, fill="#FFFFFF", stroke="#15803D", stroke_w=2.0, opacity=1.0, layer="header")
        # 3 clean legend chips
        chips = [(1120, "amber", "Model 1 (Gate)"), (1268, "red", "Stop-Grad"), (1402, "green", "Model 2 (Best)")]
        for cx, role, lbl in chips:
            col = PALETTE[role]["header"]
            self.box(cx, 44, 16, 16, rx=4, fill=col, stroke=col, stroke_w=1.0, layer="header")
            self.text_block(cx + 22, 41, 128, 22, [{"text": lbl, "size": 12.0, "weight": "bold", "color": "#1E293B"}], valign="middle", layer="header")

    def panel_shell(self, x, y, w, h, title, role="amber"):
        p = PALETTE[role]
        self.box(x, y, w, h, rx=14, fill="#FFFFFF", stroke=p["stroke"], stroke_w=2.6, opacity=1.0, layer="regions")
        self.box(x + 10, y + 10, w - 20, 44, rx=9, fill=p["header"], stroke=p["header"], stroke_w=1.0, opacity=1.0, layer="regions")
        self.text_block(
            x + 18, y + 14, w - 36, 36,
            [{"text": title, "size": 16.5, "weight": "bold", "color": "#FFFFFF", "lh": 22}],
            align="center", valign="middle", layer="text",
        )

    def to_svg(self) -> str:
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(CANVAS_W)}" height="{int(CANVAS_H)}" '
            f'viewBox="0 0 {int(CANVAS_W)} {int(CANVAS_H)}">',
            "  <defs>",
        ]
        parts.extend(f"    {d}" for d in self.svg_defs)
        parts.append("  </defs>")
        for layer_name in ("regions", "cards", "edges", "gfx", "text", "header"):
            parts.append(f'  <g id="layer-{layer_name}">')
            parts.extend(f"    {el}" for el in self.layers[layer_name])
            parts.append("  </g>")
        parts.append("</svg>")
        return "\n".join(parts)


def draw_model1_and_model2(c: SlideCanvas):
    # ==========================================================================
    # LEFT PANEL: MODEL 1 (Post-Hoc Bridge Gate, x=28, w=486)
    # ==========================================================================
    m1x, m1y, m1w, m1h = 28.0, 106.0, 486.0, 772.0
    c.panel_shell(m1x, m1y, m1w, m1h, "Model 1: Bridge Closure Gate", role="amber")

    # 3-Step Flowchart (y=170..278) — ultra minimal text
    c.box(m1x + 16, 170, m1w - 32, 106, rx=10, fill="#F8FAFC", stroke="#CBD5E1", stroke_w=1.4, layer="regions")
    s_w, s_h = 134.0, 82.0
    sx = [m1x + 26, m1x + 176, m1x + 326]
    steps_m1 = [
        (sx[0], "1. Graph G0", "deg ≤ 1", "navy"),
        (sx[1], "2. Gate", "R ≤ 96 px", "amber"),
        (sx[2], "3. 50K MLP", "p_bridge", "purple"),
    ]
    for box_x, stitle, ssub, srole in steps_m1:
        p = PALETTE[srole]
        c.box(box_x, 182, s_w, s_h, rx=8, fill=p["fill"], stroke=p["stroke"], stroke_w=1.8, layer="cards")
        c.box(box_x + 4, 186, s_w - 8, 26, rx=5, fill=p["header"], stroke="none", layer="cards")
        c.text_block(box_x + 6, 187, s_w - 12, 24, [{"text": stitle, "size": 11.4, "weight": "bold", "color": "#FFFFFF"}], align="center", valign="middle", layer="text")
        c.text_block(box_x + 6, 218, s_w - 12, 36, [{"text": ssub, "size": 12.0, "weight": "bold", "mono": True, "color": "#1E293B"}], align="center", valign="middle", layer="text")
    c.arrow([(sx[0] + s_w, 223), (sx[1], 223)], role="amber", width=2.4, halo=True)
    c.arrow([(sx[1] + s_w, 223), (sx[2], 223)], role="purple", width=2.4, halo=True)

    # LARGE VISUAL PROOF: 4.8% True Bridges vs 95.2% Parallel Streets (y=292..618)
    c.box(m1x + 16, 292, m1w - 32, 326, rx=10, fill="#1E293B", stroke="#334155", stroke_w=1.6, layer="regions")
    c.text_block(m1x + 24, 302, m1w - 48, 24, [{"text": "11,578 DEAD-END PAIRS TESTED", "size": 12.2, "weight": "bold", "color": "#FCD34D"}], align="center", layer="text")

    # Top: 4.8% True Broken Road
    c.box(m1x + 30, 336, m1w - 60, 114, rx=9, fill="#0F172A", stroke="#15803D", stroke_w=1.8, layer="cards")
    c.text_block(m1x + 40, 344, 100, 32, [{"text": "4.8%", "size": 20.0, "weight": "bold", "mono": True, "color": "#4ADE80"}], align="left", valign="middle", layer="text")
    c.text_block(m1x + 130, 344, 280, 32, [{"text": "True Shadow Gap", "size": 13.0, "weight": "bold", "color": "#E2E8F0"}], align="left", valign="middle", layer="text")
    c.line(m1x + 56, 412, m1x + 178, 412, stroke="#60A5FA", sw=9, layer="gfx")
    c.line(m1x + 278, 412, m1x + 400, 412, stroke="#60A5FA", sw=9, layer="gfx")
    c.circle(m1x + 228, 412, 26, "#334155", stroke="#94A3B8", sw=1.5, dashed=True, layer="gfx")
    c.line(m1x + 178, 412, m1x + 278, 412, stroke="#22C55E", sw=3.6, dashed=True, layer="gfx")
    c.circle(m1x + 178, 412, 6, "#3B82F6", stroke="#FFFFFF", sw=2.0, layer="gfx")
    c.circle(m1x + 278, 412, 6, "#3B82F6", stroke="#FFFFFF", sw=2.0, layer="gfx")

    # Bottom: 95.2% Parallel Streets (False Shortcuts)
    c.box(m1x + 30, 466, m1w - 60, 134, rx=9, fill="#0F172A", stroke="#EF4444", stroke_w=1.8, layer="cards")
    c.text_block(m1x + 40, 474, 110, 32, [{"text": "95.2%", "size": 20.0, "weight": "bold", "mono": True, "color": "#F87171"}], align="left", valign="middle", layer="text")
    c.text_block(m1x + 148, 474, 270, 32, [{"text": "Parallel Streets (False!)", "size": 13.0, "weight": "bold", "color": "#FCA5A5"}], align="left", valign="middle", layer="text")
    c.line(m1x + 62, 526, m1x + 230, 526, stroke="#60A5FA", sw=9, layer="gfx")
    c.line(m1x + 230, 574, m1x + 398, 574, stroke="#60A5FA", sw=9, layer="gfx")
    c.line(m1x + 230, 526, m1x + 230, 574, stroke="#EF4444", sw=3.8, dashed=True, layer="gfx")
    c.circle(m1x + 230, 526, 6.5, "#F59E0B", stroke="#FFFFFF", sw=2.0, layer="gfx")
    c.circle(m1x + 230, 574, 6.5, "#F59E0B", stroke="#FFFFFF", sw=2.0, layer="gfx")
    c.text_block(m1x + 248, 538, 160, 24, [{"text": "False Shortcut!", "size": 12.2, "weight": "bold", "color": "#F87171"}], align="left", layer="text")

    # Outcome & Verdict Footer (y=634..862)
    c.box(m1x + 16, 634, m1w - 32, 228, rx=10, fill="#FEF2F2", stroke="#B91C1C", stroke_w=2.0, layer="cards")
    c.box(m1x + 24, 644, m1w - 48, 38, rx=7, fill="#B91C1C", stroke="none", layer="cards")
    c.text_block(m1x + 28, 646, m1w - 56, 34, [{"text": "@τ=0.85:  F1 +0.0002  |  APLS -0.0029 ↓", "size": 12.6, "weight": "bold", "mono": True, "color": "#FFFFFF"}], align="center", valign="middle", layer="text")

    c.pill(m1x + 32, 698, m1w - 64, 34, "✗  False shortcuts hurt routing APLS", role="red", size=12.0)
    c.pill(m1x + 32, 742, m1w - 64, 34, "✓  Honest gate kept τ=1.01 (+0 edges)", role="slate", size=12.0)
    c.pill(m1x + 24, 810, m1w - 48, 40, "SOLUTION: Fix Upstream (Model 2) ->", role="amber", size=12.2, solid=True)

    # ==========================================================================
    # RIGHT PANEL: MODEL 2 (Asymmetric Head-Decoupled, x=552, w=1020)
    # ==========================================================================
    m2x, m2y, m2w, m2h = 552.0, 106.0, 1020.0, 772.0
    c.panel_shell(m2x, m2y, m2w, m2h, "Model 2: Asymmetric Head-Decoupled SAM-Road++ (Best Test)", role="green")

    # Connector Model 1 -> Model 2
    c.arrow([(m1x + m1w, 490), (m2x, 490)], role="green", width=4.6)

    # --- Top Flowchart (y=170..552): Clean Blocks, Low Text ---
    c.box(m2x + 16, 170, m2w - 32, 382, rx=10, fill="#F8FAFC", stroke="#CBD5E1", stroke_w=1.4, layer="regions")

    # Col 1: Inputs & Backbone
    ix = m2x + 32
    iw = 228.0
    c.box(ix, 192, iw, 150, rx=10, fill="#FFFBEB", stroke="#B45309", stroke_w=2.0, layer="cards")
    c.box(ix + 6, 198, iw - 12, 30, rx=6, fill="#B45309", stroke="none", layer="cards")
    c.text_block(ix + 10, 199, iw - 20, 28, [{"text": "RGB + Stem Skip", "size": 12.2, "weight": "bold", "color": "#FFFFFF"}], align="center", valign="middle", layer="text")
    c.text_block(ix + 12, 236, iw - 24, 96, [
        {"text": "20–40% Shadows", "size": 12.4, "weight": "bold", "color": "#92400E", "lh": 22},
        {"text": "(Exp 6 fix)", "size": 11.2, "color": "#64748B", "lh": 18},
        {"text": "HighResStem (2m, 4m)", "size": 12.0, "weight": "bold", "color": "#0F766E", "lh": 24},
    ], align="center", valign="middle", layer="text")

    c.box(ix, 376, iw, 156, rx=10, fill="#EFF6FF", stroke="#1E3A8A", stroke_w=2.0, layer="cards")
    c.box(ix + 6, 382, iw - 12, 30, rx=6, fill="#1E3A8A", stroke="none", layer="cards")
    c.text_block(ix + 10, 383, iw - 20, 28, [{"text": "SAM ViT-B", "size": 12.2, "weight": "bold", "color": "#FFFFFF"}], align="center", valign="middle", layer="text")
    c.text_block(ix + 12, 420, iw - 24, 102, [
        {"text": "Block 5 (Sharp)", "size": 12.4, "weight": "bold", "color": "#0F766E", "lh": 24},
        {"text": "Block 11 (Context)", "size": 12.4, "weight": "bold", "color": "#1E3A8A", "lh": 24},
        {"text": "Shared Decoder", "size": 11.6, "color": "#475569", "lh": 22},
    ], align="center", valign="middle", layer="text")

    # Col 2: Decoupled Head (Visual Split!)
    dx = ix + iw + 48
    dw = 352.0
    # Top: Keypoints Isolated
    c.box(dx, 192, dw, 134, rx=10, fill="#F0FDFA", stroke="#0F766E", stroke_w=2.2, layer="cards")
    c.box(dx + 6, 198, dw - 12, 30, rx=6, fill="#0F766E", stroke="none", layer="cards")
    c.text_block(dx + 10, 199, dw - 20, 28, [{"text": "Keypoint Head (Isolated)", "size": 12.2, "weight": "bold", "color": "#FFFFFF"}], align="center", valign="middle", layer="text")
    c.text_block(dx + 16, 236, dw - 104, 80, [
        {"text": "Pure BCE Only", "size": 13.0, "weight": "bold", "color": "#115E59", "lh": 24},
        {"text": "KP Dice = 0 (Exp 5 fix)", "size": 11.6, "color": "#0F766E", "lh": 22},
        {"text": "Crisp NMS Dots", "size": 11.6, "color": "#334155", "lh": 20},
    ], valign="middle", layer="text")
    c.box(dx + dw - 78, 240, 64, 64, rx=9, fill="#0F172A", stroke="#0F766E", stroke_w=1.4, layer="cards")
    c.circle(dx + dw - 46, 272, 7.5, "#2DD4BF", stroke="#FFFFFF", sw=2.2, layer="gfx")

    # Stop-gradient barrier
    c.line(dx + 8, 351, dx + dw - 8, 351, stroke="#B91C1C", sw=2.8, dashed=True, layer="gfx")
    c.pill(dx + 64, 336, dw - 128, 30, "DETACH  sg[·]  (No KP Blur!)", role="red", size=11.2, mono=True, solid=True)

    # Bottom: Road Residual Head
    c.box(dx, 378, dw, 154, rx=10, fill="#F0FDF4", stroke="#15803D", stroke_w=2.4, layer="cards")
    c.box(dx + 6, 384, dw - 12, 30, rx=6, fill="#15803D", stroke="none", layer="cards")
    c.text_block(dx + 10, 385, dw - 20, 28, [{"text": "Road Residual Head", "size": 12.2, "weight": "bold", "color": "#FFFFFF"}], align="center", valign="middle", layer="text")
    c.text_block(dx + 16, 422, dw - 104, 98, [
        {"text": "Stem + Blk 5 -> Road", "size": 12.8, "weight": "bold", "color": "#166534", "lh": 24},
        {"text": "Dice + Soft-clDice", "size": 12.2, "weight": "bold", "mono": True, "color": "#15803D", "lh": 24},
        {"text": "Sharp Thin Bridges", "size": 11.6, "color": "#334155", "lh": 22},
    ], valign="middle", layer="text")
    c.box(dx + dw - 78, 434, 64, 68, rx=9, fill="#0F172A", stroke="#15803D", stroke_w=1.4, layer="cards")
    c.line(dx + dw - 64, 488, dx + dw - 28, 448, stroke="#4ADE80", sw=6.0, layer="gfx")

    # Col 3: Clean TopoNet++
    tx = dx + dw + 48
    tw = (m2x + m2w - 32) - tx
    c.box(tx, 192, tw, 340, rx=10, fill="#F5F3FF", stroke="#6D28D9", stroke_w=2.2, layer="cards")
    c.box(tx + 6, 198, tw - 12, 30, rx=6, fill="#6D28D9", stroke="none", layer="cards")
    c.text_block(tx + 10, 199, tw - 20, 28, [{"text": "Clean TopoNet++", "size": 12.2, "weight": "bold", "color": "#FFFFFF"}], align="center", valign="middle", layer="text")

    c.pill(tx + 16, 246, tw - 32, 36, "✓  PairScale (Exp 1+4)", role="teal", size=11.6)
    c.pill(tx + 16, 294, tw - 32, 36, "✓  Polar Radar (Exp 3)", role="teal", size=11.6)
    c.pill(tx + 16, 342, tw - 32, 36, "✗  11-px Bleed (Exp 2)", role="red", size=11.6)
    c.pill(tx + 16, 390, tw - 32, 36, "✓  Road Mask Gaps", role="slate", size=11.6)
    c.pill(tx + 14, 468, tw - 28, 46, "BEST GRAPH G=(V,E)", role="green", size=12.6, solid=True)

    # Clean orthogonal / direct arrows
    c.arrow([(ix + iw, 268), (dx, 440)], role="amber", width=2.6, halo=True)
    c.arrow([(ix + iw, 434), (dx, 266)], role="navy", width=2.6, halo=True)
    c.arrow([(ix + iw, 468), (dx, 468)], role="navy", width=2.6, halo=True)
    c.arrow([(dx + dw, 258), (tx, 326)], role="teal", width=2.8, halo=True)
    c.arrow([(dx + dw, 456), (tx, 396)], role="green", width=2.8, halo=True)

    # --- Bottom Visual Charts (y=570..862): Numbers + Bars Only! ---
    ry, rh = 570.0, 292.0

    # Card A: SpaceNet Held-Out Test (382)
    r1x, r1w = m2x + 16, 336.0
    c.box(r1x, ry, r1w, rh, rx=10, fill="#F0FDF4", stroke="#15803D", stroke_w=2.0, layer="cards")
    c.box(r1x + 8, ry + 8, r1w - 16, 32, rx=6, fill="#15803D", stroke="none", layer="cards")
    c.text_block(r1x + 12, ry + 10, r1w - 24, 28, [{"text": "SpaceNet Test (382 Tiles)", "size": 12.0, "weight": "bold", "color": "#FFFFFF"}], align="center", valign="middle", layer="text")

    c.text_block(r1x + 16, ry + 48, r1w - 32, 20, [{"text": "Test APLS", "size": 11.8, "weight": "bold", "color": "#1E293B"}], layer="text")
    for idx, (lbl, val, bw, bcol) in enumerate([("E10", "70.85", 134, "#64748B"), ("Base", "71.40", 146, "#1E3A8A"), ("M2", "72.04 ↑", 164, "#15803D")]):
        by = ry + 72 + idx * 25
        c.text_block(r1x + 16, by, 44, 18, [{"text": lbl, "size": 11.2, "weight": "bold", "color": bcol}], layer="text")
        c.box(r1x + 64, by + 2, bw, 16, rx=4, fill=bcol, stroke="none", layer="gfx")
        c.text_block(r1x + 70 + bw, by, 84, 18, [{"text": val, "size": 11.2, "weight": "bold", "mono": True, "color": bcol}], layer="text")

    c.text_block(r1x + 16, ry + 154, r1w - 32, 20, [{"text": "Test TOPO F1", "size": 11.8, "weight": "bold", "color": "#1E293B"}], layer="text")
    for idx, (lbl, val, bw, bcol) in enumerate([("E10", "80.11", 142, "#64748B"), ("Base", "80.48", 154, "#1E3A8A"), ("M2", "80.56 ↑", 160, "#15803D")]):
        by = ry + 178 + idx * 25
        c.text_block(r1x + 16, by, 44, 18, [{"text": lbl, "size": 11.2, "weight": "bold", "color": bcol}], layer="text")
        c.box(r1x + 64, by + 2, bw, 16, rx=4, fill=bcol, stroke="none", layer="gfx")
        c.text_block(r1x + 70 + bw, by, 84, 18, [{"text": val, "size": 11.2, "weight": "bold", "mono": True, "color": bcol}], layer="text")

    c.pill(r1x + 14, ry + rh - 38, r1w - 28, 28, "Best Sharp Curvature: 0.9051", role="green", size=11.0, mono=True)

    # Card B: City Test APLS Gains
    r2x, r2w = r1x + r1w + 16, 326.0
    c.box(r2x, ry, r2w, rh, rx=10, fill="#EFF6FF", stroke="#1E3A8A", stroke_w=2.0, layer="cards")
    c.box(r2x + 8, ry + 8, r2w - 16, 32, rx=6, fill="#1E3A8A", stroke="none", layer="cards")
    c.text_block(r2x + 12, ry + 10, r2w - 24, 28, [{"text": "City Test APLS Deltas", "size": 12.0, "weight": "bold", "color": "#FFFFFF"}], align="center", valign="middle", layer="text")

    city_rows = [
        ("Paris", "61.1 -> 64.2", "+3.06 ↑", "green"),
        ("Shanghai", "60.4 -> 62.3", "+1.87 ↑", "green"),
        ("Khartoum", "68.4 -> 68.2", "-0.16", "slate"),
        ("Vegas", "86.1 -> 85.3", "-0.84", "slate"),
    ]
    for idx, (cname, cdelta, cdiff, crole) in enumerate(city_rows):
        cy = ry + 54 + idx * 54
        p = PALETTE[crole]
        c.box(r2x + 14, cy, r2w - 28, 44, rx=8, fill="#FFFFFF", stroke=p["stroke"], stroke_w=1.5, layer="cards")
        c.text_block(r2x + 24, cy + 4, 100, 36, [{"text": cname, "size": 12.2, "weight": "bold", "color": "#0F172A"}], valign="middle", layer="text")
        c.text_block(r2x + 124, cy + 4, 104, 36, [{"text": cdelta, "size": 10.8, "mono": True, "color": "#475569"}], valign="middle", layer="text")
        c.pill(r2x + r2w - 94, cy + 8, 72, 28, cdiff, role=crole, size=11.0, mono=True, solid=(crole == "green"))

    # Card C: DeepGlobe Zero-Shot (1,226)
    r3x = r2x + r2w + 16
    r3w = (m2x + m2w - 16) - r3x
    c.box(r3x, ry, r3w, rh, rx=10, fill="#F0FDFA", stroke="#0F766E", stroke_w=2.0, layer="cards")
    c.box(r3x + 8, ry + 8, r3w - 16, 32, rx=6, fill="#0F766E", stroke="none", layer="cards")
    c.text_block(r3x + 12, ry + 10, r3w - 24, 28, [{"text": "DeepGlobe Zero-Shot (1,226)", "size": 11.8, "weight": "bold", "color": "#FFFFFF"}], align="center", valign="middle", layer="text")

    c.text_block(r3x + 16, ry + 48, r3w - 32, 20, [{"text": "Road IoU (0 Retraining)", "size": 11.6, "weight": "bold", "color": "#1E293B"}], layer="text")
    for idx, (lbl, val, bw, bcol) in enumerate([
        ("Exp 6", "0.1623", 104, "#B91C1C"),
        ("Base", "0.1630", 106, "#64748B"),
        ("M2", "0.1771", 128, "#0F766E"),
        ("Exp 4", "0.1801", 134, "#15803D"),
    ]):
        by = ry + 78 + idx * 32
        c.text_block(r3x + 16, by, 50, 20, [{"text": lbl, "size": 11.2, "weight": "bold", "color": bcol}], layer="text")
        c.box(r3x + 68, by + 2, bw, 18, rx=4, fill=bcol, stroke="none", layer="gfx")
        c.text_block(r3x + 74 + bw, by, 72, 20, [{"text": val, "size": 11.2, "weight": "bold", "mono": True, "color": bcol}], layer="text")

    c.pill(r3x + 14, ry + 208, r3w - 28, 30, "M2: +8.7% IoU  |  clDice 0.336", role="teal", size=11.0, mono=True, solid=True)
    c.pill(r3x + 14, ry + rh - 40, r3w - 28, 28, "Zero-Shot Verified", role="teal", size=10.8)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W_IN)
    prs.slide_height = Inches(SLIDE_H_IN)
    blank_layout = prs.slide_layouts[6]

    inkscape = shutil.which("inkscape")
    if not inkscape:
        raise RuntimeError("Inkscape is required to export transparent PNGs.")

    slide = prs.slides.add_slide(blank_layout)
    canvas = SlideCanvas(
        slide,
        "Phase 3: Model 1 (Gate) -> Model 2 (Decoupled Head)",
        "Post-hoc repair fails (95% false shortcuts)  ->  End-to-end decoupled synthesis wins SpaceNet Test",
    )
    draw_model1_and_model2(canvas)

    slug = "model1_and_model2_visual"
    svg_path = OUT_DIR / f"{slug}.svg"
    png_path = OUT_DIR / f"{slug}.png"
    svg_path.write_text(canvas.to_svg(), encoding="utf-8")

    subprocess.run(
        [
            inkscape,
            str(svg_path),
            "--export-type=png",
            f"--export-filename={png_path}",
            "--export-width=2400",
            "--export-background-opacity=0.0",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    pptx_path = OUT_DIR / f"{slug}.pptx"
    prs.save(pptx_path)
    print(f"Generated clean {svg_path}, {png_path}, and {pptx_path}")


if __name__ == "__main__":
    main()
