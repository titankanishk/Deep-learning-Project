#!/usr/bin/env python3
"""Generate 2 ultra-visual, low-text, transparent-background Phase 1 slides (SVG, PNG, PPTX)."""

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
OUT_DIR = PROJECT_ROOT / "Docs" / "figures" / "phase1_2slides"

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
    """Transparent-background SVG + native PPTX slide builder for any slide background color."""

    def __init__(self, slide, title: str, subtitle: str, right_badge_lines: list, right_role: str = "navy"):
        self.slide = slide
        self.svg_defs = [
            f'<marker id="arrow-{name}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
            f'<path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{PALETTE[name]["stroke"]}"/></marker>'
            for name in PALETTE
        ]
        self.layers = {"edges": [], "cards": [], "gfx": [], "text": [], "header": []}
        self._draw_header(title, subtitle, right_badge_lines, right_role)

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

    def pill(self, x, y, w, h, text, role="teal", size=12.5, mono=False, solid=False, layer="text"):
        p = PALETTE[role]
        fill = p["header"] if solid else p["badge"]
        fg = "#FFFFFF" if solid else p["badge_text"]
        self.box(x, y, w, h, rx=8, fill=fill, stroke=p["stroke"], stroke_w=1.4, opacity=0.98, layer="cards")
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

    def arrow(self, pts, role="teal", width=3.2, dashed=False, halo=True, layer="edges"):
        col = PALETTE[role]["stroke"]
        dash_attr = ' stroke-dasharray="7 5"' if dashed else ""
        d = "M " + " L ".join(f"{px:.1f} {py:.1f}" for px, py in pts)
        if halo:
            self.layers[layer].append(
                f'<path d="{d}" fill="none" stroke="#FFFFFF" stroke-opacity="0.88" stroke-width="{width + 4.0:.1f}" '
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

    def svg_raw(self, el: str, layer: str = "gfx"):
        self.layers[layer].append(el)

    def _draw_header(self, title: str, subtitle: str, right_badge_lines: list, right_role: str):
        self.box(28, 20, 1020, 72, rx=13, fill="#FFFFFF", stroke="#CBD5E1", stroke_w=2.0, opacity=1.0, layer="header")
        self.text_block(
            48, 25, 980, 62,
            [
                {"text": title, "size": 22.0, "weight": "bold", "color": "#0F172A", "lh": 29},
                {"text": subtitle, "size": 13.0, "color": "#475569", "lh": 19},
            ],
            valign="middle", layer="header",
        )
        p = PALETTE[right_role]
        self.box(1068, 20, 504, 72, rx=13, fill="#FFFFFF", stroke=p["stroke"], stroke_w=2.0, opacity=1.0, layer="header")
        self.box(1070, 22, 500, 68, rx=12, fill=p["fill"], stroke="none", stroke_w=0.0, opacity=1.0, layer="header")
        self.text_block(1084, 25, 472, 62, right_badge_lines, align="center", valign="middle", layer="header")

    def column_shell(self, x, y, w, h, title, subtag, role="teal"):
        p = PALETTE[role]
        self.box(x, y, w, h, rx=14, fill="#FFFFFF", stroke=p["stroke"], stroke_w=2.4, opacity=1.0, layer="cards")
        self.box(x + 10, y + 10, w - 20, 42, rx=9, fill=p["header"], stroke=p["header"], stroke_w=1.0, opacity=1.0, layer="cards")
        self.text_block(
            x + 18, y + 14, w - 36, 34,
            [{"text": title, "size": 15.5, "weight": "bold", "color": "#FFFFFF", "lh": 20}],
            align="center", valign="middle", layer="text",
        )
        self.pill(x + 16, y + 60, w - 32, 26, subtag, role=role, size=11.5, mono=True)

    def failure_footer(self, x, y, w, h, metric_headline, bullet_lines, next_text, next_role="green"):
        self.box(x + 14, y, w - 28, h, rx=11, fill="#FEF2F2", stroke="#B91C1C", stroke_w=2.0, opacity=0.98, layer="cards")
        self.box(x + 22, y + 8, w - 44, 34, rx=7, fill="#B91C1C", stroke="#B91C1C", stroke_w=1.0, opacity=1.0, layer="cards")
        self.text_block(
            x + 28, y + 10, w - 56, 30,
            [{"text": metric_headline, "size": 13.0, "weight": "bold", "mono": True, "color": "#FFFFFF", "lh": 18}],
            align="center", valign="middle", layer="text",
        )
        self.text_block(
            x + 26, y + 50, w - 52, h - 98,
            bullet_lines, align="left", valign="middle", layer="text",
        )
        self.pill(x + 22, y + h - 42, w - 44, 32, next_text, role=next_role, size=11.5, solid=True)

    def to_svg(self) -> str:
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(CANVAS_W)}" height="{int(CANVAS_H)}" '
            f'viewBox="0 0 {int(CANVAS_W)} {int(CANVAS_H)}">',
            "  <defs>",
        ]
        parts.extend(f"    {d}" for d in self.svg_defs)
        parts.append("  </defs>")
        for layer_name in ("edges", "cards", "gfx", "text", "header"):
            parts.append(f'  <g id="layer-{layer_name}">')
            parts.extend(f"    {el}" for el in self.layers[layer_name])
            parts.append("  </g>")
        parts.append("</svg>")
        return "\n".join(parts)


# ==============================================================================
# SLIDE 1: Phase 1-A (3 Visual Experiments + Failures)
# ==============================================================================
def draw_slide1_phase1a(c: SlideCanvas):
    col_w = 486.0
    gap = 43.0
    xs = [28.0, 28.0 + col_w + gap, 28.0 + 2 * (col_w + gap)]  # 28, 557, 1086
    top_y = 112.0
    col_h = 766.0

    # --- Column 1: 1A Softmax Target Shift ---
    x1 = xs[0]
    c.column_shell(x1, top_y, col_w, col_h, "1A: Softmax Target Shift (23e5b0)", "RESAMPLE_MODE=softmax  •  r=2 px  •  T=0.1", role="teal")

    # Visual box: Road strip + r=2 px disc + 8 px extend corridor swallowing shift
    c.box(x1 + 16, 212, col_w - 32, 396, rx=10, fill="#F8FAFC", stroke="#CBD5E1", stroke_w=1.5, layer="cards")
    c.text_block(x1 + 26, 220, col_w - 52, 24, [{"text": "WHAT WE DID (Target Endpoint Only)", "size": 12.0, "weight": "bold", "color": "#0F766E"}], align="center", layer="text")

    # Dark satellite backdrop rectangle
    c.box(x1 + 32, 250, col_w - 64, 216, rx=10, fill="#1E293B", stroke="#334155", stroke_w=1.5, layer="cards")
    # Road asphalt ribbon across the patch
    c.line(x1 + 52, 358, x1 + col_w - 52, 358, stroke="#94A3B8", sw=36, opacity=0.45, layer="gfx")
    c.line(x1 + 52, 358, x1 + col_w - 52, 358, stroke="#CBD5E1", sw=2.0, dashed=True, opacity=0.7, layer="gfx")
    # Extendline +-8px corridor highlighting
    c.box(x1 + 112, 342, 262, 32, rx=8, fill="#F59E0B", stroke="#FBBF24", stroke_w=2.0, opacity=0.35, layer="gfx")
    c.text_block(x1 + 150, 310, 185, 22, [{"text": "±8 px ExtendLine Corridor", "size": 11.5, "weight": "bold", "color": "#FCD34D"}], align="center", layer="text")

    # Fixed source GT dot u
    ux, uy = x1 + 142, 358
    c.circle(ux, uy, 10, "#3B82F6", stroke="#FFFFFF", sw=2.5, layer="gfx")
    c.text_block(ux - 55, 382, 110, 24, [{"text": "u (Fixed GT)", "size": 11.5, "weight": "bold", "color": "#93C5FD"}], align="center", layer="text")

    # Target dot v with r=2px disc of sample offsets -> v'
    vx, vy = x1 + 332, 362
    c.circle(vx, vy, 30, "none", stroke="#5EEAD4", sw=2.0, dashed=True, layer="gfx")
    for dx in (-14, 0, 14):
        for dy in (-14, 0, 14):
            if dx * dx + dy * dy <= 220:
                c.circle(vx + dx, vy + dy, 3.0, "#99F6E4", stroke="none", layer="gfx")
    c.circle(vx - 6, vy + 4, 8, "#64748B", stroke="#FFFFFF", sw=1.8, layer="gfx")
    c.circle(vx + 10, vy - 7, 10, "#14B8A6", stroke="#FFFFFF", sw=2.5, layer="gfx")
    c.arrow([(vx - 4, vy + 2), (vx + 4, vy - 4)], role="teal", width=2.4, halo=False, layer="gfx")
    c.text_block(vx - 58, 398, 125, 34, [
        {"text": "v -> v' (≤2 px)", "size": 11.5, "weight": "bold", "color": "#5EEAD4"},
        {"text": "Still on same road!", "size": 10.5, "color": "#E2E8F0"},
    ], align="center", layer="text")

    # Bottom mini-takeaway diagram inside visual box
    c.box(x1 + 32, 482, col_w - 64, 112, rx=9, fill="#FFFBEB", stroke="#F59E0B", stroke_w=1.6, layer="cards")
    c.text_block(x1 + 44, 490, col_w - 88, 96, [
        {"text": "WHY IT HAD ZERO EFFECT:", "size": 12.0, "weight": "bold", "color": "#B45309", "lh": 18},
        {"text": "• 2 px shift sits inside the 8 px ExtendLine", "size": 12.0, "color": "#1E293B", "lh": 20},
        {"text": "• Source u stayed GT + 0 off-road negative dots", "size": 12.0, "color": "#1E293B", "lh": 20},
    ], valign="middle", layer="text")

    c.failure_footer(
        x1, 622, col_w, 240,
        "FAIL: Patch F1 = 0.9805 (vs. 0.9817 Ctrl)",
        [
            {"text": "✗  r=2 px nudge swallowed by ±8 px corridor", "size": 12.2, "weight": "bold", "color": "#7F1D1D", "lh": 22},
            {"text": "✗  One-sided shift (source u locked to GT)", "size": 12.2, "color": "#7F1D1D", "lh": 22},
            {"text": "✗  No false-positive dots tested in training", "size": 12.2, "color": "#7F1D1D", "lh": 22},
        ],
        "NEEDED NEXT: Shift Both u & v + Add FP Dots ->",
        next_role="green",
    )

    # --- Column 2: 2A Dual Shift + 4 FP Negatives ---
    x2 = xs[1]
    c.column_shell(x2, top_y, col_w, col_h, "2A: Dual Shift + 4 FP Negs (a2 / a1b0)", "RESAMPLE_SOURCES=true  •  INJECT_FP_NODES=4", role="teal")

    c.box(x2 + 16, 212, col_w - 32, 396, rx=10, fill="#F8FAFC", stroke="#CBD5E1", stroke_w=1.5, layer="cards")
    c.text_block(x2 + 26, 220, col_w - 52, 24, [{"text": "WHAT WE DID (Both Ends + Background FP Dots)", "size": 12.0, "weight": "bold", "color": "#0F766E"}], align="center", layer="text")

    # Dark satellite backdrop
    c.box(x2 + 32, 250, col_w - 64, 216, rx=10, fill="#1E293B", stroke="#334155", stroke_w=1.5, layer="cards")
    c.line(x2 + 52, 326, x2 + col_w - 52, 326, stroke="#94A3B8", sw=32, opacity=0.45, layer="gfx")
    # Both u -> u' and v -> v' shifted
    c.circle(x2 + 124, 326, 24, "none", stroke="#5EEAD4", sw=1.8, dashed=True, layer="gfx")
    c.circle(x2 + 132, 320, 9, "#14B8A6", stroke="#FFFFFF", sw=2.2, layer="gfx")
    c.text_block(x2 + 80, 274, 100, 22, [{"text": "u -> u' (r≤2)", "size": 11.2, "weight": "bold", "color": "#5EEAD4"}], align="center", layer="text")

    c.circle(x2 + 340, 326, 24, "none", stroke="#5EEAD4", sw=1.8, dashed=True, layer="gfx")
    c.circle(x2 + 348, 331, 9, "#14B8A6", stroke="#FFFFFF", sw=2.2, layer="gfx")
    c.text_block(x2 + 295, 274, 110, 22, [{"text": "v -> v' (r≤2)", "size": 11.2, "weight": "bold", "color": "#5EEAD4"}], align="center", layer="text")

    # 4 injected FP nodes in dark empty background
    fp_pts = [(x2 + 110, 404), (x2 + 228, 396), (x2 + 314, 404), (x2 + 392, 396)]
    c.line(x2 + 132, 329, x2 + 228, 396, stroke="#EF4444", sw=2.4, dashed=True, layer="gfx")
    for fx, fy in fp_pts:
        c.circle(fx, fy, 8, "#EF4444", stroke="#FFFFFF", sw=2.0, layer="gfx")
    c.text_block(x2 + 123, 434, 240, 22, [{"text": "4 Bg FP Dots (road < 32/255)", "size": 11.2, "weight": "bold", "color": "#FCA5A5"}], align="center", layer="text")
    c.text_block(x2 + 54, 366, 110, 22, [{"text": "M_road ≈ 0!", "size": 11.0, "weight": "bold", "color": "#F87171"}], align="center", layer="text")

    # Visual comparison: Empty bg FP vs Real NMS Clutter
    c.box(x2 + 32, 482, 200, 112, rx=9, fill="#FEF2F2", stroke="#EF4444", stroke_w=1.4, layer="cards")
    c.text_block(x2 + 40, 488, 184, 100, [
        {"text": "2A Synthetic FPs", "size": 11.8, "weight": "bold", "color": "#991B1B", "lh": 18},
        {"text": "Flat dark bg pixels", "size": 11.5, "color": "#475569", "lh": 18},
        {"text": "Trivial to reject!", "size": 11.5, "weight": "bold", "color": "#B91C1C", "lh": 18},
    ], align="center", valign="middle", layer="text")

    c.box(x2 + 254, 482, 200, 112, rx=9, fill="#FFFBEB", stroke="#F59E0B", stroke_w=1.4, layer="cards")
    c.text_block(x2 + 262, 488, 184, 100, [
        {"text": "Real Inference NMS", "size": 11.8, "weight": "bold", "color": "#92400E", "lh": 18},
        {"text": "Noisy peaks near", "size": 11.5, "color": "#475569", "lh": 18},
        {"text": "roofs, shadows & alleys", "size": 11.5, "weight": "bold", "color": "#B45309", "lh": 18},
    ], align="center", valign="middle", layer="text")

    c.failure_footer(
        x2, 622, col_w, 240,
        "FAIL: 3-Seed F1 = 0.9807 (Tied Control)",
        [
            {"text": "✗  Dual r=2 px still stays glued to GT roads", "size": 12.2, "weight": "bold", "color": "#7F1D1D", "lh": 22},
            {"text": "✗  Empty bg FP dots don't match real NMS errors", "size": 12.2, "color": "#7F1D1D", "lh": 22},
            {"text": "✗  Node Chamfer stuck at 31.95 px (vs. 32.26)", "size": 12.2, "color": "#7F1D1D", "lh": 22},
        ],
        "NEEDED NEXT: Real NMS Nodes in Training ->",
        next_role="green",
    )

    # --- Column 3: 3A On-Policy NMS + Dijkstra ---
    x3 = xs[2]
    c.column_shell(x3, top_y, col_w, col_h, "3A: On-Policy NMS + Dijkstra (6b82d5)", "NMS_GT_TRAINING_NODES=true  •  τ=8 px", role="red")

    c.box(x3 + 16, 212, col_w - 32, 396, rx=10, fill="#F8FAFC", stroke="#CBD5E1", stroke_w=1.5, layer="cards")
    c.text_block(x3 + 26, 220, col_w - 52, 24, [{"text": "WHAT WE DID (Live Mask NMS -> Snap to GT)", "size": 12.0, "weight": "bold", "color": "#B91C1C"}], align="center", layer="text")

    # Visual: Forked / parallel GT road branches + noisy NMS stars snapping to WRONG branch!
    c.box(x3 + 32, 250, col_w - 64, 216, rx=10, fill="#1E293B", stroke="#334155", stroke_w=1.5, layer="cards")
    # Two nearby parallel / Y-fork GT roads
    c.line(x3 + 56, 312, x3 + 412, 312, stroke="#60A5FA", sw=14, opacity=0.45, layer="gfx")
    c.line(x3 + 56, 378, x3 + 412, 378, stroke="#60A5FA", sw=14, opacity=0.45, layer="gfx")
    c.line(x3 + 56, 312, x3 + 140, 345, stroke="#60A5FA", sw=12, opacity=0.45, layer="gfx")
    c.text_block(x3 + 290, 282, 130, 20, [{"text": "GT Road A", "size": 11.0, "weight": "bold", "color": "#93C5FD"}], align="center", layer="text")
    c.text_block(x3 + 290, 392, 130, 20, [{"text": "GT Road B", "size": 11.0, "weight": "bold", "color": "#93C5FD"}], align="center", layer="text")

    # GT dots on A and B
    c.circle(x3 + 148, 312, 7, "#3B82F6", stroke="#FFFFFF", sw=2.0, layer="gfx")
    c.circle(x3 + 265, 312, 7, "#3B82F6", stroke="#FFFFFF", sw=2.0, layer="gfx")
    c.circle(x3 + 265, 378, 7, "#3B82F6", stroke="#FFFFFF", sw=2.0, layer="gfx")

    # Noisy NMS dot drifting between A and B -> snaps to WRONG branch B!
    c.circle(x3 + 265, 342, 9, "#F59E0B", stroke="#FFFFFF", sw=2.2, layer="gfx")
    c.text_block(x3 + 280, 330, 100, 22, [{"text": "Noisy NMS", "size": 11.0, "weight": "bold", "color": "#FCD34D"}], align="left", layer="text")
    c.arrow([(x3 + 265, 351), (x3 + 265, 370)], role="red", width=2.8, halo=False, layer="gfx")
    # Wrong Dijkstra edge label flip
    c.line(x3 + 148, 312, x3 + 265, 378, stroke="#EF4444", sw=2.8, dashed=True, layer="gfx")
    c.pill(x3 + 110, 422, 266, 28, "Dijkstra Label FLIPS: True <-> False!", role="red", size=11.0, solid=True)

    # Loss explosion mini bar
    c.box(x3 + 32, 482, col_w - 64, 112, rx=9, fill="#FEF2F2", stroke="#B91C1C", stroke_w=1.6, layer="cards")
    c.text_block(x3 + 44, 490, col_w - 88, 96, [
        {"text": "WHY IT COLLAPSED:", "size": 12.0, "weight": "bold", "color": "#991B1B", "lh": 18},
        {"text": "• val_topo_loss exploded: 0.027 -> 1.881 (70×!)", "size": 12.0, "weight": "bold", "color": "#1E293B", "lh": 20},
        {"text": "• Moving peaks + CPU Dijkstra = 7,279 s/ep (2× slower)", "size": 12.0, "color": "#475569", "lh": 20},
    ], valign="middle", layer="text")

    c.failure_footer(
        x3, 622, col_w, 240,
        "COLLAPSED: Patch F1 = 0.5949 (Loss 1.92)",
        [
            {"text": "✗  τ=8 px snap binds noisy peaks to wrong branch", "size": 12.2, "weight": "bold", "color": "#7F1D1D", "lh": 22},
            {"text": "✗  Flipped labels poison TopoNet Transformer", "size": 12.2, "color": "#7F1D1D", "lh": 22},
            {"text": "✗  Phase 1-A falsified: node jitter ≠ root issue!", "size": 12.2, "weight": "bold", "color": "#7F1D1D", "lh": 22},
        ],
        "PIVOT TO 1B: Fix Edge Curve Evidence ->",
        next_role="amber",
    )

    # Arrows connecting 1A -> 2A -> 3A
    c.arrow([(x1 + col_w, 490), (x2, 490)], role="green", width=4.0)
    c.arrow([(x2 + col_w, 490), (x3, 490)], role="green", width=4.0)


# ==============================================================================
# SLIDE 2: Why Phase 1-B? + Phase 1-B (3 Visual Experiments + Failures)
# ==============================================================================
def draw_slide2_phase1b(c: SlideCanvas):
    # Left Hero Column: WHY 1B? (x=28, w=368)
    wx, wy, ww, wh = 28.0, 112.0, 368.0, 766.0
    c.column_shell(wx, wy, ww, wh, "Why Phase 1-B After Phase 1-A?", "Straight Chord Misses Curved Roads", role="amber")

    # Mini 1-A summary bar chart
    c.box(wx + 16, 210, ww - 32, 134, rx=10, fill="#FFFBEB", stroke="#F59E0B", stroke_w=1.5, layer="cards")
    c.text_block(wx + 24, 216, ww - 48, 22, [{"text": "Phase 1-A Verdict (Patch F1 vs. Ctrl)", "size": 11.5, "weight": "bold", "color": "#92400E"}], align="center", layer="text")
    bars_1a = [("Ctrl", 0.982, "#1E3A8A"), ("1A", 0.981, "#64748B"), ("2A", 0.981, "#64748B"), ("3A", 0.595, "#B91C1C")]
    for i, (lbl, val, col) in enumerate(bars_1a):
        bx = wx + 34 + i * 82
        bh = max(14, (val - 0.45) * 110.0)
        by = 312 - bh
        c.box(bx, by, 48, bh, rx=4, fill=col, stroke=col, stroke_w=1.0, opacity=0.95, layer="gfx")
        c.text_block(bx - 6, by - 18, 60, 18, [{"text": f"{val:.3f}", "size": 10.2, "weight": "bold", "mono": True, "color": col}], align="center", layer="text")
        c.text_block(bx - 6, 316, 60, 18, [{"text": lbl, "size": 10.5, "weight": "bold", "color": "#334155"}], align="center", layer="text")

    # BIG Visual: Curved Road where Red Straight Line misses, Green Hermite Curve hits!
    c.box(wx + 16, 356, ww - 32, 314, rx=10, fill="#1E293B", stroke="#334155", stroke_w=1.6, layer="cards")
    c.text_block(wx + 24, 364, ww - 48, 24, [{"text": "THE STRAIGHT-CHORD BLIND SPOT", "size": 11.8, "weight": "bold", "color": "#FCD34D"}], align="center", layer="text")

    # Curved asphalt road arc inside (wx+32..wx+ww-32, y=410..560)
    p0x, p0y = wx + 66, 542
    p1x, p1y = wx + ww - 66, 536
    ctrlx, ctrly = wx + ww / 2, 392
    c.svg_raw(f'<path d="M {p0x:.1f} {p0y:.1f} Q {ctrlx:.1f} {ctrly:.1f} {p1x:.1f} {p1y:.1f}" fill="none" stroke="#94A3B8" stroke-width="32" stroke-linecap="round" stroke-opacity="0.5"/>')
    c.svg_raw(f'<path d="M {p0x:.1f} {p0y:.1f} Q {ctrlx:.1f} {ctrly:.1f} {p1x:.1f} {p1y:.1f}" fill="none" stroke="#2DD4BF" stroke-width="3.6" stroke-dasharray="6 4"/>')
    # Straight red chord cutting off road!
    c.line(p0x, p0y, p1x, p1y, stroke="#EF4444", sw=3.8, layer="gfx")
    # Tangent vectors at endpoints
    c.arrow([(p0x, p0y), (p0x + 28, p0y - 38)], role="teal", width=2.6, halo=False, layer="gfx")
    c.arrow([(p1x, p1y), (p1x + 22, p1y + 30)], role="teal", width=2.6, halo=False, layer="gfx")
    c.circle(p0x, p0y, 8, "#3B82F6", stroke="#FFFFFF", sw=2.2, layer="gfx")
    c.circle(p1x, p1y, 8, "#3B82F6", stroke="#FFFFFF", sw=2.2, layer="gfx")
    c.text_block(wx + 50, 412, ww - 100, 22, [{"text": "✓ Hermite Spline Follows Bend", "size": 11.5, "weight": "bold", "color": "#5EEAD4"}], align="center", layer="text")
    c.text_block(wx + 44, 560, ww - 88, 22, [{"text": "✗ Straight Chord Hits Grass (M=0)", "size": 11.5, "weight": "bold", "color": "#FCA5A5"}], align="center", layer="text")

    c.box(wx + 32, 594, ww - 64, 60, rx=8, fill="#0F172A", stroke="#475569", stroke_w=1.2, layer="cards")
    c.text_block(wx + 40, 598, ww - 80, 52, [
        {"text": "Moving endpoints ±2 px (1A–3A) couldn't", "size": 11.2, "color": "#E2E8F0", "lh": 17},
        {"text": "fix straight chords missing curves & ramps!", "size": 11.2, "weight": "bold", "color": "#FCD34D", "lh": 17},
    ], align="center", valign="middle", layer="text")

    # Bottom 1B Hypothesis Summary Box
    c.box(wx + 16, 684, ww - 32, 178, rx=10, fill="#F0FDFA", stroke="#0F766E", stroke_w=2.0, layer="cards")
    c.box(wx + 24, 692, ww - 48, 32, rx=7, fill="#0F766E", stroke="#0F766E", stroke_w=1.0, layer="cards")
    c.text_block(wx + 28, 694, ww - 56, 28, [{"text": "PHASE 1-B HYPOTHESIS", "size": 12.2, "weight": "bold", "color": "#FFFFFF"}], align="center", valign="middle", layer="text")
    c.text_block(wx + 26, 732, ww - 52, 80, [
        {"text": "1. Expand Decoder: 2 → 4 ch (+ cos, sin)", "size": 11.8, "weight": "bold", "color": "#115E59", "lh": 22},
        {"text": "2. Curve Sampler: 150-pt Hermite Spline", "size": 11.8, "weight": "bold", "color": "#115E59", "lh": 22},
    ], valign="middle", layer="text")
    c.pill(wx + 24, 816, ww - 48, 34, "TEST IN 3 STEPS (1B → 2B → 3B) →", role="teal", size=11.0, solid=True)

    # --- 3 Phase 1-B Columns (x = 428, 818, 1208, w = 362, gap = 28) ---
    b_w = 362.0
    b_gap = 28.0
    bxs = [428.0, 428.0 + b_w + b_gap, 428.0 + 2 * (b_w + b_gap)]

    # --- Col 1: 1B Curved Screen (a0b1) ---
    bx1 = bxs[0]
    c.column_shell(bx1, wy, b_w, wh, "1B: Tangent + Hermite (a0b1)", "3 Seeds (42,43,44)  •  CURVED=true", role="teal")

    c.box(bx1 + 14, 210, b_w - 28, 398, rx=10, fill="#F8FAFC", stroke="#CBD5E1", stroke_w=1.5, layer="cards")
    c.text_block(bx1 + 22, 218, b_w - 44, 22, [{"text": "WHAT WE DID & THE HIDDEN BUG", "size": 11.5, "weight": "bold", "color": "#0F766E"}], align="center", layer="text")

    # Visual: 2-ch checkpoint -> 4-ch decoder mismatch shattering KP channel!
    c.box(bx1 + 26, 248, b_w - 52, 184, rx=9, fill="#FFFFFF", stroke="#94A3B8", stroke_w=1.4, layer="cards")
    c.text_block(bx1 + 34, 254, b_w - 68, 20, [{"text": "map_decoder.7 Warm-Start Mismatch:", "size": 11.2, "weight": "bold", "color": "#1E293B"}], align="center", layer="text")
    # 2 pretrained channels
    c.pill(bx1 + 40, 282, 64, 28, "KP", role="navy", size=11.0, solid=True)
    c.pill(bx1 + 110, 282, 64, 28, "Road", role="navy", size=11.0, solid=True)
    c.text_block(bx1 + 180, 284, 34, 24, [{"text": "≠", "size": 18.0, "weight": "bold", "color": "#B91C1C"}], align="center", valign="middle", layer="text")
    # 4 target channels with red X on KP!
    c.pill(bx1 + 216, 282, 54, 28, "KP ✗", role="red", size=10.5, solid=True)
    c.pill(bx1 + 274, 282, 58, 28, "Rd+t", role="teal", size=10.5)

    # Big KP IoU crash bar visual
    c.box(bx1 + 40, 326, b_w - 80, 92, rx=7, fill="#FEF2F2", stroke="#EF4444", stroke_w=1.4, layer="cards")
    c.text_block(bx1 + 48, 332, b_w - 96, 80, [
        {"text": "SILENT RESET BUG CAUGHT!", "size": 11.8, "weight": "bold", "color": "#B91C1C", "lh": 18},
        {"text": "All pretrained map_decoder.7 weights skipped!", "size": 11.0, "color": "#1E293B", "lh": 18},
        {"text": "KP IoU Crashed:  0.203  ───▶  0.0007!", "size": 11.4, "weight": "bold", "mono": True, "color": "#B91C1C", "lh": 20},
    ], align="center", valign="middle", layer="text")

    # Visual: Why proxy hid it (GT nodes only)
    c.box(bx1 + 26, 444, b_w - 52, 150, rx=9, fill="#FFFBEB", stroke="#F59E0B", stroke_w=1.5, layer="cards")
    c.text_block(bx1 + 36, 452, b_w - 72, 134, [
        {"text": "WHY PROXY METRIC HID IT:", "size": 11.5, "weight": "bold", "color": "#B45309", "lh": 18},
        {"text": "• Hermite Curve dropped Chamfer -> 30.61 px", "size": 11.2, "color": "#1E293B", "lh": 20},
        {"text": "• Patch val topo_f1 used GT dots (not KP mask)", "size": 11.2, "color": "#1E293B", "lh": 20},
        {"text": "• So 0.9808 F1 ranked a0b1 #1 despite KP=0!", "size": 11.2, "weight": "bold", "color": "#991B1B", "lh": 20},
    ], valign="middle", layer="text")

    c.failure_footer(
        bx1, 622, b_w, 240,
        "FAIL: KP IoU 0.0007 | Proxy F1 0.9808",
        [
            {"text": "✗  2->4 ch mismatch wiped KP predictions", "size": 11.6, "weight": "bold", "color": "#7F1D1D", "lh": 22},
            {"text": "✗  Patch proxy metric blind to KP wipeout", "size": 11.6, "color": "#7F1D1D", "lh": 22},
            {"text": "✗  Road IoU fell 0.643 -> 0.628", "size": 11.6, "color": "#7F1D1D", "lh": 22},
        ],
        "NEXT: Test 2A+1B Grid & Full 5-Ep Run →",
        next_role="green",
    )

    # --- Col 2: 2B Combined Grid (a1b1) ---
    bx2 = bxs[1]
    c.column_shell(bx2, wy, b_w, wh, "2B: Dual Shift + Hermite (a1b1)", "2×2 Factorial Cell  •  3 Seeds", role="teal")

    c.box(bx2 + 14, 210, b_w - 28, 398, rx=10, fill="#F8FAFC", stroke="#CBD5E1", stroke_w=1.5, layer="cards")
    c.text_block(bx2 + 22, 218, b_w - 44, 22, [{"text": "WHAT WE DID (Stacking 2A + 1B)", "size": 11.5, "weight": "bold", "color": "#0F766E"}], align="center", layer="text")

    # Visual formula: [2A] + [1B] -> Conflict
    c.box(bx2 + 26, 248, b_w - 52, 62, rx=8, fill="#FFFBEB", stroke="#B45309", stroke_w=1.4, layer="cards")
    c.text_block(bx2 + 34, 252, b_w - 68, 54, [
        {"text": "2A: Dual r≤2 Softmax + 4 Bg FP", "size": 11.5, "weight": "bold", "color": "#92400E", "lh": 18},
        {"text": "(Needs sharp M_kp + M_road peaks!)", "size": 10.8, "color": "#475569", "lh": 16},
    ], align="center", valign="middle", layer="text")

    c.text_block(bx2 + 26, 312, b_w - 52, 22, [{"text": "+", "size": 18.0, "weight": "bold", "color": "#0F766E"}], align="center", valign="middle", layer="text")

    c.box(bx2 + 26, 336, b_w - 52, 66, rx=8, fill="#FEF2F2", stroke="#B91C1C", stroke_w=1.4, layer="cards")
    c.text_block(bx2 + 34, 340, b_w - 68, 58, [
        {"text": "1B: 4-Ch Decoder (KP ≈ 0!) + Hermite", "size": 11.5, "weight": "bold", "color": "#991B1B", "lh": 18},
        {"text": "(M_kp wiped -> resampler only sees Road!)", "size": 10.8, "color": "#7F1D1D", "lh": 16},
    ], align="center", valign="middle", layer="text")

    # Visual 2x2 Matrix Box
    c.box(bx2 + 26, 418, b_w - 52, 176, rx=9, fill="#FFFFFF", stroke="#64748B", stroke_w=1.5, layer="cards")
    c.text_block(bx2 + 34, 424, b_w - 68, 22, [{"text": "2×2 FACTORIAL GRID (3-Seed Mean F1)", "size": 11.2, "weight": "bold", "color": "#1E293B"}], align="center", layer="text")

    cells = [
        (bx2 + 40, 452, "Ctrl (a0b0)", "0.9817", "navy", False),
        (bx2 + 188, 452, "2A (a1b0)", "0.9807", "slate", False),
        (bx2 + 40, 520, "1B (a0b1)", "0.9808", "teal", False),
        (bx2 + 188, 520, "2B (a1b1)", "0.9804 ✗", "red", True),
    ]
    for cx, cy, cname, cval, crole, solid in cells:
        p = PALETTE[crole]
        c.box(cx, cy, 134, 58, rx=7, fill=p["header"] if solid else p["fill"], stroke=p["stroke"], stroke_w=1.8, layer="cards")
        c.text_block(cx + 6, cy + 6, 122, 46, [
            {"text": cname, "size": 10.8, "weight": "bold", "color": "#FFFFFF" if solid else "#334155", "lh": 17},
            {"text": cval, "size": 12.2, "weight": "bold", "mono": True, "color": "#FFFFFF" if solid else p["stroke"], "lh": 19},
        ], align="center", valign="middle", layer="text")

    c.failure_footer(
        bx2, 622, b_w, 240,
        "FAIL: 0.9804 (Worst in 2×2) | KP 0.0004",
        [
            {"text": "✗  Double penalty: KP reset + noisy resamp", "size": 11.6, "weight": "bold", "color": "#7F1D1D", "lh": 22},
            {"text": "✗  Resampling hurt both Base & Curved runs", "size": 11.6, "color": "#7F1D1D", "lh": 22},
            {"text": "✗  Seeds 42 & 43 scored KP IoU = 0.0000!", "size": 11.6, "color": "#7F1D1D", "lh": 22},
        ],
        "NEXT: Drop Resamp; Run Full 5-Ep Eval ->",
        next_role="green",
    )

    # --- Col 3: 3B Full 5-Epoch Eval (full_best_1 / 7ab6d33a10fb) ---
    bx3 = bxs[2]
    c.column_shell(bx3, wy, b_w, wh, "3B: Full 5-Ep Graph Eval (7ab6d3)", "5 Epochs (6,615 steps)  •  Test & DeepGlobe", role="purple")

    c.box(bx3 + 14, 210, b_w - 28, 398, rx=10, fill="#F8FAFC", stroke="#CBD5E1", stroke_w=1.5, layer="cards")
    c.text_block(bx3 + 22, 218, b_w - 44, 22, [{"text": "REAL GRAPH RESULTS (No More Proxy!)", "size": 11.5, "weight": "bold", "color": "#5B21B6"}], align="center", layer="text")

    # Visual Bar Pair 1: SpaceNet Test 382 (Red drop)
    c.box(bx3 + 26, 248, b_w - 52, 134, rx=9, fill="#FFFFFF", stroke="#B45309", stroke_w=1.5, layer="cards")
    c.text_block(bx3 + 34, 254, b_w - 68, 20, [{"text": "SpaceNet Test (382 Real Extracted Graphs)", "size": 11.2, "weight": "bold", "color": "#1E293B"}], align="center", layer="text")
    # Horizontal bar comparison
    c.text_block(bx3 + 36, 280, 72, 20, [{"text": "Base F1", "size": 10.6, "weight": "bold", "color": "#1E3A8A"}], layer="text")
    c.box(bx3 + 108, 281, 148, 15, rx=4, fill="#1E3A8A", stroke="none", layer="gfx")
    c.text_block(bx3 + 262, 280, 68, 20, [{"text": "80.48", "size": 10.6, "weight": "bold", "mono": True, "color": "#1E3A8A"}], layer="text")

    c.text_block(bx3 + 36, 303, 72, 20, [{"text": "3B F1", "size": 10.6, "weight": "bold", "color": "#B91C1C"}], layer="text")
    c.box(bx3 + 108, 304, 142, 15, rx=4, fill="#EF4444", stroke="none", layer="gfx")
    c.text_block(bx3 + 262, 303, 70, 20, [{"text": "80.30 ↓", "size": 10.6, "weight": "bold", "mono": True, "color": "#B91C1C"}], layer="text")

    c.text_block(bx3 + 34, 330, b_w - 68, 44, [
        {"text": "APLS: 70.93 vs. 71.40 base", "size": 10.6, "weight": "bold", "mono": True, "color": "#991B1B", "lh": 17},
        {"text": "KP IoU: 0.021 vs. 0.203!", "size": 10.6, "weight": "bold", "mono": True, "color": "#B91C1C", "lh": 17},
    ], align="center", valign="middle", layer="text")

    # Visual Bar Pair 2: DeepGlobe Zero-Shot (Green gain)
    c.box(bx3 + 26, 394, b_w - 52, 102, rx=9, fill="#F0FDF4", stroke="#15803D", stroke_w=1.5, layer="cards")
    c.text_block(bx3 + 34, 400, b_w - 68, 20, [{"text": "DeepGlobe Zero-Shot (1,226 Unseen Rural Tiles)", "size": 11.0, "weight": "bold", "color": "#166534"}], align="center", layer="text")
    c.text_block(bx3 + 36, 426, 72, 20, [{"text": "Base IoU", "size": 10.6, "weight": "bold", "color": "#475569"}], layer="text")
    c.box(bx3 + 108, 427, 122, 16, rx=4, fill="#64748B", stroke="none", layer="gfx")
    c.text_block(bx3 + 236, 426, 90, 20, [{"text": "0.1630", "size": 10.6, "weight": "bold", "mono": True, "color": "#475569"}], layer="text")

    c.text_block(bx3 + 36, 452, 72, 20, [{"text": "3B IoU", "size": 10.6, "weight": "bold", "color": "#15803D"}], layer="text")
    c.box(bx3 + 108, 453, 142, 16, rx=4, fill="#16A34A", stroke="none", layer="gfx")
    c.text_block(bx3 + 256, 452, 78, 20, [{"text": "0.1869 ↑", "size": 10.6, "weight": "bold", "mono": True, "color": "#15803D"}], layer="text")

    # 3 Audit Fixes Unlocked
    c.box(bx3 + 26, 508, b_w - 52, 86, rx=9, fill="#EFF6FF", stroke="#1E3A8A", stroke_w=1.5, layer="cards")
    c.text_block(bx3 + 34, 514, b_w - 68, 74, [
        {"text": "3 AUDIT FIXES UNLOCKED FOR PHASE 2:", "size": 11.2, "weight": "bold", "color": "#1E3A8A", "lh": 18},
        {"text": "✓ Slice-wise 2->4 load   ✓ 127-tile Val Gate", "size": 11.0, "weight": "bold", "color": "#0F766E", "lh": 20},
        {"text": "✓ RAM 4.5->2.1 GB (removed rtree OOM)", "size": 11.0, "weight": "bold", "color": "#0F766E", "lh": 20},
    ], align="center", valign="middle", layer="text")

    c.failure_footer(
        bx3, 622, b_w, 240,
        "FAIL: Test 0.8030 < 0.8048 | APLS 0.7093",
        [
            {"text": "✗  Pre-fix KP reset hurt Test edge recall", "size": 11.6, "weight": "bold", "color": "#7F1D1D", "lh": 22},
            {"text": "✗  Patch F1=0.9818 lied while KP crashed", "size": 11.6, "color": "#7F1D1D", "lh": 22},
            {"text": "✗  ViT 16×16 spatial blur still bottleneck!", "size": 11.6, "weight": "bold", "color": "#7F1D1D", "lh": 22},
        ],
        "PIVOT: Multi-Scale Features (Phase 2 Exp 1-6) ->",
        next_role="teal",
    )

    # Arrows connecting Why 1B -> 1B -> 2B -> 3B
    c.arrow([(wx + ww, 490), (bxs[0], 490)], role="amber", width=4.0)
    c.arrow([(bxs[0] + b_w, 490), (bxs[1], 490)], role="green", width=3.6)
    c.arrow([(bxs[1] + b_w, 490), (bxs[2], 490)], role="green", width=3.6)


SLIDES = [
    (
        "slide1_phase1a_node_resampling",
        "Phase 1-A: Node Resampling Experiments (1A → 2A → 3A)",
        "Goal: Close train-vs-test candidate node shift  •  Result: Falsified → Pivoted to Phase 1-B",
        [
            {"text": "Baseline Anchor: 2h Ctrl F1 = 0.9817  |  5-Ep Test = 0.8048", "size": 12.2, "weight": "bold", "mono": True, "color": "#1E3A8A", "lh": 20},
            {"text": "Train: GT Nodes (±1 px)   vs.   Test: Mask NMS (Chamfer 32.3 px)", "size": 11.4, "color": "#334155", "lh": 18},
        ],
        "navy",
        draw_slide1_phase1a,
    ),
    (
        "slide2_why1b_and_phase1b_curved",
        "Why Phase 1-B? & Curved Evidence Experiments (1B → 2B → 3B)",
        "Goal: Sample curving road paths via tangent-guided Hermite splines  •  Result: Caught 3 bugs → Pivoted to Phase 2",
        [
            {"text": "Color Key:  [Amber] Pivot Logic   [Teal] New 1B   [Red] Failure / Bug", "size": 11.6, "weight": "bold", "color": "#0F172A", "lh": 20},
            {"text": "Transparent Canvas: Drop onto ANY slide background color!", "size": 11.2, "color": "#0F766E", "weight": "bold", "lh": 18},
        ],
        "teal",
        draw_slide2_phase1b,
    ),
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W_IN)
    prs.slide_height = Inches(SLIDE_H_IN)
    blank_layout = prs.slide_layouts[6]

    inkscape = shutil.which("inkscape")
    if not inkscape:
        raise RuntimeError("Inkscape is required to export transparent PNGs.")

    for slug, title, subtitle, right_lines, right_role, draw_fn in SLIDES:
        slide = prs.slides.add_slide(blank_layout)
        canvas = SlideCanvas(slide, title, subtitle, right_lines, right_role)
        draw_fn(canvas)

        svg_path = OUT_DIR / f"{slug}.svg"
        png_path = OUT_DIR / f"{slug}.png"
        svg_path.write_text(canvas.to_svg(), encoding="utf-8")

        # Keep background transparent (alpha=0) so user can use any background color!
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
        print(f"Generated transparent {svg_path.name} and {png_path.name}")

    pptx_path = OUT_DIR / "phase1_visual_2slides.pptx"
    prs.save(pptx_path)
    print(f"Saved editable {pptx_path}")


if __name__ == "__main__":
    main()
