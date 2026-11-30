#!/usr/bin/env python3
"""Generate 8 code-faithful technical diagrams as editable transparent-background SVGs and native PPTX shapes."""

from pathlib import Path
from xml.sax.saxutils import escape
import math

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "Docs" / "figures" / "diagrams"

CANVAS_W = 1600.0
CANVAS_H = 900.0
SLIDE_W_IN = 13.333333
SLIDE_H_IN = 7.5

FONT_SANS = "'Inter', 'DejaVu Sans', sans-serif"
FONT_MONO = "'Liberation Mono', 'DejaVu Sans Mono', monospace"

# Consistent Semantic Palette:
# - Navy / Blue  : Baseline SAM-Road++ components
# - Teal / Green : Our custom extensions (extensions/)
# - Orange       : Feature fusion, gates, residual sums, critical bottlenecks
# - Slate        : Neutral headers, equations, code annotations
PALETTE = {
    "navy": {
        "fill": "#EFF6FF",
        "stroke": "#1E3A8A",
        "header": "#1E3A8A",
        "badge": "#DBEAFE",
        "badge_text": "#1E3A8A",
        "text": "#0F172A",
    },
    "teal": {
        "fill": "#ECFDF5",
        "stroke": "#0F766E",
        "header": "#0F766E",
        "badge": "#CCFBF1",
        "badge_text": "#115E59",
        "text": "#0F172A",
    },
    "orange": {
        "fill": "#FFF7ED",
        "stroke": "#C2410C",
        "header": "#C2410C",
        "badge": "#FFEDD5",
        "badge_text": "#9A3412",
        "text": "#0F172A",
    },
    "slate": {
        "fill": "#F8FAFC",
        "stroke": "#475569",
        "header": "#334155",
        "badge": "#E2E8F0",
        "badge_text": "#1E293B",
        "text": "#0F172A",
    },
    "white": {
        "fill": "#FFFFFF",
        "stroke": "#CBD5E1",
        "header": "#0F172A",
        "badge": "#F1F5F9",
        "badge_text": "#334155",
        "text": "#0F172A",
    },
}


def _rgb(hex_color):
    h = hex_color.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _px_x(px):
    return Inches(px * SLIDE_W_IN / CANVAS_W)


def _px_y(px):
    return Inches(px * SLIDE_H_IN / CANVAS_H)


def _px_pt(px):
    # Scale 1600px->960pt (13.333in * 72pt/in = 960pt): factor = 0.6
    return Pt(max(6.0, px * 0.6))


def _set_pptx_dash(shape, dashed):
    if not dashed:
        return
    ln = shape.line._get_or_add_ln()
    for child in list(ln):
        if child.tag.endswith("prstDash"):
            ln.remove(child)
    ln.append(parse_xml(f'<a:prstDash {nsdecls("a")} val="dash"/>'))


def _set_pptx_arrow_end(connector, end_arrow=True, start_arrow=False):
    ln = connector.line._get_or_add_ln()
    for tag in ("headEnd", "tailEnd"):
        for child in list(ln):
            if child.tag.endswith(tag):
                ln.remove(child)
    if start_arrow:
        ln.append(parse_xml(f'<a:headEnd {nsdecls("a")} type="triangle" w="med" len="med"/>'))
    if end_arrow:
        ln.append(parse_xml(f'<a:tailEnd {nsdecls("a")} type="triangle" w="med" len="med"/>'))


class DualCanvas:
    """Simultaneously builds a clean transparent SVG and an editable PowerPoint slide."""

    def __init__(self, slide, title, subtitle):
        self.slide = slide
        self.svg_defs = [
            f'<marker id="arrow-{name}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{PALETTE[name]["stroke"]}"/></marker>'
            for name in ("navy", "teal", "orange", "slate")
        ]
        self.layers = {
            "regions": [],
            "edges": [],
            "cards": [],
            "text": [],
            "header": [],
        }
        self._draw_header(title, subtitle)

    def _svg_rect(self, layer, x, y, w, h, rx, fill, stroke, stroke_w=2.0, dashed=False, opacity=1.0):
        dash_attr = ' stroke-dasharray="8 5"' if dashed else ""
        op_attr = f' fill-opacity="{opacity}"' if opacity < 1.0 else ""
        self.layers[layer].append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
            f'fill="{fill}"{op_attr} stroke="{stroke}" stroke-width="{stroke_w:.1f}"{dash_attr}/>'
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

    def _svg_text(self, layer, x, y, text, size=14, color="#0F172A", weight="normal",
                  anchor="start", mono=False, italic=False):
        ff = FONT_MONO if mono else FONT_SANS
        fs = ' font-style="italic"' if italic else ""
        self.layers[layer].append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{ff}" font-size="{size:.1f}" '
            f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{fs}>{escape(text)}</text>'
        )

    def _pptx_textbox(self, x, y, w, h, lines, align="left", valign="top"):
        tb = self.slide.shapes.add_textbox(_px_x(x), _px_y(y), _px_x(w), _px_y(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.03)
        tf.margin_right = Inches(0.03)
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
            r.font.italic = bool(line.get("italic", False))
            r.font.color.rgb = _rgb(line.get("color", "#0F172A"))
        return tb

    def add_text_block(self, x, y, w, h, lines, align="left", valign="top", layer="text"):
        """Render multi-line text to both SVG and a single grouped PPTX textbox."""
        if not lines:
            return
        total_h = sum(line.get("lh", line.get("size", 14) * 1.35) for line in lines)
        if valign == "middle":
            cur_y = y + (h - total_h) / 2.0
        else:
            cur_y = y
        tx = x if align == "left" else (x + w / 2.0 if align == "center" else x + w)
        anchor = "start" if align == "left" else ("middle" if align == "center" else "end")
        for line in lines:
            sz = line.get("size", 14)
            lh = line.get("lh", sz * 1.35)
            baseline_y = cur_y + sz * 0.85
            self._svg_text(
                layer, tx, baseline_y, line["text"],
                size=sz, color=line.get("color", "#0F172A"),
                weight=line.get("weight", "normal"), anchor=anchor,
                mono=line.get("mono", False), italic=line.get("italic", False),
            )
            cur_y += lh
        self._pptx_textbox(x, y, w, h, lines, align=align, valign=valign)

    def _draw_header(self, title, subtitle):
        # Left title pill (opaque white card so readable over transparent canvas anywhere)
        self._svg_rect("header", 30, 14, 1010, 66, 12, "#FFFFFF", "#CBD5E1", 2.0, opacity=0.97)
        self._pptx_rect(30, 14, 1010, 66, 12, "#FFFFFF", "#CBD5E1", 2.0)
        self.add_text_block(
            48, 20, 975, 54,
            [
                {"text": title, "size": 22, "weight": "bold", "color": "#0F172A", "lh": 27},
                {"text": subtitle, "size": 13.5, "color": "#475569", "lh": 18},
            ],
            layer="header",
        )

        # Right legend pill
        self._svg_rect("header", 1058, 14, 512, 66, 12, "#FFFFFF", "#CBD5E1", 2.0, opacity=0.97)
        self._pptx_rect(1058, 14, 512, 66, 12, "#FFFFFF", "#CBD5E1", 2.0)
        swatches = [
            (1078, "navy", "Baseline (SAM-Road++)"),
            (1265, "teal", "Our Additions"),
            (1418, "orange", "Feature Fusion"),
        ]
        for sx, role, lbl in swatches:
            col = PALETTE[role]["header"]
            self._svg_rect("header", sx, 36, 18, 18, 4, col, col, 1.0)
            self._pptx_rect(sx, 36, 18, 18, 4, col, col, 1.0)
            self.add_text_block(
                sx + 25, 34, 158, 24,
                [{"text": lbl, "size": 13, "weight": "bold", "color": "#1E293B", "lh": 18}],
                layer="header",
            )

    def region(self, x, y, w, h, title, role="navy", dashed=False):
        """Draw a large background grouping region with a colored header tag."""
        p = PALETTE[role]
        self._svg_rect("regions", x, y, w, h, 14, p["fill"], p["stroke"], 2.0, dashed=dashed, opacity=0.88)
        self._pptx_rect(x, y, w, h, 14, p["fill"], p["stroke"], 2.0, dashed=dashed)
        # Header band
        hdr_h = 34
        self._svg_rect("regions", x, y, w, hdr_h, 10, p["header"], p["header"], 1.0)
        self._pptx_rect(x, y, w, hdr_h, 10, p["header"], p["header"], 1.0)
        self.add_text_block(
            x + 14, y + 6, w - 28, 24,
            [{"text": title, "size": 15, "weight": "bold", "color": "#FFFFFF", "lh": 20}],
            layer="header",
        )

    def card(self, x, y, w, h, title, body_lines=None, role="navy", badge=None, dashed=False, align="left"):
        """Draw a crisp technical module card with optional header pill and bottom tensor badge."""
        p = PALETTE[role]
        self._svg_rect("cards", x, y, w, h, 11, p["fill"], p["stroke"], 2.2, dashed=dashed, opacity=0.97)
        self._pptx_rect(x, y, w, h, 11, p["fill"], p["stroke"], 2.2, dashed=dashed)

        cur_y = y + 10
        if title:
            hdr_h = 30
            self._svg_rect("cards", x + 8, y + 8, w - 16, hdr_h, 7, p["header"], p["header"], 1.0)
            self._pptx_rect(x + 8, y + 8, w - 16, hdr_h, 7, p["header"], p["header"], 1.0)
            self.add_text_block(
                x + 14, y + 12, w - 28, 24,
                [{"text": title, "size": 14, "weight": "bold", "color": "#FFFFFF", "lh": 18}],
                align="center", layer="text",
            )
            cur_y = y + 44

        badge_h = 26 if badge else 0
        body_h = max(18, (y + h - 8 - badge_h) - cur_y)
        if body_lines:
            self.add_text_block(
                x + 12, cur_y, w - 24, body_h, body_lines,
                align=align, valign="middle" if not badge and not title else "top", layer="text",
            )

        if badge:
            by = y + h - 32
            self._svg_rect("cards", x + 10, by, w - 20, 24, 6, p["badge"], p["stroke"], 1.0)
            self._pptx_rect(x + 10, by, w - 20, 24, 6, p["badge"], p["stroke"], 1.0)
            badge_sz = 11.0 if len(badge) > int((w - 28) / 7.5) else 12.0
            self.add_text_block(
                x + 14, by + 3, w - 28, 18,
                [{"text": badge, "size": badge_sz, "weight": "bold", "mono": True, "color": p["badge_text"], "lh": 16}],
                align="center", valign="middle", layer="text",
            )

    def eq_box(self, x, y, w, h, lines, role="orange"):
        p = PALETTE[role]
        self._svg_rect("cards", x, y, w, h, 9, "#FFFFFF", p["stroke"], 1.8, opacity=0.98)
        self._pptx_rect(x, y, w, h, 9, "#FFFFFF", p["stroke"], 1.8)
        self.add_text_block(x + 10, y + 6, w - 20, h - 12, lines, align="center", valign="middle", layer="text")

    def circle_op(self, cx, cy, r, symbol="⊕", role="orange", label=None, label_pos="bottom"):
        p = PALETTE[role]
        self.layers["cards"].append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{p["badge"]}" stroke="{p["stroke"]}" stroke-width="2.5"/>'
        )
        sh = self.slide.shapes.add_shape(MSO_SHAPE.OVAL, _px_x(cx - r), _px_y(cy - r), _px_x(2 * r), _px_y(2 * r))
        sh.fill.solid()
        sh.fill.fore_color.rgb = _rgb(p["badge"])
        sh.line.color.rgb = _rgb(p["stroke"])
        sh.line.width = Pt(1.8)
        self.add_text_block(
            cx - r, cy - r, 2 * r, 2 * r,
            [{"text": symbol, "size": 22, "weight": "bold", "color": p["badge_text"], "lh": 24}],
            align="center", valign="middle", layer="text",
        )
        if label:
            lx = cx - 95
            ly = cy + r + 4 if label_pos == "bottom" else cy - r - 24
            self.add_text_block(
                lx, ly, 190, 20,
                [{"text": label, "size": 12, "weight": "bold", "color": p["badge_text"], "lh": 16}],
                align="center", layer="text",
            )

    def arrow(self, pts, role="navy", width=2.6, dashed=False, label=None, label_offset=(0, -10)):
        """Draw polyline path with arrowhead and optional clean white-pill edge label."""
        col = PALETTE[role]["stroke"]
        dash_attr = ' stroke-dasharray="7 5"' if dashed else ""
        d = "M " + " L ".join(f"{px:.1f} {py:.1f}" for px, py in pts)
        self.layers["edges"].append(
            f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{width:.1f}" '
            f'stroke-linejoin="round" stroke-linecap="round"{dash_attr} marker-end="url(#arrow-{role})"/>'
        )
        # PowerPoint connector segments
        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            conn = self.slide.shapes.add_connector(
                MSO_CONNECTOR.STRAIGHT, _px_x(x1), _px_y(y1), _px_x(x2), _px_y(y2)
            )
            conn.line.color.rgb = _rgb(col)
            conn.line.width = Pt(max(1.0, width * 0.6))
            _set_pptx_dash(conn, dashed)
            if i == len(pts) - 2:
                _set_pptx_arrow_end(conn, end_arrow=True)
        if label:
            mid = len(pts) // 2
            if len(pts) == 2:
                mx = 0.5 * (pts[0][0] + pts[1][0]) + label_offset[0]
                my = 0.5 * (pts[0][1] + pts[1][1]) + label_offset[1]
            else:
                mx = pts[mid][0] + label_offset[0]
                my = pts[mid][1] + label_offset[1]
            bw = max(54, len(label) * 7.2 + 16)
            bh = 20
            self._svg_rect("edges", mx - bw / 2, my - bh / 2, bw, bh, 5, "#FFFFFF", col, 1.0, opacity=0.96)
            self._pptx_rect(mx - bw / 2, my - bh / 2, bw, bh, 5, "#FFFFFF", col, 0.8)
            self.add_text_block(
                mx - bw / 2, my - bh / 2 + 2, bw, bh - 2,
                [{"text": label, "size": 10.5, "weight": "bold", "mono": True, "color": col, "lh": 14}],
                align="center", valign="middle", layer="text",
            )

    def circle(self, cx, cy, r, fill, stroke="#0F172A", sw=1.5, layer="cards", dashed=False):
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        self.layers[layer].append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.1f}"{dash}/>'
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

    def line(self, x1, y1, x2, y2, stroke="#0F172A", sw=2.0, dashed=False, layer="cards"):
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.layers[layer].append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw:.1f}" stroke-linecap="round"{dash}/>'
        )
        conn = self.slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, _px_x(x1), _px_y(y1), _px_x(x2), _px_y(y2))
        conn.line.color.rgb = _rgb(stroke)
        conn.line.width = Pt(max(0.75, sw * 0.6))
        _set_pptx_dash(conn, dashed)

    def to_svg(self):
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(CANVAS_W)}" height="{int(CANVAS_H)}" '
            f'viewBox="0 0 {int(CANVAS_W)} {int(CANVAS_H)}">',
            "  <defs>",
        ]
        parts.extend(f"    {d}" for d in self.svg_defs)
        parts.append("  </defs>")
        for layer_name in ("regions", "edges", "cards", "text", "header"):
            parts.append(f'  <g id="layer-{layer_name}">')
            parts.extend(f"    {el}" for el in self.layers[layer_name])
            parts.append("  </g>")
        parts.append("</svg>")
        return "\n".join(parts)


# ==============================================================================
# 1. SAM-Road++ Complete Baseline Architecture
# ==============================================================================
def draw_01_baseline(c: DualCanvas):
    # Input RGB
    c.card(
        30, 195, 210, 175,
        "Satellite RGB Input",
        [
            {"text": "256 × 256 RGB patch", "size": 14, "weight": "bold"},
            {"text": "Resolution: 1.0 m/px", "size": 13, "color": "#475569"},
            {"text": "Normalize: (x − μ) / σ", "size": 12.5, "mono": True, "color": "#334155"},
        ],
        role="navy",
        badge="I ∈ [B, 3, 256, 256]",
    )

    # Stage 1: ViT-B Encoder
    c.region(280, 102, 330, 360, "1. SAM ViT-B ImageEncoderViT", role="navy")
    c.card(
        296, 148, 298, 72, None,
        [
            {"text": "PatchEmbed (Conv 16×16, stride 16)", "size": 13.5, "weight": "bold"},
            {"text": "+ learned pos_embed → [B, 16, 16, 768]", "size": 12.5, "mono": True},
        ],
        role="white",
    )
    c.card(
        296, 232, 298, 92, None,
        [
            {"text": "12× Transformer Blocks (d=768, 12h)", "size": 13.5, "weight": "bold"},
            {"text": "Window Attn w=14; Global: [2, 5, 8, 11]", "size": 12.5, "color": "#334155"},
            {"text": "Output: feats ∈ [B, 16, 16, 768]", "size": 12.5, "mono": True},
        ],
        role="white",
    )
    c.card(
        296, 336, 298, 112, None,
        [
            {"text": "SAM Neck", "size": 13.5, "weight": "bold"},
            {"text": "Conv1×1(768→256) → LN2d →", "size": 12.5, "mono": True},
            {"text": "Conv3×3(256→256, p=1) → LN2d", "size": 12.5, "mono": True},
        ],
        role="navy",
        badge="F_enc ∈ [B, 256, 16, 16]",
    )

    # Stage 2: MapDecoder
    c.region(645, 102, 575, 292, "2. MapDecoder (4× ConvTranspose2d, 16× Upsample)", role="navy")
    dec_stages = [
        (658, "Dec [0..2]", "ConvT(256→128, s=2)", "LN2d + GELU", "[B,128,32,32]"),
        (798, "Dec [3..4]", "ConvT(128→64, s=2)", "GELU (stride 4)", "[B,64,64,64]"),
        (938, "Dec [5..6]", "ConvT(64→32, s=2)", "GELU (stride 2)", "[B,32,128,128]"),
        (1078, "Head [7]", "ConvT(32→2, s=2)", "Logits → σ(·)", "[B,2,256,256]"),
    ]
    for sx, hdr, op, act, shp in dec_stages:
        c.card(
            sx, 150, 129, 175, hdr,
            [
                {"text": op, "size": 11.0, "weight": "bold", "color": "#0F172A"},
                {"text": act, "size": 11.0, "color": "#475569"},
            ],
            role="white",
            badge=shp,
            align="center",
        )
        if sx < 1078:
            c.arrow([(sx + 129, 238), (sx + 140, 238)], role="navy", width=2.0)

    c.eq_box(
        658, 336, 549, 46,
        [{"text": "Decoder Scales:  8 m/px (32²) → 4 m/px (64²) → 2 m/px (128²) → 1 m/px (256²)", "size": 11.5, "weight": "bold", "mono": True, "color": "#1E3A8A"}],
        role="navy",
    )

    # Masks & Mask Loss
    c.card(
        1252, 102, 318, 182,
        "Dense Probability Masks",
        [
            {"text": "M_kp = σ(Ŷ[:, 0]): Keypoints", "size": 13, "mono": True, "weight": "bold"},
            {"text": "M_road = σ(Ŷ[:, 1]): Road Surface", "size": 13, "mono": True, "weight": "bold"},
            {"text": "Thresholds: KP > 0.195 | Road > 0.341", "size": 12, "color": "#475569"},
        ],
        role="navy",
        badge="M̂ ∈ [B, 2, 256, 256]",
    )
    c.eq_box(
        1252, 298, 318, 96,
        [
            {"text": "Baseline Mask Loss", "size": 13, "weight": "bold", "color": "#1E3A8A"},
            {"text": "L_mask = BCEWithLogits(Ŷ, Y_gt)", "size": 13, "mono": True, "weight": "bold"},
            {"text": "Binary {0, 1} pixel supervision", "size": 12, "color": "#475569"},
        ],
        role="navy",
    )

    # Stage 3: TopoNetPlus
    c.region(280, 446, 1290, 436, "3. TopoNetPlus Edge Connectivity Head (Pairwise Transformer)", role="navy")
    c.card(
        30, 515, 210, 165,
        "Candidate Nodes V",
        [
            {"text": "Train: GT subgraph", "size": 13, "weight": "bold"},
            {"text": "(TOPO_SAMPLE_NUM=128)", "size": 12, "mono": True, "color": "#475569"},
            {"text": "Infer: Priority NMS", "size": 13, "weight": "bold"},
            {"text": "R ≤ 64 px, k ≤ 16 nbrs", "size": 12.5, "mono": True},
        ],
        role="navy",
        badge="P ∈ [B, N, 2]",
    )

    c.card(
        300, 495, 295, 125,
        "BilinearSamplerPlus",
        [
            {"text": "F.grid_sample(F_enc, norm(P))", "size": 12, "mono": True},
            {"text": "feature_proj(256→128) + ReLU", "size": 12, "mono": True, "weight": "bold"},
        ],
        role="navy",
        badge="f_src, f_tgt ∈ [B, M, 128]",
    )
    c.card(
        300, 640, 295, 145,
        "vectorized_extendline",
        [
            {"text": "Sample M_road along extended chord:", "size": 12, "weight": "bold"},
            {"text": "Pre(45) + Chord(60) + Post(45) = 150", "size": 11.0, "mono": True},
            {"text": "Offset Δ_ij = tgt_xy − src_xy ∈ ℝ²", "size": 11.5, "mono": True},
        ],
        role="navy",
        badge="c_ij ∈ ℝ¹⁵⁰, Δ_ij ∈ ℝ²",
    )

    # Orange Pair Fusion Box inside TopoNetPlus
    c.card(
        645, 515, 290, 240,
        "Pair Concat & pair_proj",
        [
            {"text": "Concatenate along channel:", "size": 13, "weight": "bold"},
            {"text": "[ f_src ‖ f_tgt ‖ c_ij ‖ Δ_ij ]", "size": 13.5, "mono": True, "weight": "bold", "color": "#9A3412"},
            {"text": "128 + 128 + 150 + 2 = 408-d", "size": 13, "mono": True},
            {"text": "Linear(408 → 128) + ReLU", "size": 13, "mono": True, "weight": "bold"},
            {"text": "(M = N_samples × 16 pairs)", "size": 12, "color": "#475569"},
        ],
        role="orange",
        badge="z_pair ∈ [B, M, 128]",
    )

    # Transformer + Output
    c.card(
        985, 515, 265, 240,
        "Star Subgraph Transformer",
        [
            {"text": "Reshape → [B·N_s, 16, 128]", "size": 12.5, "mono": True},
            {"text": "3× TransformerEncoderLayer", "size": 13.5, "weight": "bold"},
            {"text": "d_model=128, nhead=4", "size": 12.5, "mono": True},
            {"text": "dim_feedforward=128, drop=0.1", "size": 12, "mono": True},
            {"text": "Valid-pair mask prevents NaN", "size": 12, "color": "#475569"},
        ],
        role="navy",
        badge="H ∈ [B, S, 16, 128]",
    )

    c.card(
        1295, 495, 255, 145,
        "Edge Logits & Graph Output",
        [
            {"text": "output_proj: Linear(128→1)", "size": 12.5, "mono": True},
            {"text": "ê_ij = σ(z_ij) > 0.705 → E", "size": 13, "mono": True, "weight": "bold"},
            {"text": "Output Graph G = (V, E)", "size": 13.5, "weight": "bold", "color": "#1E3A8A"},
        ],
        role="navy",
        badge="ê_ij ∈ [B, S, 16, 1]",
    )
    c.eq_box(
        1295, 658, 255, 112,
        [
            {"text": "Topology Loss & Baseline Config", "size": 12.5, "weight": "bold", "color": "#1E3A8A"},
            {"text": "L_topo = Masked BCE(z_ij, e_gt)", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "L_total = L_mask + L_topo", "size": 12.5, "mono": True},
            {"text": "RESAMPLE=none | 5 ep | lr=2e-4", "size": 11.5, "mono": True, "color": "#475569"},
        ],
        role="navy",
    )

    # Bottom provenance bar
    c.eq_box(
        300, 805, 1250, 58,
        [
            {"text": "Controlled Baseline (0f2622ec656b): warm-start from e10.ckpt (80.11 / 70.85) → Val 0.8803 / 0.8936 | Test 80.48 / 71.40", "size": 13, "weight": "bold", "color": "#0F172A"},
            {"text": "Notice Phase 2 bottlenecks: (1) F_enc blurs 16×16 spatial cues; (2) train_topo_loss saturates ~0.00006 on clean GT corridors", "size": 12.5, "color": "#475569"},
        ],
        role="slate",
    )

    # Arrows
    c.arrow([(240, 282), (296, 282)], role="navy")
    c.arrow([(594, 392), (626, 392), (626, 238), (658, 238)], role="navy", label="F_enc", label_offset=(0, -14))
    c.arrow([(1207, 238), (1252, 238)], role="navy")
    # F_enc down to BilinearSamplerPlus (badge directly above arrow already reads F_enc)
    c.arrow([(445, 448), (445, 495)], role="navy")
    # Candidate nodes P -> both samplers
    c.arrow([(240, 558), (300, 558)], role="navy")
    c.arrow([(240, 610), (270, 610), (270, 712), (300, 712)], role="navy")
    # M_road -> extendline (routed cleanly at x=1232 down to corridor y=418 across to x=565)
    c.arrow([(1252, 195), (1232, 195), (1232, 420), (565, 420), (565, 640)], role="navy", dashed=True, label="M_road", label_offset=(80, -12))
    # Samplers -> Concat
    c.arrow([(595, 558), (645, 585)], role="orange")
    c.arrow([(595, 712), (645, 675)], role="orange")
    # Concat -> Transformer -> Edge Output
    c.arrow([(935, 635), (985, 635)], role="orange")
    c.arrow([(1250, 570), (1295, 570)], role="navy")
    c.arrow([(1250, 714), (1295, 714)], role="navy", dashed=True)


# ==============================================================================
# 2. Graph Extraction & Vector Graph Assembly Pipeline
# ==============================================================================
def draw_02_graph_pipeline(c: DualCanvas):
    # Stage 1: Tiled Inference
    c.region(30, 102, 330, 535, "Stage 1: Tiled Patch Blending", role="navy")
    c.card(
        48, 152, 294, 125,
        "400×400 SpaceNet RGB Tile",
        [
            {"text": "get_patch_info_one_img()", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "16 × 16 = 256 overlapping patches", "size": 13, "weight": "bold"},
            {"text": "Patch: 256×256 | Batch: 64", "size": 12.5, "mono": True},
        ],
        role="white",
        badge="INFER_PATCHES_PER_EDGE=16",
    )
    c.card(
        48, 296, 294, 150,
        "Pass 1: Mask & Feature Cache",
        [
            {"text": "net.infer_masks_and_img_features()", "size": 12, "mono": True, "weight": "bold"},
            {"text": "Fuses M_kp, M_road ÷ pixel_counter", "size": 12.5},
            {"text": "Caches per-patch F_enc & M_patch", "size": 12.5},
            {"text": "quantized uint8 [0..255] on CPU", "size": 12, "mono": True, "color": "#475569"},
        ],
        role="navy",
        badge="M_kp, M_road ∈ [400, 400]",
    )
    c.eq_box(
        48, 466, 294, 152,
        [
            {"text": "Saved Full-Tile Probability Masks", "size": 13, "weight": "bold", "color": "#1E3A8A"},
            {"text": "M_kp(y,x) = (1/N_xy) ∑ σ(Ŷ_kp)", "size": 12.5, "mono": True},
            {"text": "M_road(y,x) = (1/N_xy) ∑ σ(Ŷ_road)", "size": 12.5, "mono": True},
            {"text": "Overlap smoothing removes patch seams", "size": 12, "color": "#475569"},
        ],
        role="navy",
    )
    c.arrow([(195, 277), (195, 296)], role="navy")
    c.arrow([(195, 446), (195, 466)], role="navy")

    # Stage 2: Priority NMS
    c.region(395, 102, 385, 535, "Stage 2: Priority NMS (extract_graph_points)", role="navy")
    c.card(
        413, 152, 166, 185,
        "Keypoints (Pri = 1)",
        [
            {"text": "M_kp > 0.195×255", "size": 12, "mono": True, "weight": "bold"},
            {"text": "(ITSC_THRESHOLD)", "size": 11, "mono": True, "color": "#475569"},
            {"text": "nms_points(r = 8)", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "ITSC_NMS_RADIUS=8", "size": 11, "mono": True, "color": "#475569"},
        ],
        role="white",
        badge="V_kp (score = 1.0)",
    )
    c.card(
        595, 152, 166, 185,
        "Road Nodes (Pri = 0)",
        [
            {"text": "M_road > 0.341×255", "size": 12, "mono": True, "weight": "bold"},
            {"text": "(ROAD_THRESHOLD)", "size": 11, "mono": True, "color": "#475569"},
            {"text": "nms_points(r = 16)", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "ROAD_NMS_RADIUS=16", "size": 11, "mono": True, "color": "#475569"},
        ],
        role="white",
        badge="V_road (score = 0.0)",
    )
    c.card(
        413, 372, 348, 246,
        "Priority Merge NMS (Critical Funnel)",
        [
            {"text": "Concat [V_kp ; V_road], scores=[1..1, 0..0]", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "kps = nms_points(concat, scores, r=16)", "size": 12.5, "mono": True, "weight": "bold", "color": "#9A3412"},
            {"text": "Keypoints (score=1) ALWAYS suppress", "size": 12.5},
            {"text": "nearby road dots (score=0) inside 16 px!", "size": 12.5},
            {"text": "Returns candidate vertices V (x, y)", "size": 12.5, "color": "#475569"},
        ],
        role="orange",
        badge="V ∈ ℝ^(|V|×2) vertices",
    )
    c.arrow([(496, 337), (535, 372)], role="orange")
    c.arrow([(678, 337), (639, 372)], role="orange")

    # Stage 3: Patch Subgraph Query + TopoNetPlus
    c.region(815, 102, 380, 535, "Stage 3: Candidate Pairing & TopoNet Pass 2", role="navy")
    c.card(
        833, 152, 344, 130,
        "R-tree Spatial Crop per Patch",
        [
            {"text": "Insert V into rtree.index.Index()", "size": 12.5, "mono": True},
            {"text": "Query box [x0, y0, x1, y1] → local V_patch", "size": 12.5, "mono": True},
            {"text": "Normalize coords: V_loc = V_patch − [x0, y0]", "size": 12, "mono": True},
        ],
        role="white",
        badge="Local nodes in [0, 256)²",
    )
    c.card(
        833, 300, 344, 145,
        "KDTree Neighborhood Star Query",
        [
            {"text": "kdtree.query(V_loc, k=16+1, r=64 px)", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "Drop self (col 0); keep valid = idx < |V_loc|", "size": 12.5},
            {"text": "Build [src_idx, tgt_idx] star queries", "size": 12.5},
        ],
        role="white",
        badge="pairs ∈ [B, N_s, 16, 2]",
    )
    c.card(
        833, 464, 344, 154,
        "Batched net.infer_toponet()",
        [
            {"text": "Runs TopoNetPlus on cached patch F_enc,", "size": 12.5, "weight": "bold"},
            {"text": "M_patch & fine_map (Exp 1–6 additions)", "size": 12.5},
            {"text": "resample=False at inference time", "size": 12.5, "mono": True, "color": "#475569"},
        ],
        role="navy",
        badge="topo_scores ∈ [0, 1]^(B×N_s×16)",
    )
    c.arrow([(1005, 282), (1005, 300)], role="navy")
    c.arrow([(1005, 445), (1005, 464)], role="navy")

    # Stage 4: Edge Aggregation & Output
    c.region(1230, 102, 340, 535, "Stage 4: Multi-Patch Vector Assembly", role="navy")
    c.eq_box(
        1248, 152, 304, 130,
        [
            {"text": "Edge Score Accumulation", "size": 13.5, "weight": "bold", "color": "#1E3A8A"},
            {"text": "Across valid patches & directions:", "size": 12, "color": "#475569"},
            {"text": "edge_scores[(u,v)] += ê_ij", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "edge_counts[(u,v)] += 1", "size": 12.5, "mono": True, "weight": "bold"},
        ],
        role="navy",
    )
    c.eq_box(
        1248, 302, 304, 125,
        [
            {"text": "Average & Probability Cutoff", "size": 13.5, "weight": "bold", "color": "#9A3412"},
            {"text": "p̄(u,v) = edge_scores / edge_counts", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "Keep (u,v) iff  p̄(u,v) > TOPO_THRESHOLD", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "Default: 0.705  |  Exp 6 Cal: 0.55", "size": 12, "mono": True, "color": "#475569"},
        ],
        role="orange",
    )
    c.card(
        1248, 448, 304, 170,
        "Final Output Vector Graph",
        [
            {"text": "Vertices V: (row, col) pixel coords", "size": 12.5, "weight": "bold"},
            {"text": "Edges E: (idx_u, idx_v) pairs", "size": 12.5, "weight": "bold"},
            {"text": "Scored directly via:", "size": 12, "color": "#475569"},
            {"text": "SpaceNet TOPO & Go APLS", "size": 12.5, "weight": "bold", "color": "#0F766E"},
        ],
        role="teal",
        badge="G = (V, E) saved .p + .json",
    )
    c.arrow([(1400, 282), (1400, 302)], role="orange")
    c.arrow([(1400, 427), (1400, 448)], role="teal")

    # Inter-stage arrows
    c.arrow([(342, 540), (378, 540), (378, 245), (413, 245)], role="navy")
    c.arrow([(761, 495), (795, 495), (795, 217), (833, 217)], role="orange", label="V", label_offset=(0, -14))
    c.arrow([(1177, 541), (1212, 541), (1212, 217), (1248, 217)], role="navy", label="ê_ij", label_offset=(0, -14))

    # Bottom Callouts: Observed Bottlenecks + Legacy A* Note
    c.card(
        30, 662, 750, 212,
        "Measured Structural Bottlenecks Found in This Pipeline",
        [
            {"text": "1. Upstream Node Deficit (~12.6%): Across Baseline & Exps 1–6, 1,038–1,185 of ~8,591 GT edges lack ANY", "size": 13, "weight": "bold"},
            {"text": "   extracted vertex V within 12 px — TopoNetPass 2 cannot connect nodes Priority NMS never creates.", "size": 12.5, "color": "#475569"},
            {"text": "2. NMS Priority Interaction (Exp 5): KP_DICE=0.03 lowered KP Precision (0.455 → 0.408); wider score=1.0", "size": 13, "weight": "bold"},
            {"text": "   keypoints suppressed adjacent score=0.0 road dots inside r=16 (nodes dropped 13,347 → 13,303).", "size": 12.5, "color": "#475569"},
            {"text": "3. 1-Bridge APLS Cliff: Dropping one shadow bridge (p̄ < 0.705) cuts tile APLS by −0.24 to −0.33.", "size": 13, "weight": "bold"},
        ],
        role="orange",
    )
    c.card(
        815, 662, 755, 212,
        "Legacy Fallback: extract_graph_astar() (Commented Out in inferencer.py L121–126)",
        [
            {"text": "• graph_extraction.py preserves SAM-Road's non-neural heuristic path (extract_graph_astar):", "size": 13, "weight": "bold"},
            {"text": "    cost_field = max(kp_circle(r=6), 255 − M_road); zero out cells > block_threshold (200)", "size": 12.5, "mono": True},
            {"text": "    KDTree r=64 px → tcod.path.AStar(cost_field).get_path(u, v) checks len(path) < 64 px", "size": 12.5, "mono": True},
            {"text": "• In SAM-Road / SAM-Road++, A* is commented out and Stage 3+4 TopoNetPlus is the active extractor.", "size": 12.5, "color": "#475569"},
        ],
        role="slate",
        dashed=True,
    )


# ==============================================================================
# 3. PairScaleFusion Architecture (Exp 1 + FineSpatialAdapter)
# ==============================================================================
def draw_03_pair_scale_fusion(c: DualCanvas):
    # Left Column: Baseline Streams
    c.region(30, 102, 345, 756, "Baseline Streams (Frozen at Step 0)", role="navy")
    c.card(
        46, 150, 313, 162,
        "decode_map_multiscale(map_decoder)",
        [
            {"text": "F_enc [B, 256, 16, 16] (16 m/px)", "size": 12, "mono": True},
            {"text": "→ feat_s8 [B, 128, 32, 32] (8 m/px)", "size": 12, "mono": True},
            {"text": "→ feat_s4 [B, 64, 64, 64] (4 m/px)", "size": 12.5, "mono": True, "weight": "bold", "color": "#0F766E"},
            {"text": "→ feat_s2 [B, 32, 128, 128] (2 m/px)", "size": 12, "mono": True},
        ],
        role="white",
        badge="Preserves pretrained param names",
    )
    c.card(
        46, 338, 313, 148,
        "Candidate Pair Geometry Offset",
        [
            {"text": "src_pts, tgt_pts ∈ [B, M, 2]", "size": 12, "mono": True},
            {"text": "offset_xy Δ = tgt_xy − src_xy", "size": 12, "mono": True, "weight": "bold"},
            {"text": "NEIGHBOR_RADIUS R = 64 px", "size": 12, "mono": True},
        ],
        role="white",
        badge="Δ_xy ∈ [B, M, 2]",
    )
    c.card(
        46, 512, 313, 178,
        "Coarse TopoNet Pair Embedding",
        [
            {"text": "F_enc endpoints + 150-pt extendline", "size": 12},
            {"text": "ReLU(pair_proj([src‖tgt‖c_ij‖Δ]))", "size": 11.5, "mono": True, "weight": "bold"},
            {"text": "Untouched baseline trunk before fusion", "size": 11.5, "color": "#475569"},
        ],
        role="navy",
        badge="base_pair ∈ [B, M, 128]",
    )
    c.eq_box(
        46, 712, 313, 128,
        [
            {"text": "Exp 1 Empirical Result (b5f7e7fc)", "size": 12.5, "weight": "bold", "color": "#1E3A8A"},
            {"text": "Val TOPO F1: 0.8803 → 0.8839 (+0.0036)", "size": 11.5, "mono": True, "weight": "bold"},
            {"text": "Vegas F1: 0.9075 → 0.9165 (+0.0090)", "size": 11.5, "mono": True},
            {"text": "Gate σ(g) shrank 0.50 → 0.17 (loss~5e-4)", "size": 11.5, "color": "#9A3412"},
        ],
        role="slate",
    )

    # Middle Column: Our Fine-Scale Extensions (Teal)
    c.region(422, 102, 425, 756, "Our Additions (extensions/multiscale_toponet.py)", role="teal")
    c.card(
        438, 150, 393, 148,
        "FineFeatureSpatialAdapter (Exp 4/5/6, optional)",
        [
            {"text": "FINE_SPATIAL_MIX=true (Zero-Init Conv3×3)", "size": 11.5, "mono": True},
            {"text": "F'_s4 = F_s4 + GELU(LN2d(ZeroConv3×3(F_s4)))", "size": 11.5, "mono": True, "weight": "bold"},
            {"text": "3×3 spatial context before point lookup", "size": 11.5, "color": "#475569"},
        ],
        role="teal",
        dashed=True,
        badge="F'_s4 ∈ [B, 64, 64, 64]",
    )
    c.card(
        438, 322, 393, 162,
        "bilinear_sample_nodes + fine_node_proj",
        [
            {"text": "F.grid_sample(F'_s4, norm_pts) → [B, N, 64]", "size": 11.5, "mono": True},
            {"text": "Linear(64→128) → LayerNorm → GELU", "size": 12, "mono": True, "weight": "bold"},
            {"text": "gather(src_idx, tgt_idx) along edge pairs", "size": 12, "color": "#475569"},
        ],
        role="teal",
        badge="s_src, s_tgt ∈ [B, M, 128]",
    )
    c.card(
        438, 508, 393, 148,
        "normalized_pair_geometry(Δ_xy, R=64)",
        [
            {"text": "Scale- & orientation-normalized 5-D vector:", "size": 12, "weight": "bold"},
            {"text": "g_ij = [Δx/R, Δy/R, ‖Δ‖/R, cos α, sin α]", "size": 12, "mono": True, "weight": "bold", "color": "#115E59"},
            {"text": "(cos α, sin α) = (Δx, Δy) / max(‖Δ‖₂, 1e-4)", "size": 11.5, "mono": True},
        ],
        role="teal",
        badge="g_ij ∈ [B, M, 5]",
    )
    c.eq_box(
        438, 678, 393, 162,
        [
            {"text": "Zero-Initialization Guarantee (RESIDUAL_ZERO_INIT=true)", "size": 12.5, "weight": "bold", "color": "#115E59"},
            {"text": "res_proj.weight = 0,  res_proj.bias = 0", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "At training step 0: γ_ij ⊙ res_proj(z_fine) ≡ 0", "size": 12, "mono": True},
            {"text": "Exact logit match (atol < 1e-4) to pretrained CKPT,", "size": 11.5, "color": "#475569"},
            {"text": "non-zero ∂L/∂res_proj immediately from step 1!", "size": 11.5, "color": "#475569"},
        ],
        role="teal",
    )

    # Right Column: PairScaleFusion Core (Orange)
    c.region(915, 102, 655, 756, "PairScaleFusion Gated Residual Fusion Core", role="orange")
    c.card(
        935, 150, 615, 180,
        "Symmetric Fine-Pair Interaction MLP (fine_pair_mlp)",
        [
            {"text": "x_in = [ s_src ‖ s_tgt ‖ |s_src − s_tgt| ‖ (s_src ⊙ s_tgt) ‖ g_ij ]", "size": 12.0, "mono": True, "weight": "bold", "color": "#9A3412"},
            {"text": "Dim = 4 × 128 + 5 = 517 channels  (symmetric diff & Hadamard prod)", "size": 12, "color": "#475569"},
            {"text": "Linear(517→128) → LN → GELU → Linear(128→128) → LN", "size": 12.5, "mono": True, "weight": "bold"},
        ],
        role="white",
        badge="z_fine ∈ [B, M, 128]",
    )
    c.card(
        935, 358, 295, 175,
        "Pair-Conditioned Scale Gate",
        [
            {"text": "gate_in = [ base_pair ‖ z_fine ‖ g_ij ]", "size": 11.5, "mono": True, "weight": "bold"},
            {"text": "Dim = 128 + 128 + 5 = 261-d", "size": 11.5, "mono": True},
            {"text": "scale_gate: Linear(261→128)", "size": 12, "mono": True},
            {"text": "γ_ij = σ(scale_gate(gate_in))", "size": 12.5, "mono": True, "weight": "bold", "color": "#9A3412"},
        ],
        role="white",
        badge="γ_ij ∈ (0, 1)^128 (init ≈ 0.5)",
    )
    c.card(
        1255, 358, 295, 175,
        "Zero-Init Residual Head",
        [
            {"text": "res_proj = Linear(128 → 128)", "size": 12, "mono": True, "weight": "bold"},
            {"text": "W_res = 0,  b_res = 0", "size": 12.5, "mono": True, "color": "#0F766E", "weight": "bold"},
            {"text": "Gate scales fine residual", "size": 12},
            {"text": "elementwise: γ_ij ⊙ res_proj(z_fine)", "size": 11.5, "mono": True},
        ],
        role="teal",
        badge="Δ_pair ∈ [B, M, 128]",
    )

    c.circle_op(1240, 608, 26, "⊙", role="orange")
    c.circle_op(1405, 608, 26, "⊕", role="orange")

    c.card(
        935, 668, 615, 172,
        "Fused Output → 3× TransformerEncoder → output_proj",
        [
            {"text": "z_fused = base_pair + γ_ij ⊙ ZeroLinear(z_fine) ∈ [B, M, 128]", "size": 12.5, "mono": True, "weight": "bold", "color": "#9A3412"},
            {"text": "Reshaped [B·N_s, 16, 128] → 3× Transformer (d=128, 4h) → σ(z_ij)", "size": 12, "mono": True},
            {"text": "Downstream modules (Exp 2 Corridor / Exp 3 EndpointCtx) add onto z_fused", "size": 12, "color": "#475569"},
        ],
        role="navy",
        badge="ê_ij ∈ [B, S, 16, 1]",
    )

    # Arrows
    c.arrow([(359, 224), (438, 224)], role="teal", label="F_s4", label_offset=(0, -14))
    c.arrow([(634, 298), (634, 322)], role="teal")
    c.arrow([(359, 412), (398, 412), (398, 582), (438, 582)], role="navy")
    c.arrow([(831, 403), (880, 403), (880, 232), (935, 232)], role="teal", label="s_src,tgt", label_offset=(0, -14))
    c.arrow([(831, 582), (886, 582), (886, 282), (935, 282)], role="teal")
    c.arrow([(1150, 330), (1082, 358)], role="orange")
    c.arrow([(1335, 330), (1402, 358)], role="orange")
    # base_pair to scale_gate and ⊕ sum (clean bottom gutter y=876)
    c.arrow([(359, 598), (386, 598), (386, 666), (878, 666), (878, 446), (935, 446)], role="navy")
    c.arrow([(359, 622), (378, 622), (378, 876), (1475, 876), (1475, 608), (1431, 608)], role="navy", label="base_pair", label_offset=(-180, 0))
    c.arrow([(1082, 533), (1082, 608), (1214, 608)], role="orange")
    c.arrow([(1402, 533), (1402, 560), (1240, 560), (1240, 582)], role="teal")
    c.arrow([(1266, 608), (1379, 608)], role="orange")
    c.arrow([(1405, 634), (1405, 668)], role="orange")


# ==============================================================================
# 4. ViTMidFeatureAdapter Architecture (ViT Blocks [5] / [5, 8])
# ==============================================================================
def draw_04_vit_mid_adapter(c: DualCanvas):
    # Left: ViT-B Feature Extraction Hierarchy
    c.region(30, 102, 415, 756, "SAM ImageEncoderViT (_encode_image)", role="navy")
    c.card(
        46, 150, 383, 70, None,
        [
            {"text": "x [B,3,256,256] → PatchEmbed(16×16) + pos_embed", "size": 11.5, "mono": True, "weight": "bold"},
            {"text": "Initial ViT token grid: [B, 16, 16, 768]", "size": 11.5, "mono": True, "color": "#475569"},
        ],
        role="white",
    )
    c.card(46, 236, 383, 58, None, [{"text": "Blocks 0 – 4  (Windowed Attention, w=14)", "size": 13, "weight": "bold"}], role="white")
    c.card(
        46, 310, 383, 78, None,
        [
            {"text": "Block 5  (Global Self-Attention) — Tap 1", "size": 13.5, "weight": "bold", "color": "#0F766E"},
            {"text": "Retains sharp edges: F_blk5 ∈ [B, 16, 16, 768]", "size": 11.5, "mono": True},
        ],
        role="teal",
    )
    c.card(46, 404, 383, 56, None, [{"text": "Blocks 6 – 7  (Windowed Attention, w=14)", "size": 13, "weight": "bold"}], role="white")
    c.card(
        46, 476, 383, 78, None,
        [
            {"text": "Block 8  (Global Self-Attention) — Tap 2 (Exp 5/6)", "size": 13, "weight": "bold", "color": "#0F766E"},
            {"text": "Mid-to-high structure: F_blk8 ∈ [B, 16, 16, 768]", "size": 11.5, "mono": True},
        ],
        role="teal",
        dashed=True,
    )
    c.card(46, 570, 383, 56, None, [{"text": "Blocks 9 – 11  (Window + Final Global Block 11)", "size": 13, "weight": "bold"}], role="white")
    c.card(
        46, 642, 383, 108,
        "SAM Neck (Conv1×1 → LN → Conv3×3 → LN)",
        [
            {"text": "permute(0,3,1,2): 768 → 256 channels", "size": 12, "mono": True},
            {"text": "High semantic confidence, 16 m/px blur", "size": 11.5, "color": "#475569"},
        ],
        role="navy",
        badge="F_enc ∈ [B, 256, 16, 16]",
    )
    c.eq_box(
        46, 764, 383, 78,
        [
            {"text": "Experiment Block Selections", "size": 12.5, "weight": "bold", "color": "#1E3A8A"},
            {"text": "Exp 4: VIT_MID_BLOCKS = [5] (To TopoNet only)", "size": 11.5, "mono": True},
            {"text": "Exp 5 & 6: VIT_MID_BLOCKS = [5, 8] (To Dec+Topo)", "size": 11.5, "mono": True},
        ],
        role="slate",
    )
    for y_top, y_bot in [(220, 236), (294, 310), (388, 404), (460, 476), (554, 570), (626, 642)]:
        c.arrow([(237, y_top), (237, y_bot)], role="navy", width=2.0)

    # Center: ViTMidFeatureAdapter
    c.region(495, 102, 455, 756, "Our Addition: ViTMidFeatureAdapter (per tapped block)", role="teal")
    c.card(
        513, 150, 419, 128,
        "1. Layout Permute & Channel Projection",
        [
            {"text": "mid_bchw = F_blk_k.permute(0, 3, 1, 2)  [B,768,16,16]", "size": 11.5, "mono": True},
            {"text": "Conv2d(768 → 256, k=1, bias=False)", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "→ LayerNorm2d(256) → GELU", "size": 12.5, "mono": True, "weight": "bold"},
        ],
        role="white",
        badge="Z_mid^(k) ∈ [B, 256, 16, 16]",
    )
    c.card(
        513, 304, 419, 145,
        "2. Zero-Initialized 3×3 Spatial Residual Conv",
        [
            {"text": "res_conv: Conv2d(256 → 256, k=3, pad=1, bias=False)", "size": 11.5, "mono": True, "weight": "bold"},
            {"text": "nn.init.zeros_(self.res_conv.weight) → Δ_step0 ≡ 0", "size": 11.5, "mono": True, "color": "#0F766E"},
            {"text": "Smooths local 3×3 context across 16 m/px tokens", "size": 11.5, "color": "#475569"},
        ],
        role="teal",
        badge="ΔF^(k) ∈ [B, 256, 16, 16]",
    )
    c.card(
        513, 474, 419, 150,
        "3. Multi-Block Residual Summation (Exp 5 / 6)",
        [
            {"text": "Exp 4: mid_res = ΔF^(5)  (vit_mid_adapter)", "size": 12, "mono": True, "weight": "bold"},
            {"text": "Exp 5 & 6: mid_res = ΔF^(5) + ΔF^(8)", "size": 12, "mono": True, "weight": "bold", "color": "#9A3412"},
            {"text": "via vit_mid_extra_adapters['8'] (separate 3×3 Conv)", "size": 11.5, "color": "#475569"},
        ],
        role="orange",
        badge="ΔF_mid ∈ [B, 256, 16, 16]",
    )
    c.eq_box(
        513, 648, 419, 194,
        [
            {"text": "Exact Formulation", "size": 13.5, "weight": "bold", "color": "#0F766E"},
            {"text": "ΔF_mid = ∑_{k∈B_mid} ZeroConv₃ₓ₃(GELU(LN₂d(Conv₁ₓ₁(F_blk_k))))", "size": 10.5, "mono": True, "weight": "bold"},
            {"text": "Trained Norm Behavior (Observed):", "size": 12.5, "weight": "bold", "color": "#0F172A"},
            {"text": "• Exp 4: Adapter norm grew to 3.66 (2.5× PairScaleFusion),", "size": 11.5, "color": "#334155"},
            {"text": "  regularizing Blocks 0–5 without distorting MapDecoder.", "size": 11.5, "color": "#334155"},
            {"text": "• Note: Exp 4 combines PairScale + FineSpatial + Blk 5.", "size": 11.5, "color": "#9A3412", "weight": "bold"},
        ],
        role="teal",
    )
    c.arrow([(722, 278), (722, 304)], role="teal")
    c.arrow([(722, 449), (722, 474)], role="orange")

    # Right: Fusion & Two Verified Routing Modes
    c.region(1000, 102, 570, 756, "Residual Fusion & Verified Routing Modes", role="orange")
    c.circle_op(1080, 240, 26, "⊕", role="orange", label="F_enc + ΔF_mid", label_pos="top")
    c.card(
        1135, 160, 415, 160,
        "Adapted Backbone Representation",
        [
            {"text": "F_adapted = F_enc + ΔF_mid", "size": 14, "mono": True, "weight": "bold", "color": "#9A3412"},
            {"text": "Preserves ViT Block 11 high-level context", "size": 12.5},
            {"text": "while restoring mid-layer geometric boundaries", "size": 12.5},
        ],
        role="white",
        badge="F_adapted ∈ [B, 256, 16, 16]",
    )

    c.card(
        1020, 355, 530, 232,
        "Mode A: VIT_MID_TO_DECODER = false  (Exp 4)",
        [
            {"text": "• image_embeddings = F_enc  (untouched) → MapDecoder", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "• topo_embeddings = F_enc + ΔF^(5) → BilinearSampler → TopoNet", "size": 12, "mono": True, "weight": "bold", "color": "#0F766E"},
            {"text": "Empirical Outcomes (Run 93aafa0ec98e, single seed=42):", "size": 12, "weight": "bold", "color": "#1E3A8A"},
            {"text": "  – Val F1 0.8848 (+0.0009 vs Exp 1); Road IoU stayed frozen (0.6685)", "size": 11.5, "color": "#334155"},
            {"text": "  – Test Parity 80.36/71.46; Test Paris +3.75% F1; DeepGlobe +10.5% rel.", "size": 11.5, "color": "#334155"},
        ],
        role="navy",
        badge="Edge classifier sees Block 5; Decoder frozen",
    )

    c.card(
        1020, 610, 530, 232,
        "Mode B: VIT_MID_TO_DECODER = true  (Exp 5 & Exp 6)",
        [
            {"text": "• image_embeddings = F_enc + ΔF^(5) + ΔF^(8) → MapDecoder", "size": 12, "mono": True, "weight": "bold", "color": "#0F766E"},
            {"text": "• topo_embeddings  = F_enc + ΔF^(5) + ΔF^(8) → TopoNetPlus", "size": 12, "mono": True, "weight": "bold", "color": "#0F766E"},
            {"text": "Empirical Outcomes (Paired with HighResStemSkip + clDice):", "size": 12, "weight": "bold", "color": "#115E59"},
            {"text": "  – Broke frozen segmentation wall: Best Road Recall 0.8761 (+0.93%)", "size": 11.5, "color": "#334155"},
            {"text": "  – Exp 5 Best Curvature F1 (0.8915 / 0.8995 / 0.9022 vs 0.8879..0.8977)", "size": 11.5, "color": "#334155"},
        ],
        role="teal",
        badge="Both MapDecoder & TopoNet receive Blk 5 + 8",
    )

    # Arrows across columns
    c.arrow([(429, 349), (470, 349), (470, 214), (513, 214)], role="teal", label="F_blk5", label_offset=(0, -14))
    c.arrow([(429, 515), (480, 515), (480, 548), (513, 548)], role="teal", dashed=True, label="F_blk8", label_offset=(-18, -14))
    c.arrow([(932, 548), (974, 548), (974, 240), (1054, 240)], role="orange", label="ΔF_mid", label_offset=(0, -14))
    c.arrow([(429, 696), (472, 696), (472, 876), (986, 876), (986, 260), (1062, 260)], role="navy", label="F_enc", label_offset=(-170, 0))
    c.arrow([(1106, 240), (1135, 240)], role="orange")
    c.arrow([(1342, 320), (1342, 355)], role="navy")
    c.arrow([(1285, 320), (1285, 338), (1008, 338), (1008, 726), (1020, 726)], role="teal")


# ==============================================================================
# 5. MultiWidthBilinearCorridor (Exp 2) & EndpointLocalContext (Exp 3)
# ==============================================================================
def draw_05_corridor_and_endpoint(c: DualCanvas):
    # LEFT PANEL: MultiWidthBilinearCorridor (Exp 2)
    c.region(30, 102, 755, 772, "Exp 2: MultiWidthBilinearCorridor (MULTISCALE_CORRIDOR=true)", role="teal")

    # Geometric Swath Sketch Box
    c.card(48, 152, 719, 215, "Lateral Swath Bilinear Sampling Geometry (32 steps × 5 offsets × 2 masks)", None, role="white")
    # Draw coordinate axis + swath lines inside (x=70..410, y=205..355)
    c.line(105, 282, 365, 282, stroke="#1E3A8A", sw=3.2, layer="text")  # Main chord p0 -> p1
    for w_px, col, dsh in [(-38, "#0F766E", True), (-18, "#0F766E", False), (18, "#0F766E", False), (38, "#0F766E", True)]:
        c.line(82, 282 + w_px, 388, 282 + w_px, stroke=col, sw=1.8, dashed=dsh, layer="text")
    c.line(82, 282, 105, 282, stroke="#EA580C", sw=2.6, dashed=True, layer="text")  # pre 8px
    c.line(365, 282, 388, 282, stroke="#EA580C", sw=2.6, dashed=True, layer="text")  # post 8px
    c.circle(105, 282, 7, "#EA580C", "#0F172A", 1.8, layer="text")
    c.circle(365, 282, 7, "#EA580C", "#0F172A", 1.8, layer="text")
    c.add_text_block(
        68, 200, 340, 160,
        [
            {"text": "  p₀ (−8 px)            chord t̂             (+8 px) p₁", "size": 12, "mono": True, "weight": "bold", "color": "#0F172A", "lh": 16},
        ],
        layer="text",
    )
    c.add_text_block(
        85, 326, 310, 32,
        [{"text": "Widths w ∈ {0, ±2.5, ±5.5} px (11 px total swath) | L = 32 steps", "size": 11.5, "mono": True, "weight": "bold", "color": "#0F766E", "lh": 15}],
        layer="text",
    )
    # Right side formulas of geometric sketch
    c.add_text_block(
        420, 198, 335, 160,
        [
            {"text": "s(u) = −8 + u·(‖p₁−p₀‖ + 16), u ∈ [0,1]", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "p(s, w) = p₀ + s·t̂ + w·n̂", "size": 12.5, "mono": True, "weight": "bold", "color": "#0F766E"},
            {"text": "n̂ = (−t̂_y, t̂_x)  (edge normal)", "size": 12, "mono": True, "color": "#475569"},
            {"text": "Symmetric channel pairing (+w, −w):", "size": 12.5, "weight": "bold", "color": "#9A3412"},
            {"text": "  w=0: [c] (1ch) | w>0: [mean, min, max] (3ch)", "size": 11.5, "mono": True},
            {"text": "  × 2 masks [M_kp, M_road] = 14 channels", "size": 12, "mono": True, "weight": "bold"},
        ],
        layer="text",
    )

    c.card(
        48, 384, 719, 128,
        "1D Longitudinal Conv + 3-Zone Adaptive Pooling",
        [
            {"text": "Input: corr ∈ [B·N, 14, 32]  (F.grid_sample bilinear over masks)", "size": 12.5, "mono": True},
            {"text": "Conv1d(14→32, k=5, p=2) → GELU → Conv1d(32→48, k=5, s=2, p=2) → GELU", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "Pool over 3 longitudinal zones (pre-src, chord, post-tgt): AvgPool(3) ‖ MaxPool(3)", "size": 12, "color": "#475569"},
        ],
        role="teal",
        badge="pooled ∈ [B·N, 48×6 = 288]",
    )
    c.card(
        48, 530, 719, 138,
        "Projection, Zero-Init Residual & Fusion",
        [
            {"text": "mlp: Linear(288→128) → LayerNorm → GELU → res_proj: ZeroLinear(128→128)", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "z_out = z_pair + ZeroLinear(mlp(pooled))   (Order-invariant under p₀ ↔ p₁!)", "size": 12.5, "mono": True, "color": "#9A3412", "weight": "bold"},
        ],
        role="orange",
        badge="Δ_corr ∈ [B, N, 128] added to pair_features",
    )
    c.eq_box(
        48, 686, 719, 166,
        [
            {"text": "Exp 2 Diagnosis: City-Scale Regime Conflict (05c11a79e59a)", "size": 13.5, "weight": "bold", "color": "#9A3412"},
            {"text": "• Shanghai F1 rose to 0.8644 (+0.0060) & Khartoum to 0.8379 — wide arterials benefited", "size": 12.5, "color": "#0F172A"},
            {"text": "• Paris Val F1 CRASHED −0.0413 (0.7584 → 0.7171) & overall APLS fell to 0.8795:", "size": 12.5, "weight": "bold", "color": "#C2410C"},
            {"text": "  ±5.5 px (11 m) wide swath bled onto adjacent parallel narrow Parisian streets,", "size": 12, "color": "#334155"},
            {"text": "  falsely merging separate alleys (e.g., AOI_3_Paris_24 APLS 0.798 → 0.496).", "size": 12, "color": "#334155"},
        ],
        role="orange",
    )
    c.arrow([(407, 367), (407, 384)], role="teal")
    c.arrow([(407, 512), (407, 530)], role="orange")

    # RIGHT PANEL: EndpointLocalContext (Exp 3)
    c.region(815, 102, 755, 772, "Exp 3: EndpointLocalContext (ENDPOINT_CONTEXT=true)", role="teal")

    c.card(833, 152, 719, 215, "Mirror-Oriented Polar Stencil Around Both Endpoints (r = 4, 10 px × 8 angles)", None, role="white")
    # Polar circle diagram for source u and target v inside x=865..1175
    u_cx, u_cy = 935, 275
    v_cx, v_cy = 1105, 275
    for cx_pt, lbl_pt in [(u_cx, "u (+t̂)"), (v_cx, "v (−t̂)")]:
        c.circle(cx_pt, u_cy, 44, "none", "#0F766E", 1.8, layer="text", dashed=True)
        c.circle(cx_pt, u_cy, 20, "none", "#1E3A8A", 1.8, layer="text")
        c.circle(cx_pt, u_cy, 5, "#EA580C", "#0F172A", 1.5, layer="text")
        for deg in (0, 45, 90, 135, 180, 225, 270, 315):
            rad = math.radians(deg)
            for rr in (20, 44):
                c.circle(cx_pt + rr * math.cos(rad), u_cy + rr * math.sin(rad), 3.0, "#0F766E", "#0F766E", 0.5, layer="text")
    c.line(u_cx, u_cy, v_cx, v_cy, stroke="#EA580C", sw=2.6, layer="text")
    c.add_text_block(
        845, 198, 330, 30,
        [{"text": "u: 0°→v        edge axis        v: 0°→u", "size": 12, "mono": True, "weight": "bold", "color": "#9A3412", "lh": 16}],
        align="center", layer="text",
    )
    c.add_text_block(
        845, 326, 330, 32,
        [{"text": "Mirrored partner frame guarantees u↔v symmetry", "size": 11.5, "mono": True, "weight": "bold", "color": "#0F766E", "lh": 15}],
        align="center", layer="text",
    )
    c.add_text_block(
        1190, 198, 355, 160,
        [
            {"text": "Radii: r ∈ {4.0, 10.0} px | S = 1 + 8×2 = 17 pts", "size": 12, "mono": True, "weight": "bold"},
            {"text": "Angles θ ∈ {0°, 180°, ±45°, ±90°, ±135°}", "size": 12, "mono": True},
            {"text": "Sampled masks: [M_kp, M_road] (2 ch)", "size": 12, "mono": True, "color": "#475569"},
            {"text": "Symmetric angular ops per ring (8 vals):", "size": 12.5, "weight": "bold", "color": "#115E59"},
            {"text": "  fwd(0), back(180), mean/max(±45,±90,±135)", "size": 11.5, "mono": True},
            {"text": "Node context dim = 2 × (1 + 8×2) = 34-d", "size": 12.5, "mono": True, "weight": "bold", "color": "#9A3412"},
        ],
        layer="text",
    )

    c.card(
        833, 384, 719, 128,
        "Symmetric Pair Context Construction",
        [
            {"text": "u_ctx = encode_endpoint(p_src, +t̂, +n̂),   v_ctx = encode_endpoint(p_tgt, −t̂, −n̂)", "size": 12, "mono": True, "weight": "bold"},
            {"text": "pair_ctx = [ u_ctx ‖ v_ctx ‖ |u_ctx − v_ctx| ‖ (u_ctx ⊙ v_ctx) ]", "size": 13, "mono": True, "weight": "bold", "color": "#9A3412"},
            {"text": "4 × 34 = 136-d descriptor capturing T-junctions, alley crossings & continuation stubs", "size": 12, "color": "#475569"},
        ],
        role="teal",
        badge="pair_ctx ∈ [B, N, 136]",
    )
    c.card(
        833, 530, 719, 138,
        "2-Layer MLP, Zero-Init Residual & Fusion",
        [
            {"text": "Linear(136→128) → LN → GELU → Linear(128→128) → LN → GELU → ZeroLinear(128→128)", "size": 12, "mono": True, "weight": "bold"},
            {"text": "z_out = z_pair + ZeroLinear(MLP(pair_ctx))   (Exact step-0 equivalence)", "size": 12.5, "mono": True, "color": "#9A3412", "weight": "bold"},
        ],
        role="orange",
        badge="Δ_ctx ∈ [B, N, 128] added to pair_features",
    )
    c.eq_box(
        833, 686, 719, 166,
        [
            {"text": "Exp 3 Breakthrough: Narrow-City Resolution (0ddc3c144c86)", "size": 13.5, "weight": "bold", "color": "#0F766E"},
            {"text": "• Paris Val TOPO F1 SURGED +0.0479 (0.7584 → 0.8063); AOI_3_Paris_24 recovered 0.496 → 0.814!", "size": 12.5, "weight": "bold", "color": "#0F172A"},
            {"text": "• Highest TOPO Precision among Exps 1–4 (0.9594) & Best Endpoint Node Recall (0.5969).", "size": 12.5, "color": "#334155"},
            {"text": "• Why overall Val F1 was 0.8786: Exp 3 still kept Exp 2's wide corridor active (MULTISCALE_CORRIDOR=true);", "size": 12, "color": "#475569"},
            {"text": "  Exp 5 & 6 cleanly drop wide corridor while keeping EndpointLocalContext.", "size": 12, "weight": "bold", "color": "#115E59"},
        ],
        role="teal",
    )
    c.arrow([(1192, 367), (1192, 384)], role="teal")
    c.arrow([(1192, 512), (1192, 530)], role="orange")


# ==============================================================================
# 6. HighResStemSkip Architecture (Exp 5 & 6 Decoder Residual Skips)
# ==============================================================================
def draw_06_highres_stem_skip(c: DualCanvas):
    # Top Stream: Navy ViT + MapDecoder (Left -> Right)
    c.region(30, 102, 1540, 326, "Main Decoder Stream: SAM ViT + 4-Stage MapDecoder (decode_map_multiscale_residual)", role="navy")

    c.card(
        48, 150, 235, 186,
        "Encoder Output",
        [
            {"text": "F_enc + ΔF_mid (Exp 5/6)", "size": 12, "mono": True, "weight": "bold"},
            {"text": "16 m/px ViT tokens", "size": 12, "color": "#475569"},
            {"text": "Misses 1.9–2.9 px wide", "size": 12, "color": "#9A3412", "weight": "bold"},
            {"text": "road & shadow edges", "size": 12, "color": "#9A3412", "weight": "bold"},
        ],
        role="navy",
        badge="[B, 256, 16, 16]",
    )
    c.card(
        312, 150, 195, 186,
        "Decoder Stage 1 (8×)",
        [
            {"text": "map_decoder[0..2]:", "size": 12, "mono": True},
            {"text": "ConvT2d(256→128, s=2)", "size": 12, "mono": True, "weight": "bold"},
            {"text": "→ LN2d → GELU", "size": 12, "mono": True},
            {"text": "8 m/px feature grid", "size": 12, "color": "#475569"},
        ],
        role="white",
        badge="feat_s8 [B,128,32,32]",
    )
    c.card(
        536, 150, 190, 186,
        "Decoder Stage 2 (4×)",
        [
            {"text": "map_decoder[3..4]:", "size": 12, "mono": True},
            {"text": "ConvT2d(128→64, s=2)", "size": 12, "mono": True, "weight": "bold"},
            {"text": "→ GELU", "size": 12, "mono": True},
            {"text": "4 m/px feature grid", "size": 12, "color": "#475569"},
        ],
        role="white",
        badge="feat_s4 [B,64,64,64]",
    )
    c.circle_op(765, 243, 24, "⊕", role="orange", label="+ stem_s4", label_pos="top")
    c.card(
        822, 150, 220, 186,
        "FineSpatialAdapter",
        [
            {"text": "DECODER_FINE_MIX=true", "size": 11.5, "mono": True},
            {"text": "x + GELU(LN2d(", "size": 12, "mono": True, "weight": "bold"},
            {"text": "  ZeroConv3×3(64→64)))", "size": 12, "mono": True, "weight": "bold"},
            {"text": "Also tapped → TopoNet!", "size": 11.5, "color": "#0F766E", "weight": "bold"},
        ],
        role="teal",
        badge="fine_map [B,64,64,64]",
    )
    c.card(
        1072, 150, 185, 186,
        "Decoder Stage 3 (2×)",
        [
            {"text": "map_decoder[5..6]:", "size": 12, "mono": True},
            {"text": "ConvT2d(64→32, s=2)", "size": 12, "mono": True, "weight": "bold"},
            {"text": "→ GELU", "size": 12, "mono": True},
            {"text": "2 m/px feature grid", "size": 12, "color": "#475569"},
        ],
        role="white",
        badge="feat_s2 [B,32,128,128]",
    )
    c.circle_op(1295, 243, 24, "⊕", role="orange", label="+ stem_s2", label_pos="top")
    c.card(
        1348, 150, 202, 186,
        "Head & Output Masks",
        [
            {"text": "map_decoder[7]:", "size": 12, "mono": True},
            {"text": "ConvT2d(32→2, s=2)", "size": 12, "mono": True, "weight": "bold"},
            {"text": "→ σ(·) = [M_kp, M_road]", "size": 12, "mono": True},
            {"text": "Full 1 m/px resolution", "size": 12, "color": "#475569"},
        ],
        role="navy",
        badge="M̂ ∈ [B, 2, 256, 256]",
    )

    c.eq_box(
        48, 352, 1502, 62,
        [
            {"text": "F'_s4 = FineSpatialAdapter( feat_s4 + ZeroConv1×1(f_s4) )   |   F'_s2 = MapDecoder[5..6](F'_s4) + ZeroConv1×1(f_s2)   |   Ŷ = MapDecoder[7](F'_s2)", "size": 12.5, "mono": True, "weight": "bold", "color": "#9A3412"},
            {"text": "Step-0 safety: both proj_s4 & proj_s2 initialize weights to zero so initial decoder outputs equal pretrained SAM-Road++ (atol < 1e-4).", "size": 12, "color": "#475569"},
        ],
        role="orange",
    )

    # Bottom Stream: HighResStemSkip (Teal)
    c.region(30, 496, 1540, 380, "Our Addition: HighResStemSkip (~71K Params — Direct Sub-Patch RGB Bypass)", role="teal")

    c.card(
        48, 548, 235, 190,
        "Normalized RGB Input",
        [
            {"text": "x = (RGB − μ) / σ", "size": 13, "mono": True, "weight": "bold"},
            {"text": "Direct 1.0 m/px pixels", "size": 12.5, "weight": "bold", "color": "#0F766E"},
            {"text": "Bypasses 16×16 ViT", "size": 12.5},
            {"text": "patch_embed bottleneck", "size": 12.5},
        ],
        role="white",
        badge="x ∈ [B, 3, 256, 256]",
    )
    c.card(
        320, 548, 280, 190,
        "stem_s2  (2× Downsample, 2 m/px)",
        [
            {"text": "Conv3×3(3→32, s=2, p=1) → LN2d → GELU", "size": 10.8, "mono": True, "weight": "bold"},
            {"text": "Conv3×3(32→32, s=1, p=1) → LN2d → GELU", "size": 10.8, "mono": True, "weight": "bold"},
            {"text": "Captures crisp 1–2 px street edges & gaps", "size": 12, "color": "#475569"},
        ],
        role="teal",
        badge="f_s2 ∈ [B, 32, 128, 128]",
    )
    c.card(
        640, 548, 280, 190,
        "stem_s4  (4× Downsample, 4 m/px)",
        [
            {"text": "Conv3×3(32→64, s=2, p=1) → LN2d → GELU", "size": 10.8, "mono": True, "weight": "bold"},
            {"text": "Conv3×3(64→64, s=1, p=1) → LN2d → GELU", "size": 10.8, "mono": True, "weight": "bold"},
            {"text": "Matches MapDecoder[3..4] width & stride", "size": 12, "color": "#475569"},
        ],
        role="teal",
        badge="f_s4 ∈ [B, 64, 64, 64]",
    )
    c.card(
        960, 548, 275, 190,
        "Zero-Init Residual Gates",
        [
            {"text": "proj_s4: Conv1×1(64→64, W=0)", "size": 12, "mono": True, "weight": "bold", "color": "#9A3412"},
            {"text": "  → injects at ⊕ (4 m/px)", "size": 12, "color": "#475569"},
            {"text": "proj_s2: Conv1×1(32→32, W=0)", "size": 12, "mono": True, "weight": "bold", "color": "#9A3412"},
            {"text": "  → injects at ⊕ (2 m/px)", "size": 12, "color": "#475569"},
        ],
        role="orange",
        badge="stem_residuals {'4', '2'}",
    )
    c.eq_box(
        1265, 548, 285, 190,
        [
            {"text": "Exp 5 Impact (Even at Ep 1!)", "size": 13.5, "weight": "bold", "color": "#0F766E"},
            {"text": "Broke frozen mask ceiling:", "size": 12.5, "weight": "bold"},
            {"text": "• Best Road Recall: 0.8761", "size": 12.5, "mono": True},
            {"text": "• Curvature Mask F1:", "size": 12, "weight": "bold"},
            {"text": "  Str/Mod/Shp: .892/.900/.902", "size": 11.5, "mono": True, "color": "#0F766E", "weight": "bold"},
            {"text": "  (vs Base: .888/.895/.898)", "size": 11.5, "mono": True, "color": "#475569"},
            {"text": "• Best Paris APLS: 0.9196", "size": 12.5, "mono": True},
        ],
        role="teal",
    )

    c.eq_box(
        48, 754, 1502, 104,
        [
            {"text": "Clean Non-Crossing Skip Routing:   f_s4 → proj_s4 (straight up at x=765) → ⊕ (+stem_s4)   |   f_s2 → proj_s2 (corridor y=462) → ⊕ (+stem_s2)", "size": 12.5, "weight": "bold", "color": "#0F172A"},
            {"text": "In Exp 5 & 6, HighResStemSkip works jointly with ViT Blocks [5,8] → MapDecoder + Soft-clDice(0.06) + Soft-Dice(0.04) so fine mask gradients refine both stems.", "size": 12, "color": "#475569"},
        ],
        role="white",
    )

    # Top flow arrows
    c.arrow([(283, 243), (312, 243)], role="navy")
    c.arrow([(507, 243), (536, 243)], role="navy")
    c.arrow([(726, 243), (741, 243)], role="navy")
    c.arrow([(789, 243), (822, 243)], role="orange")
    c.arrow([(1042, 243), (1072, 243)], role="teal")
    c.arrow([(1257, 243), (1271, 243)], role="navy")
    c.arrow([(1319, 243), (1348, 243)], role="orange")
    # Bottom stem arrows
    c.arrow([(283, 643), (320, 643)], role="teal")
    c.arrow([(600, 643), (640, 643)], role="teal")
    # s4 -> proj_s4 -> straight UP into ⊕1 (clean vertical segment with label in open channel!)
    c.arrow([(765, 548), (765, 444), (765, 267)], role="orange", label="proj_s4(64→64)", label_offset=(-75, -2))
    # s2 -> clean bus at y=462 across to x=1295 and UP into ⊕2
    c.arrow([(460, 548), (460, 462), (1295, 462), (1295, 267)], role="orange", label="proj_s2(32→32) ZeroConv1×1", label_offset=(-240, 0))
    c.arrow([(920, 643), (960, 643)], role="orange")


# ==============================================================================
# 7. Topology-Aware Losses & Occlusion Regularization (Exp 5 & Exp 6)
# ==============================================================================
def draw_07_topology_losses(c: DualCanvas):
    # Q1 Top-Left: Soft-clDice & Mask Loss (Teal)
    c.region(30, 102, 755, 345, "1. Differentiable Soft-clDice & Soft-Dice (L_mask — Exp 5 & 6)", role="teal")
    c.card(
        48, 152, 340, 165,
        "soft_skeletonize(·, iter=3)",
        [
            {"text": "Input: P = σ(M̂_road), Y = M_gt_road", "size": 12, "mono": True, "weight": "bold"},
            {"text": "erode(x) = min(−Pool₃ₓ₁(−x), −Pool₁ₓ₃(−x))", "size": 11.5, "mono": True},
            {"text": "open(x)  = MaxPool₃ₓ₃(erode(x))", "size": 11.5, "mono": True},
            {"text": "3 iters matched to 1.9–2.9 px half-width", "size": 11.5, "color": "#475569"},
        ],
        role="white",
        badge="S(P), S(Y) ∈ [B, 1, 256, 256]",
    )
    c.eq_box(
        406, 152, 361, 165,
        [
            {"text": "Topological Precision & Sensitivity", "size": 12.5, "weight": "bold", "color": "#0F766E"},
            {"text": "T_prec = (∑(S(P)⊙Y) + 1) / (∑S(P) + 1)", "size": 11.5, "mono": True, "weight": "bold"},
            {"text": "T_sens = (∑(S(Y)⊙P) + 1) / (∑S(Y) + 1)", "size": 11.5, "mono": True, "weight": "bold"},
            {"text": "L_clDice = 1 − 2·T_prec·T_sens / (T_prec+T_sens+ε)", "size": 10.6, "mono": True, "color": "#9A3412", "weight": "bold"},
            {"text": "Float32 computation (FP16-overflow safe)", "size": 11.5, "color": "#475569"},
        ],
        role="teal",
    )
    c.eq_box(
        48, 330, 719, 102,
        [
            {"text": "L_mask = L_BCE(Ŷ, Y_gt) + 0.04 · L_Dice(Ŷ_road) + 0.06 · L_clDice(Ŷ_road) + w_kp · L_Dice(Ŷ_kp)", "size": 12.5, "mono": True, "weight": "bold", "color": "#0F172A"},
            {"text": "NMS Trap Caught in Exp 5: w_kp=0.03 expanded sparse binary keypoints (KP Prec 0.455 → 0.408),", "size": 12, "color": "#C2410C", "weight": "bold"},
            {"text": "suppressing road dots in r=16 NMS.  Exp 6 set w_kp = 0.0 (clean BCE only on keypoint branch).", "size": 12, "color": "#0F766E", "weight": "bold"},
        ],
        role="orange",
    )
    c.arrow([(388, 234), (406, 234)], role="teal")

    # Q2 Top-Right: Mask-Gap Occlusion (Teal)
    c.region(815, 102, 755, 345, "2. Mask-Gap Feature Occlusion (apply_mask_gap_occlusion)", role="teal")
    c.card(
        833, 152, 210, 158,
        "Predicted Mask Probs",
        [
            {"text": "M̂ = [M_kp, M_road]", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "L_mask uses UNMASKED", "size": 11.5, "color": "#1E3A8A", "weight": "bold"},
            {"text": "clean M̂ logits", "size": 11.5, "color": "#475569"},
        ],
        role="navy",
        badge="[B, 2, 256, 256]",
    )
    c.card(
        1078, 152, 270, 158,
        "3 Attenuation Holes",
        [
            {"text": "Trigger: p = 0.50 (train only)", "size": 12, "mono": True, "weight": "bold"},
            {"text": "3× box size [8..14]×[8..14] px", "size": 12, "mono": True},
            {"text": "keep = α ~ U(0, 0.15) (drops >85%)", "size": 12, "mono": True, "color": "#9A3412", "weight": "bold"},
            {"text": "M_topo = M̂ * keep", "size": 12.5, "mono": True, "weight": "bold"},
        ],
        role="teal",
        badge="Applied ONLY before TopoNet",
    )
    c.card(
        1382, 152, 170, 158,
        "TopoNetPlus",
        [
            {"text": "Corridor broken!", "size": 12.5, "weight": "bold", "color": "#9A3412"},
            {"text": "Must use ViT &", "size": 12},
            {"text": "EndpointCtx to", "size": 12},
            {"text": "bridge gaps", "size": 12},
        ],
        role="orange",
    )
    c.eq_box(
        833, 330, 719, 102,
        [
            {"text": "Exp 5 vs. Exp 6 Hole Placement Comparison", "size": 13, "weight": "bold", "color": "#0F766E"},
            {"text": "• Exp 5 (Uniform): random (x₀, y₀) — many holes hit background, leaving GT corridors untouched.", "size": 12, "color": "#334155"},
            {"text": "• Exp 6 (MASK_GAP_ROAD_FOCUSED=true): centers holes on M_road > 0.30, ending TopoNet loss collapse.", "size": 12, "weight": "bold", "color": "#115E59"},
        ],
        role="teal",
    )
    c.arrow([(1043, 231), (1078, 231)], role="teal")
    c.arrow([(1348, 231), (1382, 231)], role="orange")

    # Q3 Bottom-Left: Train-Only RGB Shadow Occlusion (dataset.py)
    c.region(30, 468, 755, 315, "3. Train-Only RGB Shadow Occlusion (Exp 6 — dataset.py L107–149)", role="teal")
    c.card(
        48, 518, 210, 145,
        "Clean Train RGB Patch",
        [
            {"text": "Probability: 0.50", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "2–4 shadows per tile", "size": 12.5, "weight": "bold"},
            {"text": "75% anchored on", "size": 12, "color": "#0F766E", "weight": "bold"},
            {"text": "road_mask > 127", "size": 12, "mono": True},
        ],
        role="white",
    )
    c.card(
        290, 518, 250, 145,
        "Building & Canopy Masks",
        [
            {"text": "• 50% Rect (10–25×16–47 px)", "size": 11.5, "mono": True},
            {"text": "  rotated, GaussianBlur(σ=1.2)", "size": 11.5, "color": "#475569"},
            {"text": "• 50% Multi-lobe canopy", "size": 11.5, "mono": True},
            {"text": "  2–3 ellipses (r∈[6,14], σ=2.0)", "size": 11.5, "color": "#475569"},
        ],
        role="teal",
        badge="Darken d ~ U(0.50, 0.80)",
    )
    c.card(
        572, 518, 195, 145,
        "Occluded Input I'",
        [
            {"text": "I' = I · Π(1 − d·S)", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "GT Road/KP/Graph", "size": 12.5, "weight": "bold", "color": "#0F766E"},
            {"text": "100% UNCHANGED!", "size": 12.5, "weight": "bold", "color": "#0F766E"},
        ],
        role="navy",
    )
    c.eq_box(
        48, 678, 719, 88,
        [
            {"text": "Observed Trade-off in Exp 6: 50–80% luminance drop on 50% of training tiles lowered", "size": 12.5, "weight": "bold", "color": "#9A3412"},
            {"text": "clean-tile sensitivity (Val Road IoU 0.670→0.658) & bright DeepGlobe zero-shot IoU (0.1623 vs 0.1801).", "size": 12, "color": "#334155"},
        ],
        role="orange",
    )
    c.arrow([(258, 590), (290, 590)], role="teal")
    c.arrow([(540, 590), (572, 590)], role="navy")

    # Q4 Bottom-Right: Mean-Normalized Focal Topology Loss
    c.region(815, 468, 755, 315, "4. Mean-Normalized Focal Topology Loss (L_topo — Exp 6, γ=1.5)", role="orange")
    c.eq_box(
        833, 518, 719, 145,
        [
            {"text": "p_t = clip( e_gt·σ(z_ij) + (1−e_gt)·(1−σ(z_ij)),  10⁻⁴,  1.0 )", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "w̃_ij = (1 − p_t)^γ  /  max( mean_valid( (1 − p_t)^γ ).detach(),  0.1 )", "size": 13, "mono": True, "weight": "bold", "color": "#9A3412"},
            {"text": "L_topo = 3.0 · mean_{valid (i,j)} ( w̃_ij · BCEWithLogits(z_ij, e_gt) )", "size": 13, "mono": True, "weight": "bold", "color": "#1E3A8A"},
            {"text": "Mean-normalization preserves effective gradient scale while upweighting ambiguous shadow edges", "size": 12, "color": "#475569"},
        ],
        role="white",
    )
    c.eq_box(
        833, 678, 719, 88,
        [
            {"text": "Calibration Effect Discovered in Exp 6 (Run 3f4db2e4e5ce, full 5 ep):", "size": 12.5, "weight": "bold", "color": "#1E3A8A"},
            {"text": "At default T=0.705: Precision peaked at 0.9644 (R=0.8008). Post-hoc T=0.55/0.28 → R=0.8213, P=0.9472 (<0.9573 base).", "size": 12, "color": "#334155"},
        ],
        role="navy",
    )

    # Bottom Unified Objective Banner
    c.eq_box(
        30, 800, 1540, 74,
        [
            {"text": "Combined Exp 6 Training Objective:    L_total  =  [ L_BCE + 0.04 L_Dice(road) + 0.06 L_clDice(road) ]  +  3.0 · L_topo^Focal(γ = 1.5)", "size": 14.5, "mono": True, "weight": "bold", "color": "#0F172A"},
            {"text": "(Exp 5 additionally included + 0.03 L_Dice(kp) and TOPO_FOCAL_GAMMA = 0.0; both used TOPO_POINT_JITTER = 1.5 px)", "size": 12.5, "color": "#475569"},
        ],
        role="orange",
    )


# ==============================================================================
# 8. Experiment Evolution & Diagnostic Decision Flowchart
# ==============================================================================
def draw_08_experiment_evolution(c: DualCanvas):
    # Top Row (y=102..428): Anchor/Baseline -> Phase 1 Pivot | Exp 1 -> Exp 2 -> Exp 3
    # Bottom Row (y=476..865): Exp 4 -> Exp 5 -> Exp 6 -> Final Test / Verdict

    # Node 0: Pretrained + Controlled Baseline
    c.card(
        30, 108, 285, 195,
        "Controlled Baseline (0f2622ec)",
        [
            {"text": "From e10.ckpt (80.11 / 70.85)", "size": 12, "mono": True, "color": "#475569"},
            {"text": "5 ep, RESAMPLE=none, extend=8", "size": 12, "mono": True, "weight": "bold"},
            {"text": "Val:  F1 0.8803 | APLS 0.8936", "size": 12.5, "mono": True, "weight": "bold", "color": "#1E3A8A"},
            {"text": "Test: F1 80.48  | APLS 71.40", "size": 12.5, "mono": True, "weight": "bold", "color": "#1E3A8A"},
            {"text": "DG IoU 0.1630 (Published ++: 81.57)", "size": 11.5, "mono": True, "color": "#475569"},
        ],
        role="navy",
        badge="5 ep / 6,615 steps | Benchmark Anchor",
    )

    # Phase 1 Side-Loop Box below Baseline
    c.card(
        30, 326, 285, 130,
        "Phase 1 Falsification (A1–A3, B1)",
        [
            {"text": "Softmax/FP resample: 0 gain; A3: 0.5949", "size": 11.5, "mono": True},
            {"text": "Curved 4-ch: Test 80.30/70.93; caught:", "size": 11.5, "color": "#9A3412", "weight": "bold"},
            {"text": "decoder.7 reset, val_topo~0.982, OOM", "size": 11.5, "color": "#334155"},
        ],
        role="slate",
        dashed=True,
        badge="Built 127-tile Val Gate",
    )

    # Exp 1
    c.card(
        355, 108, 370, 290,
        "Exp 1: PairScaleFusion (b5f7e7fc)",
        [
            {"text": "+ Stride-4 decoder tap [64×64×64]", "size": 12.5, "weight": "bold", "color": "#0F766E"},
            {"text": "+ Symmetric fine-pair MLP + σ(gate)", "size": 12.5, "weight": "bold", "color": "#0F766E"},
            {"text": "Val: F1 0.8839 (+0.0036) | R 0.8200", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "APLS 0.8871 | Vegas 0.9075 → 0.9165", "size": 12, "mono": True},
            {"text": "Diagnosis:", "size": 12, "weight": "bold", "color": "#9A3412"},
            {"text": "train_topo_loss ~5e-4 shrank gate", "size": 12, "color": "#475569"},
            {"text": "0.50 → 0.17; thin line misses gaps.", "size": 12, "color": "#475569"},
        ],
        role="teal",
        badge="5 ep / 6,615 steps | Val +0.0036",
    )

    # Exp 2
    c.card(
        770, 108, 375, 290,
        "Exp 2: +MultiWidthCorridor (05c11a79)",
        [
            {"text": "+ 5-offset swath w∈{0, ±2.5, ±5.5} px", "size": 12.5, "weight": "bold", "color": "#0F766E"},
            {"text": "+ 1D Conv + 3-zone pool (14 ch)", "size": 12.5, "weight": "bold", "color": "#0F766E"},
            {"text": "Val: F1 0.8825 (+0.0022) | APLS 0.8795", "size": 12.5, "mono": True, "weight": "bold"},
            {"text": "Shanghai 0.8644 (Best) | Paris 0.7171", "size": 12, "mono": True, "color": "#9A3412", "weight": "bold"},
            {"text": "Diagnosis:", "size": 12, "weight": "bold", "color": "#9A3412"},
            {"text": "11 px swath bled across narrow alleys", "size": 12, "color": "#475569"},
            {"text": "causing Paris −0.0413 F1 collapse.", "size": 12, "color": "#475569"},
        ],
        role="teal",
        badge="5 ep / 6,615 steps | Paris Failure",
    )

    # Exp 3
    c.card(
        1190, 108, 380, 290,
        "Exp 3: +EndpointContext (0ddc3c14)",
        [
            {"text": "+ Mirror polar rings r=4, 10 px × 8 angles", "size": 12.5, "weight": "bold", "color": "#0F766E"},
            {"text": "(Still carried Exp 2's wide corridor)", "size": 12, "color": "#9A3412"},
            {"text": "Val: F1 0.8786 | Prec 0.9594 | APLS .8843", "size": 12, "mono": True, "weight": "bold"},
            {"text": "Paris Val F1 SURGED +0.0479 (0.8063!)", "size": 12.5, "mono": True, "weight": "bold", "color": "#0F766E"},
            {"text": "Diagnosis:", "size": 12, "weight": "bold", "color": "#9A3412"},
            {"text": "Directional endpoint context solves alleys;", "size": 12, "color": "#475569"},
            {"text": "drop corridor & tap mid-ViT sharpness.", "size": 12, "color": "#475569"},
        ],
        role="teal",
        badge="5 ep / 6,615 steps | Paris +0.0479",
    )

    # Bottom Row: Exp 4 -> Exp 5 -> Exp 6 -> Overall Verified Verdict
    # Exp 4
    c.card(
        355, 515, 385, 345,
        "Exp 4: +ViTMid Blk 5 + FineMix (93aafa0e)",
        [
            {"text": "• Dropped Exp 2 corridor & Exp 3 ctx", "size": 12, "color": "#9A3412", "weight": "bold"},
            {"text": "+ FineSpatialAdapter (3×3 on s=4)", "size": 12.5, "weight": "bold", "color": "#0F766E"},
            {"text": "+ ViTMidFeatureAdapter (Blk 5 → Topo)", "size": 12.5, "weight": "bold", "color": "#0F766E"},
            {"text": "Val (1 seed=42): F1 0.8848 (+0.0009 vs Exp1)", "size": 12, "mono": True, "weight": "bold"},
            {"text": "Test (382): Parity 80.36 / 71.46 vs 80.48/71.40", "size": 12, "mono": True, "weight": "bold", "color": "#1E3A8A"},
            {"text": "Test Paris +3.75% F1 | DeepGlobe +10.5% rel.", "size": 12, "mono": True, "color": "#0F766E", "weight": "bold"},
            {"text": "Diagnosis (Why APLS 0.8885 < Base):", "size": 12, "weight": "bold", "color": "#9A3412"},
            {"text": "MapDecoder froze (Road IoU 0.6685); 12.6% GT", "size": 11.5, "color": "#475569"},
            {"text": "edges lacked NMS nodes; 1 bridge cut = −0.3 APLS", "size": 11.5, "color": "#475569"},
        ],
        role="orange",
        badge="5 ep / 6,615 steps | Promoted Test Run",
    )

    # Exp 5
    c.card(
        775, 515, 385, 345,
        "Exp 5: HighResStem + clDice (876a8a5e)",
        [
            {"text": "+ HighResStemSkip (71K, 2m & 4m RGB)", "size": 12, "weight": "bold", "color": "#0F766E"},
            {"text": "+ ViT [5,8] → Decoder+Topo + EndpointCtx", "size": 12, "weight": "bold", "color": "#0F766E"},
            {"text": "+ clDice(0.06) + Dice(0.04) + KP_Dice(0.03)", "size": 12, "mono": True},
            {"text": "+ Uniform MaskGap(0.5) + 3×Topo + Jitter", "size": 12, "mono": True},
            {"text": "Val (ep=1 / 2,646*): F1 0.8768 | APLS 0.8814", "size": 12, "mono": True, "weight": "bold"},
            {"text": "Broke Mask Wall: Road R 0.8761 (Best!)", "size": 12, "mono": True, "color": "#0F766E", "weight": "bold"},
            {"text": "Curv F1: .892 / .900 / .902 (Base .888/.895/.898)", "size": 10.8, "mono": True},
            {"text": "Diagnosis: KP Dice hurt Prec (0.455→0.408)", "size": 12, "weight": "bold", "color": "#9A3412"},
            {"text": "& val_loss save_top_k=1 locked ep=1 ckpt", "size": 11.5, "color": "#475569"},
        ],
        role="teal",
        badge="1 ep / 2,646* steps | Best Curvature F1",
    )

    # Exp 6
    c.card(
        1195, 515, 375, 345,
        "Exp 6: CleanKP+Shadow+Focal (3f4db2e4)",
        [
            {"text": "• Set KP_DICE_WEIGHT = 0.0 (crisp KP)", "size": 12, "weight": "bold", "color": "#0F766E"},
            {"text": "+ RGB Shadow Aug (p=0.5, GT intact)", "size": 12, "weight": "bold", "color": "#0F766E"},
            {"text": "+ Road-Focused MaskGap (M_road > 0.30)", "size": 12, "weight": "bold", "color": "#0F766E"},
            {"text": "+ Focal Topo Loss (γ=1.5) + --save_last_only", "size": 11.5, "mono": True},
            {"text": "Default (0.705): Best Prec 0.9644 (F1 .8751)", "size": 11.5, "mono": True, "weight": "bold"},
            {"text": "Post-Hoc Cal (0.55/0.28, non-comp.):", "size": 12, "mono": True, "weight": "bold", "color": "#9A3412"},
            {"text": "  F1 .8798 | R .8213 | APLS .8853 | P .9472", "size": 11.5, "mono": True},
            {"text": "Diagnosis: 80% RGB shadows lowered", "size": 12, "weight": "bold", "color": "#9A3412"},
            {"text": "clean Road IoU (0.658) & DeepGlobe (0.1623)", "size": 11.5, "color": "#475569"},
        ],
        role="teal",
        badge="5 ep / 6,615 steps | Peak Prec 0.9644",
    )

    # Overall Bottom-Left Synthesis Pill (under Phase 1 / Left column)
    c.eq_box(
        30, 515, 285, 345,
        [
            {"text": "Synthesized Scientific Findings", "size": 13.5, "weight": "bold", "color": "#0F172A"},
            {"text": "1. Controlled 5-ep baseline (80.48)", "size": 12, "weight": "bold", "color": "#1E3A8A"},
            {"text": "tracks SAM-Road (80.52), not", "size": 11.5, "color": "#475569"},
            {"text": "full SAM-Road++ (81.57 w/ resamp).", "size": 11.5, "color": "#475569"},
            {"text": "2. Test parity overall (80.36/71.46);", "size": 12, "weight": "bold", "color": "#9A3412"},
            {"text": "regime wins in Test Paris (+3.75%)", "size": 11.5, "color": "#0F766E"},
            {"text": "& DeepGlobe IoU (+10.5% rel.).", "size": 11.5, "color": "#0F766E"},
            {"text": "3. Val→Test drops as Road IoU falls", "size": 12, "weight": "bold", "color": "#1E3A8A"},
            {"text": "(0.671→0.547) & Shanghai rises.", "size": 11.5, "color": "#475569"},
        ],
        role="slate",
    )

    # Connecting Flow Arrows (keep short horizontal gaps label-free so text never overlaps adjacent cards!)
    c.arrow([(315, 205), (355, 205)], role="navy")
    c.arrow([(172, 303), (172, 326)], role="slate", dashed=True)
    c.arrow([(725, 253), (770, 253)], role="teal")
    c.arrow([(1145, 253), (1190, 253)], role="teal")
    # Clean serpentine return from Exp 3 down to Exp 4!
    c.arrow(
        [(1380, 398), (1380, 456), (547, 456), (547, 515)],
        role="orange",
        label="Pivot: Drop Corridor + Tap ViT Blk 5",
        label_offset=(0, 0),
    )
    c.arrow([(740, 688), (775, 688)], role="teal")
    c.arrow([(1160, 688), (1195, 688)], role="teal")


DIAGRAMS = [
    (
        "01_samroadpp_baseline_arch",
        "SAM-Road++ Complete Baseline Architecture (SAMRoadplus)",
        "ViT-B ImageEncoderViT (16 m/px) → 4-stage MapDecoder → BilinearSamplerPlus + TopoNetPlus → Vector Graph G=(V,E)",
        draw_01_baseline,
    ),
    (
        "02_graph_extraction_pipeline",
        "Inference & Vector Graph Extraction Pipeline",
        "256-patch mask blending → Priority NMS (KP pri=1 r=8, Road pri=0 r=16) → KDTree star TopoNet inference → edge averaging",
        draw_02_graph_pipeline,
    ),
    (
        "03_pair_scale_fusion_arch",
        "Exp 1: PairScaleFusion & FineFeatureSpatialAdapter",
        "Zero-initialized gated residual fusion tapping 4 m/px MapDecoder features with normalized 5-D pair geometry",
        draw_03_pair_scale_fusion,
    ),
    (
        "04_vit_mid_feature_adapter",
        "Exp 4 / 5 / 6: ViTMidFeatureAdapter Architecture",
        "Taps intermediate ViT Global-Attention Block 5 (and Block 8 in Exp 5/6) with ZeroConv3×3 residual injection",
        draw_04_vit_mid_adapter,
    ),
    (
        "05_corridor_and_endpoint_context",
        "Exp 2 (MultiWidthCorridor) & Exp 3 (EndpointLocalContext)",
        "Perpendicular 5-offset bilinear swath (Exp 2) vs. mirror-symmetric 2-ring polar stencils (Exp 3)",
        draw_05_corridor_and_endpoint,
    ),
    (
        "06_highres_stem_skip_arch",
        "Exp 5 & 6: HighResStemSkip & Residual MapDecoder",
        "71K-param RGB bypass at 2 m/px & 4 m/px injecting zero-init residual skips around the 16×16 ViT patch bottleneck",
        draw_06_highres_stem_skip,
    ),
    (
        "07_topology_aware_losses",
        "Topology-Aware Losses & Occlusion Regularization (Exp 5 & 6)",
        "Soft-clDice (iter=3), Road-Focused Mask Gaps (α≤0.15), Train-Only RGB Shadows, and Mean-Normalized Focal Topo Loss (γ=1.5)",
        draw_07_topology_losses,
    ),
    (
        "08_experiment_evolution_flowchart",
        "Experiment Evolution & Diagnostic Ablation Flowchart (Baseline → Phase 1 → Exp 1–6)",
        "Exact config deltas, verified validation/test metrics, and measured bottlenecks driving each architectural step",
        draw_08_experiment_evolution,
    ),
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W_IN)
    prs.slide_height = Inches(SLIDE_H_IN)
    blank_layout = prs.slide_layouts[6]

    for slug, title, subtitle, draw_fn in DIAGRAMS:
        slide = prs.slides.add_slide(blank_layout)
        canvas = DualCanvas(slide, title, subtitle)
        draw_fn(canvas)
        svg_path = OUT_DIR / f"{slug}.svg"
        svg_path.write_text(canvas.to_svg(), encoding="utf-8")
        print(f"Wrote {svg_path.relative_to(PROJECT_ROOT)}")

    pptx_path = OUT_DIR / "technical_diagrams_pack.pptx"
    prs.save(str(pptx_path))
    print(f"Wrote {pptx_path.relative_to(PROJECT_ROOT)} ({len(prs.slides)} editable slides)")


if __name__ == "__main__":
    main()
