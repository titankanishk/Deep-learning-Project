#!/usr/bin/env python3
"""Generate clean, connected, individual Phase 1 experiment flowcharts (SVG, PNG, and PPTX)."""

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
OUT_DIR = PROJECT_ROOT / "Docs" / "figures" / "phase1"

CANVAS_W = 1600.0
CANVAS_H = 940.0
SLIDE_W_IN = 13.333333
SLIDE_H_IN = SLIDE_W_IN * (CANVAS_H / CANVAS_W)

FONT_SANS = "'Inter', 'DejaVu Sans', sans-serif"
FONT_MONO = "'Liberation Mono', 'DejaVu Sans Mono', monospace"

PALETTE = {
    "navy": {
        "fill": "#EFF6FF",
        "stroke": "#1E3A8A",
        "header": "#1E3A8A",
        "badge": "#DBEAFE",
        "badge_text": "#1E3A8A",
    },
    "teal": {
        "fill": "#F0FDFA",
        "stroke": "#0F766E",
        "header": "#0F766E",
        "badge": "#CCFBF1",
        "badge_text": "#115E59",
    },
    "amber": {
        "fill": "#FFFBEB",
        "stroke": "#B45309",
        "header": "#B45309",
        "badge": "#FEF3C7",
        "badge_text": "#92400E",
    },
    "red": {
        "fill": "#FEF2F2",
        "stroke": "#B91C1C",
        "header": "#B91C1C",
        "badge": "#FEE2E2",
        "badge_text": "#991B1B",
    },
    "green": {
        "fill": "#F0FDF4",
        "stroke": "#15803D",
        "header": "#15803D",
        "badge": "#DCFCE7",
        "badge_text": "#166534",
    },
    "purple": {
        "fill": "#F5F3FF",
        "stroke": "#6D28D9",
        "header": "#6D28D9",
        "badge": "#EDE9FE",
        "badge_text": "#5B21B6",
    },
    "slate": {
        "fill": "#F8FAFC",
        "stroke": "#475569",
        "header": "#334155",
        "badge": "#E2E8F0",
        "badge_text": "#1E293B",
    },
}

BREADCRUMB_STEPS = [
    ("map", "Map"),
    ("a1", "1A-1"),
    ("a2", "1A-2"),
    ("a3", "1A-3"),
    ("why1b", "Why 1B"),
    ("b1", "1B-1"),
    ("b2", "1B-2"),
    ("b3", "1B-3"),
]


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


class FlowchartCanvas:
    """Dual SVG + PPTX builder with opaque clean styling and zero-overlap cards."""

    def __init__(self, slide, title: str, subtitle: str, active_step: str):
        self.slide = slide
        self.svg_defs = [
            f'<marker id="arrow-{name}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{PALETTE[name]["stroke"]}"/></marker>'
            for name in PALETTE
        ]
        self.layers = {
            "bg": [],
            "regions": [],
            "edges": [],
            "cards": [],
            "gfx": [],
            "text": [],
            "header": [],
        }
        self._svg_rect("bg", 0, 0, CANVAS_W, CANVAS_H, 0, "#FFFFFF", "none", 0.0)
        self._svg_rect("bg", 14, 12, CANVAS_W - 28, CANVAS_H - 24, 16, "#F8FAFC", "#E2E8F0", 1.5)
        self._pptx_rect(0, 0, CANVAS_W, CANVAS_H, 0, "#FFFFFF", "none", 0.0)
        self._pptx_rect(14, 12, CANVAS_W - 28, CANVAS_H - 24, 16, "#F8FAFC", "#E2E8F0", 1.5)

        self._draw_header(title, subtitle, active_step)

    def _svg_rect(self, layer, x, y, w, h, rx, fill, stroke, stroke_w=2.0, dashed=False, opacity=1.0):
        dash_attr = ' stroke-dasharray="8 5"' if dashed else ""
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

    def _svg_text(self, layer, x, y, text, size=14, color="#0F172A", weight="normal", anchor="start", mono=False, italic=False):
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
        if not lines:
            return
        total_h = sum(line.get("lh", line.get("size", 14) * 1.38) for line in lines)
        if valign == "middle":
            cur_y = y + (h - total_h) / 2.0
        else:
            cur_y = y
        tx = x if align == "left" else (x + w / 2.0 if align == "center" else x + w)
        anchor = "start" if align == "left" else ("middle" if align == "center" else "end")
        for line in lines:
            sz = line.get("size", 14)
            lh = line.get("lh", sz * 1.38)
            baseline_y = cur_y + sz * 0.85
            self._svg_text(
                layer, tx, baseline_y, line["text"],
                size=sz, color=line.get("color", "#0F172A"),
                weight=line.get("weight", "normal"), anchor=anchor,
                mono=line.get("mono", False), italic=line.get("italic", False),
            )
            cur_y += lh
        self._pptx_textbox(x, y, w, h, lines, align=align, valign=valign)

    def _draw_header(self, title: str, subtitle: str, active_step: str):
        self._svg_rect("header", 30, 24, 960, 74, 12, "#FFFFFF", "#CBD5E1", 1.8)
        self._pptx_rect(30, 24, 960, 74, 12, "#FFFFFF", "#CBD5E1", 1.8)
        self.add_text_block(
            48, 30, 924, 62,
            [
                {"text": title, "size": 21.0, "weight": "bold", "color": "#0F172A", "lh": 28},
                {"text": subtitle, "size": 12.8, "color": "#475569", "lh": 20},
            ],
            valign="middle", layer="header",
        )

        self._svg_rect("header", 1008, 24, 562, 74, 12, "#FFFFFF", "#CBD5E1", 1.8)
        self._pptx_rect(1008, 24, 562, 74, 12, "#FFFFFF", "#CBD5E1", 1.8)
        self.add_text_block(
            1024, 29, 530, 18,
            [{"text": "PHASE 1 EXPERIMENT CHAIN", "size": 10.5, "weight": "bold", "color": "#64748B", "lh": 14}],
            align="left", layer="header",
        )

        active_idx = next((i for i, (k, _) in enumerate(BREADCRUMB_STEPS) if k == active_step), 0)
        chip_w = 58.0
        gap = 8.5
        start_x = 1024.0
        cy = 52.0
        ch = 32.0
        for idx, (key, label) in enumerate(BREADCRUMB_STEPS):
            cx = start_x + idx * (chip_w + gap)
            if idx == active_idx:
                fill, stroke, fg = "#0F766E", "#0F766E", "#FFFFFF"
            elif idx < active_idx:
                fill, stroke, fg = "#DBEAFE", "#1E3A8A", "#1E3A8A"
            else:
                fill, stroke, fg = "#F1F5F9", "#CBD5E1", "#64748B"

            self._svg_rect("header", cx, cy, chip_w, ch, 7, fill, stroke, 1.5)
            self._pptx_rect(cx, cy, chip_w, ch, 7, fill, stroke, 1.5)
            self.add_text_block(
                cx + 2, cy + 4, chip_w - 4, ch - 8,
                [{"text": label, "size": 11.0, "weight": "bold", "color": fg, "lh": 14}],
                align="center", valign="middle", layer="header",
            )
            if idx < len(BREADCRUMB_STEPS) - 1:
                lx1 = cx + chip_w + 1
                lx2 = cx + chip_w + gap - 1
                ymid = cy + ch / 2.0
                self.layers["header"].append(
                    f'<line x1="{lx1:.1f}" y1="{ymid:.1f}" x2="{lx2:.1f}" y2="{ymid:.1f}" '
                    f'stroke="#94A3B8" stroke-width="1.6"/>'
                )

    def region(self, x, y, w, h, title, role="slate", dashed=False):
        p = PALETTE[role]
        self._svg_rect("regions", x, y, w, h, 14, p["fill"], p["stroke"], 1.8, dashed=dashed, opacity=0.72)
        self._pptx_rect(x, y, w, h, 14, p["fill"], p["stroke"], 1.8, dashed=dashed)
        hdr_h = 30
        tag_w = min(w - 16, max(220, len(title) * 8.1 + 28))
        self._svg_rect("regions", x + 8, y + 6, tag_w, hdr_h, 7, p["header"], p["header"], 1.0)
        self._pptx_rect(x + 8, y + 6, tag_w, hdr_h, 7, p["header"], p["header"], 1.0)
        self.add_text_block(
            x + 18, y + 10, tag_w - 20, 22,
            [{"text": title, "size": 12.8, "weight": "bold", "color": "#FFFFFF", "lh": 18}],
            valign="middle", layer="header",
        )

    def card(self, x, y, w, h, title, body_lines=None, role="navy", badge=None, tag=None, dashed=False, align="left"):
        p = PALETTE[role]
        self._svg_rect("cards", x, y, w, h, 11, "#FFFFFF", p["stroke"], 2.2, dashed=dashed)
        self._pptx_rect(x, y, w, h, 11, "#FFFFFF", p["stroke"], 2.2, dashed=dashed)
        self._svg_rect("cards", x + 2, y + 2, w - 4, h - 4, 10, p["fill"], "none", 0.0, opacity=0.65)

        cur_y = y + 10
        if title:
            hdr_h = 34
            self._svg_rect("cards", x + 8, y + 8, w - 16, hdr_h, 8, p["header"], p["header"], 1.0)
            self._pptx_rect(x + 8, y + 8, w - 16, hdr_h, 8, p["header"], p["header"], 1.0)
            title_sz = 12.8 if len(title) > int((w - 28) / 8.0) else 13.8
            self.add_text_block(
                x + 14, y + 12, w - 28, 26,
                [{"text": title, "size": title_sz, "weight": "bold", "color": "#FFFFFF", "lh": 18}],
                align="center", valign="middle", layer="text",
            )
            cur_y = y + 50

        if tag:
            tw = min(124, max(68, len(tag) * 7.5 + 14))
            tx = x + w - tw - 12
            ty = y - 10
            self._svg_rect("cards", tx, ty, tw, 20, 6, p["badge"], p["stroke"], 1.5)
            self._pptx_rect(tx, ty, tw, 20, 6, p["badge"], p["stroke"], 1.5)
            self.add_text_block(
                tx + 4, ty + 2, tw - 8, 16,
                [{"text": tag, "size": 9.8, "weight": "bold", "mono": True, "color": p["badge_text"], "lh": 13}],
                align="center", valign="middle", layer="text",
            )

        badge_h = 34 if badge else 6
        body_h = max(20, (y + h - badge_h) - cur_y)
        if body_lines:
            self.add_text_block(
                x + 14, cur_y, w - 28, body_h, body_lines,
                align=align, valign="middle" if not badge and not title else "top", layer="text",
            )

        if badge:
            by = y + h - 34
            self._svg_rect("cards", x + 10, by, w - 20, 26, 6, p["badge"], p["stroke"], 1.0)
            self._pptx_rect(x + 10, by, w - 20, 26, 6, p["badge"], p["stroke"], 1.0)
            badge_sz = 10.2 if len(badge) > int((w - 28) / 7.2) else 11.2
            self.add_text_block(
                x + 14, by + 3, w - 28, 20,
                [{"text": badge, "size": badge_sz, "weight": "bold", "mono": True, "color": p["badge_text"], "lh": 15}],
                align="center", valign="middle", layer="text",
            )

    def bottom_diagnosis_pair(
        self,
        fail_title: str,
        fail_lines: list,
        next_title: str,
        next_lines: list,
        fail_role: str = "red",
        next_role: str = "green",
        y: float = 626,
        h: float = 286,
    ):
        self.card(30, y, 745, h, fail_title, fail_lines, role=fail_role)
        mid_y = y + h / 2.0
        self.arrow([(775, mid_y), (825, mid_y)], role=next_role, width=4.0)
        self.card(825, y, 745, h, next_title, next_lines, role=next_role)

    def arrow(self, pts, role="navy", width=2.8, dashed=False, label=None, label_offset=(0, -16)):
        col = PALETTE[role]["stroke"]
        dash_attr = ' stroke-dasharray="7 5"' if dashed else ""
        d = "M " + " L ".join(f"{px:.1f} {py:.1f}" for px, py in pts)
        self.layers["edges"].append(
            f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{width:.1f}" '
            f'stroke-linejoin="round" stroke-linecap="round"{dash_attr} marker-end="url(#arrow-{role})"/>'
        )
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
            bw = max(48, len(label) * 6.5 + 12)
            bh = 20
            self._svg_rect("edges", mx - bw / 2, my - bh / 2, bw, bh, 5, "#FFFFFF", col, 1.1)
            self._pptx_rect(mx - bw / 2, my - bh / 2, bw, bh, 5, "#FFFFFF", col, 0.8)
            self.add_text_block(
                mx - bw / 2, my - bh / 2 + 2, bw, bh - 2,
                [{"text": label, "size": 10.2, "weight": "bold", "mono": True, "color": col, "lh": 13}],
                align="center", valign="middle", layer="text",
            )

    def svg_raw(self, element: str, layer: str = "gfx"):
        self.layers[layer].append(element)

    def to_svg(self) -> str:
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(CANVAS_W)}" height="{int(CANVAS_H)}" '
            f'viewBox="0 0 {int(CANVAS_W)} {int(CANVAS_H)}">',
            "  <defs>",
        ]
        parts.extend(f"    {d}" for d in self.svg_defs)
        parts.append("  </defs>")
        for layer_name in ("bg", "regions", "edges", "cards", "gfx", "text", "header"):
            parts.append(f'  <g id="layer-{layer_name}">')
            parts.extend(f"    {el}" for el in self.layers[layer_name])
            parts.append("  </g>")
        parts.append("</svg>")
        return "\n".join(parts)


# ==============================================================================
# Individual Phase 1 Flowcharts (Story Chain: 00 -> 07)
# ==============================================================================

def draw_00_story_roadmap(c: FlowchartCanvas):
    """Overview connecting Baseline -> Phase 1-A (A1-A3) -> Why 1B -> Phase 1-B (1-3) -> Phase 2."""
    c.region(28, 114, 1544, 492, "Phase 1 Complete Experimental Narrative (Nov 17–20): Hypothesis -> Falsification -> Pivot", role="slate")

    c.card(
        48, 162, 330, 195,
        "Anchor: SAMRoadplus (a0b0 / 0f2622ec)",
        [
            {"text": "Trains TopoNet on clean GT nodes", "size": 12.2, "weight": "bold"},
            {"text": "Tests on noisy NMS mask peaks", "size": 12.2, "color": "#475569"},
            {"text": "Straight 150-pt extendline (±8 px)", "size": 11.5, "mono": True},
            {"text": "2h Ctrl: F1 0.9817 | Chamfer 32.26 px", "size": 11.2, "mono": True, "color": "#1E3A8A", "weight": "bold"},
            {"text": "5ep Test: F1 0.8048 | APLS 0.7140", "size": 11.2, "mono": True, "color": "#1E3A8A", "weight": "bold"},
        ],
        role="navy",
        badge="Baseline to Beat",
    )

    c.card(
        426, 162, 345, 195,
        "Phase 1-A1: Softmax Target Shift",
        [
            {"text": "Run: 23e5b01196df (2h, seed=42)", "size": 11.2, "mono": True, "color": "#475569"},
            {"text": "Shift target node v (r=2 px, T=0.1)", "size": 12.2, "weight": "bold", "color": "#0F766E"},
            {"text": "Result: patch F1 = 0.9805 (no gain)", "size": 11.5, "mono": True, "color": "#B91C1C", "weight": "bold"},
            {"text": "Why failed: u stayed GT; 2px < 8px ext", "size": 11.8, "color": "#475569"},
        ],
        role="teal",
        badge="-> Need: Move Src u + Add FP Negs",
    )

    c.card(
        819, 162, 355, 195,
        "Phase 1-A2: Dual Shift + 4 FP Negs",
        [
            {"text": "Runs: a2_src, a2_fp, a1b0 (3 seeds)", "size": 11.2, "mono": True, "color": "#475569"},
            {"text": "Shift both u & v + 4 bg FP dots", "size": 12.2, "weight": "bold", "color": "#0F766E"},
            {"text": "Result: 0.9807 mean (tied control)", "size": 11.5, "mono": True, "color": "#B91C1C", "weight": "bold"},
            {"text": "Why failed: easy bg negs ≠ NMS clutter", "size": 11.8, "color": "#475569"},
        ],
        role="teal",
        badge="-> Need: Real NMS Nodes in Train",
    )

    c.card(
        1222, 162, 330, 195,
        "Phase 1-A3: On-Policy NMS + Dijkstra",
        [
            {"text": "Run: 6b82d5fdd2c7 (2h, seed=42)", "size": 11.2, "mono": True, "color": "#475569"},
            {"text": "Run inference NMS -> GT snap (τ=8)", "size": 12.2, "weight": "bold", "color": "#B91C1C"},
            {"text": "Result: F1 COLLAPSED to 0.5949!", "size": 11.5, "mono": True, "color": "#B91C1C", "weight": "bold"},
            {"text": "Why failed: wrong-branch label flips", "size": 11.8, "color": "#475569"},
        ],
        role="red",
        badge="-> Falsified 1A; Pivot to 1B!",
    )

    c.card(
        48, 405, 330, 184,
        "Why Phase 1-B? (Pivot Logic)",
        [
            {"text": "1A proved <2px shift isn't bottleneck", "size": 11.8, "weight": "bold", "color": "#92400E"},
            {"text": "Straight extendline misses road bends", "size": 12.2, "weight": "bold"},
            {"text": "Fix: Predict 2 tangent channels +", "size": 11.8, "color": "#0F766E", "weight": "bold"},
            {"text": "sample 150-pt Cubic Hermite curve!", "size": 11.8, "color": "#0F766E", "weight": "bold"},
        ],
        role="amber",
        badge="Straight Chord -> Curved Spline",
    )

    c.card(
        426, 405, 345, 184,
        "Phase 1-B1: Curved Screen (a0b1)",
        [
            {"text": "3 seeds (1b368d, ae4765, 702aea)", "size": 11.2, "mono": True, "color": "#475569"},
            {"text": "4-ch Decoder + Hermite Spline", "size": 12.2, "weight": "bold", "color": "#0F766E"},
            {"text": "Result: Ch 30.61 px | KP IoU 0.0007!", "size": 11.5, "mono": True, "color": "#B91C1C", "weight": "bold"},
            {"text": "Caught: 2->4 ch mismatch reset KP!", "size": 11.8, "color": "#B91C1C"},
        ],
        role="teal",
        badge="-> Test A1+B1 Grid & Full 5ep",
    )

    c.card(
        819, 405, 355, 184,
        "Phase 1-B2: Combined Grid (a1b1)",
        [
            {"text": "3 seeds (b2b4a9, e5d3a7, 3a7138)", "size": 11.2, "mono": True, "color": "#475569"},
            {"text": "Dual Softmax + 4 FP + Hermite Spline", "size": 12.2, "weight": "bold", "color": "#0F766E"},
            {"text": "Result: F1 0.9804 | KP IoU 0.0004!", "size": 11.5, "mono": True, "color": "#B91C1C", "weight": "bold"},
            {"text": "Why failed: KP reset + useless resamp", "size": 11.8, "color": "#475569"},
        ],
        role="teal",
        badge="-> Drop Resamp; Run Full a0b1",
    )

    c.card(
        1222, 405, 330, 184,
        "Phase 1-B3: Full 5-Ep (full_best_1)",
        [
            {"text": "Run: 7ab6d33a10fb (5ep, SpaceNet+DG)", "size": 11.2, "mono": True, "color": "#475569"},
            {"text": "Test F1: 0.8030 | APLS: 0.7093 (<base)", "size": 11.2, "mono": True, "color": "#B91C1C", "weight": "bold"},
            {"text": "DeepGlobe IoU: 0.1869 (vs 0.1630)", "size": 11.2, "mono": True, "color": "#15803D", "weight": "bold"},
            {"text": "KP IoU=0.0212 exposed proxy flaw!", "size": 11.8, "color": "#92400E"},
        ],
        role="purple",
        badge="-> 3 Audit Fixes -> Phase 2",
    )

    c.arrow([(378, 259), (426, 259)], role="navy")
    c.arrow([(771, 259), (819, 259)], role="teal")
    c.arrow([(1174, 259), (1222, 259)], role="red")
    c.arrow([(1387, 357), (1387, 381), (213, 381), (213, 405)], role="amber", label="Phase 1-A Falsified -> Pivot", label_offset=(0, 0))
    c.arrow([(378, 497), (426, 497)], role="amber")
    c.arrow([(771, 497), (819, 497)], role="teal")
    c.arrow([(1174, 497), (1222, 497)], role="purple")

    c.bottom_diagnosis_pair(
        "What Phase 1 Disproved & Caught (Why We Stopped Heuristics)",
        [
            {"text": "• Node Jitter (A1/A2) Disproved: ≤2 px resampling gave 0 gain over control (0.9805–0.9807 vs 0.9817).", "size": 12.6, "weight": "bold"},
            {"text": "• On-Policy NMS (A3) Collapsed: Early noisy NMS points flipped Dijkstra edge labels (topo_f1 = 0.5949).", "size": 12.6, "weight": "bold", "color": "#991B1B"},
            {"text": "• Curved Evidence (1B) Underperformed: 5-ep Test F1 0.8030 / APLS 0.7093 trailed Baseline (0.8048 / 0.7140).", "size": 12.4},
            {"text": "• Silent 2→4 Ch Surgery Bug: Expanding map_decoder.7 skipped pretrained KP weights (KP IoU 0.203 → 0.0007).", "size": 12.4, "color": "#991B1B"},
            {"text": "• Blind Proxy Metric: Lightning val topo_f1 (~0.982) tested easy GT pairs and missed KP & Test graph loss.", "size": 12.4},
        ],
        "Engineering Fixes Landed -> Why We Moved to Phase 2 (Exp 1-6)",
        [
            {"text": "1. Slice-Wise Weight Surgery: Fixed map_decoder.7 transfer in model_roadplus.py so extra channels keep KP.", "size": 12.4, "weight": "bold", "color": "#166534"},
            {"text": "2. Real 127-Tile Validation Gate: Added --split validation TOPO/APLS scoring before touching 382 Test tiles.", "size": 12.4, "weight": "bold", "color": "#166534"},
            {"text": "3. Host RAM OOM Fix: Replaced 2,040 C++ rtree indices + eager reads in dataset.py (4.5 GB → 2.1 GB RSS).", "size": 12.4},
            {"text": "4. Scientific Pivot to Feature Scale: Instead of perturbing dots or splines on 16× blurry maps, Phase 2", "size": 12.4, "weight": "bold"},
            {"text": "   injects zero-init Stride-4 decoder, ViT Block 5/8, polar radar & HighResStem features (Exp 1–6).", "size": 12.4, "color": "#0F766E", "weight": "bold"},
        ],
    )


def draw_01_a1_softmax(c: FlowchartCanvas):
    """Phase 1-A1: Softmax Target Node Resampling."""
    c.region(28, 114, 1544, 492, "Phase 1-A1 Architecture: Softmax Resampling on Target Endpoints Only (screen_a1_softmax)", role="slate")

    c.card(
        48, 170, 222, 304,
        "1. Input & Backbone",
        [
            {"text": "RGB Patch [256×256×3]", "size": 12.2, "weight": "bold"},
            {"text": "SAM ViT-B (12 blocks)", "size": 12.2, "color": "#1E3A8A", "weight": "bold"},
            {"text": "Stride-16 embeddings", "size": 11.8},
            {"text": "[B, 256, 16, 16]", "size": 11.5, "mono": True},
            {"text": "GT subdivided nodes", "size": 11.8, "color": "#475569"},
            {"text": "(4 px step, ±1 px noise)", "size": 11.2, "mono": True, "color": "#475569"},
        ],
        role="navy",
        badge="Unchanged Baseline",
    )

    c.card(
        318, 170, 232, 304,
        "2. 2-Ch MapDecoder",
        [
            {"text": "4× ConvTranspose2d", "size": 12.2, "weight": "bold"},
            {"text": "Sigmoid probability maps:", "size": 11.8},
            {"text": "• Ch 0: M_kp  [256×256]", "size": 11.2, "mono": True},
            {"text": "• Ch 1: M_road [256×256]", "size": 11.2, "mono": True},
            {"text": "Combined peak score:", "size": 11.8, "weight": "bold", "color": "#0F766E"},
            {"text": "s(q) = M_kp + M_road", "size": 11.2, "mono": True, "color": "#0F766E", "weight": "bold"},
        ],
        role="navy",
        badge="Heatmaps for Peak Pull",
    )

    c.card(
        604, 170, 315, 304,
        "3. A1 Softmax Resampler",
        [
            {"text": "vectorized_node_resampling()", "size": 11.0, "mono": True, "weight": "bold", "color": "#0F766E"},
            {"text": "• Disc r ≤ 2 px (13 offsets)", "size": 11.8},
            {"text": "• Softmax peak pull (T = 0.1):", "size": 11.8},
            {"text": "  w_δ ∝ exp(s(v+δ) / 0.1)", "size": 11.0, "mono": True, "weight": "bold"},
            {"text": "• Target v -> v_new (sampled)", "size": 11.8, "weight": "bold", "color": "#0F766E"},
            {"text": "• Source u stays EXACT GT!", "size": 11.8, "weight": "bold", "color": "#B91C1C"},
        ],
        role="teal",
        tag="+ NEW A1",
        badge="RESAMPLE_MODE=softmax, T=0.1",
    )

    c.card(
        973, 170, 285, 304,
        "4. Straight Line + Pair",
        [
            {"text": "Asymmetric endpoints:", "size": 12.2, "weight": "bold"},
            {"text": "• Src u: exact GT node", "size": 11.8, "color": "#B91C1C"},
            {"text": "• Tgt v_new: r≤2 px shifted", "size": 11.8, "color": "#0F766E"},
            {"text": "vectorized_extendline():", "size": 11.2, "mono": True, "weight": "bold"},
            {"text": "150 straight road pts (±8 px)", "size": 11.8},
            {"text": "0 off-road FP nodes queried", "size": 11.8, "color": "#B91C1C", "weight": "bold"},
        ],
        role="slate",
        badge="408-d Pair Vector",
    )

    c.card(
        1306, 170, 244, 304,
        "5. TopoNetPlus Head",
        [
            {"text": "3-layer Transformer", "size": 12.2, "weight": "bold"},
            {"text": "(d=128, 4 heads)", "size": 11.5, "mono": True},
            {"text": "Predicts edge logit", "size": 12.0},
            {"text": "σ(z_uv) -> [0, 1]", "size": 12.0, "mono": True},
            {"text": "Loss: Mask BCE +", "size": 11.8, "color": "#475569"},
            {"text": "Pair Edge BCE", "size": 11.8, "color": "#475569"},
        ],
        role="navy",
        badge="Output Graph Edge Score",
    )

    # Mini visual on bottom-left + full explanation card on bottom-right inside region
    c.card(48, 492, 410, 96, "", [], role="slate")
    c.svg_raw('<text x="64" y="514" font-family="Inter, DejaVu Sans, sans-serif" font-size="11.5" font-weight="bold" fill="#1E293B">r=2 px Disc (13 offsets)</text>')
    # Draw 5x5 offset dots within r<=2
    cx0, cy0, sp = 140.0, 548.0, 12.0
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            if dx * dx + dy * dy <= 4:
                col = "#0F766E" if (dx == 1 and dy == 0) else ("#1E3A8A" if (dx == 0 and dy == 0) else "#94A3B8")
                rad = 4.2 if (dx in (0, 1) and dy == 0) else 2.8
                c.svg_raw(f'<circle cx="{cx0 + dx * sp:.1f}" cy="{cy0 + dy * sp:.1f}" r="{rad}" fill="{col}"/>')
    c.svg_raw('<line x1="215" y1="548" x2="430" y2="548" stroke="#94A3B8" stroke-width="8" stroke-linecap="round" opacity="0.4"/>')
    c.svg_raw('<line x1="215" y1="548" x2="430" y2="548" stroke="#1E3A8A" stroke-width="2.5"/>')
    c.svg_raw('<circle cx="245" cy="548" r="5" fill="#1E3A8A"/>')
    c.svg_raw('<circle cx="385" cy="542" r="5" fill="#0F766E"/>')
    c.svg_raw('<text x="240" y="572" font-family="Inter, DejaVu Sans, sans-serif" font-size="10.5" font-weight="bold" fill="#1E3A8A">u (GT)</text>')
    c.svg_raw('<text x="366" y="532" font-family="Inter, DejaVu Sans, sans-serif" font-size="10.5" font-weight="bold" fill="#0F766E">v_new</text>')
    c.svg_raw('<text x="285" y="572" font-family="Inter, DejaVu Sans, sans-serif" font-size="10.5" font-weight="bold" fill="#B45309">±8 px extend</text>')

    c.card(
        482, 492, 1068, 96,
        "",
        [
            {"text": "Why ≤ 2 px Target Shift Had Almost Zero Effect:  Moving v inside r=2 px keeps v_new on the same road stripe — already covered", "size": 12.0, "weight": "bold", "color": "#92400E"},
            {"text": "by vectorized_extendline (±8 px), while source endpoints (u) stayed locked to GT and 0 off-road false positives were ever sampled.", "size": 12.0, "color": "#475569"},
        ],
        role="amber",
    )

    c.arrow([(270, 322), (318, 322)], role="navy")
    c.arrow([(550, 322), (604, 322)], role="teal", label="s(q)", label_offset=(0, -16))
    c.arrow([(919, 322), (973, 322)], role="teal", label="v_new", label_offset=(0, -16))
    c.arrow([(1258, 322), (1306, 322)], role="navy")

    c.bottom_diagnosis_pair(
        "Result & Why Phase 1-A1 Failed (Run 23e5b01196df, 2h, Seed 42)",
        [
            {"text": "• Measured Metrics: patch topo_f1 = 0.9805 (vs. 0.9817 ctrl) | road_iou = 0.6433 | kp_iou = 0.1948", "size": 11.4, "mono": True, "weight": "bold"},
            {"text": "  node_chamfer = 31.31 px (vs. 31.88 px) | node_match_f1 = 0.3011 | val_loss = 0.0683.", "size": 11.4, "mono": True},
            {"text": "• Failure Cause 1 (Range Too Narrow): Sampling within r = 2 px only nudges target dots along the", "size": 12.4, "weight": "bold", "color": "#991B1B"},
            {"text": "  same road centerline — already absorbed by vectorized_extendline (extend_length = 8 px).", "size": 12.4},
            {"text": "• Failure Cause 2 (One-Sided & Clean Negatives): Source nodes u stayed fixed on GT (RESAMPLE_SOURCES", "size": 12.4, "weight": "bold", "color": "#991B1B"},
            {"text": "  = false), and TopoNet never encountered off-road false-positive endpoints during training.", "size": 12.4},
        ],
        "What Is Needed Next -> Transition to Phase 1-A2",
        [
            {"text": "1. Resample BOTH Endpoints (RESAMPLE_SOURCES=true): Perturb both source u and target v so", "size": 12.4, "weight": "bold", "color": "#166534"},
            {"text": "   neither side of a candidate edge sits cleanly on ground truth.", "size": 12.4},
            {"text": "2. Inject Off-Road Negative Dots (INJECT_FP_NODES=4): Force TopoNet to actively reject", "size": 12.4, "weight": "bold", "color": "#166534"},
            {"text": "   false-positive candidate nodes placed outside true road corridors.", "size": 12.4},
            {"text": "-> Next Experiment: Phase 1-A2 (a2_sources, a2_false_positives, a1b0).", "size": 11.6, "mono": True, "weight": "bold", "color": "#0F766E"},
        ],
    )


def draw_02_a2_dual_fp(c: FlowchartCanvas):
    """Phase 1-A2: Dual Resampling + Off-Road FP Injection."""
    c.region(28, 114, 1544, 492, "Phase 1-A2 Architecture: Dual-Endpoint Resampling + 4 Off-Road FP Negatives (a2_sources / a2_fp / a1b0)", role="slate")

    c.card(
        48, 170, 255, 308,
        "1. GT Nodes + FP Injector",
        [
            {"text": "GT Subdivided Patch Nodes", "size": 12.2, "weight": "bold"},
            {"text": "+ inject_false_positive_nodes()", "size": 10.6, "mono": True, "weight": "bold", "color": "#B45309"},
            {"text": "• Pick 4 pts where road < 32/255", "size": 11.8},
            {"text": "• Min spacing ≥ 16 px from GT", "size": 11.8},
            {"text": "• Pair with src, valid=True,", "size": 11.8},
            {"text": "  connected = False (hard neg)", "size": 11.0, "mono": True, "color": "#B45309", "weight": "bold"},
        ],
        role="amber",
        tag="+ NEW A2-FP",
        badge="INJECT_FP_NODES = 4",
    )

    c.card(
        360, 170, 232, 308,
        "2. Encoder + 2-Ch Maps",
        [
            {"text": "SAM ViT-B [256, 16, 16]", "size": 12.0, "weight": "bold"},
            {"text": "MapDecoder [256, 256, 2]", "size": 12.0},
            {"text": "• Ch 0: M_kp", "size": 11.5, "mono": True},
            {"text": "• Ch 1: M_road", "size": 11.5, "mono": True},
            {"text": "Peak heatmap:", "size": 11.8},
            {"text": "s(q) = M_kp + M_road", "size": 11.2, "mono": True, "color": "#1E3A8A"},
        ],
        role="navy",
        badge="Unchanged 2-Ch Decoder",
    )

    c.card(
        644, 170, 310, 308,
        "3. Dual Softmax Resampler",
        [
            {"text": "RESAMPLE_SOURCES = true", "size": 11.2, "mono": True, "weight": "bold", "color": "#0F766E"},
            {"text": "• Both u and v shift via", "size": 12.0, "weight": "bold"},
            {"text": "  softmax(s / 0.1) in r = 2 px", "size": 11.2, "mono": True},
            {"text": "• pair_src = new_points[u]", "size": 11.0, "mono": True},
            {"text": "• pair_tgt = new_points[v]", "size": 11.0, "mono": True},
            {"text": "• Samples ViT feats at BOTH", "size": 11.8, "color": "#0F766E"},
            {"text": "  shifted coordinates", "size": 11.8, "color": "#0F766E"},
        ],
        role="teal",
        tag="+ NEW A2-SRC",
        badge="Both Ends Shifted (T=0.1)",
    )

    c.card(
        1012, 170, 268, 308,
        "4. Straight Corridor",
        [
            {"text": "Line evidence u' -> v'", "size": 12.2, "weight": "bold"},
            {"text": "vectorized_extendline (±8 px)", "size": 11.0, "mono": True},
            {"text": "150 samples along chord", "size": 11.8},
            {"text": "Limitation:", "size": 11.8, "weight": "bold", "color": "#B91C1C"},
            {"text": "FP dots sit in flat dark bg", "size": 11.8, "color": "#475569"},
            {"text": "(M_road ≈ 0 along line!)", "size": 11.0, "mono": True, "color": "#B91C1C"},
        ],
        role="slate",
        badge="Trivial Negative Geometry",
    )

    c.card(
        1330, 170, 220, 308,
        "5. TopoNetPlus Head",
        [
            {"text": "408-d Pair Embedding", "size": 12.0, "weight": "bold"},
            {"text": "3-layer Transformer", "size": 11.8},
            {"text": "Trained on:", "size": 11.8, "weight": "bold"},
            {"text": "• Shifted GT pairs", "size": 11.8},
            {"text": "• + 4 easy FP pairs", "size": 11.8},
            {"text": "Predicts edge prob", "size": 11.8},
        ],
        role="navy",
        badge="Edge BCE Loss",
    )

    c.card(
        48, 498, 1502, 88,
        "",
        [
            {"text": "Sub-Stages:  A2a (a2_sources, 360396): F1 = 0.9818  |  A2b (a2_fp, dc1f9a): F1 = 0.9820  |  A1B0 (3 seeds): mean F1 = 0.9807", "size": 11.5, "mono": True, "weight": "bold", "color": "#1E293B"},
            {"text": "Even with both endpoints shifted and 4 FP nodes injected, node_chamfer stayed 31.95 px (vs. 32.26 px baseline) and node_match_f1 = 0.3020 (vs. 0.3063).", "size": 12.0, "color": "#475569"},
        ],
        role="slate",
    )

    c.arrow([(303, 324), (360, 324)], role="amber", label="GT+FP", label_offset=(0, -16))
    c.arrow([(592, 324), (644, 324)], role="navy")
    c.arrow([(954, 324), (1012, 324)], role="teal", label="u', v'", label_offset=(0, -16))
    c.arrow([(1280, 324), (1330, 324)], role="navy")

    c.bottom_diagnosis_pair(
        "Result & Why Phase 1-A2 Failed (a2_sources / a2_fp / 3-Seed a1b0)",
        [
            {"text": "• Measured Metrics: 3-seed a1b0 mean topo_f1 = 0.9807 ± 0.0002 (vs. 0.9817 a0b0),", "size": 11.5, "mono": True, "weight": "bold"},
            {"text": "  road_iou = 0.6434, kp_iou = 0.1978, node_chamfer = 31.95 px, node_match_f1 = 0.3020.", "size": 11.5, "mono": True},
            {"text": "• Failure Cause 1 (Still GT-Anchored): Dual r=2 px resampling stays tied to GT node", "size": 12.4, "weight": "bold", "color": "#991B1B"},
            {"text": "  spacing, missing the real ~32 px Chamfer gap caused by NMS peak clustering & dropouts.", "size": 12.4},
            {"text": "• Failure Cause 2 (Trivial Negatives): Random background dots (road_mask < 32) have near-zero", "size": 12.4, "weight": "bold", "color": "#991B1B"},
            {"text": "  road heatmap along the whole chord — unlike real false-positive peaks on rooftops/shadows.", "size": 12.4},
        ],
        "What Is Needed Next -> Transition to Phase 1-A3",
        [
            {"text": "1. Stop Synthesizing Jitter Around GT: Put the ACTUAL inference peak-picker (NMS) directly", "size": 12.4, "weight": "bold", "color": "#166534"},
            {"text": "   inside training_step() so TopoNet trains on true predicted node distributions.", "size": 12.4},
            {"text": "2. Relabel Against GT Graph: Snap predicted NMS nodes to the subdivided GT graph (τ ≤ 8 px)", "size": 12.4, "weight": "bold", "color": "#166534"},
            {"text": "   and assign connectivity labels using Dijkstra shortest-path reachability.", "size": 12.4},
            {"text": "-> Next Experiment: Phase 1-A3 (screen_a3_nms_gt, extensions/on_policy_nodes.py).", "size": 11.6, "mono": True, "weight": "bold", "color": "#0F766E"},
        ],
    )


def draw_03_a3_on_policy_nms(c: FlowchartCanvas):
    """Phase 1-A3: On-Policy Inference NMS + Dijkstra Relabeling."""
    c.region(28, 114, 1544, 492, "Phase 1-A3 Architecture: True Inference NMS + GT Graph Snapping During Training (screen_a3_nms_gt)", role="slate")

    c.card(
        48, 170, 232, 308,
        "1. Encoder & 2-Ch Maps",
        [
            {"text": "RGB Patch [256×256×3]", "size": 12.2, "weight": "bold"},
            {"text": "SAM ViT-B -> MapDecoder", "size": 12.0},
            {"text": "Predicts raw probabilities:", "size": 11.8},
            {"text": "mask_scores [B,2,256,256]", "size": 10.8, "mono": True},
            {"text": "Note: Early masks contain", "size": 11.8, "color": "#B91C1C"},
            {"text": "noisy peaks & broken lines", "size": 11.8, "color": "#B91C1C"},
        ],
        role="navy",
        badge="Detached to CPU/NumPy",
    )

    c.card(
        326, 170, 255, 308,
        "2. Inference Peak NMS",
        [
            {"text": "extract_graph_points()", "size": 11.2, "mono": True, "weight": "bold", "color": "#0F766E"},
            {"text": "• ITSC > 0.195 (r = 8 px)", "size": 11.2, "mono": True},
            {"text": "• ROAD > 0.341 (r = 16 px)", "size": 11.2, "mono": True},
            {"text": "• Cap ≤ 512 nodes/patch", "size": 11.8},
            {"text": "Produces true on-policy", "size": 11.8, "weight": "bold"},
            {"text": "predicted vertex set V_pred", "size": 11.8, "weight": "bold"},
        ],
        role="teal",
        tag="+ NEW A3",
        badge="NMS_GT_TRAINING_NODES=true",
    )

    c.card(
        645, 170, 295, 308,
        "3. KDTree Snap (τ ≤ 8 px)",
        [
            {"text": "cKDTree(GT_subdivide).query()", "size": 10.8, "mono": True, "weight": "bold", "color": "#B91C1C"},
            {"text": "• Keep nodes with d ≤ τ = 8 px", "size": 11.8},
            {"text": "• Drop unmatched noisy peaks", "size": 11.8},
            {"text": "SILENT TRAP AT JUNCTIONS:", "size": 11.8, "weight": "bold", "color": "#B91C1C"},
            {"text": "A slightly shifted NMS peak", "size": 11.8, "color": "#991B1B"},
            {"text": "snaps to the WRONG branch", "size": 11.8, "weight": "bold", "color": "#991B1B"},
            {"text": "or parallel alley within 8 px!", "size": 11.8, "color": "#991B1B"},
        ],
        role="red",
        tag="BOTTLENECK",
        badge="extensions/on_policy_nodes.py",
    )

    c.card(
        1004, 170, 282, 308,
        "4. Dijkstra Edge Relabel",
        [
            {"text": "Shortest-path check on GT:", "size": 12.2, "weight": "bold"},
            {"text": "d_G ≤ 1.25·d_euclid + 2 px", "size": 11.0, "mono": True, "weight": "bold"},
            {"text": "Drop |Δ| ≤ AMBIGUITY (4 px)", "size": 11.0, "mono": True},
            {"text": "Wrong-branch snap flips", "size": 11.8, "weight": "bold", "color": "#B91C1C"},
            {"text": "connected: True <-> False!", "size": 11.2, "mono": True, "weight": "bold", "color": "#B91C1C"},
            {"text": "Also bypasses softmax resamp", "size": 11.4, "color": "#475569"},
        ],
        role="red",
        badge="Corrupted Supervision!",
    )

    c.card(
        1348, 170, 202, 308,
        "5. TopoNetPlus",
        [
            {"text": "Queries pairs inside", "size": 11.8},
            {"text": "R = 64 px (k ≤ 16)", "size": 11.4, "mono": True},
            {"text": "Trains on noisy", "size": 11.8, "color": "#B91C1C", "weight": "bold"},
            {"text": "flipped edge labels", "size": 11.8, "color": "#B91C1C", "weight": "bold"},
            {"text": "Result: Loss explodes", "size": 11.8, "weight": "bold", "color": "#B91C1C"},
            {"text": "val_topo_loss = 1.881", "size": 10.8, "mono": True, "color": "#B91C1C"},
        ],
        role="navy",
        badge="Collapse: F1 0.5949",
    )

    c.card(
        48, 498, 1502, 88,
        "",
        [
            {"text": "Runtime & Optimization Cost:  CPU NMS + cKDTree + Dijkstra per patch slowed 1 epoch to 7,278.6 s (~2.02 h, 600 steps) vs ~3,400 s!", "size": 11.4, "mono": True, "weight": "bold", "color": "#991B1B"},
            {"text": "Because predicted mask peaks shift on every gradient step, the target graph topology itself is non-stationary — destabilizing TopoNet's pretrained Transformer weights.", "size": 12.0, "color": "#475569"},
        ],
        role="amber",
    )

    c.arrow([(280, 324), (326, 324)], role="navy")
    c.arrow([(581, 324), (645, 324)], role="teal", label="V_pred", label_offset=(0, -16))
    c.arrow([(940, 324), (1004, 324)], role="red", label="snapped", label_offset=(0, -16))
    c.arrow([(1286, 324), (1348, 324)], role="red", label="y_flip", label_offset=(0, -16))

    c.bottom_diagnosis_pair(
        "Result & Why Phase 1-A3 Failed (Run 6b82d5fdd2c7, 2h, Seed 42)",
        [
            {"text": "• Measured Metrics: patch topo_f1 COLLAPSED 0.9817 -> 0.5949 | val_topo_loss = 1.8809", "size": 11.5, "mono": True, "weight": "bold", "color": "#991B1B"},
            {"text": "  val_loss = 1.9238 (vs. 0.0701 ctrl) | road_iou = 0.6423 | keypoint_iou = 0.1888.", "size": 11.5, "mono": True},
            {"text": "• Failure Cause 1 (Non-Stationary Label Inversion): Snapping noisy NMS dots to GT within 8 px", "size": 12.4, "weight": "bold", "color": "#991B1B"},
            {"text": "  frequently binds dots onto intersecting or parallel branches, flipping Dijkstra True/False labels.", "size": 12.4},
            {"text": "• Failure Cause 2 (CPU Bottleneck): Per-patch NMS + Dijkstra doubled epoch wall time (7,279 s/ep).", "size": 12.4},
        ],
        "What Is Needed Next -> Pivot to Why Phase 1-B?",
        [
            {"text": "1. Stop Perturbing Nodes (Phase 1-A Falsified): Across A1, A2, and A3, shifting nodes either", "size": 12.4, "weight": "bold", "color": "#166534"},
            {"text": "   had zero effect (A1/A2) or catastrophically broke edge supervision (A3).", "size": 12.4},
            {"text": "2. Re-Diagnose the True Edge Bottleneck: Why does TopoNet miss connections even with valid nodes?", "size": 12.4, "weight": "bold", "color": "#166534"},
            {"text": "   Look at the corridor feature itself: vectorized_extendline ONLY checks a straight chord!", "size": 12.4},
            {"text": "-> Next Step: Phase 1 Pivot Diagram ('Why Phase 1-B?') -> Curved Hermite Evidence.", "size": 11.6, "mono": True, "weight": "bold", "color": "#0F766E"},
        ],
    )


def draw_04_why_phase1b(c: FlowchartCanvas):
    """Bridge Flowchart: Why Phase 1-B? (Falsifying 1A -> Straight-Chord Blindness -> Curved Hermite)."""
    c.region(28, 114, 485, 492, "1. Phase 1-A Falsification Verdict", role="red")
    c.card(
        48, 162, 445, 116,
        "A1 & A2: Softmax Shift + FP Negatives",
        [
            {"text": "• A1 (23e5b0): 0.9805 | A2/a1b0 (3 seeds): 0.9807", "size": 11.4, "mono": True, "weight": "bold"},
            {"text": "• Verdict: ≤2 px shifts lie inside extend_length=8 px", "size": 12.0},
            {"text": "  and bg FP negs do not mimic real road junctions.", "size": 12.0, "color": "#475569"},
        ],
        role="slate",
    )
    c.card(
        48, 294, 445, 116,
        "A3: On-Policy NMS + Dijkstra Snap",
        [
            {"text": "• A3 (6b82d5): topo_f1 COLLAPSED -> 0.5949!", "size": 11.4, "mono": True, "weight": "bold", "color": "#B91C1C"},
            {"text": "• Verdict: Unstable NMS dots + τ=8 px snapping", "size": 12.0},
            {"text": "  flip edge labels and poison TopoNet gradients.", "size": 12.0, "color": "#475569"},
        ],
        role="red",
    )
    c.card(
        48, 426, 445, 160,
        "Scientific Conclusion of Phase 1-A",
        [
            {"text": "Exposure bias in node placement is NOT the", "size": 12.4, "weight": "bold", "color": "#991B1B"},
            {"text": "primary bottleneck — even given clean nodes,", "size": 12.4, "weight": "bold", "color": "#991B1B"},
            {"text": "TopoNet still mis-scores curved & winding roads!", "size": 12.4, "weight": "bold"},
            {"text": "We must fix HOW edge evidence is sampled.", "size": 12.0, "color": "#0F766E", "weight": "bold"},
        ],
        role="amber",
    )

    c.region(545, 114, 510, 492, "2. The Straight-Line Sampling Blind Spot", role="amber")
    c.card(
        565, 162, 470, 282,
        "Baseline: vectorized_extendline (Straight Chord)",
        [
            {"text": "Baseline connects p0 -> p1 by a rigid straight line (±8 px)", "size": 11.8, "weight": "bold"},
            {"text": "and samples 150 integer road pixels along that chord.", "size": 11.8},
        ],
        role="navy",
    )
    c.svg_raw('<rect x="588" y="254" width="424" height="172" rx="8" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>')
    c.svg_raw('<path d="M 622 372 Q 797 268 972 365" fill="none" stroke="#99F6E4" stroke-width="24" stroke-linecap="round"/>')
    c.svg_raw('<path d="M 622 372 Q 797 268 972 365" fill="none" stroke="#0F766E" stroke-width="3.2" stroke-dasharray="6 4"/>')
    c.svg_raw('<line x1="622" y1="372" x2="972" y2="365" stroke="#B91C1C" stroke-width="3.2"/>')
    c.svg_raw('<circle cx="622" cy="372" r="6.5" fill="#1E3A8A" stroke="#FFFFFF" stroke-width="2"/>')
    c.svg_raw('<circle cx="972" cy="365" r="6.5" fill="#1E3A8A" stroke="#FFFFFF" stroke-width="2"/>')
    c.svg_raw('<text x="612" y="394" font-family="Inter, DejaVu Sans, sans-serif" font-size="11.5" font-weight="bold" fill="#1E3A8A">p0</text>')
    c.svg_raw('<text x="968" y="388" font-family="Inter, DejaVu Sans, sans-serif" font-size="11.5" font-weight="bold" fill="#1E3A8A">p1</text>')
    c.svg_raw('<text x="797" y="284" font-family="Inter, DejaVu Sans, sans-serif" font-size="11.5" font-weight="bold" fill="#0F766E" text-anchor="middle">True Curved Road / Roundabout (Hermite Path)</text>')
    c.svg_raw('<text x="797" y="405" font-family="Inter, DejaVu Sans, sans-serif" font-size="11.5" font-weight="bold" fill="#B91C1C" text-anchor="middle">Straight Chord Cuts Off Road (M_road ≈ 0!)</text>')

    c.card(
        565, 456, 470, 130,
        "Impact on SpaceNet & DeepGlobe",
        [
            {"text": "• Roundabouts, highway ramps & winding rural roads:", "size": 11.8, "weight": "bold"},
            {"text": "  Straight chord drops off the road mask -> false negative.", "size": 11.8, "color": "#B91C1C"},
            {"text": "• Straight chords can also cut across parallel alleys.", "size": 11.8, "color": "#475569"},
        ],
        role="amber",
    )

    c.region(1087, 114, 485, 492, "3. Phase 1-B Solution: Curved Evidence", role="teal")
    c.card(
        1107, 162, 445, 195,
        "Idea B-1: 4-Channel Orientation Head",
        [
            {"text": "• Expand map_decoder.7: 2 -> 4 channels", "size": 12.2, "weight": "bold", "color": "#0F766E"},
            {"text": "  Ch 0-1: KP + Road | Ch 2-3: (u_x, u_y)", "size": 11.4, "mono": True},
            {"text": "• L2-normalize to unit tangent t_hat", "size": 11.8},
            {"text": "• Antipodal orientation loss:", "size": 11.8, "weight": "bold"},
            {"text": "  L_orient = 1 - |t_hat · t_gt|  (2θ GT)", "size": 11.2, "mono": True, "color": "#0F766E", "weight": "bold"},
        ],
        role="teal",
    )
    c.card(
        1107, 376, 445, 210,
        "Idea B-2: Cubic Hermite Spline Sampler",
        [
            {"text": "• Sample endpoint tangents at p0 & p1", "size": 12.2, "weight": "bold", "color": "#0F766E"},
            {"text": "• Sign-align tangents along chord dir", "size": 11.8},
            {"text": "• Compute Hermite tangents m0, m1 (scale=0.5)", "size": 11.8},
            {"text": "• Evaluate cubic curve p(t) across 150 pts", "size": 11.8},
            {"text": "  with ±8 px extension -> bilinear sample M_road", "size": 10.8, "mono": True, "color": "#0F766E"},
        ],
        role="teal",
        badge="CURVED_EVIDENCE = true",
    )

    c.arrow([(513, 360), (545, 360)], role="red")
    c.arrow([(1055, 360), (1087, 360)], role="teal")

    c.bottom_diagnosis_pair(
        "Why Phase 1-A Could Not Solve Connectivity Alone",
        [
            {"text": "• All three Phase 1-A designs (A1 softmax, A2 dual+FP, A3 on-policy NMS) kept straight-chord", "size": 12.4, "weight": "bold"},
            {"text": "  corridor sampling (vectorized_extendline) completely unchanged.", "size": 12.4},
            {"text": "• Thus, moving candidate points by ≤2 px could never fix straight lines cutting off curving roads,", "size": 12.4},
            {"text": "  while raw NMS + Dijkstra snapping in A3 destabilized training supervision (F1 0.5949).", "size": 12.4, "color": "#991B1B"},
        ],
        "What Phase 1-B Tests Step-by-Step (1B-1 -> 1B-2 -> 1B-3)",
        [
            {"text": "• Phase 1-B1 (screen_a0b1, 3 seeds): Test 4-ch tangent head + cubic Hermite corridor alone.", "size": 12.4, "weight": "bold", "color": "#166534"},
            {"text": "• Phase 1-B2 (screen_a1b1, 3 seeds): Test 2×2 interaction combining A1/A2 resampling + Hermite.", "size": 12.4, "weight": "bold", "color": "#166534"},
            {"text": "• Phase 1-B3 (full_best_1, 5 epochs): Train & evaluate on real 382 SpaceNet Test + 1,226 DeepGlobe.", "size": 12.4, "weight": "bold", "color": "#166534"},
            {"text": "-> Next Diagram: Phase 1-B1 (screen_a0b1).", "size": 11.6, "mono": True, "weight": "bold", "color": "#0F766E"},
        ],
        fail_role="amber",
        next_role="green",
    )


def draw_05_b1_curved_screen(c: FlowchartCanvas):
    """Phase 1-B1: 4-Ch Tangent Head + Cubic Hermite Corridor (screen_a0b1)."""
    c.region(28, 114, 1544, 492, "Phase 1-B1 Architecture: 4-Channel Orientation Head + Cubic Hermite Sampling (screen_a0b1)", role="slate")

    c.card(
        48, 170, 222, 298,
        "1. Input & SAM ViT-B",
        [
            {"text": "RGB Patch [256×256×3]", "size": 12.2, "weight": "bold"},
            {"text": "SAM ViT-B Encoder", "size": 12.2, "color": "#1E3A8A", "weight": "bold"},
            {"text": "[B, 256, 16, 16]", "size": 11.5, "mono": True},
            {"text": "GT subdivided nodes", "size": 11.8, "color": "#475569"},
            {"text": "RESAMPLE_MODE = none", "size": 11.0, "mono": True},
        ],
        role="navy",
        badge="No Node Resampling",
    )

    c.card(
        316, 170, 312, 298,
        "2. Expanded 4-Ch Decoder",
        [
            {"text": "map_decoder.7: 2 -> 4 channels!", "size": 12.2, "weight": "bold", "color": "#0F766E"},
            {"text": "• Ch 0-1: Keypoint & Road logits", "size": 11.2, "mono": True},
            {"text": "• Ch 2-3: Tangent norm(u_x, u_y)", "size": 11.2, "mono": True},
            {"text": "SILENT CHECKPOINT BUG:", "size": 11.8, "weight": "bold", "color": "#B91C1C"},
            {"text": "Shape mismatch [32,2] vs [32,4]", "size": 11.0, "mono": True, "color": "#B91C1C"},
            {"text": "SKIPPED pretrained KP+Road weights!", "size": 11.5, "weight": "bold", "color": "#B91C1C"},
        ],
        role="red",
        tag="BUG CAUGHT!",
        badge="KP IoU Dropped 0.203 -> 0.0007",
    )

    c.card(
        678, 148, 342, 130,
        "3A. Antipodal Tangent Supervision",
        [
            {"text": "GT tangent via 2θ doubling (conf ≥ 0.75)", "size": 11.5},
            {"text": "L_orient = mean(1 - |t_pred · t_gt|)", "size": 11.2, "mono": True, "weight": "bold", "color": "#0F766E"},
            {"text": "Trains continuous road direction at pixels", "size": 11.5, "color": "#475569"},
        ],
        role="teal",
        tag="+ NEW 1B",
    )

    c.card(
        678, 298, 342, 185,
        "3B. Cubic Hermite Curve Sampler",
        [
            {"text": "vectorized_curve_samples() (scale=0.5)", "size": 11.0, "mono": True, "weight": "bold", "color": "#0F766E"},
            {"text": "• Bilinear-sample tangents t0, t1 at (p0, p1)", "size": 11.4},
            {"text": "• Align sign to chord: dot(t, chord) ≥ 0", "size": 11.4},
            {"text": "• Fit H00·p0 + H10·m0 + H01·p1 + H11·m1", "size": 11.0, "mono": True},
            {"text": "• Sample 150 bilinear pts on M_road (±8 px)", "size": 11.4, "weight": "bold"},
        ],
        role="teal",
        tag="+ NEW 1B",
        badge="Replaces Straight ExtendLine",
    )

    c.card(
        1088, 170, 222, 298,
        "4. TopoNetPlus",
        [
            {"text": "Inputs [408-d -> 128]:", "size": 11.8, "weight": "bold"},
            {"text": "• ViT src/tgt at GT pts", "size": 11.4},
            {"text": "• 150 Hermite samples", "size": 11.4, "color": "#0F766E", "weight": "bold"},
            {"text": "• Offset Δ_xy", "size": 11.4},
            {"text": "Proxy Blindspot:", "size": 11.8, "weight": "bold", "color": "#B45309"},
            {"text": "Uses GT pts, so", "size": 11.4, "color": "#B45309"},
            {"text": "KP IoU≈0 stayed hidden!", "size": 11.4, "weight": "bold", "color": "#B45309"},
        ],
        role="navy",
        badge="3-Layer Transformer",
    )

    c.card(
        1356, 170, 194, 298,
        "5. 2h Screening",
        [
            {"text": "3 seeds (42, 43, 44):", "size": 11.8, "weight": "bold"},
            {"text": "1b368d, ae4765, 702aea", "size": 10.6, "mono": True},
            {"text": "Patch F1: 0.9808", "size": 11.6, "mono": True, "weight": "bold"},
            {"text": "Chamfer: 30.61 px", "size": 11.6, "mono": True, "color": "#0F766E", "weight": "bold"},
            {"text": "(lowest in 2×2 grid)", "size": 11.0, "color": "#475569"},
            {"text": "KP IoU: 0.0007!", "size": 11.6, "mono": True, "color": "#B91C1C", "weight": "bold"},
        ],
        role="amber",
        badge="Ranked #1 in Screen",
    )

    c.card(
        48, 498, 1502, 88,
        "",
        [
            {"text": "Why Was screen_a0b1 Promoted Despite KP IoU = 0.0007?  Automated promote_screen_configs.py ranked runs by saturated patch val topo_f1 (~0.981)!", "size": 11.8, "weight": "bold", "color": "#991B1B"},
            {"text": "Because validation_step() during training only scored GT-sampled dot pairs (never running NMS on predicted keypoint masks), the keypoint wipeout went undetected until full eval.", "size": 11.8, "color": "#475569"},
        ],
        role="amber",
    )

    c.arrow([(270, 319), (316, 319)], role="navy")
    c.arrow([(628, 240), (678, 213)], role="teal")
    c.arrow([(628, 370), (678, 390)], role="teal")
    c.arrow([(1020, 390), (1088, 336)], role="teal", label="150-pt", label_offset=(0, -16))
    c.arrow([(1310, 319), (1356, 319)], role="navy")

    c.bottom_diagnosis_pair(
        "Result & Why Phase 1-B1 Failed (screen_a0b1, 3 Seeds: 42, 43, 44)",
        [
            {"text": "• 3-Seed Mean: patch topo_f1 = 0.9808 ± 0.0004 (vs. 0.9817 a0b0) | road_iou = 0.6281", "size": 11.4, "mono": True, "weight": "bold"},
            {"text": "  node_chamfer = 30.61 px (-1.65 px) | val_loss = 0.1039 | keypoint_iou = 0.0007!", "size": 11.4, "mono": True, "color": "#991B1B"},
            {"text": "• Failure Cause 1 (map_decoder.7 Weight Reset): Changing 2 -> 4 output channels broke exact shape", "size": 12.4, "weight": "bold", "color": "#991B1B"},
            {"text": "  matching during warm-start from e10.ckpt, wiping out pretrained keypoint & road heads.", "size": 12.4},
            {"text": "• Failure Cause 2 (Misleading Patch Proxy): Patch topo_f1 (~0.981) masked the collapsed KP head.", "size": 12.4},
        ],
        "What Is Needed Next -> Phase 1-B2 & Phase 1-B3",
        [
            {"text": "1. Complete the Planned 2×2 Factorial Grid (Phase 1-B2): Test whether combining A1/A2", "size": 12.4, "weight": "bold", "color": "#166534"},
            {"text": "   resampling + B1 curved Hermite evidence (screen_a1b1) shows synergy or hurts further.", "size": 12.4},
            {"text": "2. Run Full 5-Epoch Real Graph Evaluation (Phase 1-B3): Run full_best_1 (a0b1) for 5 epochs", "size": 12.4, "weight": "bold", "color": "#166534"},
            {"text": "   and evaluate actual extracted SpaceNet Test (382) & DeepGlobe Zero-Shot (1,226) graphs!", "size": 12.4},
            {"text": "-> Next Experiment: Phase 1-B2 (screen_a1b1, 3 seeds).", "size": 11.6, "mono": True, "weight": "bold", "color": "#0F766E"},
        ],
    )


def draw_06_b2_combined_a1b1(c: FlowchartCanvas):
    """Phase 1-B2: Combined Dual Resampling + Curved Hermite (screen_a1b1)."""
    c.region(28, 114, 1544, 492, "Phase 1-B2 Architecture: 2×2 Factorial Combination A1B1 = Dual Softmax + 4 FP + Hermite (screen_a1b1)", role="slate")

    c.card(
        48, 170, 245, 298,
        "1. GT + 4 FP Negatives",
        [
            {"text": "GT Subdivided Nodes", "size": 12.2, "weight": "bold"},
            {"text": "+ INJECT_FP_NODES = 4", "size": 11.2, "mono": True, "weight": "bold", "color": "#B45309"},
            {"text": "  (road_mask < 32/255,", "size": 11.0, "mono": True},
            {"text": "   min sep ≥ 16 px)", "size": 11.0, "mono": True},
            {"text": "SAM ViT-B [256, 16, 16]", "size": 11.8, "color": "#1E3A8A"},
        ],
        role="amber",
        badge="From Phase 1-A2",
    )

    c.card(
        339, 170, 286, 298,
        "2. 4-Ch Decoder (Pre-Fix)",
        [
            {"text": "MapDecoder.7: 2 -> 4 ch", "size": 12.2, "weight": "bold", "color": "#B91C1C"},
            {"text": "• Ch 0: KP  (RESET -> ~0!)", "size": 11.0, "mono": True, "color": "#B91C1C", "weight": "bold"},
            {"text": "• Ch 1: Road (relearned)", "size": 11.0, "mono": True},
            {"text": "• Ch 2-3: Unit Tangent", "size": 11.0, "mono": True, "color": "#0F766E"},
            {"text": "Cross-module side effect:", "size": 11.8, "weight": "bold", "color": "#B91C1C"},
            {"text": "M_kp≈0 starves s = M_kp+M_road", "size": 11.3, "color": "#991B1B"},
        ],
        role="red",
        tag="RESET BUG",
        badge="KP IoU = 0.0004 (42/43: 0)",
    )

    c.card(
        681, 170, 290, 298,
        "3. Dual Softmax Resampler",
        [
            {"text": "RESAMPLE_MODE = softmax", "size": 11.0, "mono": True, "weight": "bold", "color": "#0F766E"},
            {"text": "RESAMPLE_SOURCES = true", "size": 11.0, "mono": True, "weight": "bold", "color": "#0F766E"},
            {"text": "Shifts u -> u', v -> v'", "size": 12.0, "weight": "bold"},
            {"text": "over (M_kp + M_road) in r=2", "size": 11.8},
            {"text": "Because M_kp ≈ 0, resampler", "size": 11.4, "color": "#475569"},
            {"text": "sees blurry Road mask only.", "size": 11.4, "color": "#475569"},
        ],
        role="teal",
        tag="A1/A2 PART",
        badge="T = 0.1, r = 2 px",
    )

    c.card(
        1027, 170, 282, 298,
        "4. Hermite Curve Sampler",
        [
            {"text": "CURVED_EVIDENCE = true", "size": 11.0, "mono": True, "weight": "bold", "color": "#0F766E"},
            {"text": "Samples tangents at (u', v')", "size": 11.8},
            {"text": "Fits cubic Hermite spline", "size": 12.2, "weight": "bold"},
            {"text": "150 bilinear samples (±8 px)", "size": 11.8},
            {"text": "L_total = BCE + L_orient", "size": 11.0, "mono": True, "color": "#0F766E"},
            {"text": "(ORIENTATION_WEIGHT = 1.0)", "size": 10.6, "mono": True},
        ],
        role="teal",
        tag="B1 PART",
        badge="408-d Curved Pair Feats",
    )

    c.card(
        1355, 170, 195, 298,
        "5. 2×2 Outcome",
        [
            {"text": "3 seeds (42,43,44):", "size": 11.8, "weight": "bold"},
            {"text": "b2b4a9, e5d3a7, 3a7138", "size": 10.2, "mono": True},
            {"text": "Patch F1: 0.9804", "size": 11.6, "mono": True, "weight": "bold", "color": "#B91C1C"},
            {"text": "Lowest in 2×2 grid!", "size": 11.8, "weight": "bold", "color": "#B91C1C"},
            {"text": "KP IoU: 0.0004", "size": 11.6, "mono": True, "color": "#B91C1C"},
        ],
        role="navy",
        badge="A1+B1 < B1 Alone",
    )

    c.card(
        48, 498, 1502, 88,
        "",
        [
            {"text": "2×2 Factorial Grid (3 Seeds Each, 2h Runs):  A0B0 Ctrl = 0.9817  |  A1B0 (Resamp) = 0.9807  |  A0B1 (Curved) = 0.9808  |  A1B1 (Both) = 0.9804", "size": 11.2, "mono": True, "weight": "bold", "color": "#1E293B"},
            {"text": "Key 2×2 Takeaway: Adding node resampling (A1) hurt both baseline (0.9817 -> 0.9807) and curved evidence (0.9808 -> 0.9804), while curved runs suffered the 2->4 channel reset.", "size": 11.8, "color": "#475569"},
        ],
        role="slate",
    )

    c.arrow([(293, 319), (339, 319)], role="amber")
    c.arrow([(625, 319), (681, 319)], role="red", label="KP≈0", label_offset=(0, -16))
    c.arrow([(971, 319), (1027, 319)], role="teal", label="u', v'", label_offset=(0, -16))
    c.arrow([(1309, 319), (1355, 319)], role="navy")

    c.bottom_diagnosis_pair(
        "Result & Why Phase 1-B2 Failed (screen_a1b1, 3 Seeds: 42, 43, 44)",
        [
            {"text": "• 3-Seed Mean: patch topo_f1 = 0.9804 ± 0.0002 (lowest of the 2×2 grid!)", "size": 11.4, "mono": True, "weight": "bold", "color": "#991B1B"},
            {"text": "  road_iou = 0.6288 | kp_iou = 0.0004 (0.0000 on seeds 42 & 43) | node_chamfer = 31.02 px.", "size": 11.4, "mono": True},
            {"text": "• Failure Cause 1 (Double Penalty): Inherited both the silent 2->4 channel KP weight reset AND", "size": 12.4, "weight": "bold", "color": "#991B1B"},
            {"text": "  non-beneficial r=2 px node resampling (which worsened node_chamfer vs. a0b1: 31.02 vs. 30.61 px).", "size": 12.4},
            {"text": "• Failure Cause 2 (Short 2h Horizon): 2h screening (~2 epochs) wasn't enough to test full convergence.", "size": 12.4},
        ],
        "What Is Needed Next -> Transition to Phase 1-B3",
        [
            {"text": "1. Drop Resampling Completely (RESAMPLE_MODE=none): Factorial grid proved A1 adds noise.", "size": 12.4, "weight": "bold", "color": "#166534"},
            {"text": "2. Run Full 5-Epoch Training & Real Graph Test (full_best_1): Train the promoted A0B1", "size": 12.4, "weight": "bold", "color": "#166534"},
            {"text": "   curved model for a full 5 epochs (6,615 steps) and run full SpaceNet Test (382 tiles)", "size": 12.4},
            {"text": "   TOPO/APLS + DeepGlobe Zero-Shot (1,226 images) to measure true graph extraction quality.", "size": 12.4},
            {"text": "-> Next Experiment: Phase 1-B3 (full_best_1, Run 7ab6d33a10fb).", "size": 11.6, "mono": True, "weight": "bold", "color": "#0F766E"},
        ],
    )


def draw_07_b3_full_curved(c: FlowchartCanvas):
    """Phase 1-B3: Full 5-Epoch Curved Evidence & Final Phase 1 Audit (full_best_1 / 7ab6d33a10fb)."""
    c.region(28, 114, 1544, 492, "Phase 1-B3 Architecture: Full 5-Epoch Curved Evidence & End-to-End Graph Evaluation (full_best_1)", role="slate")

    c.card(
        48, 168, 245, 290,
        "1. 5-Ep SpaceNet Train",
        [
            {"text": "Run: 7ab6d33a10fb (seed=42)", "size": 11.2, "mono": True, "weight": "bold"},
            {"text": "Resumed 5f2e7ea7 -> 6,615 steps", "size": 11.0, "mono": True},
            {"text": "CURVED_EVIDENCE = true", "size": 11.2, "mono": True, "color": "#0F766E", "weight": "bold"},
            {"text": "RESAMPLE_MODE = none", "size": 11.2, "mono": True},
            {"text": "Warm-start: spacenet_e10.ckpt", "size": 11.2, "color": "#475569"},
        ],
        role="navy",
        badge="5 Epochs = 6,615 Steps",
    )

    c.card(
        340, 168, 272, 290,
        "2. Pre-Fix 4-Ch Decoder",
        [
            {"text": "Ch 0-1: KP + Road masks", "size": 11.5, "mono": True},
            {"text": "Ch 2-3: Unit Tangent field", "size": 11.5, "mono": True, "color": "#0F766E"},
            {"text": "Even after 5 full epochs:", "size": 11.8, "weight": "bold", "color": "#B91C1C"},
            {"text": "• road_iou: 0.6343 (vs 0.6407)", "size": 11.0, "mono": True},
            {"text": "• kp_iou: 0.0212 vs 0.2026!", "size": 11.0, "mono": True, "color": "#B91C1C", "weight": "bold"},
            {"text": "10× lower KP IoU hurt NMS dots!", "size": 11.4, "color": "#991B1B"},
        ],
        role="red",
        tag="PRE-FIX CKPT",
        badge="Root Audit Exposed This!",
    )

    c.card(
        660, 168, 275, 290,
        "3. Hermite + TopoNetPlus",
        [
            {"text": "150 bilinear samples along", "size": 11.8},
            {"text": "cubic Hermite spline (scale=0.5)", "size": 11.6, "weight": "bold", "color": "#0F766E"},
            {"text": "Evaluated with:", "size": 11.8, "weight": "bold"},
            {"text": "• ITSC > 0.195, ROAD > 0.341", "size": 11.0, "mono": True},
            {"text": "• TOPO_THRESHOLD = 0.705", "size": 11.0, "mono": True},
            {"text": "Full tiled graph inference", "size": 11.6, "color": "#475569"},
        ],
        role="teal",
        badge="Real Extracted Graphs",
    )

    c.card(
        988, 168, 262, 290,
        "4A. SpaceNet Test (382)",
        [
            {"text": "TOPO F1:   0.8030 (vs 0.8048)", "size": 11.0, "mono": True, "weight": "bold", "color": "#B91C1C"},
            {"text": "Precision: 0.9331 (vs 0.9267)", "size": 11.0, "mono": True, "color": "#15803D"},
            {"text": "Recall:    0.7048 (vs 0.7112)", "size": 11.0, "mono": True, "color": "#B91C1C"},
            {"text": "APLS:      0.7093 (vs 0.7140)", "size": 11.0, "mono": True, "color": "#B91C1C"},
            {"text": "Mod/Shp Curv: +0.06% / +0.02%", "size": 10.8, "mono": True},
        ],
        role="amber",
        badge="Slightly Below Control",
    )

    c.card(
        1302, 168, 248, 290,
        "4B. DeepGlobe (1,226)",
        [
            {"text": "Zero-Shot Domain Transfer:", "size": 11.8, "weight": "bold", "color": "#15803D"},
            {"text": "Road IoU: 0.1869 (vs 0.1630)", "size": 11.0, "mono": True, "weight": "bold", "color": "#15803D"},
            {"text": "clDice:   0.3519 (vs 0.3181)", "size": 11.0, "mono": True, "weight": "bold", "color": "#15803D"},
            {"text": "Pseudo F1: 0.3899 (vs 0.3500)", "size": 11.0, "mono": True},
            {"text": "Hint: Tangent loss prevents", "size": 11.4, "color": "#475569"},
            {"text": "overfitting to city grids", "size": 11.4, "color": "#475569"},
        ],
        role="green",
        badge="Strong Cross-Domain Signal",
    )

    c.card(
        48, 502, 1502, 86,
        "",
        [
            {"text": "Critical Measurement Revelation:  During 7ab6d33a10fb, patch val topo_f1 reported 0.9818 — almost identical to Baseline 0.9820 — even though real keypoint_iou had", "size": 11.8, "weight": "bold", "color": "#991B1B"},
            {"text": "crashed 10× (0.2026 -> 0.0212) and Test APLS dropped (0.7140 -> 0.7093). Phase 1 proved we MUST evaluate real extracted graphs on a Validation Split before trusting any proxy!", "size": 11.8, "color": "#475569"},
        ],
        role="red",
    )

    c.arrow([(293, 313), (340, 313)], role="navy")
    c.arrow([(612, 313), (660, 313)], role="red")
    c.arrow([(935, 313), (988, 313)], role="teal")
    # Cleanly route DeepGlobe branch below card 4A so it never passes behind 4A
    c.arrow(
        [(798, 458), (798, 480), (1426, 480), (1426, 458)],
        role="green",
        label="Zero-Shot Transfer Eval",
        label_offset=(-314, 0),
    )

    c.bottom_diagnosis_pair(
        "Phase 1 Final Failure Audit (3 Root Bottlenecks Found)",
        [
            {"text": "1. Broken 2->4 Ch Warm-Start: map_decoder.7 shape mismatch wiped pretrained KP weights (0.203->0.021).", "size": 12.2, "weight": "bold", "color": "#991B1B"},
            {"text": "2. Saturated Proxy Metric: Lightning val topo_f1 (~0.982) only tests easy GT pairs, hiding real graph", "size": 12.2, "weight": "bold", "color": "#991B1B"},
            {"text": "   degradation; plus Test split was touched too early in Phase 1 without a clean Validation graph gate.", "size": 12.2},
            {"text": "3. Blurry 16×16 Features & OOM: SAM ViT-B's 16 m/px grid smears narrow streets (e.g. Paris), while", "size": 12.2},
            {"text": "   2,040 rtree objects caused 4.5 GB host RAM OOM kills during runs.", "size": 12.2},
        ],
        "What Is Needed Next -> Engineering Fixes & Phase 2 Architecture",
        [
            {"text": "1. Fix Code & Infra First: Slice-wise weight transfer in model_roadplus.py; vectorized NumPy", "size": 12.2, "weight": "bold", "color": "#166534"},
            {"text": "   bboxes in dataset.py (4.5->2.1 GB RAM); and isolated 127-tile --split validation TOPO/APLS gate.", "size": 12.2, "weight": "bold", "color": "#166534"},
            {"text": "2. Pivot from Heuristics to Multi-Scale Representation (Phase 2: Exp 1–6):", "size": 12.2, "weight": "bold", "color": "#0F766E"},
            {"text": "   Build zero-init residual modules (PairScaleFusion s=4, MultiWidthCorridor, EndpointLocalContext,", "size": 12.2},
            {"text": "   ViTMid Block 5/8, HighResStemSkip & Soft-clDice) inside extensions/multiscale_toponet.py.", "size": 11.2, "mono": True, "color": "#0F766E", "weight": "bold"},
        ],
    )


DIAGRAMS = [
    (
        "00_phase1_story_roadmap",
        "Phase 1 — Complete Experimental Story & Transition Chain",
        "How Baseline -> Phase 1-A (A1 -> A2 -> A3) -> Why 1B? -> Phase 1-B (1B-1 -> 1B-2 -> 1B-3) led to Phase 2",
        "map",
        draw_00_story_roadmap,
    ),
    (
        "01_phase1_a1_softmax_resampling",
        "Phase 1 - A1: Softmax Target Node Resampling",
        "Run: screen_a1_softmax (23e5b01196df, 2h, seed=42)  •  Nudge target dots r ≤ 2 px toward mask peaks (T=0.1)",
        "a1",
        draw_01_a1_softmax,
    ),
    (
        "02_phase1_a2_dual_and_fp",
        "Phase 1 - A2: Dual-Endpoint Resampling & Off-Road FP Injection",
        "Runs: a2_sources (360396), a2_false_positives (dc1f9a), a1b0 (3 seeds)  •  Shift u & v + 4 negative bg dots",
        "a2",
        draw_02_a2_dual_fp,
    ),
    (
        "03_phase1_a3_on_policy_nms",
        "Phase 1 - A3: On-Policy Inference NMS + Dijkstra Snapping",
        "Run: screen_a3_nms_gt (6b82d5fdd2c7, 2h, seed=42)  •  Extract live NMS dots during training & relabel via GT",
        "a3",
        draw_03_a3_on_policy_nms,
    ),
    (
        "04_phase1_why_phase1b",
        "Phase 1 - Pivot: Why Phase 1-B? (Falsifying 1A -> Curved Evidence)",
        "Diagnostic Transition  •  Why node-placement heuristics failed and why straight-chord sampling misses curves",
        "why1b",
        draw_04_why_phase1b,
    ),
    (
        "05_phase1_b1_curved_screen",
        "Phase 1 - B1: 4-Channel Tangent Head & Cubic Hermite Corridor",
        "Runs: screen_a0b1 (1b368d060798, ae4765879e37, 702aea32e5f9; 3 seeds)  •  Tangent field + 150-pt spline",
        "b1",
        draw_05_b1_curved_screen,
    ),
    (
        "06_phase1_b2_combined_a1b1",
        "Phase 1 - B2: Combined Dual Resampling + Curved Hermite (2×2 Grid)",
        "Runs: screen_a1b1 (b2b4a9421fba, e5d3a7f38576, 3a7138a2f0a7; 3 seeds)  •  Factorial test of A1 + B1",
        "b2",
        draw_06_b2_combined_a1b1,
    ),
    (
        "07_phase1_b3_full_curved_eval",
        "Phase 1 - B3: Full 5-Epoch Curved Evidence & Graph Audit (full_best_1)",
        "Run: full_best_1 (7ab6d33a10fb, 5 ep / 6,615 steps, seed=42)  •  SpaceNet Test (382) & DeepGlobe (1,226)",
        "b3",
        draw_07_b3_full_curved,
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
        raise RuntimeError("Inkscape is required to rasterize clean SVG flowcharts to PNG.")

    for slug, title, subtitle, active_step, draw_fn in DIAGRAMS:
        slide = prs.slides.add_slide(blank_layout)
        canvas = FlowchartCanvas(slide, title, subtitle, active_step)
        draw_fn(canvas)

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
                "--export-background=#FFFFFF",
                "--export-background-opacity=1.0",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"Generated {svg_path.name} and {png_path.name}")

    pptx_path = OUT_DIR / "phase1_flowcharts_pack.pptx"
    prs.save(pptx_path)
    print(f"Saved {pptx_path}")


if __name__ == "__main__":
    main()
