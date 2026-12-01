#!/usr/bin/env python3
"""Generate 1 clean transparent-background architecture map showing where all Phase 2 & Model 1/2 novelties plug into SAM-Road++."""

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
OUT_DIR = PROJECT_ROOT / "Docs" / "figures" / "phase2_overview"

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
        self.layers = {"regions": [], "edges": [], "cards": [], "gfx": [], "text": [], "header": []}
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

    def box(self, x, y, w, h, rx=11, fill="#FFFFFF", stroke="#CBD5E1", stroke_w=2.0, dashed=False, opacity=1.0, layer="cards"):
        self._svg_rect(layer, x, y, w, h, rx, fill, stroke, stroke_w, dashed, opacity)
        self._pptx_rect(x, y, w, h, rx, fill, stroke, stroke_w, dashed)

    def module_card(self, x, y, w, h, title, lines, role="teal", tag=None, badge=None, dashed=False):
        p = PALETTE[role]
        self.box(x, y, w, h, rx=11, fill="#FFFFFF", stroke=p["stroke"], stroke_w=2.2, dashed=dashed, opacity=1.0, layer="cards")
        self.box(x + 2, y + 2, w - 4, h - 4, rx=10, fill=p["fill"], stroke="none", stroke_w=0.0, opacity=0.72, layer="cards")
        # Header bar
        self.box(x + 7, y + 7, w - 14, 28, rx=7, fill=p["header"], stroke="none", stroke_w=0.0, layer="cards")
        tsz = 11.4 if len(title) > int((w - 22) / 7.2) else 12.2
        self.text_block(
            x + 10, y + 8, w - 20, 26,
            [{"text": title, "size": tsz, "weight": "bold", "color": "#FFFFFF"}],
            align="center", valign="middle", layer="text",
        )
        if tag:
            tw = min(132, max(62, len(tag) * 6.8 + 14))
            tx = x + w - tw - 10
            ty = y - 10
            self.box(tx, ty, tw, 19, rx=5, fill=p["badge"], stroke=p["stroke"], stroke_w=1.4, layer="cards")
            self.text_block(
                tx + 3, ty + 1, tw - 6, 17,
                [{"text": tag, "size": 9.4, "weight": "bold", "mono": True, "color": p["badge_text"]}],
                align="center", valign="middle", layer="text",
            )
        bot_pad = 30 if badge else 6
        self.text_block(
            x + 12, y + 40, w - 24, h - 40 - bot_pad,
            lines, align="center", valign="middle", layer="text",
        )
        if badge:
            by = y + h - 28
            self.box(x + 9, by, w - 18, 21, rx=5, fill=p["badge"], stroke=p["stroke"], stroke_w=1.0, layer="cards")
            bsz = 9.8 if len(badge) > int((w - 22) / 6.6) else 10.6
            self.text_block(
                x + 12, by + 1, w - 24, 19,
                [{"text": badge, "size": bsz, "weight": "bold", "mono": True, "color": p["badge_text"]}],
                align="center", valign="middle", layer="text",
            )

    def arrow(self, pts, role="teal", width=2.8, dashed=False, label=None, label_offset=(0, -13), halo=True):
        col = PALETTE[role]["stroke"]
        dash_attr = ' stroke-dasharray="6 4"' if dashed else ""
        d = "M " + " L ".join(f"{px:.1f} {py:.1f}" for px, py in pts)
        if halo:
            self.layers["edges"].append(
                f'<path d="{d}" fill="none" stroke="#FFFFFF" stroke-opacity="0.92" stroke-width="{width + 3.6:.1f}" '
                f'stroke-linejoin="round" stroke-linecap="round"/>'
            )
        self.layers["edges"].append(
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
        if label:
            mid = len(pts) // 2
            if len(pts) == 2:
                mx = 0.5 * (pts[0][0] + pts[1][0]) + label_offset[0]
                my = 0.5 * (pts[0][1] + pts[1][1]) + label_offset[1]
            else:
                mx = pts[mid][0] + label_offset[0]
                my = pts[mid][1] + label_offset[1]
            bw = max(48, len(label) * 6.3 + 12)
            bh = 19
            self.box(mx - bw / 2, my - bh / 2, bw, bh, rx=5, fill="#FFFFFF", stroke=col, stroke_w=1.1, layer="edges")
            self.text_block(
                mx - bw / 2 + 2, my - bh / 2 + 1, bw - 4, bh - 2,
                [{"text": label, "size": 9.8, "weight": "bold", "mono": True, "color": col}],
                align="center", valign="middle", layer="text",
            )

    def _draw_header(self, title: str, subtitle: str):
        self.box(28, 18, 976, 66, rx=13, fill="#FFFFFF", stroke="#CBD5E1", stroke_w=2.0, layer="header")
        self.text_block(
            46, 22, 940, 58,
            [
                {"text": title, "size": 21.0, "weight": "bold", "color": "#0F172A", "lh": 28},
                {"text": subtitle, "size": 12.6, "color": "#475569", "lh": 18},
            ],
            valign="middle", layer="header",
        )
        self.box(1022, 18, 550, 66, rx=13, fill="#FFFFFF", stroke="#CBD5E1", stroke_w=2.0, layer="header")
        chips = [
            (1038, "navy", "Baseline Spine"),
            (1176, "teal", "Feature / Context"),
            (1328, "green", "Losses / M2"),
            (1456, "red", "Dropped / Risk"),
        ]
        for cx, role, lbl in chips:
            col = PALETTE[role]["header"]
            self.box(cx, 43, 15, 15, rx=4, fill=col, stroke=col, stroke_w=1.0, layer="header")
            self.text_block(cx + 20, 40, 120, 22, [{"text": lbl, "size": 11.4, "weight": "bold", "color": "#1E293B"}], valign="middle", layer="header")

    def to_svg(self) -> str:
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(CANVAS_W)}" height="{int(CANVAS_H)}" '
            f'viewBox="0 0 {int(CANVAS_W)} {int(CANVAS_H)}">',
            "  <defs>",
        ]
        parts.extend(f"    {d}" for d in self.svg_defs)
        parts.append("  </defs>")
        for layer_name in ("regions", "edges", "cards", "gfx", "text", "header"):
            parts.append(f'  <g id="layer-{layer_name}">')
            parts.extend(f"    {el}" for el in self.layers[layer_name])
            parts.append("  </g>")
        parts.append("</svg>")
        return "\n".join(parts)


def draw_phase2_hook_map(c: SlideCanvas):
    # ==========================================================================
    # MIDDLE SPINE: Unchanged SAM-Road++ Baseline Architecture (y=380..498)
    # ==========================================================================
    c.box(22, 366, 1556, 152, rx=14, fill="#EFF6FF", stroke="#1E3A8A", stroke_w=2.0, dashed=True, opacity=0.45, layer="regions")
    c.box(34, 505, 290, 24, rx=6, fill="#1E3A8A", stroke="none", layer="regions")
    c.text_block(40, 506, 278, 22, [{"text": "SAM-ROAD++ BASELINE SPINE", "size": 11.2, "weight": "bold", "color": "#FFFFFF"}], align="center", valign="middle", layer="text")

    by, bh = 382.0, 114.0
    # 5 clean spine stages
    c.module_card(
        38, by, 184, bh,
        "1. RGB Patch",
        [
            {"text": "[256 × 256 × 3]", "size": 11.4, "weight": "bold", "mono": True},
            {"text": "1.0 m/px Tile", "size": 11.2, "color": "#475569"},
        ],
        role="navy",
    )
    c.module_card(
        268, by, 232, bh,
        "2. SAM ViT-B",
        [
            {"text": "12 ViT Blocks", "size": 11.4, "weight": "bold"},
            {"text": "Blk 11 -> [256,16,16]", "size": 10.8, "mono": True, "color": "#1E3A8A"},
            {"text": "(16 m/px blurry grid)", "size": 10.4, "color": "#64748B"},
        ],
        role="navy",
    )
    c.module_card(
        548, by, 276, bh,
        "3. Map Decoder",
        [
            {"text": "4× ConvT (s=8, 4, 2, 1)", "size": 11.0, "weight": "bold", "mono": True},
            {"text": "Road + KP Heatmaps", "size": 11.2, "color": "#1E3A8A"},
        ],
        role="navy",
    )
    c.module_card(
        872, by, 210, bh,
        "4. Peak NMS",
        [
            {"text": "ITSC r=8, ROAD r=16", "size": 10.6, "mono": True, "weight": "bold"},
            {"text": "Candidate Nodes (V)", "size": 11.2, "color": "#475569"},
        ],
        role="navy",
    )
    c.module_card(
        1132, by - 3, 430, bh + 6,
        "5. TopoNetPlus -> Road Graph G=(V,E)",
        [
            {"text": "BilinearSample(ViT) + 150-pt Straight Line", "size": 11.0, "weight": "bold"},
            {"text": "3-Layer Transformer -> Edge Prob (>0.705)", "size": 11.0, "color": "#1E3A8A"},
        ],
        role="navy",
    )

    # Spine horizontal arrows
    c.arrow([(222, 439), (268, 439)], role="navy", width=3.0)
    c.arrow([(500, 439), (548, 439)], role="navy", width=3.0)
    c.arrow([(824, 439), (872, 439)], role="navy", width=3.0)
    c.arrow([(1082, 439), (1132, 439)], role="navy", width=3.0)

    # ==========================================================================
    # TOP ROW: Input, Skip & Feature/Context Hooks (y=104..252 -> 130px lane!)
    # ==========================================================================
    th = 148.0
    # Hook 1: RGB Shadows (Exp 6 / M2) over Stage 1
    c.module_card(
        34, 104, 196, th,
        "RGB Shadow Aug",
        [
            {"text": "Darken RGB patches", "size": 11.4, "weight": "bold", "color": "#92400E"},
            {"text": "Exp 6: 50–80% (too dark)", "size": 10.2, "color": "#B91C1C"},
            {"text": "M2: 20–40% (mild!)", "size": 10.6, "weight": "bold", "color": "#15803D"},
        ],
        role="amber",
        tag="EXP 6 + M2",
    )
    c.arrow([(110, 252), (110, 382)], role="amber", label="input aug", label_offset=(-24, -4))

    # Hook 2: HighResStemSkip (Exp 5 / 6 / M2) bypassing ViT 16x16 straight to MapDecoder
    c.module_card(
        260, 104, 240, th,
        "HighResStemSkip",
        [
            {"text": "71K RGB Conv Skips", "size": 11.6, "weight": "bold", "color": "#0F766E"},
            {"text": "Feeds crisp 2m & 4m", "size": 11.0},
            {"text": "edges past ViT blur", "size": 11.0, "color": "#475569"},
        ],
        role="teal",
        tag="EXP 5 / 6 / M2",
    )
    # Dedicated non-overlapping Y-lanes in y=268..356
    c.arrow([(194, 382), (194, 276), (316, 276), (316, 252)], role="teal", label="raw RGB", label_offset=(0, 0))
    c.arrow([(444, 252), (444, 316), (594, 316), (594, 382)], role="teal", label="s=2, s=4", label_offset=(0, 0))

    # Hook 3: ViTMidFeatureAdapter (Exp 4 / 5 / 6 / M2) tapping ViT Block 5 (& 8)
    c.module_card(
        532, 104, 276, th,
        "ViTMidAdapter",
        [
            {"text": "Taps ViT Blk 5 (& 8)", "size": 11.6, "weight": "bold", "color": "#0F766E"},
            {"text": "ZeroConv3×3 bypass", "size": 11.0, "mono": True},
            {"text": "Exp4->Topo | Exp5+->Dec", "size": 10.2, "color": "#475569"},
        ],
        role="teal",
        tag="EXP 4 / 5 / 6 / M2",
    )
    c.arrow([(384, 382), (384, 286), (566, 286), (566, 252)], role="teal", label="Blk 5/8", label_offset=(0, 0))
    c.arrow([(684, 252), (684, 382)], role="teal", label="Exp 5+", label_offset=(28, 22))
    c.arrow([(766, 252), (766, 342), (1186, 342), (1186, 379)], role="teal", label="Exp 4+ -> Topo", label_offset=(-24, 0))

    # Hook 4: PairScaleFusion (Exp 1 / 4 / M2) tapping MapDecoder s=4 -> TopoNetPlus
    c.module_card(
        840, 104, 306, th,
        "PairScaleFusion (s=4)",
        [
            {"text": "Samples s=4 Decoder [64×64]", "size": 11.2, "weight": "bold", "color": "#0F766E"},
            {"text": "+ FineSpatial 3×3 (Exp 4+)", "size": 10.8},
            {"text": "Zoomed endpoint features", "size": 10.6, "color": "#475569"},
        ],
        role="teal",
        tag="EXP 1 / 4 / M2",
    )
    c.arrow([(740, 382), (740, 276), (922, 276), (922, 252)], role="teal", label="s=4 feat", label_offset=(0, 0))
    c.arrow([(1046, 252), (1046, 314), (1296, 314), (1296, 379)], role="teal", label="s=4 -> Topo", label_offset=(0, 0))

    # Hook 5: Edge Evidence Hooks (Exp 2 Dropped Corridor vs Exp 3 Polar Radar)
    c.module_card(
        1180, 102, 386, 78,
        "MultiWidthCorridor (11-px Swath)",
        [
            {"text": "Bled across Paris alleys (-4.1% F1) -> DROPPED", "size": 10.4, "weight": "bold", "color": "#B91C1C"},
        ],
        role="red",
        tag="EXP 2 (DROPPED)",
        dashed=True,
    )
    c.module_card(
        1180, 192, 386, 94,
        "Endpoint Polar Radar",
        [
            {"text": "r={4,10} px × 8 angles around (u, v) on Masks", "size": 10.8, "weight": "bold", "color": "#0F766E"},
            {"text": "Fixed Paris +4.8% without mid-edge bleed", "size": 10.4, "color": "#475569"},
        ],
        role="teal",
        tag="EXP 3 / 5 / 6 / M2",
    )
    c.arrow([(810, 382), (810, 296), (1248, 296), (1248, 286)], role="teal")
    c.arrow([(1446, 286), (1446, 379)], role="teal", label="rings", label_offset=(24, 2))

    # ==========================================================================
    # BOTTOM ROW: Decoder Losses / Decoupling, Index, Occlusion, Topo Loss / M1
    # ==========================================================================
    by_bot, bh_bot = 576.0, 294.0

    # Bottom-Left Quick Index: Which Exp Added What? (x=34, w=328)
    c.module_card(
        34, by_bot, 328, bh_bot,
        "Phase 2 & 3 Quick Map",
        [
            {"text": "Exp 1  ->  PairScale (s=4)", "size": 11.2, "weight": "bold", "mono": True, "color": "#0F766E", "lh": 26},
            {"text": "Exp 2  ->  +11-px Corridor (Dropped)", "size": 11.0, "mono": True, "color": "#B91C1C", "lh": 26},
            {"text": "Exp 3  ->  +Endpoint Polar Radar", "size": 11.2, "weight": "bold", "mono": True, "color": "#0F766E", "lh": 26},
            {"text": "Exp 4  ->  PairScale + ViT Blk 5", "size": 11.2, "weight": "bold", "mono": True, "color": "#0F766E", "lh": 26},
            {"text": "Exp 5  ->  Stem + ViT[5,8] + clDice", "size": 11.0, "mono": True, "color": "#1E3A8A", "lh": 26},
            {"text": "Exp 6  ->  KP Dice=0 + Shadow + Focal", "size": 10.8, "mono": True, "color": "#B45309", "lh": 26},
            {"text": "Model 2 -> Decoupled Road + Clean Mix", "size": 11.0, "weight": "bold", "mono": True, "color": "#15803D", "lh": 26},
        ],
        role="slate",
    )

    # Hook 6 (Below Stage 3 Map Decoder): Mask Losses & Model 2 Decoupling (x=392, w=452)
    c.module_card(
        392, by_bot, 452, bh_bot,
        "Decoder Losses & Model 2 Decoupling",
        [
            {"text": "1. Topology Road Losses (Exp 5 / 6 / M2):", "size": 11.8, "weight": "bold", "color": "#166534", "lh": 20},
            {"text": "   BCE + 0.04 Dice + 0.06 Soft-clDice (thin roads)", "size": 11.0, "mono": True, "lh": 20},
            {"text": "2. Keypoint Trap & Fix:", "size": 11.8, "weight": "bold", "color": "#B91C1C", "lh": 22},
            {"text": "   Exp 5 KP Dice=0.03 blurred dots -> Exp 6/M2 set 0.0", "size": 11.0, "color": "#475569", "lh": 20},
            {"text": "3. Model 2 AsymmetricRoadDecoderHead:", "size": 11.8, "weight": "bold", "color": "#15803D", "lh": 22},
            {"text": "   DETACH_ROAD_BASE=True splits Stem+Blk5+clDice", "size": 10.8, "mono": True, "color": "#166534", "lh": 20},
            {"text": "   onto a separate road branch (0 KP blur!)", "size": 11.0, "color": "#166534", "lh": 20},
        ],
        role="green",
        tag="EXP 5 / 6 / MODEL 2",
        badge="Hooks directly on Map Decoder outputs",
    )
    c.arrow([(662, 496), (662, 576)], role="green", label="Road vs KP", label_offset=(48, 0))

    # Hook 7 (Below Stage 4->5): Mask-Gap Occlusion & Node Jitter (x=874, w=326)
    c.module_card(
        874, by_bot, 326, bh_bot,
        "TopoNet Input Augs",
        [
            {"text": "1. Mask-Gap Holes (Exp 5/6/M2):", "size": 11.8, "weight": "bold", "color": "#0F766E", "lh": 22},
            {"text": "   Punches 3 holes (8–14 px) in", "size": 11.2, "lh": 20},
            {"text": "   road mask fed to TopoNet", "size": 11.2, "lh": 20},
            {"text": "   (road-focused in Exp 6 & M2)", "size": 10.8, "color": "#475569", "lh": 20},
            {"text": "2. Node Jitter ±1.5 px (Exp 5+):", "size": 11.8, "weight": "bold", "color": "#0F766E", "lh": 24},
            {"text": "   Prevents GT dot memorization", "size": 11.0, "color": "#475569", "lh": 20},
        ],
        role="teal",
        tag="EXP 5 / 6 / M2",
        badge="Feeds occluded masks into TopoNet",
    )
    c.arrow([(1038, 576), (1038, 540), (1200, 540), (1200, 499)], role="teal", label="occluded masks", label_offset=(-42, 0))

    # Hook 8 (Below Stage 5 TopoNetPlus): Topo Losses & Stage-4 Model 1 (x=1230, w=342)
    c.module_card(
        1230, by_bot, 342, bh_bot,
        "Topo Losses & Model 1 Gate",
        [
            {"text": "1. Anti-Saturation Loss (Exp 5+):", "size": 11.6, "weight": "bold", "color": "#6D28D9", "lh": 22},
            {"text": "   2×–3× Edge BCE weight (M2=2×)", "size": 11.0, "mono": True, "lh": 20},
            {"text": "   Exp 6: Focal Topo (γ=1.5)", "size": 11.0, "color": "#B45309", "lh": 20},
            {"text": "2. Model 1 Post-Inference Gate:", "size": 11.6, "weight": "bold", "color": "#B45309", "lh": 24},
            {"text": "   Stage-4 50K MLP AFTER graph G", "size": 11.0, "lh": 20},
            {"text": "   Honest gate kept τ=1.01 (+0 edges)", "size": 10.8, "color": "#B91C1C", "lh": 20},
        ],
        role="purple",
        tag="EXP 5 / 6 / M1 / M2",
        badge="Trains TopoNet + Post-Checks Graph",
    )
    c.arrow([(1400, 499), (1400, 576)], role="purple", label="loss / Stage-4", label_offset=(54, 0))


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
        "Architecture Hook Map: Where Every Phase 2 & 3 Novelty Plugs In",
        "SAM-Road++ Baseline Spine (Navy)  +  Exact Insertion Points for Exp 1–6, Model 1, and Model 2",
    )
    draw_phase2_hook_map(canvas)

    slug = "phase2_novelties_in_baseline"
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
    print(f"Generated {svg_path}, {png_path}, and {pptx_path}")


if __name__ == "__main__":
    main()
