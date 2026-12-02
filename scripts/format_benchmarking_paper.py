#!/usr/bin/env python3
"""
Format BENCHMARKING_PAPER.docx and BENCHMARKING_PAPER_1PAGE.docx
to fit cleanly on standard A4 paper without table overflow or awkward pagination.
"""

import os
import re
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import parse_xml, OxmlElement
from docx.oxml.ns import nsdecls, qn

A4_WIDTH_INCHES = 8.2677   # 210 mm
A4_HEIGHT_INCHES = 11.6929 # 297 mm
MARGIN_INCHES = 0.45       # ~11.4 mm
PRINTABLE_WIDTH_TWIPS = int((A4_WIDTH_INCHES - 2 * MARGIN_INCHES) * 1440) # 10609 twips

def set_cell_margins_and_borders(table, col_widths_twips):
    total_w = sum(col_widths_twips)
    tblPr = table._tbl.tblPr
    
    # Table alignment center
    tblAlign = parse_xml(r'<w:jc xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:val="center"/>')
    tblPr.append(tblAlign)
    
    # Set table width
    tblW = parse_xml(f'<w:tblW xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:w="{total_w}" w:type="dxa"/>')
    tblPr.append(tblW)
    
    # Cell padding
    tblCellMar = parse_xml(r'''
    <w:tblCellMar xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
        <w:top w:w="60" w:type="dxa"/>
        <w:left w:w="80" w:type="dxa"/>
        <w:bottom w:w="60" w:type="dxa"/>
        <w:right w:w="80" w:type="dxa"/>
    </w:tblCellMar>
    ''')
    tblPr.append(tblCellMar)
    
    # Borders: clean academic style
    tblBorders = parse_xml(r'''
    <w:tblBorders xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
        <w:top w:val="single" w:sz="6" w:space="0" w:color="1F4E79"/>
        <w:left w:val="none"/>
        <w:bottom w:val="single" w:sz="8" w:space="0" w:color="1F4E79"/>
        <w:right w:val="none"/>
        <w:insideH w:val="single" w:sz="4" w:space="0" w:color="D9E1E8"/>
        <w:insideV w:val="none"/>
    </w:tblBorders>
    ''')
    tblPr.append(tblBorders)
    
    # Table grid
    tblGrid = OxmlElement('w:tblGrid')
    for w in col_widths_twips:
        gridCol = parse_xml(f'<w:gridCol xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:w="{w}"/>')
        tblGrid.append(gridCol)
    table._tbl.insert(table._tbl.index(tblPr) + 1, tblGrid)

def format_row(row, is_header=False, is_even=False, col_widths_twips=None, font_size_pt=7.5):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(parse_xml(r'<w:cantSplit xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'))
    
    if is_header:
        trPr.append(parse_xml(r'<w:tblHeader xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'))
    
    for idx, cell in enumerate(row.cells):
        w = col_widths_twips[idx] if col_widths_twips and idx < len(col_widths_twips) else 1000
        cell.width = Inches(w / 1440.0)
        tcPr = cell._tc.get_or_add_tcPr()
        tcW = parse_xml(f'<w:tcW xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:w="{w}" w:type="dxa"/>')
        tcPr.append(tcW)
        
        # Shading
        if is_header:
            shd = parse_xml(r'<w:shd xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:fill="1F4E79"/>')
            tcPr.append(shd)
        elif is_even:
            shd = parse_xml(r'<w:shd xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:fill="F4F7FA"/>')
            tcPr.append(shd)
            
        # Format text inside cell
        for p in cell.paragraphs:
            p.paragraph_format.space_before = Pt(0.5)
            p.paragraph_format.space_after = Pt(0.5)
            p.paragraph_format.line_spacing = 1.05
            for run in p.runs:
                run.font.name = 'Calibri'
                run.font.size = Pt(font_size_pt)
                if is_header:
                    run.font.bold = True
                    run.font.color.rgb = RGBColor(255, 255, 255)
                else:
                    run.font.color.rgb = RGBColor(30, 30, 30)

def add_formatted_runs(paragraph, text, font_size_pt=8.5):
    tokens = re.split(r'(\*\*.*?\*\*|`.*?`|\[.*?\]\(.*?\))', text)
    for token in tokens:
        if not token:
            continue
        if token.startswith('**') and token.endswith('**'):
            run = paragraph.add_run(token[2:-2])
            run.font.bold = True
        elif token.startswith('`') and token.endswith('`'):
            run = paragraph.add_run(token[1:-1])
            run.font.name = 'Consolas'
            run.font.color.rgb = RGBColor(160, 40, 40)
        elif token.startswith('[') and '](' in token and token.endswith(')'):
            m = re.match(r'\[(.*?)\]\((.*?)\)', token)
            if m:
                run = paragraph.add_run(m.group(1))
                run.font.color.rgb = RGBColor(46, 117, 182)
                run.font.underline = True
            else:
                run = paragraph.add_run(token)
        else:
            run = paragraph.add_run(token)
            
        if not (token.startswith('`') and token.endswith('`')):
            run.font.name = 'Calibri'
        run.font.size = Pt(font_size_pt)

def create_full_document(md_path, docx_path):
    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Inches(A4_WIDTH_INCHES)
    sec.page_height = Inches(A4_HEIGHT_INCHES)
    sec.top_margin = Inches(MARGIN_INCHES)
    sec.bottom_margin = Inches(MARGIN_INCHES)
    sec.left_margin = Inches(MARGIN_INCHES)
    sec.right_margin = Inches(MARGIN_INCHES)
    
    with open(md_path, 'r', encoding='utf-8') as f:
        md_text = f.read()

    lines = md_text.splitlines()
    i = 0
    table_lines = []
    table_count = 0
    
    # Table column width allocations (total = 10609 twips)
    col_widths_tbl0 = [850, 1600, 1350, 680, 680, 720, 680, 1400, 2649]
    col_widths_tbl1 = [1700, 2250, 2050, 1850, 2759]
    col_widths_tbl2 = [2400, 850, 850, 850, 850, 4809]
    col_widths_tbl3 = [3500, 4400, 2709]
    
    tbl_widths_map = {0: col_widths_tbl0, 1: col_widths_tbl1, 2: col_widths_tbl2, 3: col_widths_tbl3}
    tbl_fonts_map = {0: 7.2, 1: 7.5, 2: 7.8, 3: 8.0}

    while i < len(lines):
        line = lines[i].strip()
        
        # Check table
        if line.startswith('|') and '|' in line[1:]:
            table_lines.append(line)
            i += 1
            while i < len(lines) and lines[i].strip().startswith('|'):
                table_lines.append(lines[i].strip())
                i += 1
            
            rows_data = []
            for tline in table_lines:
                if re.match(r'^\|[\s\-:]+(\|[\s\-:]+)+\|$', tline):
                    continue
                cells = [c.strip() for c in tline.split('|')[1:-1]]
                if cells:
                    rows_data.append(cells)
            
            if rows_data:
                widths = tbl_widths_map.get(table_count, [int(PRINTABLE_WIDTH_TWIPS / len(rows_data[0]))] * len(rows_data[0]))
                font_sz = tbl_fonts_map.get(table_count, 7.5)
                
                tbl = doc.add_table(rows=len(rows_data), cols=len(widths))
                set_cell_margins_and_borders(tbl, widths)
                
                for r_idx, row_vals in enumerate(rows_data):
                    is_hdr = (r_idx == 0)
                    row_obj = tbl.rows[r_idx]
                    for c_idx, val in enumerate(row_vals):
                        if c_idx < len(row_obj.cells):
                            val_clean = val.replace('**', '').replace('`', '')
                            p = row_obj.cells[c_idx].paragraphs[0]
                            p.text = val_clean
                            if re.match(r'^[0-9\.\—\-\+]+$', val_clean):
                                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                            elif c_idx == 0 and len(row_vals) > 5:
                                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                            else:
                                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    format_row(row_obj, is_header=is_hdr, is_even=(r_idx % 2 == 0 and not is_hdr), col_widths_twips=widths, font_size_pt=font_sz)
                
                table_count += 1
                table_lines = []
                
                p_space = doc.add_paragraph()
                p_space.paragraph_format.space_before = Pt(0)
                p_space.paragraph_format.space_after = Pt(2)
                p_space.paragraph_format.line_spacing = 1.0
            continue
            
        if not line:
            i += 1
            continue
            
        # Title (# )
        if line.startswith('# '):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.keep_with_next = True
            run = p.add_run(line[2:].strip())
            run.font.name = 'Calibri'
            run.font.size = Pt(14.5)
            run.font.bold = True
            run.font.color.rgb = RGBColor(31, 78, 121)
            i += 1
            continue
            
        # Heading 2 (## )
        if line.startswith('## '):
            heading_text = line[3:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.keep_with_next = True
            run = p.add_run(heading_text)
            run.font.name = 'Calibri'
            run.font.size = Pt(10.5)
            run.font.bold = True
            run.font.color.rgb = RGBColor(31, 78, 121)
            i += 1
            continue
            
        # Heading 3 (### )
        if line.startswith('### '):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.keep_with_next = True
            run = p.add_run(line[4:].strip())
            run.font.name = 'Calibri'
            run.font.size = Pt(9.5)
            run.font.bold = True
            run.font.color.rgb = RGBColor(46, 117, 182)
            i += 1
            continue
            
        # Status block
        if line.startswith('**Status:**'):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.05
            p.paragraph_format.left_indent = Inches(0.1)
            p_pr = p._p.get_or_add_pPr()
            pBdr = parse_xml(r'''
            <w:pBdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
                <w:left w:val="single" w:sz="18" w:space="8" w:color="1F4E79"/>
            </w:pBdr>
            ''')
            p_pr.append(pBdr)
            
            run_b = p.add_run("Status: ")
            run_b.font.name = 'Calibri'
            run_b.font.size = Pt(8.0)
            run_b.font.bold = True
            run_b.font.color.rgb = RGBColor(31, 78, 121)
            
            run_t = p.add_run(line.replace('**Status:**', '').strip())
            run_t.font.name = 'Calibri'
            run_t.font.size = Pt(8.0)
            run_t.font.italic = True
            run_t.font.color.rgb = RGBColor(70, 70, 70)
            i += 1
            continue
            
        # Bullet list (- or •)
        if line.startswith('- ') or line.startswith('• '):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0.5)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.08
            p.paragraph_format.left_indent = Inches(0.18)
            run_bullet = p.add_run("•  ")
            run_bullet.font.name = 'Calibri'
            run_bullet.font.size = Pt(8.2)
            run_bullet.font.color.rgb = RGBColor(31, 78, 121)
            
            content = line[2:].strip()
            add_formatted_runs(p, content, font_size_pt=8.2)
            i += 1
            continue
            
        # Numbered list (1. 2. 3.)
        num_match = re.match(r'^([0-9]+)\.\s+(.*)$', line)
        if num_match:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0.5)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.08
            p.paragraph_format.left_indent = Inches(0.18)
            
            num_str = num_match.group(1) + ".  "
            run_num = p.add_run(num_str)
            run_num.font.name = 'Calibri'
            run_num.font.size = Pt(8.2)
            run_num.font.bold = True
            run_num.font.color.rgb = RGBColor(31, 78, 121)
            
            content = num_match.group(2).strip()
            add_formatted_runs(p, content, font_size_pt=8.2)
            i += 1
            continue
            
        # Normal body paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0.5)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.10
        add_formatted_runs(p, line, font_size_pt=8.4)
        i += 1
        
    doc.save(docx_path)
    print(f"Generated {docx_path} successfully.")


def create_one_page_document(md_path, docx_path):
    """
    Creates a dedicated, beautiful 1-page executive summary paper on A4.
    Fits all core benchmark results, questions, baseline inventory, and decision gate
    onto exactly ONE sheet of A4 paper.
    """
    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Inches(A4_WIDTH_INCHES)
    sec.page_height = Inches(A4_HEIGHT_INCHES)
    sec.top_margin = Inches(0.35)
    sec.bottom_margin = Inches(0.35)
    sec.left_margin = Inches(0.35)
    sec.right_margin = Inches(0.35)
    
    PRINT_W_1P = int((A4_WIDTH_INCHES - 2 * 0.35) * 1440) # 10897 twips
    
    # Title
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(1)
    run_t = p_title.add_run("A Benchmark of Satellite Road Extraction Models: Repository Evidence & Study Plan")
    run_t.font.name = 'Calibri'
    run_t.font.size = Pt(12.5)
    run_t.font.bold = True
    run_t.font.color.rgb = RGBColor(31, 78, 121)
    
    # Executive Status bar
    p_stat = doc.add_paragraph()
    p_stat.paragraph_format.space_before = Pt(0)
    p_stat.paragraph_format.space_after = Pt(3)
    p_stat.paragraph_format.line_spacing = 1.05
    run_sb = p_stat.add_run("Protocol Status: ")
    run_sb.font.name = 'Calibri'
    run_sb.font.size = Pt(7.5)
    run_sb.font.bold = True
    run_sb.font.color.rgb = RGBColor(31, 78, 121)
    run_st = p_stat.add_run("Working benchmark protocol and study plan. Compares graph-supervised road reconstruction on SpaceNet 3 (1.0 m/px) with zero-shot transfer on DeepGlobe across identical splits, metrics, and fair compute controls.")
    run_st.font.name = 'Calibri'
    run_st.font.size = Pt(7.5)
    run_st.font.italic = True
    run_st.font.color.rgb = RGBColor(70, 70, 70)
    
    # Heading: Benchmark Results at a Glance
    p_h1 = doc.add_paragraph()
    p_h1.paragraph_format.space_before = Pt(2)
    p_h1.paragraph_format.space_after = Pt(1)
    p_h1.paragraph_format.keep_with_next = True
    r = p_h1.add_run("1. Primary Benchmark Results at a Glance")
    r.font.name = 'Calibri'
    r.font.size = Pt(9.5)
    r.font.bold = True
    r.font.color.rgb = RGBColor(31, 78, 121)
    
    # Main results table (compact)
    col_w = [900, 1800, 1500, 720, 720, 760, 720, 1500, 2277] # total = 10897
    rows_data = [
        ['Track', 'Model / run', 'Split / domain', 'TOPO P', 'TOPO R', 'TOPO F1', 'APLS', 'Raster IoU/Dice', 'Status / provenance'],
        ['Graph', 'Official SAM-Road ViT-B 256', 'SpaceNet 3 held-out test', '0.9288', '0.7042', '0.8011', '0.7085', '—', 'Stored local JSON (371 TOPO, 356 APLS)'],
        ['Graph', 'SAM-Road++ / RoadPlus local', 'SpaceNet 3 held-out test', '0.9320', '0.7078', '0.8046', '0.7072', '—', 'Stored local JSON (371 TOPO, 355 APLS)'],
        ['Graph', 'SAM-Road published paper', "SpaceNet protocol", '—', '—', '0.8052', '0.7164', '—', 'Published literature reference in repo docs'],
        ['Graph', 'RNGDet++ / Sat2Graph', 'Paper benchmark', '—', '—', '—', '—', '—', 'Relevant published external comparators'],
        ['Raster', 'SAM 1 curriculum tuning, Exp4', 'Legacy SpaceNet raster', '—', '—', '—', '—', 'IoU 0.1355 / Dice 0.2386', 'Historical leaderboard (noncanonical split)'],
        ['Transfer', 'SAM 1 curriculum tuning, Exp4', 'Legacy DeepGlobe eval', '—', '—', '—', '—', 'IoU 0.4794 / Dice —', 'Historical leaderboard (not zero-shot)'],
        ['Transfer', 'SAM 2 decoder checkpoints', 'DeepGlobe / SpaceNet', '—', '—', '—', '—', '—', 'Checkpoints present; no paper aggregate'],
        ['Transfer', 'SAM-Road CityScale 512', 'Cross-domain transfer', '—', '—', '—', '—', '—', 'Checkpoint available for zero-shot testing']
    ]
    
    tbl = doc.add_table(rows=len(rows_data), cols=len(col_w))
    set_cell_margins_and_borders(tbl, col_w)
    for r_idx, row_vals in enumerate(rows_data):
        is_hdr = (r_idx == 0)
        row_obj = tbl.rows[r_idx]
        for c_idx, val in enumerate(row_vals):
            p = row_obj.cells[c_idx].paragraphs[0]
            p.text = val
            if re.match(r'^[0-9\.\—\-\+]+$', val):
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            elif c_idx == 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        format_row(row_obj, is_header=is_hdr, is_even=(r_idx % 2 == 0 and not is_hdr), col_widths_twips=col_w, font_size_pt=6.8)
        
    p_note = doc.add_paragraph()
    p_note.paragraph_format.space_before = Pt(1)
    p_note.paragraph_format.space_after = Pt(2)
    p_note.paragraph_format.line_spacing = 1.05
    rn = p_note.add_run("Stored delta (RoadPlus − SAM-Road): ")
    rn.font.bold = True
    rn.font.size = Pt(7.2)
    rn2 = p_note.add_run("TOPO F1 +0.00353, APLS −0.00129. Descriptive evidence only; single runs with unequal APLS counts require multi-seed replication.")
    rn2.font.size = Pt(7.2)
    rn2.font.italic = True
    
    # 2-Column Summary Box below
    # Heading: Research Questions & Protocol
    p_h2 = doc.add_paragraph()
    p_h2.paragraph_format.space_before = Pt(2)
    p_h2.paragraph_format.space_after = Pt(1)
    p_h2.paragraph_format.keep_with_next = True
    r = p_h2.add_run("2. Core Research Hypotheses & Controlled 2×2 Factorial Matrix")
    r.font.name = 'Calibri'
    r.font.size = Pt(9.5)
    r.font.bold = True
    r.font.color.rgb = RGBColor(31, 78, 121)
    
    # Factorial Table + Hypothesis in a side-by-side or clean compact table
    col_w_fac = [2700, 3600, 2000, 2597]
    fac_data = [
        ['Node Policy (A)', 'Edge Evidence Representation (B)', 'Model Name', 'Research Focus'],
        ['A0: Baseline sampling', 'B0: Straight / extended-line corridor', 'Baseline (SAM-Road++)', 'Exact official replication anchor'],
        ['A1: On-policy resampling', 'B0: Straight corridor', 'Node-Policy Ablation', 'Removes train/test node mismatch'],
        ['A0: Baseline sampling', 'B1: Orientation-aware Hermite curves', 'Curved Evidence', 'Curvature adaptation on turns/corners'],
        ['A1: On-policy resampling', 'B1: Orientation-aware Hermite curves', 'Combined Model', 'Full interaction of node and edge novelties']
    ]
    tbl_fac = doc.add_table(rows=len(fac_data), cols=len(col_w_fac))
    set_cell_margins_and_borders(tbl_fac, col_w_fac)
    for r_idx, row_vals in enumerate(fac_data):
        is_hdr = (r_idx == 0)
        row_obj = tbl_fac.rows[r_idx]
        for c_idx, val in enumerate(row_vals):
            p = row_obj.cells[c_idx].paragraphs[0]
            p.text = val
        format_row(row_obj, is_header=is_hdr, is_even=(r_idx % 2 == 0 and not is_hdr), col_widths_twips=col_w_fac, font_size_pt=6.8)

    # 3. Protocol Controls & Decision Gate
    p_h3 = doc.add_paragraph()
    p_h3.paragraph_format.space_before = Pt(3)
    p_h3.paragraph_format.space_after = Pt(1)
    p_h3.paragraph_format.keep_with_next = True
    r = p_h3.add_run("3. Fairness Protocol, Error Strata & Decision Gate")
    r.font.name = 'Calibri'
    r.font.size = Pt(9.5)
    r.font.bold = True
    r.font.color.rgb = RGBColor(31, 78, 121)
    
    p_proto = doc.add_paragraph()
    p_proto.paragraph_format.space_before = Pt(0)
    p_proto.paragraph_format.space_after = Pt(1)
    p_proto.paragraph_format.line_spacing = 1.05
    add_formatted_runs(p_proto, "• **Dataset Splits:** SpaceNet 3 canonical 1.0 m/px across Vegas, Paris, Shanghai, Khartoum (2,040 train / 127 val / 382 test). DeepGlobe zero-shot 1.0 m/px (1,226 test tiles). Untouched official TOPO and APLS metrics.", font_size_pt=7.2)

    p_strata = doc.add_paragraph()
    p_strata.paragraph_format.space_before = Pt(0)
    p_strata.paragraph_format.space_after = Pt(1)
    p_strata.paragraph_format.line_spacing = 1.05
    add_formatted_runs(p_strata, "• **Error Stratification:** Disaggregate TOPO and APLS by curvature bins (straight, moderate, sharp turns via polyline turning angles) and junction degree (continuation deg=2 vs intersection deg≥3) to pinpoint failure modes.", font_size_pt=7.2)

    p_gate = doc.add_paragraph()
    p_gate.paragraph_format.space_before = Pt(0)
    p_gate.paragraph_format.space_after = Pt(1)
    p_gate.paragraph_format.line_spacing = 1.05
    add_formatted_runs(p_gate, "• **Decision Gate for Claims:** A novel curved-evidence claim is justified only if multi-seed full evaluations demonstrate statistically repeatable topology/path gains over the exact SAM-Road++ baseline on high-curvature strata without test-set threshold tuning.", font_size_pt=7.2)

    doc.save(docx_path)
    print(f"Generated 1-page paper {docx_path} successfully.")

if __name__ == '__main__':
    create_full_document('BENCHMARKING_PAPER.md', 'BENCHMARKING_PAPER.docx')
    create_one_page_document('BENCHMARKING_PAPER.md', 'BENCHMARKING_PAPER_1PAGE.docx')
