#!/usr/bin/env python3
"""
SpaceNet 3 GeoJSON Road Rasterizer
Converts SpaceNet 3 vector linestring road networks into binary segmentation masks
matching the 1300x1300 Pan-Sharpened RGB GeoTIFFs.
"""

import os
import glob
import json
from PIL import Image, ImageDraw
import numpy as np

def rasterize_chip(tif_path, geojson_path, mask_out_path, road_width_px=10):
    im = Image.open(tif_path)
    # GeoTIFF tags for pixel scale and tiepoint
    scale = im.tag_v2.get(33550)
    tiepoint = im.tag_v2.get(33922)

    if not scale or not tiepoint:
        print(f"Warning: Missing geo tags in {tif_path}")
        return False

    dx, dy = scale[0], scale[1]
    x0, y0 = tiepoint[3], tiepoint[4]
    w, h = im.size

    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)

    def lonlat_to_pixel(lon, lat):
        px = (lon - x0) / dx
        py = (y0 - lat) / dy
        return (px, py)

    if os.path.exists(geojson_path) and os.path.getsize(geojson_path) > 0:
        try:
            with open(geojson_path) as f:
                data = json.load(f)
            for feature in data.get("features", []):
                geom = feature.get("geometry")
                if not geom:
                    continue
                coords = geom.get("coordinates", [])
                geom_type = geom.get("type")
                lines = [coords] if geom_type == "LineString" else coords
                for line in lines:
                    pts = [lonlat_to_pixel(p[0], p[1]) for p in line]
                    if len(pts) >= 2:
                        draw.line(pts, fill=255, width=road_width_px)
        except Exception as e:
            print(f"Notice: Could not parse {geojson_path}: {e}")

    os.makedirs(os.path.dirname(mask_out_path), exist_ok=True)
    mask.save(mask_out_path)
    return True

def process_all_spacenet(data_root):
    aoi_dirs = glob.glob(os.path.join(data_root, "SpaceNet_Roads_Sample", "AOI_*_Roads_Sample"))
    total_processed = 0

    for aoi in sorted(aoi_dirs):
        aoi_name = os.path.basename(aoi)
        rgb_dir = os.path.join(aoi, "RGB-PanSharpen")
        geojson_dir = os.path.join(aoi, "geojson", "spacenetroads")
        mask_dir = os.path.join(aoi, "masks")

        if not os.path.exists(rgb_dir):
            continue

        os.makedirs(mask_dir, exist_ok=True)
        tif_files = glob.glob(os.path.join(rgb_dir, "*.tif"))
        print(f"[{aoi_name}] Found {len(tif_files)} RGB GeoTIFFs...")

        for tif_path in sorted(tif_files):
            fname = os.path.basename(tif_path)
            # Find matching geojson:
            # tif: RGB-PanSharpen_AOI_2_Vegas_img230.tif -> geojson: spacenetroads_AOI_2_Vegas_img230.geojson
            chip_id = fname.replace("RGB-PanSharpen_", "").replace(".tif", "")
            geojson_name = f"spacenetroads_{chip_id}.geojson"
            geojson_path = os.path.join(geojson_dir, geojson_name)
            mask_out_path = os.path.join(mask_dir, f"{chip_id}_mask.png")

            success = rasterize_chip(tif_path, geojson_path, mask_out_path)
            if success:
                total_processed += 1

    print(f"\nDone! Successfully rasterized {total_processed} SpaceNet road masks.")

if __name__ == "__main__":
    project_data = "/home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/data"
    process_all_spacenet(project_data)
