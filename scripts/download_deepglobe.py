#!/usr/bin/env python3
"""
DeepGlobe Road Extraction Dataset Downloader & Extractor
Downloads the full 6,226 tile DeepGlobe Road dataset (1024x1024 RGB tiles + binary masks)
using multi-threaded chunked downloads.
"""

import os
import sys
import argparse
import urllib.request
import zipfile
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

HF_URL = "https://huggingface.co/datasets/k4nnguyen/deepglobe-roads/resolve/main/datasetdg.zip"

def resolve_url_and_size(url):
    print(f"Resolving CDN endpoint for {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        final_url = resp.geturl()
        content_length = int(resp.headers.get("Content-Length", 0))
    print(f"Resolved endpoint: {final_url[:60]}...")
    print(f"Total size: {content_length / (1024*1024):.2f} MB ({content_length} bytes)")
    return final_url, content_length

def download_chunk(url, start, end, out_path):
    headers = {"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"}
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            with open(out_path, "r+b") as f:
                f.seek(start)
                f.write(data)
            return len(data)
        except Exception as e:
            if attempt == 2:
                raise e
            time.sleep(1)

def download_multithreaded(url, out_path, num_workers=16, chunk_size_mb=16):
    final_url, total_size = resolve_url_and_size(url)
    total_mb = total_size / (1024 * 1024)

    if not os.path.exists(out_path) or os.path.getsize(out_path) != total_size:
        print(f"Pre-allocating target file: {out_path}...")
        with open(out_path, "wb") as f:
            f.truncate(total_size)

    chunk_size = chunk_size_mb * 1024 * 1024
    chunks = []
    start = 0
    while start < total_size:
        end = min(start + chunk_size - 1, total_size - 1)
        chunks.append((start, end))
        start = end + 1

    total_chunks = len(chunks)
    print(f"Downloading in {total_chunks} chunks ({chunk_size_mb} MB each) using {num_workers} threads...")

    completed_bytes = 0
    t0 = time.time()
    last_print = t0

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        future_to_chunk = {
            executor.submit(download_chunk, final_url, c[0], c[1], out_path): c for c in chunks
        }
        for future in as_completed(future_to_chunk):
            bytes_downloaded = future.result()
            completed_bytes += bytes_downloaded
            now = time.time()
            if now - last_print >= 2.0 or completed_bytes == total_size:
                elapsed = now - t0
                speed = (completed_bytes / (1024 * 1024)) / elapsed if elapsed > 0 else 0
                pct = (completed_bytes / total_size) * 100
                print(f"Progress: {completed_bytes / (1024*1024):.1f}/{total_mb:.1f} MB ({pct:.1f}%) - Speed: {speed:.2f} MB/s", end="\r", flush=True)
                last_print = now

    print(f"\nDownload finished in {time.time() - t0:.2f}s!")

def extract_zip(zip_path, extract_dir):
    print(f"Extracting {zip_path} to {extract_dir}...")
    os.makedirs(extract_dir, exist_ok=True)
    t0 = time.time()
    # Use system unzip for fast extraction
    res = subprocess.run(["unzip", "-q", "-o", zip_path, "-d", extract_dir])
    if res.returncode != 0:
        print("unzip failed, falling back to python zipfile...")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(extract_dir)
    print(f"Extraction complete in {time.time() - t0:.2f}s!")

def main():
    parser = argparse.ArgumentParser(description="Download DeepGlobe Road Extraction dataset")
    parser.add_argument("--dest", default="/home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/data",
                        help="Destination directory")
    parser.add_argument("--extract", action="store_true", help="Extract archive after download")
    parser.add_argument("--workers", type=int, default=16, help="Number of download threads")
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    zip_path = os.path.join(args.dest, "deepglobe_roads.zip")

    print("=" * 60)
    print("DeepGlobe Road Extraction Dataset Downloader")
    print(f"Destination: {zip_path}")
    print("=" * 60)

    download_multithreaded(HF_URL, zip_path, num_workers=args.workers)

    if args.extract:
        target_extract = os.path.join(args.dest, "deepglobe_roads")
        extract_zip(zip_path, target_extract)

if __name__ == "__main__":
    main()

