#!/usr/bin/env python3
"""
SpaceNet 3 Road Dataset Downloader & Extractor
Downloads SpaceNet 3 road network data from AWS S3 public endpoints using multi-threaded HTTP chunking.
"""

import os
import sys
import argparse
import urllib.request
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

DATASETS = {
    "sample": {
        "filename": "SN3_roads_sample.tar.gz",
        "url": "https://spacenet-dataset.s3.amazonaws.com/spacenet/SN3_roads/tarballs/SN3_roads_sample.tar.gz",
        "size_mb": 728.8,
        "description": "SpaceNet 3 Sample (AOI 5 Khartoum sample with images & geojson roads)"
    },
    "paris": {
        "filename": "SN3_roads_train_AOI_3_Paris.tar.gz",
        "url": "https://spacenet-dataset.s3.amazonaws.com/spacenet/SN3_roads/tarballs/SN3_roads_train_AOI_3_Paris.tar.gz",
        "size_mb": 5651.8,
        "description": "SpaceNet 3 Paris Full Training Set (~5.5 GB)"
    },
    "khartoum": {
        "filename": "SN3_roads_train_AOI_5_Khartoum.tar.gz",
        "url": "https://spacenet-dataset.s3.amazonaws.com/spacenet/SN3_roads/tarballs/SN3_roads_train_AOI_5_Khartoum.tar.gz",
        "size_mb": 5020.4,
        "description": "SpaceNet 3 Khartoum Full Training Set (~4.9 GB)"
    },
    "vegas": {
        "filename": "SN3_roads_train_AOI_2_Vegas.tar.gz",
        "url": "https://spacenet-dataset.s3.amazonaws.com/spacenet/SN3_roads/tarballs/SN3_roads_train_AOI_2_Vegas.tar.gz",
        "size_mb": 24887.1,
        "description": "SpaceNet 3 Vegas Full Training Set (~24.3 GB)"
    },
    "shanghai": {
        "filename": "SN3_roads_train_AOI_4_Shanghai.tar.gz",
        "url": "https://spacenet-dataset.s3.amazonaws.com/spacenet/SN3_roads/tarballs/SN3_roads_train_AOI_4_Shanghai.tar.gz",
        "size_mb": 24603.5,
        "description": "SpaceNet 3 Shanghai Full Training Set (~24.0 GB)"
    }
}

def get_content_length(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req) as resp:
        return int(resp.headers.get("Content-Length", 0))

def download_chunk(url, start, end, out_path):
    headers = {"Range": f"bytes={start}-{end}"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as resp:
        data = resp.read()
    with open(out_path, "r+b") as f:
        f.seek(start)
        f.write(data)
    return len(data)

def download_file_multithreaded(url, out_path, num_workers=16, chunk_size_mb=8):
    total_size = get_content_length(url)
    if total_size == 0:
        raise ValueError(f"Could not determine file size for {url}")

    total_mb = total_size / (1024 * 1024)
    print(f"File size: {total_mb:.2f} MB ({total_size} bytes)")

    # Pre-allocate file
    if not os.path.exists(out_path) or os.path.getsize(out_path) != total_size:
        print(f"Allocating local file at {out_path}...")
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
            executor.submit(download_chunk, url, c[0], c[1], out_path): c for c in chunks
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

def extract_archive(tar_path, extract_dir):
    print(f"Extracting {tar_path} to {extract_dir}...")
    t0 = time.time()
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=extract_dir)
    print(f"Extraction complete in {time.time() - t0:.2f}s!")

def main():
    parser = argparse.ArgumentParser(description="Download SpaceNet 3 dataset")
    parser.add_argument("--dataset", choices=list(DATASETS.keys()), default="sample",
                        help="Dataset variant to download (default: sample)")
    parser.add_argument("--dest", default="/home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project/data",
                        help="Destination directory")
    parser.add_argument("--extract", action="store_true", help="Extract archive after download")
    parser.add_argument("--workers", type=int, default=16, help="Number of download threads")
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    info = DATASETS[args.dataset]
    tar_path = os.path.join(args.dest, info["filename"])

    print("=" * 60)
    print(f"Target: {info['description']}")
    print(f"Destination: {tar_path}")
    print("=" * 60)

    download_file_multithreaded(info["url"], tar_path, num_workers=args.workers)

    if args.extract:
        extract_archive(tar_path, args.dest)

if __name__ == "__main__":
    main()

