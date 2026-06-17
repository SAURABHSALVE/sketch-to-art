"""STEP 1 (Diagram 3): collect furniture product photos into data/raw.

This is a thin, polite downloader. It does NOT bypass any site's terms — point
it at sources you are allowed to use:
  * a CSV/TXT file of image URLs (one per line)   --urls urls.txt
  * an existing HuggingFace image dataset           --hf_dataset <id>
  * a local folder you already have                 --copy_from <dir>

For real volume, prefer open/licensed sources: IKEA Open Data, public product
catalogs you have rights to, or HF datasets with permissive licenses.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import requests
from PIL import Image
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
HEADERS = {"User-Agent": "furniture-controlnet-dataset/0.1 (research)"}


def _save(img_bytes: bytes, out_dir: Path, min_size: int) -> bool:
    import io
    try:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        return False
    if min(img.size) < min_size:
        return False
    name = hashlib.md5(img_bytes).hexdigest()[:16]
    img.save(out_dir / f"{name}.png")
    return True


def from_urls(urls_file: Path, out_dir: Path, min_size: int, limit: int | None) -> int:
    urls = [u.strip() for u in urls_file.read_text(encoding="utf-8").splitlines() if u.strip()]
    if limit:
        urls = urls[:limit]
    n = 0
    for u in tqdm(urls, desc="download"):
        try:
            r = requests.get(u, headers=HEADERS, timeout=20)
            r.raise_for_status()
            if _save(r.content, out_dir, min_size):
                n += 1
        except Exception:
            continue
    return n


def from_hf(dataset_id: str, out_dir: Path, min_size: int, limit: int | None,
            image_key: str) -> int:
    from datasets import load_dataset

    ds = load_dataset(dataset_id, split="train", streaming=True)
    n = 0
    for i, row in enumerate(tqdm(ds, desc="hf")):
        if limit and n >= limit:
            break
        img = row.get(image_key)
        if img is None:
            continue
        try:
            img = img.convert("RGB")
            if min(img.size) < min_size:
                continue
            img.save(out_dir / f"hf_{i:07d}.png")
            n += 1
        except Exception:
            continue
    return n


def from_folder(src: Path, out_dir: Path, min_size: int, limit: int | None) -> int:
    files = [p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS]
    if limit:
        files = files[:limit]
    n = 0
    for p in tqdm(files, desc="copy"):
        try:
            img = Image.open(p).convert("RGB")
            if min(img.size) < min_size:
                continue
            img.save(out_dir / f"{p.stem}.png")
            n += 1
        except Exception:
            continue
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/raw")
    ap.add_argument("--urls", help="text file of image URLs")
    ap.add_argument("--hf_dataset", help="HuggingFace image dataset id")
    ap.add_argument("--hf_image_key", default="image")
    ap.add_argument("--copy_from", help="local folder of images")
    ap.add_argument("--min_size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    if args.urls:
        total += from_urls(Path(args.urls), out_dir, args.min_size, args.limit)
    if args.hf_dataset:
        total += from_hf(args.hf_dataset, out_dir, args.min_size, args.limit, args.hf_image_key)
    if args.copy_from:
        total += from_folder(Path(args.copy_from), out_dir, args.min_size, args.limit)
    if not (args.urls or args.hf_dataset or args.copy_from):
        print("Nothing to do. Pass --urls / --hf_dataset / --copy_from.")
        return
    print(f"Collected {total} images -> {out_dir}")


if __name__ == "__main__":
    main()
