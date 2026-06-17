"""STEP 2 (Diagram 3): batch HED soft-edge map generation.

Reads every image in --in_dir, filters by background/size rules, writes a
512x512 grayscale edge PNG to --out_dir, and (with --augment) optionally
applies thickness jitter / stroke dropout to make edges look more like rough
human sketches.

    python scripts/gen_edges.py --in_dir data/raw --out_dir data/edges \
        --min_size 512 --scribble
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.utils import hed_edge  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def is_neutral_bg(img: Image.Image, thresh: float = 0.6) -> bool:
    """Heuristic: keep images whose border pixels are mostly white/neutral
    (Diagram 3 filter rule: white/neutral bg only)."""
    arr = np.asarray(img.convert("RGB"))
    h, w, _ = arr.shape
    border = np.concatenate([
        arr[:8, :, :].reshape(-1, 3), arr[-8:, :, :].reshape(-1, 3),
        arr[:, :8, :].reshape(-1, 3), arr[:, -8:, :].reshape(-1, 3)])
    brightness = border.mean(axis=1)
    low_sat = border.max(axis=1) - border.min(axis=1) < 30
    neutral = (brightness > 180) & low_sat
    return neutral.mean() >= thresh


def augment_edges(edge: Image.Image, p_dropout: float = 0.05) -> Image.Image:
    arr = np.asarray(edge.convert("L"))
    k = np.random.choice([1, 2, 3])              # thickness jitter
    if k > 1:
        arr = cv2.dilate(arr, np.ones((k, k), np.uint8))
    if p_dropout > 0:                            # stroke dropout
        mask = np.random.rand(*arr.shape) < p_dropout
        arr[mask] = 0
    return Image.fromarray(arr).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="data/raw")
    ap.add_argument("--out_dir", default="data/edges")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--min_size", type=int, default=512)
    ap.add_argument("--scribble", action="store_true", help="coarser, sketch-like edges")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--no_bg_filter", action="store_true")
    ap.add_argument("--device", default="cpu", help="cpu|cuda")
    args = ap.parse_args()

    in_dir, out_dir = Path(args.in_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [p for p in in_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]
    print(f"Found {len(files)} candidate images in {in_dir}")

    kept = 0
    for p in tqdm(files):
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            continue
        if min(img.size) < args.min_size:
            continue
        if not args.no_bg_filter and not is_neutral_bg(img):
            continue
        try:
            edge = hed_edge(img, size=args.size, device=args.device, scribble=args.scribble)
        except Exception as e:  # noqa: BLE001
            print(f"  skip {p.name}: {e}")
            continue
        if args.augment:
            edge = augment_edges(edge)
        edge.save(out_dir / f"{p.stem}.png")
        kept += 1

    print(f"Wrote {kept} edge maps to {out_dir}")


if __name__ == "__main__":
    main()
