"""STEP 3 (Diagram 3): auto-generate captions with BLIP-2 and assemble the
final metadata.jsonl that pairs each image with its edge map + caption.

    python scripts/gen_captions.py \
        --img_dir data/raw --edge_dir data/edges \
        --out data/metadata.jsonl --enrich

Output rows (Diagram 3 STEP 4):
    {"image": "raw/chair_001.png",
     "conditioning": "edges/chair_001.png",
     "text": "oak dining chair, studio, white background, product photo"}

Only images that have a matching edge map are written, so the dataset is
guaranteed to be complete triplets.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Template enrichment tags (Diagram 3 STEP 3: + material / lighting / style).
STYLE_TAGS = ["studio lighting", "soft shadows", "white background",
              "neutral background", "product photo", "photorealistic render",
              "high detail", "catalog photo"]


def load_blip2(device: str, eight_bit: bool):
    from transformers import Blip2ForConditionalGeneration, Blip2Processor

    name = "Salesforce/blip2-opt-2.7b"
    processor = Blip2Processor.from_pretrained(name)
    kwargs = {}
    if eight_bit and device == "cuda":
        kwargs.update(load_in_8bit=True, device_map="auto")
    else:
        kwargs.update(torch_dtype=torch.float16 if device == "cuda" else torch.float32)
    model = Blip2ForConditionalGeneration.from_pretrained(name, **kwargs)
    if not (eight_bit and device == "cuda"):
        model = model.to(device)
    model.eval()
    return processor, model


@torch.no_grad()
def caption_image(processor, model, img: Image.Image, device: str) -> str:
    prompt = "a photo of"  # nudge BLIP-2 toward a descriptive product caption
    inputs = processor(img, text=prompt, return_tensors="pt").to(
        device, torch.float16 if device == "cuda" else torch.float32)
    out = model.generate(**inputs, max_new_tokens=40, num_beams=3)
    text = processor.batch_decode(out, skip_special_tokens=True)[0].strip()
    return text


def enrich(caption: str, k: int = 2) -> str:
    tags = random.sample(STYLE_TAGS, k=min(k, len(STYLE_TAGS)))
    return f"{caption}, {', '.join(tags)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_dir", default="data/raw")
    ap.add_argument("--edge_dir", default="data/edges")
    ap.add_argument("--out", default="data/metadata.jsonl")
    ap.add_argument("--data_root", default="data",
                    help="paths in metadata are written relative to this")
    ap.add_argument("--enrich", action="store_true", help="append style/material tags")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--eight_bit", action="store_true", help="8-bit BLIP-2 (saves VRAM)")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    img_dir, edge_dir = Path(args.img_dir), Path(args.edge_dir)
    root = Path(args.data_root)
    imgs = [p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]
    if args.limit:
        imgs = imgs[: args.limit]

    print(f"Loading BLIP-2 on {args.device} (8bit={args.eight_bit}) ...")
    processor, model = load_blip2(args.device, args.eight_bit)

    rows, missing = [], 0
    for p in tqdm(imgs):
        edge = edge_dir / f"{p.stem}.png"
        if not edge.exists():
            missing += 1
            continue
        try:
            cap = caption_image(processor, model, Image.open(p).convert("RGB"), args.device)
        except Exception as e:  # noqa: BLE001
            print(f"  caption fail {p.name}: {e}")
            continue
        if args.enrich:
            cap = enrich(cap)
        rows.append({
            "image": str(p.relative_to(root)).replace("\\", "/"),
            "conditioning": str(edge.relative_to(root)).replace("\\", "/"),
            "text": cap,
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} rows -> {out} ({missing} images had no edge map)")


if __name__ == "__main__":
    main()
