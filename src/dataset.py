"""FurnitureDataset — loads (image, edge_map, caption) triplets and applies
transforms (Diagram 3, STEP 5 / Diagram 5).

Two backends:
  * `metadata.jsonl` in `data_root` with rows
        {"image": "images/chair_001.png",
         "conditioning": "edges/chair_001.png",
         "text": "oak dining chair, studio, white bg"}
  * or a HuggingFace `datasets` dir/hub id (set data_root to the hub id).

Output per item (collated into a batch by the default collator):
  pixel_values      : float32 [3,H,W] in [-1,1]   (target image -> VAE)
  conditioning_pixel_values : float32 [3,H,W] in [0,1] (edge map -> ControlNet)
  input_ids         : int64 [77]                  (tokenized caption)
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class FurnitureDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        tokenizer,
        resolution: int = 512,
        center_crop: bool = False,
        random_flip: bool = True,
        proportion_empty_prompts: float = 0.0,
        image_column: str = "image",
        conditioning_column: str = "conditioning",
        caption_column: str = "text",
    ):
        self.root = Path(data_root)
        self.tokenizer = tokenizer
        self.resolution = resolution
        self.proportion_empty_prompts = proportion_empty_prompts
        self.image_column = image_column
        self.conditioning_column = conditioning_column
        self.caption_column = caption_column

        self.records = self._load_records()
        if not self.records:
            raise RuntimeError(
                f"No records found under {self.root}. Expected metadata.jsonl "
                f"or a HF dataset. Run scripts/gen_edges.py + gen_captions.py first."
            )

        # Target image: resize -> (crop) -> flip -> [-1,1]
        crop = transforms.CenterCrop(resolution) if center_crop \
            else transforms.RandomCrop(resolution)
        self.image_tf = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            crop,
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),   # -> [-1, 1]
        ])
        # Conditioning (edge) map stays in [0,1]; ControlNet expects unnormalized.
        # IMPORTANT: must share the same crop/flip as the target image — handled
        # manually in __getitem__ so the spatial transforms stay aligned.
        self.cond_tf = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ])
        self.random_flip = random_flip
        self.center_crop = center_crop

    # ------------------------------------------------------------------ #
    def _load_records(self) -> list[dict]:
        meta = self.root / "metadata.jsonl"
        if meta.exists():
            rows = []
            with open(meta, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
            return rows
        # Fallback: HF datasets (local saved dir or hub id)
        try:
            from datasets import load_dataset

            ds = load_dataset(str(self.root), split="train")
            return [dict(r) for r in ds]
        except Exception:
            return []

    def __len__(self) -> int:
        return len(self.records)

    # ------------------------------------------------------------------ #
    def _open(self, rel_or_abs: str) -> Image.Image:
        p = Path(rel_or_abs)
        if not p.is_absolute():
            p = self.root / rel_or_abs
        return Image.open(p).convert("RGB")

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        image = self._open(rec[self.image_column])
        cond = self._open(rec[self.conditioning_column])

        # Resize both to the working resolution first.
        image = transforms.functional.resize(image, self.resolution)
        cond = transforms.functional.resize(cond, self.resolution)

        # Shared random crop coords so image & edge stay pixel-aligned.
        if self.center_crop:
            i = (image.height - self.resolution) // 2
            j = (image.width - self.resolution) // 2
        else:
            i = random.randint(0, max(0, image.height - self.resolution))
            j = random.randint(0, max(0, image.width - self.resolution))
        image = transforms.functional.crop(image, i, j, self.resolution, self.resolution)
        cond = transforms.functional.crop(cond, i, j, self.resolution, self.resolution)

        # Shared horizontal flip.
        if self.random_flip and random.random() < 0.5:
            image = transforms.functional.hflip(image)
            cond = transforms.functional.hflip(cond)

        pixel_values = transforms.functional.to_tensor(image)
        pixel_values = transforms.functional.normalize(pixel_values, [0.5], [0.5])
        conditioning_pixel_values = transforms.functional.to_tensor(cond)

        # Caption (CFG dropout: randomly blank some prompts).
        caption = rec.get(self.caption_column, "") or ""
        if random.random() < self.proportion_empty_prompts:
            caption = ""
        input_ids = self.tokenizer(
            caption,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids[0]

        return {
            "pixel_values": pixel_values,
            "conditioning_pixel_values": conditioning_pixel_values,
            "input_ids": input_ids,
        }


def collate_fn(examples: list[dict]) -> dict:
    pixel_values = torch.stack([e["pixel_values"] for e in examples]).contiguous().float()
    cond = torch.stack([e["conditioning_pixel_values"] for e in examples]).contiguous().float()
    input_ids = torch.stack([e["input_ids"] for e in examples])
    return {
        "pixel_values": pixel_values,
        "conditioning_pixel_values": cond,
        "input_ids": input_ids,
    }
