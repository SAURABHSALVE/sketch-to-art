"""Shared utilities: config loading, seeding, image <-> base64, and the HED
edge detector used both for dataset construction and for API preprocessing.

Keeping the edge logic in one place guarantees the *same* conditioning is used
at train time (gen_edges.py) and inference time (api/app.py) — a mismatch here
is the most common cause of "works in training, garbage at serving".
"""
from __future__ import annotations

import base64
import io
import os
import random
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import yaml
from PIL import Image

# controlnet_aux is heavy (pulls torch models); import lazily inside the detector.

RESOLUTION_DEFAULT = 512


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    """Thin attribute-access wrapper over the YAML dict so code reads
    `cfg.learning_rate` instead of `cfg["learning_rate"]`."""
    _data: dict = field(default_factory=dict)

    def __getattr__(self, item: str) -> Any:
        try:
            return self._data[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def get(self, item: str, default: Any = None) -> Any:
        return self._data.get(item, default)

    def to_dict(self) -> dict:
        return dict(self._data)


def load_config(path: str, overrides: dict | None = None) -> Config:
    """Load YAML config and apply CLI/programmatic overrides (None values
    are ignored so argparse defaults don't clobber the file)."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                data[k] = v
    return Config(data)


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------- #
# Image <-> base64 (API transport, Diagram 6)
# --------------------------------------------------------------------------- #
def b64_to_pil(data: str) -> Image.Image:
    """Decode a base64 PNG/JPEG (with or without a data-URI prefix) to RGB."""
    if "," in data and data.strip().startswith("data:"):
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def pil_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def resize_square(img: Image.Image, size: int = RESOLUTION_DEFAULT) -> Image.Image:
    """Resize the long side and center-pad/crop to a square `size`x`size`.
    ControlNet wants a fixed square input; we letterbox to avoid distortion."""
    img = img.convert("RGB")
    img.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    off = ((size - img.width) // 2, (size - img.height) // 2)
    canvas.paste(img, off)
    return canvas


# --------------------------------------------------------------------------- #
# HED edge detector (Diagram 1/3: controlnet_aux HEDdetector -> soft edge map)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _get_hed_detector(device: str = "cpu"):
    from controlnet_aux import HEDdetector

    det = HEDdetector.from_pretrained("lllyasviel/Annotators")
    # controlnet_aux models expose .to() on their underlying nn.Module
    try:
        det.netNetwork = det.netNetwork.to(device)  # type: ignore[attr-defined]
    except Exception:
        pass
    return det


def hed_edge(
    img: Image.Image,
    size: int = RESOLUTION_DEFAULT,
    device: str = "cpu",
    scribble: bool = False,
) -> Image.Image:
    """Run HED soft-edge detection and return a 512x512 grayscale-as-RGB map.

    scribble=True coarsens the edges to a thicker scribble (closer to a human
    hand sketch) — useful when your end users draw rough sketches rather than
    clean line art.
    """
    img = resize_square(img, size)
    det = _get_hed_detector(device)
    edge = det(img, scribble=scribble, image_resolution=size)
    return edge.convert("RGB").resize((size, size), Image.LANCZOS)
