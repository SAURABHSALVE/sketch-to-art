"""Inference engine (Diagram 6): StableDiffusionControlNetPipeline wrapper that
turns a sketch + prompt into a product render.

Reusable from both the CLI and the FastAPI app. Loads once, generates many.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache

import torch
from diffusers import (
    ControlNetModel,
    DPMSolverMultistepScheduler,
    StableDiffusionControlNetPipeline,
    UniPCMultistepScheduler,
)
from PIL import Image

from .utils import hed_edge, resize_square


def _pick_device(device: str | None) -> str:
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class GenParams:
    prompt: str
    negative_prompt: str = "blurry, deformed, low quality, watermark, text"
    num_inference_steps: int = 30      # Diagram 6: 20–50
    guidance_scale: float = 7.5        # Diagram 6
    controlnet_conditioning_scale: float = 1.0  # Diagram 6: cond_scale 0.8–1.0
    seed: int | None = None
    num_images: int = 1                # Diagram 6: multi-variant


class SketchToProduct:
    def __init__(
        self,
        base_model: str = "runwayml/stable-diffusion-v1-5",
        controlnet_path: str = "checkpoints/controlnet-final",
        device: str | None = None,
        dtype: torch.dtype | None = None,
        scheduler: str = "dpm",        # "dpm" (DPM++) | "unipc"
    ):
        self.device = _pick_device(device)
        self.dtype = dtype or (torch.float16 if self.device != "cpu" else torch.float32)

        controlnet = ControlNetModel.from_pretrained(controlnet_path, torch_dtype=self.dtype)
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            base_model, controlnet=controlnet, torch_dtype=self.dtype, safety_checker=None)
        if scheduler == "unipc":
            pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        else:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config, use_karras_sigmas=True, algorithm_type="dpmsolver++")
        pipe.set_progress_bar_config(disable=True)

        # Memory savers — important on the 8 GB RTX 5050.
        if self.device == "cuda":
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
            pipe.enable_vae_slicing()
            pipe.enable_attention_slicing()
        self.pipe = pipe.to(self.device)

    # ------------------------------------------------------------------ #
    def preprocess(self, sketch: Image.Image, run_hed: bool, scribble: bool = False) -> Image.Image:
        """If the user uploads a *photo*, run HED to get an edge map. If they
        upload an actual line sketch, just resize it (run_hed=False)."""
        if run_hed:
            return hed_edge(sketch, device=self.device if self.device != "mps" else "cpu",
                            scribble=scribble)
        return resize_square(sketch)

    def generate(
        self,
        sketch: Image.Image,
        params: GenParams,
        run_hed: bool = False,
        scribble: bool = False,
    ) -> list[Image.Image]:
        control = self.preprocess(sketch, run_hed=run_hed, scribble=scribble)
        generator = None
        if params.seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(params.seed)
        out = self.pipe(
            prompt=[params.prompt] * params.num_images,
            negative_prompt=[params.negative_prompt] * params.num_images,
            image=control,
            num_inference_steps=params.num_inference_steps,
            guidance_scale=params.guidance_scale,
            controlnet_conditioning_scale=params.controlnet_conditioning_scale,
            generator=generator,
        )
        return out.images


@lru_cache(maxsize=1)
def get_engine(controlnet_path: str = "checkpoints/controlnet-final",
               base_model: str = "runwayml/stable-diffusion-v1-5") -> SketchToProduct:
    """Cached singleton so the FastAPI worker loads the model once."""
    return SketchToProduct(base_model=base_model, controlnet_path=controlnet_path)


# --------------------------------------------------------------------------- #
def _cli() -> None:
    p = argparse.ArgumentParser(description="Sketch -> product render")
    p.add_argument("--sketch", required=True, help="path to sketch/photo")
    p.add_argument("--prompt", required=True)
    p.add_argument("--out", default="samples/out.png")
    p.add_argument("--controlnet", default="checkpoints/controlnet-final")
    p.add_argument("--base_model", default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--cond_scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--hed", action="store_true", help="run HED edge detection on input")
    p.add_argument("--scribble", action="store_true")
    args = p.parse_args()

    engine = SketchToProduct(base_model=args.base_model, controlnet_path=args.controlnet)
    imgs = engine.generate(
        Image.open(args.sketch),
        GenParams(prompt=args.prompt, num_inference_steps=args.steps,
                  guidance_scale=args.guidance, controlnet_conditioning_scale=args.cond_scale,
                  seed=args.seed, num_images=args.n),
        run_hed=args.hed, scribble=args.scribble)
    from pathlib import Path
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for i, im in enumerate(imgs):
        path = args.out if len(imgs) == 1 else args.out.replace(".png", f"_{i}.png")
        im.save(path)
        print("saved", path)


if __name__ == "__main__":
    _cli()
