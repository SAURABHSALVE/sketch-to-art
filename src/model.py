"""Model assembly (Diagram 2 + 5): load frozen SD 1.5 components and a trainable
ControlNet, freeze everything except the ControlNet branch.

The two-stream design (Diagram 2): the SD UNet weights are LOCKED; only the
ControlNet copy of the encoder + its zero-convolutions are updated. We return
the individual modules so the training loop can wire the forward pass exactly
as drawn (text -> CLIP, image -> VAE, edge -> ControlNet residuals -> UNet).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDPMScheduler,
    UNet2DConditionModel,
)
from transformers import CLIPTextModel, CLIPTokenizer


@dataclass
class SDControlNetModules:
    tokenizer: CLIPTokenizer
    text_encoder: CLIPTextModel
    vae: AutoencoderKL
    unet: UNet2DConditionModel
    controlnet: ControlNetModel
    noise_scheduler: DDPMScheduler


def load_models(
    base_model: str,
    controlnet_init: str | None = None,
    revision: str | None = None,
) -> SDControlNetModules:
    """Load SD 1.5 sub-models + ControlNet.

    controlnet_init:
        * a repo/path  -> warm-start the control branch from an existing
          scribble/HED ControlNet (recommended, far faster to converge).
        * None         -> initialise the ControlNet from the SD UNet encoder
          (ControlNetModel.from_unet), training the control branch fresh.
    """
    tokenizer = CLIPTokenizer.from_pretrained(
        base_model, subfolder="tokenizer", revision=revision
    )
    text_encoder = CLIPTextModel.from_pretrained(
        base_model, subfolder="text_encoder", revision=revision
    )
    vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae", revision=revision)
    unet = UNet2DConditionModel.from_pretrained(
        base_model, subfolder="unet", revision=revision
    )
    noise_scheduler = DDPMScheduler.from_pretrained(base_model, subfolder="scheduler")

    if controlnet_init:
        controlnet = ControlNetModel.from_pretrained(controlnet_init)
    else:
        controlnet = ControlNetModel.from_unet(unet)

    # --- Freeze the frozen stream (Diagram 2: weights locked) ---
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    # ControlNet is the ONLY trainable module.
    controlnet.train()
    controlnet.requires_grad_(True)

    return SDControlNetModules(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        vae=vae,
        unet=unet,
        controlnet=controlnet,
        noise_scheduler=noise_scheduler,
    )


def count_trainable_params(controlnet: ControlNetModel) -> int:
    return sum(p.numel() for p in controlnet.parameters() if p.requires_grad)
