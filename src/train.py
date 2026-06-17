"""Training loop — ControlNet fine-tune on furniture sketches (Diagram 4).

Forward pass (exactly as drawn):
  image -> VAE.encode -> latent (z0)               [* 0.18215 scaling]
  noise ~ N(0,I), t ~ U[0,T]  -> z_t = q(z_t | z0)
  caption -> CLIP.encode -> text_embeds            [10% empty-prompt CFG dropout]
  controlnet(z_t, t, text, edge_map) -> down/mid residuals
  unet(z_t, t, text, + residuals) -> noise_pred
  loss = MSE(noise_pred, noise)                    [Min-SNR weighting]
  backward -> grad clip(1.0) -> AdamW step -> cosine LR -> EMA update

Usage (Kaggle / local / RunPod):
  accelerate launch -m src.train --config train_config.yaml
  python -m src.train --config train_config.yaml          # single GPU
Any config key can be overridden: --max_train_steps 30000 --train_batch_size 2
"""
from __future__ import annotations

import argparse
import logging
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel, compute_snr
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .dataset import FurnitureDataset, collate_fn
from .model import count_trainable_params, load_models
from .utils import load_config

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
def parse_args() -> tuple[str, dict]:
    p = argparse.ArgumentParser(description="ControlNet fine-tune (SD 1.5)")
    p.add_argument("--config", default="train_config.yaml")
    # Common overrides (None => keep YAML value)
    for key, typ in [
        ("base_model", str), ("controlnet_init", str), ("data_root", str),
        ("output_dir", str), ("resolution", int), ("learning_rate", float),
        ("train_batch_size", int), ("gradient_accumulation_steps", int),
        ("max_train_steps", int), ("checkpointing_steps", int),
        ("validation_steps", int), ("mixed_precision", str),
        ("resume_from_checkpoint", str), ("seed", int), ("report_to", str),
        ("snr_gamma", float),
    ]:
        p.add_argument(f"--{key}", type=typ, default=None)
    args = p.parse_args()
    overrides = {k: v for k, v in vars(args).items() if k != "config"}
    return args.config, overrides


# --------------------------------------------------------------------------- #
def main() -> None:
    config_path, overrides = parse_args()
    cfg = load_config(config_path, overrides)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        mixed_precision=cfg.mixed_precision,
        log_with=None if cfg.get("report_to", "none") in (None, "none") else cfg.report_to,
        project_config=ProjectConfiguration(project_dir=str(out_dir),
                                            logging_dir=str(out_dir / "logs")),
    )
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if cfg.get("seed") is not None:
        set_seed(cfg.seed)

    if cfg.get("allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True

    # --- Models (Diagram 2) -------------------------------------------------
    m = load_models(cfg.base_model, cfg.get("controlnet_init"), cfg.get("revision"))
    weight_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(
        cfg.mixed_precision, torch.float32)

    # Frozen modules to device in inference dtype; ControlNet stays fp32 for stable grads.
    m.vae.to(accelerator.device, dtype=weight_dtype)
    m.text_encoder.to(accelerator.device, dtype=weight_dtype)
    m.unet.to(accelerator.device, dtype=weight_dtype)
    m.controlnet.to(accelerator.device)

    if cfg.get("enable_xformers"):
        try:
            m.unet.enable_xformers_memory_efficient_attention()
            m.controlnet.enable_xformers_memory_efficient_attention()
        except Exception as e:  # noqa: BLE001
            logger.warning("xformers unavailable: %s", e)
    if cfg.get("gradient_checkpointing"):
        m.controlnet.enable_gradient_checkpointing()

    ema = None
    if cfg.get("use_ema"):
        ema = EMAModel(m.controlnet.parameters(), decay=cfg.ema_decay,
                       model_cls=type(m.controlnet), model_config=m.controlnet.config)

    logger.info("Trainable ControlNet params: %.1fM",
                count_trainable_params(m.controlnet) / 1e6)

    # --- Optimizer ----------------------------------------------------------
    optimizer = torch.optim.AdamW(
        m.controlnet.parameters(),
        lr=cfg.learning_rate,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        weight_decay=cfg.adam_weight_decay,
        eps=cfg.adam_epsilon,
    )

    # --- Data ---------------------------------------------------------------
    dataset = FurnitureDataset(
        data_root=cfg.data_root, tokenizer=m.tokenizer, resolution=cfg.resolution,
        center_crop=cfg.get("center_crop", False), random_flip=cfg.get("random_flip", True),
        proportion_empty_prompts=cfg.get("proportion_empty_prompts", 0.0),
        image_column=cfg.get("image_column", "image"),
        conditioning_column=cfg.get("conditioning_column", "conditioning"),
        caption_column=cfg.get("caption_column", "text"),
    )
    loader = DataLoader(
        dataset, shuffle=True, collate_fn=collate_fn,
        batch_size=cfg.train_batch_size, num_workers=cfg.get("dataloader_num_workers", 4),
    )

    # --- Steps / schedule ---------------------------------------------------
    steps_per_epoch = math.ceil(len(loader) / cfg.gradient_accumulation_steps)
    if cfg.get("num_train_epochs"):
        max_steps = cfg.num_train_epochs * steps_per_epoch
    else:
        max_steps = cfg.max_train_steps
    num_epochs = math.ceil(max_steps / steps_per_epoch)

    lr_scheduler = get_scheduler(
        cfg.lr_scheduler, optimizer=optimizer,
        num_warmup_steps=cfg.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=max_steps * accelerator.num_processes,
    )

    m.controlnet, optimizer, loader, lr_scheduler = accelerator.prepare(
        m.controlnet, optimizer, loader, lr_scheduler)
    if ema is not None:
        ema.to(accelerator.device)

    if accelerator.is_main_process and cfg.get("report_to", "none") not in (None, "none"):
        accelerator.init_trackers(
            cfg.get("wandb_project", "furniture-controlnet"),
            config=cfg.to_dict(),
            init_kwargs={"wandb": {"name": cfg.get("tracker_run_name")}}
            if cfg.report_to == "wandb" else {},
        )

    # --- Resume -------------------------------------------------------------
    global_step = 0
    resume = cfg.get("resume_from_checkpoint")
    if resume:
        path = None
        if resume == "latest":
            ckpts = sorted(out_dir.glob("checkpoint-*"),
                           key=lambda p: int(p.name.split("-")[-1]))
            path = ckpts[-1] if ckpts else None
        elif Path(resume).exists():
            path = Path(resume)
        if path is not None:
            logger.info("Resuming from %s", path)
            accelerator.load_state(str(path))
            global_step = int(path.name.split("-")[-1])

    # --- Train loop (Diagram 4) --------------------------------------------
    snr_gamma = cfg.get("snr_gamma")
    progress = tqdm(range(global_step, max_steps), disable=not accelerator.is_local_main_process)
    done = False
    for epoch in range(num_epochs):
        if done:
            break
        m.controlnet.train()
        for batch in loader:
            with accelerator.accumulate(m.controlnet):
                # 1. Encode target image to latent (frozen VAE).
                latents = m.vae.encode(
                    batch["pixel_values"].to(dtype=weight_dtype)).latent_dist.sample()
                latents = latents * m.vae.config.scaling_factor   # 0.18215

                # 2. Sample noise + timestep, build noisy latent.
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, m.noise_scheduler.config.num_train_timesteps, (bsz,),
                    device=latents.device).long()
                noisy = m.noise_scheduler.add_noise(latents, noise, timesteps)

                # 3. Text embeddings (frozen CLIP).
                enc_hidden = m.text_encoder(batch["input_ids"])[0].to(dtype=weight_dtype)

                # 4. ControlNet forward -> residuals.
                cond_img = batch["conditioning_pixel_values"].to(dtype=weight_dtype)
                down_res, mid_res = m.controlnet(
                    noisy, timesteps, encoder_hidden_states=enc_hidden,
                    controlnet_cond=cond_img, return_dict=False)

                # 5. UNet predicts noise (frozen) with injected residuals.
                model_pred = m.unet(
                    noisy, timesteps, encoder_hidden_states=enc_hidden,
                    down_block_additional_residuals=[r.to(weight_dtype) for r in down_res],
                    mid_block_additional_residual=mid_res.to(weight_dtype),
                ).sample

                # 6. Target depends on prediction type.
                if m.noise_scheduler.config.prediction_type == "v_prediction":
                    target = m.noise_scheduler.get_velocity(latents, noise, timesteps)
                else:
                    target = noise

                # 7. Loss (optionally Min-SNR weighted).
                if snr_gamma:
                    snr = compute_snr(m.noise_scheduler, timesteps)
                    mse_w = torch.stack(
                        [snr, snr_gamma * torch.ones_like(snr)], dim=1).min(dim=1)[0]
                    if m.noise_scheduler.config.prediction_type == "v_prediction":
                        mse_w = mse_w / (snr + 1)
                    else:
                        mse_w = mse_w / snr
                    loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
                    loss = loss.mean(dim=[1, 2, 3]) * mse_w
                    loss = loss.mean()
                else:
                    loss = F.mse_loss(model_pred.float(), target.float())

                # 8. Backward + clip + step + LR + zero.
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(m.controlnet.parameters(), cfg.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=cfg.get("set_grads_to_none", True))

            # --- Per optimizer-step bookkeeping ---
            if accelerator.sync_gradients:
                if ema is not None:
                    ema.step(m.controlnet.parameters())
                global_step += 1
                progress.update(1)
                progress.set_postfix(loss=f"{loss.item():.4f}",
                                     lr=f"{lr_scheduler.get_last_lr()[0]:.2e}")

                if accelerator.is_main_process:
                    if global_step % cfg.get("logging_steps", 50) == 0:
                        accelerator.log({"loss": loss.item(),
                                         "lr": lr_scheduler.get_last_lr()[0]}, step=global_step)
                    if global_step % cfg.checkpointing_steps == 0:
                        _save_checkpoint(accelerator, out_dir, global_step, cfg)
                    if global_step % cfg.validation_steps == 0:
                        _run_validation(accelerator, m, ema, cfg, global_step, weight_dtype)

                if global_step >= max_steps:
                    done = True
                    break

    # --- Final save (Diagram 4: save .safetensors) -------------------------
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        ctrl = accelerator.unwrap_model(m.controlnet)
        if ema is not None:
            ema.copy_to(ctrl.parameters())     # bake EMA weights into the export
        final = out_dir / "controlnet-final"
        ctrl.save_pretrained(final, safe_serialization=True)
        logger.info("Saved final ControlNet to %s", final)
    accelerator.end_training()


# --------------------------------------------------------------------------- #
def _save_checkpoint(accelerator, out_dir: Path, step: int, cfg) -> None:
    # Rotate old checkpoints to respect checkpoints_total_limit.
    limit = cfg.get("checkpoints_total_limit")
    if limit:
        ckpts = sorted(out_dir.glob("checkpoint-*"),
                       key=lambda p: int(p.name.split("-")[-1]))
        while len(ckpts) >= limit:
            victim = ckpts.pop(0)
            import shutil
            shutil.rmtree(victim, ignore_errors=True)
    path = out_dir / f"checkpoint-{step}"
    accelerator.save_state(str(path))
    logger.info("Saved checkpoint %s", path)


@torch.no_grad()
def _run_validation(accelerator, m, ema, cfg, step: int, weight_dtype) -> None:
    if not accelerator.is_main_process:
        return
    prompts = cfg.get("validation_prompts") or []
    if not prompts:
        return
    logger.info("Running validation at step %d", step)
    from diffusers import StableDiffusionControlNetPipeline, UniPCMultistepScheduler

    ctrl = accelerator.unwrap_model(m.controlnet)
    if ema is not None:
        ema.store(ctrl.parameters())
        ema.copy_to(ctrl.parameters())

    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        cfg.base_model, controlnet=ctrl, vae=m.vae,
        text_encoder=m.text_encoder, tokenizer=m.tokenizer, unet=m.unet,
        safety_checker=None, torch_dtype=weight_dtype)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(accelerator.device)
    pipe.set_progress_bar_config(disable=True)

    val_dir = Path(cfg.output_dir) / "validation" / f"step-{step}"
    val_dir.mkdir(parents=True, exist_ok=True)
    # Use the first few dataset edge maps as control inputs.
    ds = FurnitureDataset(cfg.data_root, m.tokenizer, resolution=cfg.resolution,
                          random_flip=False)
    from PIL import Image
    for i, prompt in enumerate(prompts[: cfg.get("num_validation_images", 4)]):
        rec = ds.records[i % len(ds.records)]
        edge = ds._open(rec[ds.conditioning_column]).resize((cfg.resolution, cfg.resolution))
        gen = torch.Generator(device=accelerator.device).manual_seed(cfg.get("seed", 0))
        img = pipe(prompt, image=edge,
                   negative_prompt=cfg.get("validation_negative_prompt"),
                   num_inference_steps=30, generator=gen).images[0]
        img.save(val_dir / f"{i:02d}.png")
        edge.save(val_dir / f"{i:02d}_edge.png")

    if ema is not None:
        ema.restore(ctrl.parameters())
    del pipe
    torch.cuda.empty_cache()
    logger.info("Validation images -> %s", val_dir)


if __name__ == "__main__":
    main()
