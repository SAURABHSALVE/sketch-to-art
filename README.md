# furniture-controlnet — Sketch-to-Product Synthesizer

Turn a hand sketch (or edge map) of a piece of furniture + a text prompt into a
photorealistic product render. A **ControlNet** is fine-tuned on top of a
**frozen Stable Diffusion 1.5** backbone; only the control branch is trained.

```
sketch ──HED──▶ edge map ──┐
                           ├─▶ ControlNet ─(residuals)─▶ frozen SD 1.5 UNet ─▶ VAE ─▶ render
prompt ──CLIP──▶ text embeds┘
```

See the design diagrams in [`../`](../) (`01_system_overview.png` … `06_inference_api.png`).

---

## 1. Why this design (the analysis)

| Decision | Choice | Reasoning |
|---|---|---|
| Backbone | SD 1.5 (frozen) | Huge community ecosystem, 512² native, cheap to run on T4/8 GB. Only ControlNet trains → ~360M trainable params vs ~860M for full SD. |
| Control signal | HED soft edges (scribble option) | Robust to messy hand sketches; same detector used at train **and** serve time (in `src/utils.py`) to avoid train/serve skew. |
| ControlNet init | warm-start from `control_v11p_sd15_scribble` | Converges in ~10–20k steps instead of 50k+ from scratch. |
| Captions | BLIP-2 auto-caption + tag enrichment | No manual labelling for 5k–20k images. |
| Loss | ε-MSE + **Min-SNR (γ=5)** weighting | Faster, more stable convergence than plain MSE. |
| Precision | fp16 + grad checkpointing | Fits the 16–24 GB training budget; T4-friendly. |
| Sampler (serve) | DPM++ / UniPC, ~30 steps | Best quality/speed trade-off at inference. |

**End-to-end latency targets:** A100 ~1.5s · RTX 4090 ~3s · local RTX 5050 ~8–15s · T4 ~12s.

## 2. Project layout
```
furniture-controlnet/
├── data/{raw,edges}/  metadata.jsonl     # dataset triplets
├── src/  dataset.py model.py train.py inference.py utils.py
├── scripts/  scrape.py gen_edges.py gen_captions.py
├── api/  app.py  Dockerfile              # FastAPI /generate
├── notebooks/  kaggle_train.ipynb        # one-click Kaggle training
├── checkpoints/                          # trained .safetensors
├── train_config.yaml  requirements.txt
```

## 3. Setup
```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows: .venv\Scripts\activate
# Kaggle T4: torch is preinstalled. Local RTX 5050 (Blackwell) needs cu128 nightly:
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
pip install -r requirements.txt
```

## 4. Build the dataset (Diagram 3)
```bash
# STEP 1 — collect photos. Fastest start: pull from a HuggingFace dataset.
#   Starter (~1.5k clean product photos):
python scripts/scrape.py --hf_dataset Arkan0ID/furniture-dataset --hf_image_key image --out_dir data/raw --min_size 480
#   Scale-up (IKEA white-bg product photos):
#   python scripts/scrape.py --hf_dataset jeffreyszhou/ikea-us-products-2025 --out_dir data/raw
#   Or a local folder you have rights to:
#   python scripts/scrape.py --copy_from /path/to/photos --out_dir data/raw

# STEP 2 — HED edge maps (use --scribble for rough sketch-like edges)
python scripts/gen_edges.py --in_dir data/raw --out_dir data/edges --device cuda --scribble

# STEP 3 — BLIP-2 captions + metadata.jsonl
python scripts/gen_captions.py --img_dir data/raw --edge_dir data/edges \
       --out data/metadata.jsonl --enrich --eight_bit
```
Result: `data/metadata.jsonl` rows = `{image, conditioning, text}` triplets.

## 5. Train (Diagram 4)
```bash
# Single GPU
python -m src.train --config train_config.yaml
# Multi-GPU (Kaggle T4 x2, etc.)
accelerate launch -m src.train --config train_config.yaml --max_train_steps 20000
```
On **Kaggle** just run `notebooks/kaggle_train.ipynb` top-to-bottom. Checkpoints
land in `checkpoints/checkpoint-<step>/` (auto-resume via `resume_from_checkpoint: latest`);
the final EMA-baked model is `checkpoints/controlnet-final/`.

> **Kaggle 12h cap:** save to `/kaggle/working`, commit the notebook, then attach
> that output as a dataset to the next session to resume.

## 6. Inference
```bash
# CLI — sketch in, render out
python -m src.inference --sketch my_sketch.png \
    --prompt "oak dining chair, studio lighting, white background" \
    --n 3 --out samples/chair.png
# add --hed if the input is a photo rather than a clean line sketch
```

## 7. Serve (Diagram 6)
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
# POST base64 sketch + prompt:
curl -s localhost:8000/generate -H "Content-Type: application/json" \
  -d '{"sketch":"<base64>","prompt":"walnut coffee table, product photo","num_images":1}'
```
Docker (needs NVIDIA Container Toolkit):
```bash
docker build -t furniture-controlnet -f api/Dockerfile .
docker run --gpus all -p 8000:8000 furniture-controlnet
```

## 8. Hardware notes
- **8 GB RTX 5050 (local):** inference works with fp16 + VAE/attention slicing
  (already enabled). Training is tight at 512² — prefer Kaggle/RunPod; if training
  locally use `--train_batch_size 1 --gradient_accumulation_steps 16` and enable
  gradient checkpointing (default on).
- **Kaggle T4 (16 GB):** `train_batch_size 4`, fp16 — the sweet spot here.

## 9. Roadmap / extensions
- Swap SD 1.5 → SDXL + ControlNet for higher fidelity (more VRAM).
- Add multi-control (edge + depth) for stronger geometry locking.
- LoRA the ControlNet for cheaper, swappable material styles.
