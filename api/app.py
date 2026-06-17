"""FastAPI serving layer (Diagram 6).

POST /generate
  body: {sketch: base64 PNG, prompt: str, ...params}
  -> validate (pydantic) -> decode base64 -> [optional HED] -> SD ControlNet
     pipeline -> base64 PNG(s) out.

Run locally:
  uvicorn api.app:app --host 0.0.0.0 --port 8000
Env:
  CONTROLNET_PATH   (default checkpoints/controlnet-final)
  BASE_MODEL        (default runwayml/stable-diffusion-v1-5)
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference import GenParams, get_engine
from src.utils import b64_to_pil, pil_to_b64

CONTROLNET_PATH = os.environ.get("CONTROLNET_PATH", "checkpoints/controlnet-final")
BASE_MODEL = os.environ.get("BASE_MODEL", "runwayml/stable-diffusion-v1-5")


# --- Request / response schemas (Diagram 6: Validate Input, Pydantic) -------
class GenerateRequest(BaseModel):
    sketch: str = Field(..., description="base64-encoded PNG/JPEG sketch or photo")
    prompt: str = Field(..., min_length=1, max_length=400)
    negative_prompt: str = "blurry, deformed, low quality, watermark, text"
    num_inference_steps: int = Field(30, ge=10, le=75)
    guidance_scale: float = Field(7.5, ge=1.0, le=20.0)
    controlnet_conditioning_scale: float = Field(1.0, ge=0.0, le=2.0)
    seed: int | None = None
    num_images: int = Field(1, ge=1, le=4)
    run_hed: bool = Field(False, description="run HED on the input (photo->edges)")
    scribble: bool = False


class GenerateResponse(BaseModel):
    images: list[str]          # base64 PNGs
    latency_ms: float
    params: dict


# --- Lifespan: warm the model once at startup (Diagram 6: GPU worker pool) --
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Trigger the cached singleton load so the first request isn't cold.
    try:
        get_engine(CONTROLNET_PATH, BASE_MODEL)
        app.state.ready = True
    except Exception as e:  # noqa: BLE001
        app.state.ready = False
        app.state.load_error = str(e)
    yield


app = FastAPI(title="Sketch-to-Product Synthesizer", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if getattr(app.state, "ready", False) else "loading",
            "controlnet": CONTROLNET_PATH, "base_model": BASE_MODEL,
            "error": getattr(app.state, "load_error", None)}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    t0 = time.time()
    try:
        sketch = b64_to_pil(req.sketch)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"invalid sketch base64: {e}")

    try:
        engine = get_engine(CONTROLNET_PATH, BASE_MODEL)
        imgs = engine.generate(
            sketch,
            GenParams(
                prompt=req.prompt, negative_prompt=req.negative_prompt,
                num_inference_steps=req.num_inference_steps,
                guidance_scale=req.guidance_scale,
                controlnet_conditioning_scale=req.controlnet_conditioning_scale,
                seed=req.seed, num_images=req.num_images),
            run_hed=req.run_hed, scribble=req.scribble)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"generation failed: {e}")

    return GenerateResponse(
        images=[pil_to_b64(im) for im in imgs],
        latency_ms=round((time.time() - t0) * 1000, 1),
        params=req.model_dump(exclude={"sketch"}),
    )
