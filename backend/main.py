# backend/main.py
import os
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Optional

from .model import load_pipeline
from .generator import generate_image, OUTPUT_DIR
from .pipeline import generate_and_verify

# Absolute paths so the app works no matter where it is started from
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

app = FastAPI(title="Semantic-Guided Text-to-Image")

# Serve generated images
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")

# Serve frontend assets (CSS / JS)
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


class GenerateRequest(BaseModel):
    prompt: str
    negative_prompt: Optional[str] = None
    num_inference_steps: int = Field(default=30, ge=1, le=100)
    guidance_scale: float = Field(default=7.5, ge=1.0, le=20.0)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    width: int = Field(default=1024, ge=512, le=1024)
    height: int = Field(default=1024, ge=512, le=1024)


@app.on_event("startup")
def startup_event():
    """Load the model once when the server starts.
    If loading fails, the server still runs (health reports the error)."""
    try:
        load_pipeline()
    except Exception as exc:
        print(f"[startup] Failed to load pipeline: {exc}")


@app.get("/")
def serve_index():
    """Serve the frontend entry point."""
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/health")
def health():
    try:
        load_pipeline()                     # raises if still broken
        return {"status": "ok", "model_loaded": True}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/generate")
def generate(req: GenerateRequest):
    try:
        result = generate_image(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            num_inference_steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
            seed=req.seed,
            width=req.width,
            height=req.height,
        )
        return {
            "image_url": f"/outputs/{result['filename']}",
            "metadata": {
                "elapsed_seconds": result["elapsed_seconds"],
                "seed": result["seed"],
                "steps": result["steps"],
                "guidance_scale": result["guidance_scale"],
                "width": result["width"],
                "height": result["height"],
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/generate-verify")
def generate_verify(req: GenerateRequest):
    """NLP -> SDXL -> CV check -> bounded correction (max 3 images)."""
    if not req.prompt.strip():
        raise HTTPException(status_code=422, detail="Prompt is empty")
    try:
        return generate_and_verify(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            num_inference_steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
            seed=req.seed,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
