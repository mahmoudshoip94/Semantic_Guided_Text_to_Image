# backend/generator.py
import os
import time
import uuid
import threading
import torch

from .model import load_pipeline

# Serialise all generation requests – the pipeline is not thread‑safe
_lock = threading.Lock()

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def generate_image(
    prompt: str,
    negative_prompt: str | None = None,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    seed: int = 42,
    width: int = 1024,
    height: int = 1024,
) -> dict:
    """Run the same inference call as the Streamlit app and save the result."""
    pipe = load_pipeline()
    generator = torch.Generator(device="cuda").manual_seed(int(seed))

    with _lock:                     # only one generation at a time
        try:
            start = time.time()
            result = pipe(
                prompt=prompt,
                negative_prompt=(
                    negative_prompt
                    if negative_prompt and negative_prompt.strip()
                    else None
                ),
                num_inference_steps=int(num_inference_steps),
                guidance_scale=float(guidance_scale),
                width=int(width),
                height=int(height),
                generator=generator,
            )
            elapsed = time.time() - start
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise RuntimeError(
                "CUDA Out Of Memory. Reduce resolution or steps."
            ) from exc
        except Exception as exc:
            torch.cuda.empty_cache()
            raise RuntimeError(f"Generation failed: {exc}") from exc

    image = result.images[0]
    filename = f"sdxl_{seed}_{uuid.uuid4().hex[:8]}.png"
    filepath = os.path.join(OUTPUT_DIR, filename)
    image.save(filepath, format="PNG")

    # Release temporary objects
    del result
    del image
    torch.cuda.empty_cache()

    return {
        "filename": filename,
        "elapsed_seconds": round(elapsed, 2),
        "seed": int(seed),
        "steps": int(num_inference_steps),
        "guidance_scale": float(guidance_scale),
        "width": int(width),
        "height": int(height),
    }