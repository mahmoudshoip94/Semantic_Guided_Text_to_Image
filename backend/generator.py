import os
import time
import uuid
import torch
from .model import MODEL_ID, load_pipeline
from modules.gpu import gpu_operation
from .prompt_limits import check_prompt_limits

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


@gpu_operation("SDXL token validation")
def validate_prompt(prompt: str, negative_prompt=None) -> list[dict]:
    # Tokenization only; cached SDXL weights remain on CPU.
    return check_prompt_limits(load_pipeline(), prompt, negative_prompt)


@gpu_operation("SDXL generation")
def generate_image(prompt: str, negative_prompt: str | None = None,
                   num_inference_steps: int = 30, guidance_scale: float = 7.5,
                   seed: int = 42, width: int = 1024, height: int = 1024,
                   progress=None) -> dict:
    request_start = time.perf_counter()
    if width % 8 or height % 8:
        raise ValueError("Width and height must be multiples of 8")
    if progress:
        progress({"stage": "loading_sdxl", "message": "Preparing SDXL; first use may take longer"})
    pipe = None
    result = None
    try:
        pipe = load_pipeline()
        token_counts = check_prompt_limits(pipe, prompt, negative_prompt)
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

        def step_done(_pipe, step, _timestep, callback_kwargs):
            if progress:
                progress({"stage": "generating", "message": f"SDXL step {step + 1}/{num_inference_steps}",
                          "step": step + 1, "steps": num_inference_steps})
            return callback_kwargs

        start = time.time()
        result = pipe(
            prompt=prompt, negative_prompt=negative_prompt.strip() if negative_prompt and negative_prompt.strip() else None,
            num_inference_steps=int(num_inference_steps), guidance_scale=float(guidance_scale),
            width=int(width), height=int(height), generator=generator,
            callback_on_step_end=step_done,
        )
        elapsed = time.time() - start
        filename = f"sdxl_{seed}_{uuid.uuid4().hex[:8]}.png"
        result.images[0].save(os.path.join(OUTPUT_DIR, filename), format="PNG")
        configuration = {"model_id": MODEL_ID, "model_revision": getattr(pipe.config, "_commit_hash", None),
                         "scheduler": type(pipe.scheduler).__name__, "dtype": str(pipe.unet.dtype),
                         "offload": "model_cpu_offload"}
    finally:
        result = None
        if pipe is not None:
            pipe.maybe_free_model_hooks()
    return {"filename": filename, "elapsed_seconds": round(elapsed, 2), "seed": int(seed),
            "steps": int(num_inference_steps), "guidance_scale": float(guidance_scale),
            "width": int(width), "height": int(height), "token_counts": token_counts,
            "total_seconds": round(time.perf_counter() - request_start, 2), **configuration}
