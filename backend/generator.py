"""Text-to-image inference through the native distilled FLUX.2 Klein pipeline."""
import os
import time
import uuid

import psutil
import torch
from .model import BASE_MODEL_ID, MODEL_ID, REVISION, load_pipeline, load_tokenizer, unload_pipeline, model_status
from modules.gpu import gpu_operation
from .prompt_limits import MAX_SEQUENCE_LENGTH, check_prompt_limits

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def validate_prompt(prompt: str) -> list[dict]:
    return check_prompt_limits(load_tokenizer(), prompt)


@gpu_operation("FLUX generation")
def generate_image(prompt: str, num_inference_steps: int = 4, guidance_scale: float = 1.0,
                   seed: int = 42, width: int = 768, height: int = 768, progress=None) -> dict:
    request_start = time.perf_counter()
    if width % 16 or height % 16:
        raise ValueError("Width and height must be multiples of 16")
    if not 1 <= num_inference_steps <= 20:
        raise ValueError("FLUX inference steps must be between 1 and 20")
    if guidance_scale != 1.0:
        raise ValueError("The distilled FLUX model uses guidance scale 1.0")
    token_counts = validate_prompt(prompt)
    if progress:
        progress({"stage": "loading_flux", "message": "Preparing FLUX.2 Klein NF4; first use may take longer"})
    pipe = None
    result = None
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        pipe = load_pipeline()
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

        def step_done(_pipe, step, _timestep, callback_kwargs):
            if progress:
                progress({"stage": "generating", "message": f"FLUX step {step + 1}/{num_inference_steps}",
                          "step": step + 1, "steps": num_inference_steps})
            return callback_kwargs

        if progress:
            progress({"stage": "generating", "message": "Encoding Qwen3 prompt and preparing FLUX latents",
                      "step": 0, "steps": num_inference_steps})
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = pipe(
            prompt=prompt, max_sequence_length=MAX_SEQUENCE_LENGTH,
            num_inference_steps=int(num_inference_steps), guidance_scale=float(guidance_scale),
            width=int(width), height=int(height), generator=generator,
            callback_on_step_end=step_done,
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        filename = f"flux_{seed}_{uuid.uuid4().hex[:8]}.png"
        image = result.images[0]
        if image.size != (width, height):
            raise RuntimeError(f"Unexpected FLUX output dimensions: {image.size}")
        image.save(os.path.join(OUTPUT_DIR, filename), format="PNG")
        memory = psutil.Process().memory_info()
        configuration = {"model_id": MODEL_ID, "base_model_id": BASE_MODEL_ID, "model_revision": REVISION,
                         "scheduler": type(pipe.scheduler).__name__, "dtype": str(pipe.transformer.dtype),
                         "quantization": "NF4", "offload": model_status()["mode"],
                         "transformer": type(pipe.transformer).__name__,
                         "text_encoder": type(pipe.text_encoder).__name__, "vae": type(pipe.vae).__name__,
                         "post_generation_devices": {name: sorted({str(p.device) for p in model.parameters()})
                                                     for name, model in (("transformer", pipe.transformer),
                                                                         ("text_encoder", pipe.text_encoder),
                                                                         ("vae", pipe.vae))},
                         "peak_allocated_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                         "peak_reserved_vram_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
                         "process_ram_mib": round(memory.rss / 2**20, 1),
                         "process_peak_ram_mib": round(getattr(memory, "peak_wset", memory.rss) / 2**20, 1)}
    except Exception:
        # A failed transfer or inference can leave hooks/models partially resident.
        unload_pipeline()
        pipe = None
        raise
    finally:
        result = None
    return {"filename": filename, "elapsed_seconds": round(elapsed, 2), "seed": int(seed),
            "steps": int(num_inference_steps), "guidance_scale": float(guidance_scale),
            "width": int(width), "height": int(height), "token_counts": token_counts,
            "total_seconds": round(time.perf_counter() - request_start, 2), **configuration}
