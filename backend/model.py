import os
import torch
from diffusers import DiffusionPipeline
from modules.gpu import GPUError, gpu_operation

MODEL_ID = os.getenv("SDXL_MODEL_ID", "stabilityai/stable-diffusion-xl-base-1.0")
_pipeline = None


def model_status():
    return {"model_loaded": _pipeline is not None, "model_id": MODEL_ID,
            "cuda_available": torch.cuda.is_available(), "mode": "model_cpu_offload"}


@gpu_operation("SDXL loading")
def load_pipeline():
    """Cache weights in RAM; move components to CUDA only when required."""
    global _pipeline
    if not torch.cuda.is_available():
        raise GPUError("SDXL requires a CUDA GPU. Check the NVIDIA driver and CUDA PyTorch installation.")
    if _pipeline is not None:
        return _pipeline
    # Failed loads are retryable. Never cache a partially loaded pipeline.
    pipe = DiffusionPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
    )
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    pipe.enable_attention_slicing("max")
    pipe.set_progress_bar_config(disable=True)
    _pipeline = pipe
    return pipe
