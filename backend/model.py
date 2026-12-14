import os
import threading
import torch
from diffusers import DiffusionPipeline

# Same model ID as the Streamlit app
MODEL_ID = os.getenv("SDXL_MODEL_ID", "stabilityai/stable-diffusion-xl-base-1.0")

_pipeline = None
_load_error = None
_lock = threading.Lock()


def load_pipeline():
    """Load the SDXL pipeline exactly once, using the same
    configuration as the existing Streamlit app."""
    global _pipeline, _load_error
    with _lock:
        if _pipeline is not None:
            return _pipeline
        if _load_error is not None:
            raise _load_error

        try:
            pipe = DiffusionPipeline.from_pretrained(
                MODEL_ID,
                torch_dtype=torch.float16,
                variant="fp16",
                use_safetensors=True,
            )
            # Same VRAM optimisations as app.py
            if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 12e9:
                pipe.to("cuda")             # big GPU (e.g. Colab T4): saves system RAM
                pipe.vae.enable_tiling()
            else:
                pipe.enable_model_cpu_offload()
            pipe.vae.enable_slicing()
            pipe.enable_attention_slicing("max")
            if hasattr(pipe, "_progress_bar_config"):
                pipe._progress_bar_config = {"disable": True}

            _pipeline = pipe
            return _pipeline
        except Exception as exc:
            _load_error = exc
            raise