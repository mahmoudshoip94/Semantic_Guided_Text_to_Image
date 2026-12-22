"""Lazy, cached FLUX.2 Klein distilled NF4 pipeline."""
import json
import os
from pathlib import Path
from threading import RLock

import torch
from modules.gpu import GPUError, gpu_operation, host_commit_headroom_gib

BASE_MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
MODEL_ID = os.getenv("FLUX_MODEL_ID", "hlhc/FLUX.2-klein-4B-bnb-4bit")
DEFAULT_REVISION = "199c1411ab9dc4111e9fe7e8e3dc3fc4e63c2648"
REVISION = os.getenv("FLUX_MODEL_REVISION", DEFAULT_REVISION if MODEL_ID == "hlhc/FLUX.2-klein-4B-bnb-4bit" else "main")
CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "huggingface"
os.environ.setdefault("HF_XET_CACHE", str(CACHE_DIR.parent / "xet"))
FILES = ("model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*")
_pipeline = None
_active_mode = None
_tokenizer = None
_tokenizer_lock = RLock()


def cached_snapshot(*, tokenizer_only=False, local_files_only=False):
    """Prefer complete local snapshots and validate quantization before fetching weights."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    local = Path(MODEL_ID)
    if local.is_dir():
        return local.resolve()

    options = {"repo_id": MODEL_ID, "revision": REVISION, "cache_dir": CACHE_DIR}
    config_patterns = ["tokenizer/*"] if tokenizer_only else ["model_index.json", "*/config.json"]
    patterns = ["tokenizer/*"] if tokenizer_only else FILES
    required = ["tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "tokenizer/chat_template.jinja"]
    if not tokenizer_only:
        required += ["model_index.json", "scheduler/scheduler_config.json",
                     "text_encoder/config.json", "transformer/config.json", "vae/config.json",
                     "text_encoder/model.safetensors", "transformer/diffusion_pytorch_model.safetensors",
                     "vae/diffusion_pytorch_model.safetensors"]
    try:
        path = Path(snapshot_download(**options, local_files_only=True, allow_patterns=patterns))
        if all((path / file).is_file() for file in required):
            return path
    except LocalEntryNotFoundError:
        pass
    if local_files_only:
        raise FileNotFoundError("FLUX checkpoint files are not cached. Run python -m backend.model.")
    path = Path(snapshot_download(**options, allow_patterns=config_patterns, max_workers=2))
    if tokenizer_only:
        return path
    verify_checkpoint(path)
    return Path(snapshot_download(**options, allow_patterns=FILES, max_workers=2))


def load_tokenizer(*, local_files_only=False):
    global _tokenizer
    with _tokenizer_lock:
        if _tokenizer is None:
            from transformers import AutoTokenizer
            path = cached_snapshot(tokenizer_only=True, local_files_only=local_files_only)
            _tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer", local_files_only=True)
        return _tokenizer


def verify_checkpoint(path):
    index = json.loads((path / "model_index.json").read_text(encoding="utf-8"))
    if index.get("_class_name") != "Flux2KleinPipeline" or not index.get("is_distilled"):
        raise ValueError("A distilled FLUX.2 Klein pipeline is required.")
    for part in ("transformer", "text_encoder"):
        config = json.loads((path / part / "config.json").read_text(encoding="utf-8"))
        if part == "transformer" and (config.get("_class_name") != "Flux2Transformer2DModel"
                                      or config.get("joint_attention_dim") != 7680):
            raise ValueError("Expected the FLUX.2 Klein 4B transformer configuration.")
        if part == "text_encoder" and (config.get("model_type") != "qwen3"
                                       or config.get("hidden_size") != 2560):
            raise ValueError("Expected the Qwen3 text encoder for Klein 4B.")
        quant = config.get("quantization_config", {})
        if (quant.get("quant_method") != "bitsandbytes" or not quant.get("load_in_4bit")
                or quant.get("bnb_4bit_quant_type") != "nf4"
                or not quant.get("bnb_4bit_use_double_quant")
                or quant.get("bnb_4bit_compute_dtype") != "bfloat16"):
            raise ValueError(f"{part} must be checkpointed in bitsandbytes NF4 with BF16 compute.")


def model_status():
    return {"model_loaded": _pipeline is not None, "model_id": MODEL_ID,
            "base_model_id": BASE_MODEL_ID, "model_revision": REVISION,
            "quantization": "NF4", "cuda_available": torch.cuda.is_available(),
            "mode": _active_mode or "auto"}


@gpu_operation("FLUX loading")
def load_pipeline():
    global _pipeline, _active_mode
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise GPUError("FLUX NF4 requires a CUDA GPU with BF16 support and compatible PyTorch.")
    if _pipeline is not None:
        return _pipeline
    from diffusers import Flux2KleinPipeline, FlowMatchEulerDiscreteScheduler
    from bitsandbytes.nn import Linear4bit
    from transformers import Qwen3ForCausalLM

    free_vram, _ = torch.cuda.mem_get_info()
    # Keeping the compact checkpoint on the 8 GiB GPU avoids an additional
    # full host copy of its weights under WDDM. CPU offload is viable when
    # dedicated VRAM is tighter and the system has enough commit headroom.
    mode = "gpu_resident" if free_vram >= 6.5 * 2**30 else "model_cpu_offload"
    if mode == "model_cpu_offload" and host_commit_headroom_gib() < 10.5:
        raise GPUError("FLUX needs more free VRAM or host commit headroom for CPU offload. "
                       "Close memory-intensive applications and retry.")
    path = cached_snapshot()
    verify_checkpoint(path)
    # Transformers may otherwise auto-enable optional Hub rotary kernels for
    # CUDA models. Load the checkpointed encoder with native PyTorch SDPA and
    # NF4 kernels. With CPU offload, release it before loading the transformer.
    text_encoder = Qwen3ForCausalLM.from_pretrained(
        path / "text_encoder", dtype=torch.bfloat16, local_files_only=True,
        use_safetensors=True, trust_remote_code=False, device_map={"": "cuda:0"},
        attn_implementation="sdpa", use_kernels=False, low_cpu_mem_usage=True,
    ).eval()
    if mode == "model_cpu_offload":
        text_encoder.to("cpu")
    torch.cuda.empty_cache()
    pipe = Flux2KleinPipeline.from_pretrained(
        path, dtype=torch.bfloat16, local_files_only=True, use_safetensors=True,
        tokenizer=load_tokenizer(), text_encoder=text_encoder, low_cpu_mem_usage=True,
    )
    if not isinstance(pipe.scheduler, FlowMatchEulerDiscreteScheduler):
        raise ValueError("FLUX requires its Flow Matching Euler scheduler.")
    for model in (pipe.transformer, pipe.text_encoder):
        layers = [module for module in model.modules() if isinstance(module, Linear4bit)]
        if not layers or any(getattr(layer.weight.quant_state, "quant_type", None) != "nf4"
                             for layer in layers):
            raise RuntimeError("The loaded checkpoint did not preserve NF4 linear weights.")
    if mode == "gpu_resident":
        pipe.to("cuda")
    else:
        pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    _pipeline = pipe
    _active_mode = mode
    return pipe


@gpu_operation("FLUX eviction")
def unload_pipeline():
    global _pipeline, _active_mode
    _pipeline = None
    _active_mode = None


if __name__ == "__main__":
    snapshot = cached_snapshot()
    verify_checkpoint(snapshot)
    print(f"FLUX NF4 checkpoint cached at {snapshot}")
