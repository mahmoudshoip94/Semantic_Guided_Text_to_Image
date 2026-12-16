"""One process-wide GPU owner; cached weights rest on CPU between calls.

Run one backend process: CUDA cannot be coordinated across uvicorn workers.
"""
from functools import wraps
import gc
import threading
import torch

GPU_LOCK = threading.RLock()
_local = threading.local()


class GPUError(RuntimeError):
    pass


def clear_cuda_cache():
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            # Cleanup must not replace the original GPU error or a saved result.
            pass


def gpu_operation(stage):
    """Hold the same reentrant lock for model transfers and computation."""
    def decorate(fn):
        @wraps(fn)
        def guarded(*args, **kwargs):
            with GPU_LOCK:
                outer = not getattr(_local, "depth", 0)
                _local.depth = getattr(_local, "depth", 0) + 1
                try:
                    if outer:
                        clear_cuda_cache()
                    return fn(*args, **kwargs)
                except torch.cuda.OutOfMemoryError:
                    raise GPUError(f"{stage}: CUDA out of memory. Existing candidates were retained. "
                                   "Close other GPU applications and retry at a smaller resolution.") from None
                finally:
                    _local.depth -= 1
                    if outer:
                        clear_cuda_cache()
        return guarded
    return decorate
