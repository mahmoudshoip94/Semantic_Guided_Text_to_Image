"""Small in-memory queue for GUI progress; synchronous endpoints remain available."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import threading
import time
import uuid
import logging

from modules.NLP.output import SceneGraphError
from modules.gpu import GPUError
from .pipeline import generate_and_verify
from .prompt_limits import PromptLimitError
from .runtime import require_current_backend, runtime_info

LOG = logging.getLogger("uvicorn.error.correction")

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="generation")
_lock = threading.Lock()
_jobs = {}
MAX_JOBS = 32


def _error(exc):
    if isinstance(exc, PromptLimitError):
        return {"code": "prompt_limit", "message": str(exc), "token_counts": exc.counts}
    if isinstance(exc, SceneGraphError):
        return {"code": "scene_requires_revision", "message": str(exc),
                "errors": exc.errors, "scene": exc.scene}
    return {"code": "gpu_error" if isinstance(exc, GPUError) else "generation_error", "message": str(exc)}


def submit(settings: dict, verify: bool, *, preview=False) -> str:
    require_current_backend()
    jid = uuid.uuid4().hex
    requested = "transformer" if preview else settings.get("correction_method", "transformer")
    with _lock:
        # Retain active work; evict only completed jobs when the queue fills.
        for key in list(_jobs):
            if len(_jobs) < MAX_JOBS:
                break
            if _jobs[key]["status"] in {"completed", "failed"}:
                del _jobs[key]
        if len(_jobs) >= MAX_JOBS:
            raise ValueError("Generation queue is full. Try again after active jobs finish.")
        _jobs[jid] = {"status": "queued", "stage": "queued", "message": "Waiting in the generation queue",
                      "created_at": time.time(), "requested_correction_method": requested,
                      "evaluation_mode": settings.get("evaluation_mode") if not preview else None,
                      "kind": "correction_preview" if preview else "generation", "backend": runtime_info()}
    LOG.info("job=%s accepted requested_method=%s evaluation_mode=%s preview_only=%s",
             jid, requested, settings.get("evaluation_mode"), preview)

    def progress(event):
        with _lock:
            _jobs[jid].update(event)

    def work():
        progress({"status": "running", "message": "Starting request"})
        try:
            require_current_backend()
            if preview:
                from .correction_preview import preview_correction
                result = preview_correction(**settings, progress=progress)
            else:
                result = generate_and_verify(**settings, verify=verify, progress=progress)
            result.update({"job_id": jid, "accepted_correction_method": requested, "backend": runtime_info()})
            progress({"status": "completed", "stage": "completed", "message": "Finished", "result": result})
            LOG.info("job=%s completed requested_method=%s", jid, requested)
        except Exception as exc:
            LOG.exception("job=%s failed requested_method=%s preview_only=%s", jid, requested, preview)
            with _lock:
                failed_stage = _jobs[jid].get("stage")
            progress({"status": "failed", "stage": "failed", "failed_stage": failed_stage,
                      "message": str(exc), "error": _error(exc)})

    _executor.submit(work)
    return jid


def snapshot(jid: str):
    with _lock:
        return deepcopy(_jobs.get(jid))
