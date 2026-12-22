# backend/main.py
import os
import math

# Bound CPU inference threads on the target hybrid laptop CPU. Environment
# overrides remain available for other hardware and standalone evaluation.
_cpu_threads = str(min(6, os.cpu_count() or 1))
os.environ.setdefault("OMP_NUM_THREADS", _cpu_threads)
os.environ.setdefault("MKL_NUM_THREADS", _cpu_threads)
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Literal, Optional

from .model import model_status
from .generator import OUTPUT_DIR
from .pipeline import generate_and_verify
from modules.NLP.output import SceneGraphError
from modules.gpu import GPUError
from .jobs import submit, snapshot
from .prompt_limits import PromptLimitError
from modules.feedback.qwen_config import model_status as correction_model_status
from .runtime import API_CONTRACT, require_current_backend, runtime_info

# Absolute paths so the app works no matter where it is started from
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

app = FastAPI(title="Semantic-Guided Text-to-Image")


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    # Pydantic includes the rejected input in errors. inf/nan are not JSON values.
    def serializable(value):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        if isinstance(value, dict):
            return {k: serializable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [serializable(v) for v in value]
        return str(value) if isinstance(value, Exception) else value
    return JSONResponse(status_code=422, content={"detail": serializable(exc.errors())})


@app.middleware("http")
async def integration_contract(request, call_next):
    contract = request.headers.get("X-Studio-Contract")
    if contract and contract != API_CONTRACT:
        return JSONResponse(status_code=409, content={"detail": "GUI/backend version mismatch. Restart the backend and refresh the page."})
    if request.method == "POST" and request.url.path in {"/jobs", "/correction-preview", "/generate", "/generate-verify"}:
        try:
            require_current_backend()
        except ValueError as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})
    response = await call_next(request)
    response.headers["X-Studio-Contract"] = API_CONTRACT
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response

# Serve generated images
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")

# Serve frontend assets (CSS / JS)
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str
    num_inference_steps: int = Field(default=4, ge=1, le=20)
    guidance_scale: Literal[1.0] = 1.0
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    width: int = Field(default=768, ge=512, le=1024, multiple_of=16)
    height: int = Field(default=768, ge=512, le=1024, multiple_of=16)
    correction_method: Literal["rule_based", "transformer"] = "transformer"
    evaluation_mode: Optional[Literal["direct", "transformer_optimization", "transformer_feedback"]] = None

    @model_validator(mode="after")
    def select_method(self):
        # Retain compatibility with old clients while restoring one application workflow.
        self.correction_method = "transformer"
        self.evaluation_mode = None
        return self


class JobRequest(GenerateRequest):
    verify: bool = True


class CorrectionPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    original_prompt: str = Field(min_length=1)
    scene: dict
    verification_report: dict
    history: list[dict] = Field(default_factory=list)
    source_attempt: Optional[int] = None


@app.get("/")
def serve_index():
    """Serve the frontend entry point."""
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/health")
def health():
    # Readiness is independent of downloads/model loading on the first request.
    return {"status": "ok", **model_status(), "correction_model": correction_model_status(), **runtime_info()}


@app.post("/jobs", status_code=202)
def create_job(req: JobRequest):
    if not req.prompt.strip():
        raise HTTPException(status_code=422, detail="Prompt is empty")
    try:
        return {"job_id": submit(req.model_dump(exclude={"verify"}), req.verify),
                "requested_correction_method": req.correction_method, "evaluation_mode": req.evaluation_mode, **runtime_info()}
    except ValueError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc


@app.post("/correction-preview", status_code=202)
def correction_preview(req: CorrectionPreviewRequest):
    try:
        return {"job_id": submit(req.model_dump(), False, preview=True),
                "requested_correction_method": "transformer", **runtime_info()}
    except ValueError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    state = snapshot(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Job expired or backend restarted")
    return state


@app.post("/generate")
def generate(req: GenerateRequest):
    try:
        result = generate_and_verify(
            prompt=req.prompt,
            num_inference_steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
            seed=req.seed,
            width=req.width,
            height=req.height,
            correction_method=req.correction_method, evaluation_mode=req.evaluation_mode, verify=False,
        )
        # Retain the synchronous generation response aliases for existing clients.
        result.update({"image_url": result["attempts"][0]["image_url"], "metadata": result["attempts"][0]["metadata"]})
        return result
    except SceneGraphError as exc:
        raise HTTPException(status_code=422, detail={"code": "scene_requires_revision", "message": str(exc),
                                                   "errors": exc.errors, "scene": exc.scene}) from exc
    except PromptLimitError as exc:
        raise HTTPException(status_code=422, detail={"code": "prompt_limit", "message": str(exc),
                                                   "token_counts": exc.counts}) from exc
    except GPUError as exc:
        raise HTTPException(status_code=503, detail={"code": "gpu_error", "message": str(exc)}) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/generate-verify")
def generate_verify(req: GenerateRequest):
    """NLP -> FLUX.2 Klein -> CV check -> bounded correction (max 3 images)."""
    if not req.prompt.strip():
        raise HTTPException(status_code=422, detail="Prompt is empty")
    try:
        return generate_and_verify(
            prompt=req.prompt,
            num_inference_steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
            seed=req.seed,
            width=req.width,
            height=req.height,
            correction_method=req.correction_method,
            evaluation_mode=req.evaluation_mode,
        )
    except SceneGraphError as exc:
        raise HTTPException(status_code=422, detail={
            "code": "scene_requires_revision",
            "message": str(exc),
            "errors": exc.errors,
            "scene": exc.scene,
        }) from exc
    except PromptLimitError as exc:
        raise HTTPException(status_code=422, detail={"code": "prompt_limit", "message": str(exc),
                                                   "token_counts": exc.counts}) from exc
    except GPUError as exc:
        raise HTTPException(status_code=503, detail={"code": "gpu_error", "message": str(exc)}) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
