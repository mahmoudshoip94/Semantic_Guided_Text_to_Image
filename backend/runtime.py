"""Version handshake: never pair fresh browser assets with stale imported engines."""
import hashlib
import os
from pathlib import Path
import uuid

API_CONTRACT = "three-image-qwen-v4"
ROOT = Path(__file__).resolve().parents[1]
_SOURCES = ["backend/main.py", "backend/jobs.py", "backend/pipeline.py", "backend/runtime.py",
            "backend/correction_preview.py", "modules/feedback/loop.py", "modules/feedback/correction.py",
            "modules/feedback/transformer.py", "modules/feedback/semantic_guard.py",
            "modules/feedback/qwen_config.py", "modules/feedback/qwen_manifest.json",
            "modules/NLP/extractor.py", "modules/NLP/qwen.py", "modules/NLP/output.py",
            "modules/NLP/parser.py", "backend/generator.py", "backend/model.py", "backend/prompt_limits.py",
            "modules/gpu.py", "modules/CV/evaluator.py", "modules/CV/detector.py", "modules/CV/output.py",
            "modules/CV/assignment.py", "modules/CV/color.py", "modules/CV/relations.py", "modules/CV/similarity.py"]


def source_fingerprint():
    digest = hashlib.sha256()
    for name in _SOURCES:
        path = ROOT / name
        digest.update(name.encode())
        digest.update(path.read_bytes() if path.exists() else b"missing")
    return digest.hexdigest()[:20]


_LOADED_FINGERPRINT = source_fingerprint()
_INSTANCE = uuid.uuid4().hex[:12]


def runtime_info():
    current = source_fingerprint()
    return {"api_contract": API_CONTRACT, "backend_instance": _INSTANCE, "pid": os.getpid(),
            "loaded_source": _LOADED_FINGERPRINT, "disk_source": current,
            "restart_required": current != _LOADED_FINGERPRINT}


def require_current_backend():
    if source_fingerprint() != _LOADED_FINGERPRINT:
        raise ValueError("Backend source changed after startup. Stop the existing backend and restart run.bat.")
