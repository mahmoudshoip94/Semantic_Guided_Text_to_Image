"""Local-only correction model configuration. No model is loaded on import."""
import json
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / ".cache" / "huggingface"
MANIFEST = Path(__file__).with_name("qwen_manifest.json")


def local_snapshot():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("model_id") != MODEL_ID:
        raise ValueError("Correction model manifest does not match the selected Qwen model")
    revision = manifest["revision"]
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Invalid correction model revision")
    path = CACHE_DIR / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / revision
    if not (path / "model.safetensors").is_file():
        raise FileNotFoundError("Local Qwen weights unavailable. Run python -m modules.feedback.download_model using backend/.venv")
    return path


def model_status():
    status = {"model_id": MODEL_ID, "device": "cpu", "dtype": "float32", "cache_directory": str(CACHE_DIR)}
    try:
        path = local_snapshot()
        status.update({"weights_cached": True, "revision": path.name, "snapshot": str(path)})
    except (OSError, ValueError, KeyError) as exc:
        status.update({"weights_cached": False, "cache_error": str(exc)})
    return status
