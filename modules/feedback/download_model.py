"""Explicit one-time download only. Does not load weights or run inference."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download
from .qwen_config import CACHE_DIR, MANIFEST, MODEL_ID


def main():
    # Reuse the recorded snapshot if downloading an interrupted/missing cache.
    revision = "main"
    if MANIFEST.exists():
        revision = json.loads(MANIFEST.read_text(encoding="utf-8"))["revision"]
    snapshot = Path(snapshot_download(
        MODEL_ID, revision=revision, cache_dir=str(CACHE_DIR),
        allow_patterns=["config.json", "generation_config.json", "model.safetensors",
                        "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                        "special_tokens_map.json", "LICENSE", "README.md"],
    ))
    if not (snapshot / "model.safetensors").is_file():
        raise RuntimeError("Download did not provide the required safetensors weights")
    MANIFEST.write_text(json.dumps({"model_id": MODEL_ID, "revision": snapshot.name,
                                   "cache_directory": ".cache/huggingface"}, indent=2) + "\n", encoding="utf-8")
    print(f"Cached {MODEL_ID}\nRevision: {snapshot.name}\nLocation: {snapshot}", flush=True)


if __name__ == "__main__":
    main()
