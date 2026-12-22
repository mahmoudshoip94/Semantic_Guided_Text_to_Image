# Semantic-Guided Text-to-Image

The Windows studio uses the distilled **FLUX.2 Klein 4B** rectified-flow transformer, with a pre-quantized bitsandbytes NF4 checkpoint. It generates three candidates and evaluates them against immutable scene requirements.

```text
English prompt
  -> Qwen2.5 instruction model -> validated Scene Graph (spaCy recovery)
  -> semantic prompt optimization
  -> FLUX.2 Klein NF4 -> candidate PNG
  -> Grounding DINO -> instance assignment, count, color, spatial checks
  -> CLIP similarity -> evidence-guided Qwen prompt correction
  -> repeat for seeds base, base + 1, base + 2 -> ranked candidates
```

## Generator architecture

| Component | Implementation |
|---|---|
| Source model | `black-forest-labs/FLUX.2-klein-4B` (distilled) |
| Pre-quantized checkpoint | `hlhc/FLUX.2-klein-4B-bnb-4bit`, revision `199c1411ab9dc4111e9fe7e8e3dc3fc4e63c2648` |
| Pipeline | `Flux2KleinPipeline` |
| Image generator | `Flux2Transformer2DModel`, rectified flow, NF4 double quantization, BF16 compute |
| Conditioning | NF4 Qwen3 text encoder; native chat template, non-thinking mode, hidden states from layers 9, 18 and 27, maximum 512 tokens including template |
| Scheduler | `FlowMatchEulerDiscreteScheduler` with checkpoint-native configuration |
| VAE / latents | `AutoencoderKLFlux2`, BF16, 8x VAE compression and 2x2 packed latents; native latent normalization and decoding in Diffusers |
| Guidance | Distilled inference, scale 1.0 |
| Defaults | 4 steps, 768 x 768, seed 42; dimensions are multiples of 16 |
| Progress | Native step-end callbacks and actual load/verification/correction stages |

The generator uses the pipeline's native prompt encoding, packed latent preparation, flow integration and VAE decoding. The backend validates the exact templated conditioning length before inference. The distilled text-to-image path accepts a single positive description. Negative prompts are unsupported. A fresh CPU random generator for each sequential seed makes the inputs reproducible under the same checkpoint, settings and software/hardware environment.

The Qwen2.5-0.5B instruction model used for scene understanding and correction is a separate CPU model from FLUX's Qwen3 conditioning encoder.

## Launch on Windows

From the repository root:

```powershell
.\run.bat
```

The launcher looks for `backend\.venv\Scripts\python.exe` first, then `venv\Scripts\python.exe`. It starts one FastAPI process, checks the current API contract at `/health`, and opens **http://127.0.0.1:8000**. Close the server console or press Ctrl+C to stop it. For direct startup:

```powershell
.\backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Use one worker because the job queue, CUDA lock and model caches are process-local. Health checks do not load model weights.

## Environment and model cache

Python 3.12 on Windows x64, NVIDIA driver with CUDA 12.8 runtime support, and an RTX 5050 with BF16 and SM 120 support are the target. The existing CUDA-enabled Torch 2.7.0+cu128 stack exposes native SM 120. The backend defaults to six CPU inference threads on this hybrid laptop processor, with environment overrides available. The project pins Diffusers 0.43.0, Transformers 5.27.0, Accelerate 1.16.0, safetensors 0.8.0 and BitsAndBytes 0.51.0 in `backend/requirements.txt`. These versions include the native Klein pipeline, Qwen3, pre-quantized NF4 loading, and CPU offload APIs. See the local migration report for actual compatibility and inference results.

For a fresh environment:

```powershell
py -3.12 -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\backend\.venv\Scripts\python.exe -m backend.model
.\backend\.venv\Scripts\python.exe -m modules.feedback.download_model
```

The FLUX cache helper downloads only the quantized repository's pipeline components (about 4.83 GB total). It validates the distilled model and NF4/BF16 configurations before fetching weights. Files live under `.cache/huggingface` and are reused from disk by subsequent requests. No full-precision FLUX download is needed. The CPU correction model uses its existing pinned local cache. Grounding DINO and CLIP use their Hugging Face cache.

To use a previously saved compatible Colab NF4 pipeline, set `FLUX_MODEL_ID` to its local directory containing `model_index.json` plus tokenizer, text_encoder, transformer, scheduler and vae subdirectories. For a different compatible Hugging Face checkpoint, set `FLUX_MODEL_ID` and `FLUX_MODEL_REVISION`. Both transformer and text encoder must already be NF4 with BF16 compute. The default is pinned to the checkpoint above.

Official model card and release documentation:

- https://huggingface.co/hlhc/FLUX.2-klein-4B-bnb-4bit
- https://huggingface.co/black-forest-labs/FLUX.2-klein-4B
- https://huggingface.co/docs/bitsandbytes/installation

## Memory management

| Component | Default | Lifecycle |
|---|---|---|
| Qwen understanding/correction | Qwen/Qwen2.5-0.5B-Instruct | Lazy CPU float32 cache |
| Normalization/recovery | en_core_web_sm | CPU |
| FLUX generator | Klein 4B NF4 | Lazy pipeline; automatic GPU residency or native CPU offload, tiled VAE |
| Detector | IDEA-Research/grounding-dino-tiny | Lazy RAM cache, GPU during detection |
| Similarity | openai/clip-vit-base-patch32 | Lazy RAM cache, GPU during scoring |

The shared reentrant GPU lock serializes CUDA operations and transfers. On the 8 GB card, FLUX keeps its compact NF4 weights on GPU when at least 6.5 GiB VRAM is available at load time. This avoids a second large host-RAM copy under WDDM. Native component CPU offload is available when VRAM is constrained and host commit headroom is sufficient. Qwen3 uses native PyTorch SDPA with optional Hub kernels disabled. DINO and CLIP offload after their respective GPU operations, and verification runs on CPU when there is insufficient GPU or system-memory headroom alongside resident FLUX. Measured Windows commit headroom controls cache eviction when necessary. Eviction releases in-memory weights; the local disk checkpoint is reused. CUDA OOM errors retain existing candidates; lowering resolution or closing GPU-intensive apps can help.

## Manual workflow

1. Enter an English description with objects, counts, colors and simple spatial relations.
2. Open Generation settings to change steps, seed and resolution. Guidance remains 1.0. The default is 4 steps at 768 x 768.
3. Click **Generate & Verify**. Follow live stages and step progress.
4. Compare candidates and the selected best image. Switch Original / Detections to inspect overlays.
5. Expand each attempt for original and exact generation prompts, correction decisions, supported checks, confidence, boxes, color evidence, token count, model and seed metadata.
6. Download PNGs and JSON reports. The report records per-image pipeline-call time, total generation time, peak allocated/reserved CUDA memory and process RAM.

The full workflow reviews three candidates unless a real error prevents continuation. CV evaluates the original graph on every attempt. UNKNOWN is retained when evidence is insufficient. Confirmed failures drive targeted correction; the original requirements are validated after rewriting. Qwen failures are recorded with safe rule-based recovery where supported. The best candidate is selected by supported-constraint pass fraction, fewer confirmed failures, then CLIP similarity, with the earlier candidate retained on exact ties. These metrics measure semantic evidence. The offline comparison modes support early stopping and rule-based/Transformer correction.

The correction preview API accepts a saved graph, verification report and history, and evaluates the same NLP correction planner. It reads cached FLUX tokenizer files without loading generator weights.

## API and source map

| Endpoint | Purpose |
|---|---|
| GET / | Studio GUI |
| GET /health | Readiness and generator status |
| POST /jobs | Queue generation with optional verification |
| GET /jobs/{job_id} | Progress, previews, final result or error |
| POST /correction-preview | CPU correction preview from saved evidence |
| POST /generate | Synchronous generation |
| POST /generate-verify | Synchronous verified generation |

Request generation fields are `prompt`, `num_inference_steps`, `guidance_scale` (1.0), `seed`, `width`, `height`, and optional existing correction/evaluation settings. Jobs accept `verify`. The frontend and backend share contract `three-image-flux-v1`.

- `backend/model.py` loads and caches the quantized pipeline.
- `backend/prompt_limits.py` checks native Qwen3 conditioning.
- `backend/generator.py` handles seeded flow inference and resource metadata.
- `backend/pipeline.py` integrates NLP, generation, verification and ranking.
- `modules/NLP/`, `modules/CV/`, and `modules/feedback/` implement semantic guidance.
- `frontend/` serves the existing HTML/CSS/JavaScript studio.
- `evaluation/run_ablation.py` uses FLUX in the offline comparison protocol with a separate results directory. Existing historical reports and notebooks contain the prior baseline and its recorded results.

## Evidence and limitations

Preliminary user-reported Google Colab results for FLUX.2 Klein 4B NF4 were 9/9 generated images, 8/9 manually fully correct, average 6.72 seconds and approximately 5.87 GiB peak allocated VRAM. These measurements came from Colab. See [FLUX_MIGRATION_REPORT.md](FLUX_MIGRATION_REPORT.md) for measured Windows results and remaining issues.

The original [Project Model Performance Audit](PROJECT_TEST_REPORT.md), [audit progress](AUDIT_PROGRESS.md), SDXL baseline notebook and historical evaluation artifacts document the pre-migration system. They remain historical evidence. The original NLP and CV limitations still apply: unsupported material and context details remain unverified, ambiguous detections can produce UNKNOWN, and prompt correction can regress individual constraints. The project does not train or fine-tune models.

Local outputs and cache directories are ignored by Git. Download run reports before shutting down because jobs live in process memory.
