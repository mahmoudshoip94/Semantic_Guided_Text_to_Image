# Semantic Image Studio

A local academic prototype with an inspectable pipeline:

```text
English prompt -> Qwen understanding -> validated immutable Scene Graph
 -> Qwen optimization -> SDXL -> CV -> failure-guided correction -> next image
 -> three verified candidates using base_seed, base_seed + 1, base_seed + 2
```

## What is implemented

- **NLP:** existing CPU Qwen extracts scene requirements first; deterministic normalization and validation protect object/count/color bindings, relation direction and context. spaCy is a secondary, explicitly recorded recovery path after bounded Qwen failure. Ambiguous or unrepresentable requirements require clarification.
- **Generation:** SDXL 1.0 base with its native text encoders. Both positive and negative prompts are checked against both tokenizer limits; text is never silently truncated.
- **Verification:** Grounding DINO detections, conservative deduplication and disjoint instance assignment, crop-based HSV colors, and left/right/above/below checks. Each supported constraint receives PASS, FAIL or UNKNOWN.
- **Workflow:** the GUI has one three-image generation/verification workflow. Qwen prepares the first prompt and targets confirmed CV failures; bounded rejection uses an explicit safe fallback. Failed prompts are not silently reused. Each attempt has its own sequential seed and fresh CPU random generator; other generation settings stay consistent. CV evaluates immutable original requirements.
- **Selection:** supported constraint pass fraction, then fewer confirmed failures, then CLIP prompt-image similarity. Unverified images cannot replace verified candidates. These scores are **not image-quality scores**.
- **GUI:** live backend stages and SDXL steps, early saved-image previews, readable scene requirements, side-by-side attempts, original/overlay switching, constraint reports, corrections and regressions, PNG downloads and JSON report downloads. Technical details are expandable.

The legacy generation-only API skips CV; the GUI always generates and verifies. No RAG, model training, segmentation or inpainting is implemented. See `PROJECT_TEST_REPORT.md` for actual runtime evidence, accuracy limits and remaining issues; historical evaluation files are not current validation evidence.

## Launch on Windows

From the repository root, using the existing environment:

```powershell
.\run.bat
```

The launcher uses `backend\.venv\Scripts\python.exe`, starts one backend process, waits up to approximately 120 seconds for `/health`, then opens **http://127.0.0.1:8000**. Keep its backend window open; use Ctrl+C there to stop it.

To start the backend directly instead:

```powershell
.\backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Then open the same URL. Do not run multiple workers: the model caches, GPU lock and job queue are process-local.

`/health` checks backend readiness; it does not load models or promise successful generation. Models load lazily on the first generation request, which can take substantially longer, especially if weights are not cached. Progress shows the actual backend stage, not an estimated overall percentage.

## Environment setup (only if missing)

Requires Python 3.12, a CUDA-capable NVIDIA GPU with a compatible driver/PyTorch build, and sufficient system RAM for cached weights. CPU-only SDXL generation is not implemented. The code uses CPU offloading to reduce simultaneous GPU residency; available VRAM still limits resolution and may cause OOM.

The commands below document the existing project's setup; the launcher does not install packages or download weights itself.

```powershell
py -3.12 -m venv backend\.venv
```

Install the project's recorded CUDA PyTorch stack when compatible with your machine:

```powershell
.\backend\.venv\Scripts\python.exe -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

`backend/requirements.txt` includes the spaCy English model. PyTorch is installed separately to select the CUDA build. The application requires no frontend build step, Node server, or additional frontend packages. An internet connection is needed on first use if pretrained model files are not cached.

## Manual workflow

1. Enter an English description with everyday objects, explicit counts, basic colors and simple 2D relations.
2. Open **Generation settings** to set the negative prompt, steps, guidance, seed and resolution. Width and height must be multiples of eight between 512 and 1024.
3. Click **Generate & Verify**. There are no method selectors. The base seed advances by one for each subsequent candidate.
4. Watch the active stage and actual SDXL steps. Saved candidates appear before verification finishes. The scene graph appears after NLP validation.
5. Compare all completed attempts horizontally. **Selected best** identifies the backend-selected candidate. **Original / Detections** changes the hero image and all attempt cards; unavailable overlays fall back to the original with an explicit note.
6. Expand each attempt to inspect the actual prompts, applied corrections, improvements/regressions, PASS/FAIL/UNKNOWN checks, detection IDs, confidence, boxes, assignments, color measurements, token counts and configuration.
7. Download individual images, individual attempt reports, or the full run report. JSON reports contain actual inputs, metadata, verification evidence and local image URLs; download the PNGs separately.

Processing totals include model preparation, generation, verification and output preparation once the queued job begins. The per-image **SDXL call** time measures the diffusion pipeline call, not the entire request. Scheduler, precision and available model revision are reported from the loaded pipeline; a missing revision is explicitly null, not a pinned checkpoint.

If the browser temporarily loses connectivity, **Reconnect to this run** retrieves the existing job without resubmitting it. A new run creates a separate queued job. Refreshing the page does not restore the UI session automatically.

## Models and memory

| Component | Default model | Lifecycle |
|---|---|---|
| Understanding/correction | `Qwen/Qwen2.5-0.5B-Instruct` | CPU float32 cache, local-only weights |
| Normalization/recovery | `en_core_web_sm` | Existing CPU spaCy model |
| Generator | `stabilityai/stable-diffusion-xl-base-1.0` | RAM cache + model CPU offload |
| Detector | `IDEA-Research/grounding-dino-tiny` | RAM cache; GPU only during detection |
| Similarity | `openai/clip-vit-base-patch32` | RAM cache; GPU only during similarity |

A shared reentrant GPU lock serializes model transfers and GPU work, including synchronous API calls. DINO and CLIP offload to CPU after each use without reloading their weights between attempts. Existing configuration variables are `SDXL_MODEL_ID`, `CV_DETECTOR_ID`, `CV_CLIP_ID` and `CV_DEVICE` (`cpu` or `cuda`). Model overrides must retain the expected native model interfaces. The old `CV_KEEP_LOADED` flag is no longer used.

## Phase 6B: Transformer correction

**Historical implementation notes below describe older evaluation/preview behavior.** The current GUI workflow is described above. For executed tests, current fallback behavior, model limitations and reproducible commands, use `PROJECT_TEST_REPORT.md` and `AUDIT_PROGRESS.md`; older A/B/C/manual-preview GUI instructions are not current controls.

Modes B and C use the existing [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) before the first SDXL image. A uses original input without Qwen. C invokes Qwen again for confirmed visual failures. Rejected initial optimization uses original input, explicitly labelled `direct_fallback`. Rejected, repeated or cosmetic-only feedback corrections stop generation and retain the best image; Transformer evaluation modes never generate a rule-based fallback. Legacy rule correction and the manual preview fallback remain explicitly audited. Switching modes preserves the selected settings.

Full original, accepted optimized and exact SDXL prompts appear below every attempt by default, with highlighted word changes, targeted requirements, modification policy, executed source and fixed seed. Rejected proposals are diagnostics, never actual image prompts. The existing offline evaluator uses the same A/B/C modes and refuses legacy output configs as current evaluations.

The selected checkpoint has been downloaded into `.cache/huggingface/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/`; `modules/feedback/qwen_manifest.json` pins its exact revision. This cache is ignored by Git. To explicitly restore the cache on another machine, using the existing environment:

```powershell
.\backend\.venv\Scripts\python.exe -m modules.feedback.download_model
```

This helper only downloads the selected model files; it does not load weights or run inference. Application startup does not download Qwen. All runtime Qwen loading is local-only, with remote code and hub kernels disabled. Missing files trigger an explicit original-input fallback before the first image, or stop feedback correction. No packages were added: the existing Transformers, PyTorch, Accelerate, Hugging Face Hub, safetensors and Pydantic packages provide the required functionality.

The model loads lazily for initial optimization in B/C or a requested manual correction preview, uses float32 on CPU with an explicit CPU device map, and is reused between requests. It does not use GPU VRAM. SDXL still requires CUDA. Qwen adds roughly 2 GB of parameter RAM plus temporary tensors/KV cache; CPU correction can be slow. The complete correction input is capped at 699 Qwen tokens, including the official chat template. Oversized input is rejected without truncating original requirements. Plain-text output has a 192-token budget and native EOS stopping. A 60-second decode budget starts only after the first generated token; initial prefill is recorded separately as time to first token and cannot be interrupted mid-forward by this stopping criterion. Outputs stopped by a token/time budget without EOS are explicitly rejected as potentially incomplete.

Qwen receives only the original prompt, a compact graph (objects/counts/attributes/relations/context), failed and passed requirement text, and short summaries of previous strategies/outcomes. It also receives the latest generated prompt to avoid repeating ineffective wording. It receives no raw detections, boxes, histograms, scores, JSON output schema or full historical reports. All attempted prompts remain server-side for repetition rejection. UNKNOWN checks are not supplied as failures. Qwen returns only a concise natural-language scene prompt; the application constructs `corrected_prompt`, `targeted_constraints`, `correction_strategy` and `reason` metadata after validating it. The model cannot write CV scores. Each rewrite is checked against every original graph constraint, not only its targets, and both native SDXL tokenizers. Previously attempted prompts are rejected. Strategy metadata describes the application-requested rewrite policy, not model-generated reasoning. Every subsequent image is verified independently against a fresh copy of the original graph, with the existing three-generation cap and best-image retention unchanged.

Validation compares object/count/color/attribute facts using a one-to-one identity mapping independent of graph IDs and order, including repeated identical objects (bounded search; unresolved mappings fall back). It normalizes inverse directed relations (`A left_of B` equals `B right_of A`, likewise above/below), redundant color fields, and grounded copular spatial grammar such as “are positioned to the left of”. Context content remains required. New content, missing details, scope operators, unbound quantities, real actions, and changed object bindings are rejected. The original saved graph is never rewritten. Preview and exported audits show both graphs, normalized facts, identity mapping and exact object/relation/context/content differences, including rejected outputs. Qwen instructions prioritize confirmed failed requirements over cosmetic paraphrasing. This conservative parser-based guard cannot prove arbitrary English equivalence. Qwen cannot see images; its output is not visual truth. Invalid/incomplete output, unsafe rewrites, token overflow, missing weights/dependencies or CPU errors produce visible fallback reasons. In Transformer evaluation modes, feedback rejection stops immediately and retains the best image. Initial optimization rejection uses explicitly labelled original input only if it fits both SDXL limits.

Each attempt exposes requested/used method, model/device, strategy, corrected prompt, targeted failed requirements, CPU correction-attempt time (including lazy loading/validation), and any fallback. The expandable run configuration also records correction decisions that did not lead to another generation. Reports retain these fields for manual inspection. The application and this model have not been launched or used for inference during implementation.

## Correction trace and manual preview

Close any previously running backend console before launching `run.bat`, then refresh the browser. The launcher now refuses an occupied port instead of accepting an older process's `/health`. The GUI checks `fixed-seed-qwen-v3`, the backend's loaded-source fingerprint and its explicit correction-method acknowledgement before submitting generation. Editing backend correction code while the server is running requires a restart. Unknown API fields are rejected instead of silently ignored. Static assets are served without caching.

A browser's exported `request.correction_method` is only the browser's selection, not proof that the server executed that engine. Current exports also include `server_ack`, backend instance/source identifiers, accepted/requested/executed methods, and per-correction trace IDs. A report lacking all Phase 6B audit fields is unversioned/legacy evidence; identical images alone do not distinguish a rule run from a fallback. The checked-in current path always serializes correction audits, including failures.

Console logs show method dispatch, CPU Qwen load/reuse, generation start/end, raw response, semantic guard verdict, fallback stage/reason, and the exact prompt passed to the existing SDXL generation function. Each attempt and correction decision records `raw_response`, decoded text, generated token IDs/counts, stopping conditions and output/semantic/token verdicts, model/device, timings, and fallback information. Fallback reasons are copied to `correction_notes` and shown visibly on the attempt card. Accepted Transformer text must match its validated prompt immediately before image generation.

To inspect correction without another image:

1. Click **Preview Qwen only** on a completed attempt with confirmed FAIL checks, or open **Manual Qwen correction preview** and import a saved full-run/attempt JSON report (including legacy exports).
2. Select the saved attempt and click **Run Qwen correction preview**. This is an explicit CPU inference request by you; importing a report alone runs no model.
3. Inspect the complete raw response (including special tokens), decoded scene text, input/output token counts, first-token/decode/generation timings, EOS/stopping diagnostics, guard verdict, fallback, targets and proposed prompt. Use **Download preview trace** to save the evidence and result. Full run exports also include manual previews made in the page.

The preview calls the same Qwen planner, reuses the original saved graph and exact saved verification report, and does not call SDXL or CV inference. It loads only cached native SDXL tokenizer/config files to enforce token limits, not SDXL weights. Missing native tokenizer files are reported; the preview does not download them. No image, original graph, verification score or best-candidate selection is changed by a preview. Jobs remain in memory and the preview uses the existing single-worker queue.

## API and source map

| Endpoint | Purpose |
|---|---|
| `GET /` | Studio GUI |
| `GET /health` | Readiness, CUDA availability and generator loading status |
| `POST /jobs` | Enqueue a request (`verify: true` or `false`); explicitly acknowledge correction method |
| `POST /correction-preview` | Enqueue a CPU-only Qwen preview using saved scene/evidence; no image generation |
| `GET /jobs/{job_id}` | Real progress, preview URL, scene graph, result or error |
| `POST /generate` | Existing synchronous generation API |
| `POST /generate-verify` | Existing synchronous verified pipeline API |
| `/outputs/...` | Generated PNGs and detection overlays |

- `backend/`: API, jobs, model lifecycle, token limits, generation and integration.
- `modules/NLP/`: extraction, graph validation and controlled text.
- `modules/CV/`: detection, assignment, counting, color and relation evidence.
- `modules/feedback/`: conservative correction, candidate comparison and selection.
- `frontend/`: standalone HTML/CSS/JavaScript served by FastAPI.
- `evaluation/`: existing evaluation utilities and historical artifacts, separate from GUI scores. Historical results do not validate the current implementation.

## Errors and limitations

- Negation, unresolved references and ambiguous constraints can require restating the prompt. Unsupported materials, actions, context and depth relations are not treated as verified.
- Same-class objects without distinguishing evidence, uncertain overlaps, weak detections and mixed colors can remain UNKNOWN. No detection does not establish absence. Confirmed nonzero count mismatches without uncertain evidence return FAIL.
- Internal CV evidence can be wrong. Prompt correction can regress individual constraints and cannot guarantee better images. The UI exposes changes and preserves the highest-ranked available candidate.
- Overlong prompts are rejected before generation. If additional correction text cannot fit, the original requirements are retained and correction stops.
- CUDA OOM errors explain the failing operation. Lower resolution or free GPU memory before retrying. Images and earlier verified results are retained when a later attempt fails. If inspection fails, saved images remain available with UNKNOWN checks. If CLIP alone fails, completed predicate checks are retained.
- Outputs persist in `outputs/`; jobs and reports are held in memory (up to 32 jobs, completed jobs evicted as needed). Restarting the backend loses job state, so download reports you need to keep.
- This implementation has been reviewed statically. The current GUI and model behavior require manual evaluation; no runtime success or accuracy is claimed here.

### CPU prefill versus decode timeout

The previous Qwen path serialized full reports/history and an output JSON schema, and used Hugging Face `max_time=60`. That budget includes initial prefill and is checked after generated tokens. The cached Qwen vocabulary represents three backticks as one token (ID 73594), so an expensive prefill followed by that first token can exhaust the old budget before any useful JSON. A recorded 121-second call with only backticks is consistent with this mechanism; the old report did not record token IDs/termination details to prove its exact stop condition. The official cached chat template already supplied the assistant prefix, and decoding already sliced off input tokens.

The new path applies that same official template with `add_generation_prompt=True` and tokenizes once. It explicitly uses the checkpoint/tokenizer EOS IDs and native pad ID, removes the full-call `max_time`, and times the bounded decode phase after the first token. Full raw generated output, a separate special-token-free decode, output IDs, generation settings and actual termination reason are retained in both preview and run traces. No period/newline stop rule can silently cut off remaining scene requirements. No inference or timing benchmark was run during this change.
