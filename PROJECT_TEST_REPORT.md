# Project Model Performance Audit

> Historical pre-migration evidence from the SDXL baseline (Git checkpoint `checkpoint-pre-flux-2026-12-22`). Current FLUX architecture and launch instructions are in [README.md](README.md). The local migration measurements are in [FLUX_MIGRATION_REPORT.md](FLUX_MIGRATION_REPORT.md).

16 December 2026 · Windows · Existing cached models only

## Conclusions

- **Qwen 0.5B is not reliable enough to remain the primary semantic engine.** Existing real-inference evidence supports evaluating a stronger local instruction model, subject to the machine's memory budget.
- **SDXL generates images successfully, but failed the complete requested composition in all three independently inspected isolated images.** Keep it as a baseline; prioritize a measured comparison with a generator offering better compositional adherence before choosing a replacement.
- **The complete backend feedback run is NOT verified.** Its first SDXL call was stopped by the resource guard. The authorized isolation path subsequently produced three images, followed by actual CV verification in a separate process.
- No model was installed or replaced. No production architecture, GUI or software tests were changed or rerun during this final model-only phase.

## Execution and resource outcome

One job was submitted through `POST /jobs`: `a07f13c8708946b69f40818f58eac404`, requesting verification and seeds 42/43/44. Qwen understanding failed twice; the existing recorded rule fallback produced a graph independently confirmed against the original requirements. Initial optimization was rejected, so the correct original prompt reached SDXL unchanged.

The resource guard terminated the audit-owned process during the first generation, before an image was saved. This was host RAM/commit exhaustion, **not demonstrated CUDA VRAM exhaustion**. Therefore no successful three-image API feedback run, current-run correction benefit, or integrated best-image result is claimed.

SDXL was then isolated in a fresh process without Qwen/backend/CV residency. Exactly three images were generated; that process exited before a separate CV process verified those same three images. There were four actual SDXL calls in this phase: one aborted API call and three completed isolated calls.

| Stage | Outcome | Minimum available RAM | Minimum commit headroom | Maximum sampled VRAM |
|---|---|---:|---:|---:|
| Integrated API attempt | Resource guard aborted | 0.429 GiB | 0.927 GiB | 4950 MiB |
| Isolated SDXL, three images | Completed | 0.466 GiB | 1.065 GiB | 5460 MiB |
| Separate CV, three images | Completed | 5.793 GiB | 10.620 GiB | 1874 MiB |

These are periodic samples, not guaranteed instantaneous peaks. RAM and commit minima may occur at different times; the guard aborts when both are low simultaneously. Isolation still approached resource limits. All audit model processes exited; VRAM returned to 0 MiB and no audit backend remained listening on port 8000.

Environment: approximately 16 GB RAM, RTX 5050 Laptop GPU with 8151 MiB VRAM; Python 3.12.10, Torch 2.7.0+cu128, Transformers 5.27.0, Diffusers 0.43.0, Accelerate 1.16.0. Existing models: Qwen2.5-0.5B-Instruct, SDXL base 1.0, Grounding DINO tiny, CLIP ViT-B/32. Runtime model access was offline; no alternative weights were downloaded.

## Independently validated requirements and actual SDXL inputs

Original and actual positive prompt for every completed isolated image:

> Two red apples to the left of a green bottle on a wooden table.

Required facts: apple count **2**, apple color **red**; bottle count **1**, bottle color **green**; **apple → left_of → bottle**; wooden-table context. These facts were independently specified before inspecting the new images or their CV predictions.

All three actual SDXL calls used:

- Negative prompt: `blurry, low quality, distorted, watermark`.
- 30 steps, guidance 7.5, 512 × 512, `EulerDiscreteScheduler`, UNet float16.
- Fresh CPU random generators with actual seeds **42, 43, 44**; the same cached pipeline identity was reused.
- Both native encoders measured 17 positive and 12 negative tokens, within their 77-token limits. No truncation or prompt mismatch was found.

The actual pipeline-call wrapper recorded the supplied kwargs, not merely the intended request. See [isolated-generation.json](outputs/audit/isolated-generation.json). The integrated aborted call also received the exact original prompt: [api-run-outcome.json](outputs/audit/api-run-outcome.json).

## Generated images: independent inspection before CV

| Seed | Image | Independent observation | Full original scene satisfied? | CV adherence |
|---|---|---|---|---:|
| 42 | [Image](outputs/sdxl_42_b852b521.png) | Two clear green bottle/carafe forms; one obvious red apple-shaped mass, without a clearly separate second apple. Two-panel layout; wooden-table material unclear. | No | 0.286 |
| 43 | [Image](outputs/sdxl_43_1012b868.png) | One heavily shadowed red apple left of one green bottle on a visible wood-grain table. Second apple missing. | No | 0.571 |
| 44 | [Image](outputs/sdxl_44_e4fe9a4f.png) | One red apple **right** of one green bottle. Abstract background rather than a clearly represented wooden table. | No | 0.000; all checks UNKNOWN |

**Independent full-scene adherence: 0/3.** Seed 42's fused-looking fruit form makes its exact apple count less certain, but its two clear containers independently violate the one-bottle requirement. Color binding is broadly recognizable in the visible objects. Seed 43 is the closest partial match and has the highest CV constraint score, but it still fails the required apple count.

Diffusion-call times were 34.21, 23.17 and 20.59 seconds respectively. This is one scene and three seeds at 512 × 512, below the project's default 1024 × 1024 setting; it is not a general model benchmark. No new 1024-resolution run or competing generator was evaluated.

These images used the **same correct prompt**, with Qwen excluded from isolated generation. Their differences are seed variation. They provide no evidence of improvement caused by Qwen correction.

## Attribution of remaining failures

| Component | Evidence | Assessment |
|---|---|---|
| Qwen understanding | Original real dataset: 0/15 positive prompts exactly matched independently defined graphs. Recorded paired-example run: 3/15, matching only `color`, `above`, `predicative`. The latter run predates final missing-content safeguards. In the actual API request, Qwen invented an unspecified brown table attribute and then emitted an unsupported color; both attempts were rejected. | **REPLACEMENT RECOMMENDED** for primary understanding. Formatting, prompting and validation-interface limitations also contribute; parameter count alone is not proven to explain every failure. |
| Qwen optimization/correction | Earlier actual CV-guided probes preserved required versus observed values and unsuccessful prompts. JSON-shaped input elicited JSON echoes; readable input plus paired examples produced prose. Final confirmed-failure proposals still repeated the original wording with cosmetic grammar changes and were rejected. A plausible initial prose rewrite also failed Qwen graph revalidation. | **NEEDS FIXING.** No demonstrated successful meaningful Qwen correction. Some rejection is a schema/revalidation-interface failure rather than an incorrect scene description. |
| SDXL | Correct original semantics reached the actual pipeline unchanged; all three isolated seeds failed full composition. One-apple outputs and a reversed layout occurred without Qwen participating. | **WORKING WITH LIMITATIONS.** These failures belong to generation under the tested settings, not incorrect Qwen requirements or GUI rendering. |
| CV | Confirmed the missing apple in seeds 42/43 and excess bottle in seed 42. Seed 44 produced overlapping duplicate boxes: three apple boxes and two bottle boxes for one visible object of each class. Ambiguity handling excluded all from confident counts, leaving every check UNKNOWN. | **WORKING WITH LIMITATIONS.** Does not falsely declare success, but can fail to verify visually clear objects/direction in stylized outputs. Detector/postprocessing uncertainty must be separated from actual scene correctness. |
| Combined model residency | Integrated API run exceeded safe host RAM/commit headroom while isolated SDXL completed. | **NEEDS FIXING** before reliable deployment. A larger co-resident LLM could worsen this blocker. |

CV details: seed 43's apple crop was mostly classified black under shadow; the final color check remained UNKNOWN because the required two instances were incomplete. Seed 44's visible reversed relation was not confirmed as FAIL because endpoint evidence was uncertain. The 0.000 score therefore means no supported passes, not an empty or zero-quality image.

CLIP similarities were 35.83, 33.17 and 32.31. The highest belonged to seed 42 despite its wrong count. CLIP is not a reliable count/composition correctness measure; the existing selection policy correctly uses constraint checks first.

Existing earlier CV evidence remains useful: five independently annotated reference scenes yielded correct counts for all ten class-level queries and IoU ≥ 0.5 for all fifteen annotated instances. This small selected reference set does not negate the newly observed stylized-image limitation. No thresholds or scores were changed.

## Prioritized recommendations

1. **Resolve the memory budget before increasing model size.** The current integrated stack did not complete even at 512 × 512. Measure total residency and commit requirements; consider separately resident stages or more host memory as future approved work. No such architecture or system changes were made here.
2. **Evaluate a stronger local instruction LLM to replace Qwen 0.5B as the primary NLP/correction model.** Require reliable structured extraction and meaningful failure-conditioned rewrites on the existing frozen examples, while retaining original-requirement validation. The present model is unsuitable for that responsibility. No particular replacement has been tested for accuracy or hardware fit.
3. **Keep SDXL as the reproducible baseline, but prioritize comparison with a generator having stronger compositional adherence if exact counts and directions are essential.** Qwen replacement alone cannot explain away these isolated SDXL failures. Do not claim an untested alternative is better or install one blindly; select a replacement only after a bounded comparison under the available memory budget.
4. **Retain the current CV models provisionally.** Review duplicate/ambiguity behavior and lighting sensitivity against independent labels; keep UNKNOWN honest. Do not lower thresholds or alter scoring merely to improve reported adherence.

## Evidence and scope

- [Independent requirements](outputs/audit/independent-scene-review.json), [pre-CV image observations](outputs/audit/manual-image-review.json), [new CV results](outputs/audit/isolated-cv.json), [overlays](outputs/audit/isolated-cv-44-overlay.png).
- [Original Qwen baseline](outputs/audit/nlp-baseline-full.json), [paired-example results](outputs/audit/nlp-fewshot-after.json), [actual final feedback probe](outputs/audit/feedback-final.json).
- [Model-performance summary](outputs/audit/MODEL_PERFORMANCE_SUMMARY.json), `outputs/audit/*-stage.json` resource histories, and [resumable audit checkpoint](AUDIT_PROGRESS.md).

Earlier completed software checks (78 Python checks and 8 mock-DOM checks) were not repeated and do not establish AI semantic correctness. Normal launcher behavior, a completed integrated feedback run, larger images and replacement-model superiority remain unverified. Latest-phase changes are limited to this report, progress records and local inference/evidence artifacts; no GUI interaction, new unit tests, model installation or architectural modifications occurred.
