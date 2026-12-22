# Audit checkpoint

> Historical pre-migration evidence from the SDXL baseline (Git checkpoint `checkpoint-pre-flux-2026-12-22`). Current FLUX architecture and launch instructions are in [README.md](README.md). The local migration measurements are in [FLUX_MIGRATION_REPORT.md](FLUX_MIGRATION_REPORT.md).

Updated: 2026-12-16 (Africa/Cairo). Resume this file before running more inference.

## Completed

- Inspected application backend, Qwen/NLP, CV, feedback, frontend, launcher, evaluation tools and existing tests. Notebook cell inventory inspected; historical artifacts are not current validation evidence.
- Environment: Windows, Python 3.12.10 in `backend/.venv`, Torch 2.7.0+cu128, Transformers 5.27.0, Diffusers 0.43.0, Accelerate 1.16.0, spaCy 3.8.21, Pillow 13.0.0, NumPy 2.5.4; RTX 5050 Laptop, 8151 MiB VRAM, 16 GiB physical RAM.
- Installed test tooling into the existing backend environment: pytest 9.2.0, httpx 0.29.0. No production dependency/model changes.
- CUDA allocation/sum probe passed (8.0). Cached weights found for existing Qwen, SDXL, Grounding DINO and CLIP.
- Baseline existing tests executed ONCE: **15 passed, 6 failed**, 27.93 seconds. Evidence: `outputs/audit/baseline.txt`, `baseline.xml`.
- Added independently annotated 18-case NLP dataset and bounded real Qwen runner: `tests/audit/nlp_cases.json`, `run_nlp.py`.
- Baseline Qwen attempted for color/example/positioned: **BLOCKED during model loading by Windows paging-file error 1455**. These are not semantic accuracy failures or completed inference. Evidence: `outputs/audit/nlp-baseline.json`, `.log`.
- IDE interruption reported by user. Resumed by inspecting saved evidence; did not rerun completed baseline tests. At resume GPU has 0 MiB used and no Python processes remained.

## Baseline interpretation / confirmed inspection findings

- Three CV assertions expect superseded unsafe behavior: suppress uncertain nested detections, treat missing detections as confirmed absence, and pass color despite incomplete required instances. Preserve conservative UNKNOWN semantics; document stale expectations explicitly.
- Legacy integration tests call non-application modes without token validation, expect early stop, and expect five historical variants although evaluator now has three. Replace stale contract assertions with independently defined current workflow assertions, retaining baseline evidence.
- Extraction trusts Qwen counts and some relation/attribute content without full grounding; singular normalization and repeated-class directional validation need focused regression evidence before fixes.
- GUI clears metadata instead of displaying supplied seed/time/dimensions; seed label incorrectly says fixed seed every attempt; partial-run summary claims all images verified.
- Launcher has an environment-sensitive `cmd` command containing the workspace path's `&`; investigate live startup rather than assuming HTTP 200 proves launcher readiness.

## Next

1. Save resource-monitoring runner and stage logs/checkpoints; run heavy model stages sequentially, with RAM/commit/VRAM preflight and abort thresholds.
2. Add current-contract lightweight regressions, run before fixing, then apply focused confirmed fixes and rerun affected tests.
3. Resume real Qwen at the resource-blocked cases once memory is safe; assess all 18 annotated cases. Keep raw outputs and provenance; no fallback counted as Qwen success.
4. Independently annotate selected existing images and controlled reference scenes; run actual cached CV inference.
5. Run actual three-candidate SDXL/CV pipeline with sequential seeds (limited run), inspect images and reports, then a bounded comparison separating prompt correction from seed effects if resources permit.
6. Verify backend/launcher/UI and regression suite; create English `PROJECT_TEST_REPORT.md` with evidence and explicit blocked/skipped coverage.

## Resumed checkpoint 2

- Current system headroom recovered: approximately 6.8 GiB available RAM, 15.4 GiB available commit; page file 15467 MiB. No unrelated processes stopped or OS settings changed.
- Added `run_stage.py`: saves resource samples and process status during each bounded stage, with low-memory abort and sequential heavy-model policy. Its initial probe used the default light preflight due to an argument parsing bug, corrected immediately; actual resource samples were still persisted.
- Real resumed Qwen inference completed for `A green bottle.` but both extraction attempts were rejected with invalid relationship endpoints. This is a real extraction failure, separate from the earlier memory block. Evidence: `nlp-resumed-probe.json`, `qwen-resumed-probe.log`, `qwen-resumed-probe-stage.json`.
- Added 25 independently specified schema/semantic regressions; before fixes: **11 passed, 14 failed** in 4.23 s. Evidence: `semantics-before.txt/xml`.
- Saved complete audit-start source text/hashes to `outputs/audit/source-before.json` (47 files), preserving pre-existing user changes.
- First production fix is diagnostic only: failed Qwen extraction now preserves the full audit in `SceneGraphError`, so raw model responses remain inspectable on bounded retry failure. NLP runner now saves error diagnostics and supports `--resume`.

Earlier working-tree changes predate the audit and must be preserved.

## Checkpoint 3: lightweight fixes and real baseline in progress

- Semantic tests after focused normalization, count/color grounding, same-class dependency grounding, relative-clause handling, positive-schema negation policy, article-only context equivalence, and cosmetic `placed` handling: **25 passed** (7.13 s), `semantics-after.txt/xml`.
- Added workflow/fault tests: before fix **6 passed, 1 failed**; after fix **7 passed** (0.28 s), `workflow-before/after.txt/xml`.
- Fixed confirmed partial-result loss when correction and its safe fallback both fail. Earlier candidates now return with explicit errors instead of losing the whole job. No unchanged failed prompt is generated.
- Fixed inspected GUI defects: supplied metadata was discarded, label incorrectly described fixed seeds, error-only scene payload could crash rendering, verification summary overclaimed completion, and fallback reasons were hidden. GUI layout and controls preserved.
- Real 18-case Qwen baseline is running sequentially in audit-owned process under `qwen-baseline-full-stage.json`; do not start another heavy test until its status is terminal. It imported the pre-fix extraction code, so its results are baseline despite concurrent on-disk edits.
- Raw baseline responses confirm schema-example contamination (invented wooden table, copied object names/IDs). Replaced concrete scene example with compact field-only instructions; corrected retries to expose actual validation reasons. This change still requires real inference verification.
- NLP runner corrected so generic schema/model failures on ambiguous inputs are NOT counted as successful ambiguity handling. Earlier baseline rejection rows must be reclassified using saved raw output; never present generic failures as semantic success.
- Visually reviewed contact sheet of existing outputs (12/30 images) and saved file mapping; choose independently annotated natural images for CV checks before running detector.

## Checkpoint 4: backend and model diagnosis

- Completed all 18 baseline Qwen cases (363.8 s) in `nlp-baseline-full.json`; no structured positive case matched its gold graph. Original rejection rows marked true by an older runner are NOT valid semantic success unless raw output proves deliberate clarification. Preserve original rows and correct interpretation in final metrics.
- Compact instruction-only pilot still failed 3/3: `nlp-after.json`. Four raw diagnostic prompts show plain QA succeeds while JSON/schema responses omit fields or invent structure: `qwen-schema-probes.json` (18.0 s).
- Four paired-example diagnostic probes in `qwen-fewshot-probes.json`: simple color graph succeeds, other graphs still include invalid relation labels or invented facts. Added two generic, paired examples to the existing instruction prompt for a bounded full regression; no model replacement or architecture change. Remaining limitations must be reported honestly.
- Added API/queue/GPU/native tokenizer tests: before fixes **16 passed, 1 failed**; after fixes plus fingerprint coverage test **18 passed** (6.55 s). Evidence `backend-before/after.txt/xml`.
- Confirmed API root cause: Pydantic includes an infinite rejected input in its error payload and Starlette refuses to JSON-encode it, producing 500 rather than 422. Added safe validation-error serialization. Also expanded source fingerprint to include validation/generation/CV/GPU sources.
- Independently annotated 4 natural reference images and a controlled shape fixture before CV inference; `tests/audit/cv_cases.json` and `run_cv.py`. These labels are not detector predictions.

## Checkpoint 5: full paired-example run complete

- Completed `qwen-fewshot-full` in **228.6 s**, all 18 rows saved in `nlp-fewshot-after.json`. This run used the paired examples and earlier grounding checks; the subsequently added missing-content/relation checks were not loaded into that process. Final instruction/guard behavior needs a targeted real regression, not another unchanged full baseline.
- Real output exposed omitted relations/objects/context being accepted as complete graphs. Added three regressions: before fix **25 passed, 3 failed** (`coverage-before`); now checking coverage of original substantive content and explicit dependency-grounded relations, plus conservative ambiguous-pronoun handling. Neutral positioned/located/placed grammar remains excluded only when linked to a spatial clause.
- Added 8 Node rendering-logic tests (mock DOM, not a real browser): **8 passed**, `frontend-unit.txt`.
- Confirmed no production CV thresholds, scoring weights or models have been changed.
- Next heavy stage: actual cached CV against independently annotated reference cases, sequentially under resource monitor.

## Checkpoint 6: CV and regression complete; feedback probe running

- `cv-real` completed: 5 real DINO/CLIP evaluations; all 10 annotated class counts matched; all 15 ground-truth instances localized IoU >= 0.5. Exact per-check results saved in `cv-real.json`; overlays saved for every case. Wrong direction correctly FAIL; missing/excess endpoint identities conservatively UNKNOWN; controlled left-of correctly PASS; city absence UNKNOWN. No CV code/threshold changes needed.
- Missing-content/relation and pronoun regressions now **29 passed**, `coverage-after.txt/xml`.
- Updated obsolete existing test assertions to the independently required current policy (uncertain nesting/missing evidence UNKNOWN, exactly three application candidates, existing offline evaluator has three legacy variants). Original baseline failures remain preserved. No production criterion was weakened.
- Full current Python suite: **75 passed**, 16.95 s. `regression.txt/xml`. Native SDXL positive/negative tokenizers were exercised without loading SDXL weights.
- `feedback-real` is the only heavy running stage. Uses actual CV wrong-direction evidence and independently validated gold graph to isolate Qwen optimization/correction; results saved incrementally in `feedback-real.json`.
- Created interim `PROJECT_TEST_REPORT.md`; replace interim sections with final evidence after actual SDXL/backend/GUI stages.

## Checkpoint 7: production code frozen for end-to-end run

- Actual original feedback: `feedback-real.json` (Qwen echoed input JSON / hit output budget; explicit fallbacks).
- Readable-input diagnostic: `feedback-plaintext.json` (91.1 s). Natural-language request plus paired output examples then tested in `feedback-final.json` (80.4 s): Qwen now returns plain scene text, but correction remains cosmetic and initial graph revalidation fails. Both are rejected with explicit fallback, not counted as successful Qwen corrections.
- Added 2 focused correction-request/duplicate/cosmetic tests, both passed.
- Added and reproduced a noun-identity hole (color word used as object name with actual noun hidden in attributes), then fixed original-noun grounding.
- Full final Python regression: **78 passed**, 17.09 s (`regression-final.txt/xml`). Production Qwen/validation/loop/API/frontend changes are now frozen pending actual end-to-end testing.
- Idle instrumented backend startup succeeded and was stopped before any SDXL inference to apply the confirmed correction-input fix; this is not an end-to-end generation result.
- Next: start `serve_e2e.py` under `run_stage.py` as label `e2e-actual`, use GUI for one job at 512x512, 30 steps, CFG 7.5, seeds 42/43/44, normal negative prompt. Transparent tracing records actual SDXL kwargs and cached model identities. Do not launch another model process concurrently.


## Checkpoint 8: user stopped live Computer Use

- Native Edge GUI was inspected (browser access host unavailable). Confirmed one workflow, correct base-seed label, prompt, negative prompt, steps 30, CFG 7.5, seed 42, and 512x512 dimensions.
- User pressed physical Escape during the attempted Generate click. Computer Use stopped immediately; no further UI actions performed.
- Saved `outputs/audit/ui-interruption.json`: {"requests": 0, "sdxl_calls": 0, "cv_calls": 0, "reason": "User stopped Computer Use with physical Escape before GUI submission was confirmed."}.
- If requests=0, idle audit-owned server was asked to shut down via its stop flag. No actual SDXL generation has been verified yet; do not claim end-to-end success.
- Next resume: inspect e2e-actual-stage.json/e2e-trace.json and server state; continue actual end-to-end testing through API if GUI control is not wanted, then optional one matched-seed control, launcher probes, final evidence/report. Do not rerun completed baseline/Qwen/CV suites unnecessarily.


## Checkpoint 9: model-only API run submitted

Latest scope: no more software tests, GUI edits, browser/Computer Use, installations or architecture changes. One actual backend API job submitted: a07f13c8708946b69f40818f58eac404. Original prompt: Two red apples to the left of a green bottle on a wooden table. Settings: 512x512, 30 steps, CFG 7.5, negative prompt blurry, low quality, distorted, watermark, seeds 42/43/44, verify=true. Submission saved to outputs/audit/api-run-ack.json. Only heavy stage is model-e2e-api; inspect e2e-state.json/e2e-trace.json and model-e2e-api-stage.json before any further action. No control.flag: exactly this three-image run; no extra control generation authorized in latest scope.

Independent pre-generation review saved to outputs/audit/independent-scene-review.json. Qwen understanding rejected twice (invented brown table / unsupported color), but existing validated rule fallback matches all original target facts. API job continues; no extra isolated generation needed unless it later blocks.

API run was aborted by the resource guard during attempt 1, before any saved candidate: {"api_job": "a07f13c8708946b69f40818f58eac404", "outcome": "aborted_by_resource_guard", "reason": "Low RAM and commit headroom; stopped audit-owned process tree", "last_state": {"stage": "loading_sdxl", "attempt": 1, "step": null, "steps": null, "message": "Preparing SDXL; first use may take longer"}, "sdxl_calls": [{"prompt": "Two red apples to the left of a green bottle on a wooden table.", "negative_prompt": "blurry, low quality, distorted, watermark", "num_inference_steps": 30, "guidance_scale": 7.5, "width": 512, "height": 512, "seed": 42, "generator_device": "cpu", "pipeline_identity": 2338279970608, "scheduler": "EulerDiscreteScheduler", "started": 1797384302.3851273}], "cv_calls": 0, "minimum_available_ram_gib": 0.429, "minimum_available_commit_gib": 0.927, "maximum_sampled_vram_mib": 4950}. Next: isolate SDXL in a fresh process without Qwen; generate exactly three images with independently validated original prompt, seeds42/43/44, then verify in separate CV process after generator exits. Full co-resident end-to-end run is BLOCKED by host RAM/commit; no hardware/architecture/model changes authorized.

## Checkpoint 10: actual isolated generation completed

Generated exactly three images using the unchanged validated original prompt, seeds42/43/44, 512x512, 30steps, CFG7.5, same negative prompt and Euler scheduler. outputs/audit/isolated-generation.json contains actual SDXL kwargs, metadata and paths; isolated-sdxl-stage.json contains memory monitoring. All three images independently inspected BEFORE new CV inference and recorded in manual-image-review.json: no image clearly satisfies the entire original scene. Seed42 has two clear green containers; seed43 has only one apple; seed44 has one apple to the right of the bottle. No further generation planned. Next: run actual CV on only these three new images in a fresh process, finalize model-focused report.

## Checkpoint 11: model-only phase completed

Actual CV completed on all three isolated images in a fresh process (isolated-cv.json). Independent manual full-scene adherence: 0/3. Scores seed42=0.286, seed43=0.571, seed44=0.0 (all UNKNOWN due ambiguous duplicates). Actual SDXL kwargs verified identical original positive/negative prompt, 30steps, CFG7.5, 512x512, Euler scheduler; seeds42/43/44 and same cached pipeline identity. These differences are seed variation, not Qwen improvement. API feedback run remained blocked by RAM/commit guard; isolated three-image run succeeded. Summary saved MODEL_PERFORMANCE_SUMMARY.json. No more tests, generation, model installation, browser work or code changes planned. Finalize PROJECT_TEST_REPORT.md and verify audit-owned processes have exited.

Final PROJECT_TEST_REPORT.md completed with actual API memory block, three isolated SDXL images and independent/manual-versus-CV attribution, verified prompts/seeds and prioritized model recommendations. Latest model-only scope complete; no additional generation/testing/installations/browser work.
