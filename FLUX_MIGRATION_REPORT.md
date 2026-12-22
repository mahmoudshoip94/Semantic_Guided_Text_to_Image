# FLUX.2 Klein 4B NF4 migration report

22 December 2026 - Windows - NVIDIA RTX 5050 Laptop GPU

## Checkpoint and architecture

The clean pre-migration commit is `50abeeca4e6439fb26e8bdcf65424881d32f00ad`, tagged `checkpoint-pre-flux-2026-12-22`.

The supplied Colab NF4 notebook was unavailable in the repository and nearby project files. The selected fallback is [hlhc/FLUX.2-klein-4B-bnb-4bit](https://huggingface.co/hlhc/FLUX.2-klein-4B-bnb-4bit), pinned at `199c1411ab9dc4111e9fe7e8e3dc3fc4e63c2648`. Its metadata declares the distilled `Flux2KleinPipeline`, `FlowMatchEulerDiscreteScheduler`, `Flux2Transformer2DModel`, Qwen3 causal text encoder and `AutoencoderKLFlux2`. Both transformer and text encoder declare double-quantized NF4 with bfloat16 compute. The safetensors headers contain 109 and 252 NF4 state entries respectively. All 12 required pipeline files completed caching (4.83 GB), without fetching full-precision model weights. The transformer, text encoder and VAE SHA-256 hashes match their Hugging Face ETags.

The active generator now loads this pre-quantized pipeline through Diffusers with automatic GPU residency or model CPU offload and VAE tiling. The token validator uses the Qwen3 chat template and enforces the native 512-token sequence limit. The default settings are 4 flow inference steps, scale 1.0, 768 x 768 and sequential seeds 42/43/44. Negative prompts are removed from active generation and preview contracts. The semantic-guidance workflow, original requirements, CV predicates, correction methods, ranking, three-candidate UI and API routes are carried forward.

Checkpoint cache files and generated images are ignored by Git. The earlier SDXL experiments are retained as historical evidence.

## Local software and CUDA compatibility

| Component | Observed in launcher environment |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU, 8151 MiB dedicated VRAM |
| Compute capability | 12.0 (Blackwell); Torch compiled with sm_120 |
| NVIDIA driver | 610.74 |
| Python | 3.12.10 |
| PyTorch / CUDA | 2.7.0+cu128 / 12.8 |
| Diffusers | 0.43.0 |
| Transformers | 5.27.0 |
| Accelerate | 1.16.0 |
| BitsAndBytes | 0.51.0 (installed for this migration) |
| Safetensors | 0.8.0 |

A real bitsandbytes NF4 layer was quantized with bfloat16 compute and double quantization on the RTX 5050. CUDA inference produced finite output. Accelerate's CPU offload hook moved the same layer back to CUDA and returned an identical output; it ended on CPU. The test verified uint8 packed storage and NF4 quant state. The native Klein pipeline and flow scheduler imported successfully. The exact FLUX tokenizer reported 27 tokens for the three-candidate smoke prompt including chat conditioning. `pip check` found no broken requirements. These measurements establish basic runtime compatibility. The completed transformer safetensors file has SHA-256 `cef148dda6860f07a7ffd83b47fb4feec4980c9bc5067f3087fb933a9778ba3b`, matching the Hub ETag. Existing lightweight software checks passed (78 Python checks and 8 Node DOM checks).

## Real end-to-end smoke check

The first real API request reached model loading, then failed because Transformers automatically attempted to fetch an optional Hub rotary kernel in offline mode. It saved no generation. The failure evidence is in `outputs/flux-smoke/initial-kernel-failure/`. The Qwen3 encoder is now loaded explicitly with native PyTorch SDPA, NF4 and optional Hub kernels disabled, then moved to CPU before loading the flow transformer. The second real API run loaded the NF4 pipeline and entered Qwen3 conditioning. The resource guard ended it before any image was saved: 0.256 GiB available physical RAM, 0.701 GiB commit headroom, 5.815 GiB backend working set and 2686 MiB sampled VRAM. Data are in `outputs/flux-smoke/cpu-offload-memory-abort/`. This demonstrated host-memory pressure from CPU offload. The loader now uses resident GPU weights on the RTX 5050 when at least 6.5 GiB VRAM is free; CV is routed to CPU when system or GPU headroom is limited. The third API request lost its HTTP connection during preparation. The backend log did not capture a Python exception. The monitor originally terminated its server when polling failed. Evidence is in `outputs/flux-smoke/gpu-resident-connection-loss/`. The smoke monitor now retries transient HTTP failures and enables Python crash diagnostics. Preliminary Colab values provided by the project owner were 9/9 generated images, 8/9 manually correct, 6.72 seconds per image and approximately 5.87 GiB peak allocated VRAM.


### Direct local generation

The actual GPU-resident FLUX pipeline completed a 768 x 768 image at seed 42 using four steps, guidance 1.0 and the original apple/bottle prompt. Native generation took 7.12 seconds (46.88 seconds including initial model preparation). PyTorch peak allocated VRAM was 5991.8 MiB (5.85 GiB), peak reserved was 7034 MiB (6.87 GiB), and peak process working set was 2727.5 MiB. Periodic samples showed a minimum of 3.796 GiB available RAM and 2.423 GiB commit headroom. The generated image shows two separately recognizable red apples to the left of a single green bottle on a wooden table. The manual composition check passed. See [image](outputs/flux_42_34061bc8.png), [generation details](outputs/flux-smoke/direct-inference.json), and [resource samples](outputs/audit/flux-direct-inference-stage.json). The generation process exited and dedicated VRAM returned to zero. The final integrated API run also completed successfully.

## Final integrated Windows smoke run

**Completed successfully.** Real API job `97850e710be34ba3b51133f4723781af` generated and verified all three candidates, performed the initial optimization and two subsequent prompt review/correction stages, and ranked the results. The backend reported zero errors and no partial result. The API served the actual frontend and current contract. The run used the offline model cache throughout.

Original and actual generation prompt for all candidates:

> Two red apples to the left of a green bottle on a wooden table.

The independently specified requirements were two red apples, one green bottle, apples to the left of the bottle, and a wooden table. All three images satisfy the complete scene on manual inspection. Seed 44 has one partially occluded but recognizable second apple.

| Seed | Image | FLUX call | Total generation including preparation | CV adherence | CLIP | Verified |
|---:|---|---:|---:|---:|---:|---|
| 42 | [Image](outputs/flux_42_3f4ffd4d.png) | 6.98 s | 18.82 s | 5/7 (71.4%) | 33.83 | Yes |
| 43 | [Image](outputs/flux_43_92982f41.png) | 5.21 s | 14.54 s | 7/7 (100%) | 35.76 | Yes |
| 44 | [Image](outputs/flux_44_c4a24ba0.png) | 5.18 s | 14.47 s | 5/7 (71.4%) | 34.77 | Yes |

- **Manual full-scene adherence: 3/3.** Each image is 768 x 768, and every actual pipeline call used 4 inference steps, scale 1.0, the pinned NF4 model and a fresh CPU random generator. The mean pipeline-call time was **5.79 seconds**. The full semantic workflow took **499.78 seconds** (8 min 20 s), including CPU Qwen understanding, revalidation, CV, memory-pressure eviction and model preparation.
- **Best candidate: seed 43 (attempt 2).** All seven supported checks passed. The detector and CLIP both ran on CPU because of host/GPU headroom. Seeds 42 and 44 had five PASS checks and two UNKNOWN checks for bottle color and the dependent spatial relation. The green glass bottle reflected yellow surroundings, creating ambiguous color evidence. Both apple instances and bottle count were verified for every image. The wood context was retained but is outside supported CV verification.
- **Reproducibility:** the isolated and integrated seed 42 PNGs were byte-identical (SHA-256 `134c0907a6066456e825e176428274081cc27cf486985e79d110cbd6ab28be18`).
- **Correction:** Qwen2.5 understanding rejected two proposals, and the validated rule fallback recovered the correct graph. The initial optimization and both inter-image reviews ran real Qwen inference, with two rejected proposals each. The guard rejected malformed relationship types during graph revalidation. There were no confirmed visual FAIL checks in this run, so the existing audited direct fallback reused the valid original prompt. The generations show improved composition relative to the historical baseline on this scene. They do not demonstrate improvement caused by a Qwen rewrite.
- **Memory strategy:** FLUX used the GPU-resident NF4 mode. Grounding DINO and CLIP used CPU verification. The memory-pressure policy released cached weights between attempts as needed, causing the three pipeline loads from the existing disk cache. This prevented the host-commit exhaustion observed with model CPU offload in the earlier attempt.

### Actual resource usage

| Measurement | Result |
|---|---:|
| Maximum PyTorch allocated VRAM across three calls | 5994.7 MiB (5.85 GiB) |
| Maximum PyTorch reserved VRAM | 7034 MiB (6.87 GiB) |
| Maximum periodically sampled NVIDIA dedicated VRAM | 7126 / 8151 MiB (6.96 GiB) |
| Maximum periodically sampled system RAM used | 14.510 / 15.715 GiB |
| Maximum periodically sampled backend working set | 4.893 GiB |
| Highest process peak working set reported by generation metadata | 5421.8 MiB (5.29 GiB) |
| Minimum available physical RAM | 1.204 GiB |
| Minimum available commit headroom | 1.241 GiB |

Periodic system samples may miss instantaneous peaks. The recorded PyTorch allocator peaks include generation and model preparation. All smoke processes exited after completion. Dedicated VRAM returned to 0 MiB and port 8000 was free.

### Remaining limitations

The existing Qwen2.5-0.5B semantic model remains the main latency bottleneck and can reject plausible paraphrases during graph revalidation. The final run had no confirmed visual failures to target with a corrective rewrite. The CV verifier correctly retained UNKNOWN for ambiguous color evidence. The target 768 x 768 configuration is verified on this machine with the observed background memory usage. Other resolutions and scenes have not been measured in this migration. This one scene and three seeds constitute a local smoke check rather than a general model benchmark.

[Final run JSON](outputs/flux-smoke/result.json) | [resource samples](outputs/flux-smoke/resource-report.json) | [server log](outputs/flux-smoke/server.log).

## Launch

Run `.\run.bat` from the project root. The launcher uses the existing backend virtual environment and opens the Studio at http://127.0.0.1:8000. The pinned quantized checkpoint is already cached locally. No new model weights or generated output files are tracked by Git.
