# T4 Qwen3-4B implementation and compute profile (R6)

This directory preserves a GPU integration check and a throughput-only profile. It contains no task-efficacy evaluation and must not be interpreted as evidence that IC-SWPL improves GSM8K or ARC.

## Provenance

- Colab CLI session: `ic-swpl-qwen3-4b-normal-train-seed101-t4-20261212T000000Z-r6` (only the dedicated R6 runtime was used)
- Repository commit used by the run: `a7f62cad3b1e53a79c088d121255235d5335d46e`
- Model: `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c`
- Data: GSM8K and ARC-Challenge train/dev revisions recorded in `manifest.json`; official test splits were not accessed.
- Runtime: Tesla T4, 15 GiB VRAM, compute capability 7.5, Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.52.4.
- PyTorch returned `bf16_supported=true`, but native BF16 support is false on this T4. The run explicitly enabled BF16 emulation; it is a distinct precision/performance condition.
- Model snapshot: 3 safetensors shards, 8,044,982,000 bytes. `verified_manifest.json` records each shard's SHA-256 and verifies every shard's tensor keys against the index. Tokenizer loaded with local-only mode.

## F1 integration check

`summary.json` records `zero_exact`, `cache_greedy_equal`, `input_conditioning_changes`, `generation_weight_fixed`, `controller_gradient_finite`, and `base_frozen` as true. Cached and uncached greedy sequences matched across three generated positions. The unrounded perturbation maximum was 0.00048828125 against a cap of 0.0011485915631055832. The base model hash matched across smoke and profile.

## Compute profile

`profile_results.json` is `complete_with_failures`: all 12 recomputation-enabled parameter/backend candidates completed both measured updates. Four no-recomputation candidate families failed during warmup with CUDA OOM and were skipped on repeat; these failures are retained. The selected configuration is chunk 131072, recomputation enabled, default AdamW, SDPA. Its two measured updates took 78.5958 s and 78.6105 s for 16 micro-forwards each, with peak reserved memory 9,653,190,656 bytes (61.73% of the 15,637,086,208-byte device). Paired speedups against the 65536 reference were 1.0140x and 1.0113x, exceeding the 0.247% baseline repeat spread. The repeated controller update matched exactly; the selected update's max absolute difference from the reference was 1.1921e-7.

`optimization_decision.t4-emulated.json` binds this decision to the profile digest and profiled commit. This measurement supports an implementation setting only. It does not measure learning quality or justify the 100-update experiment by itself.

## Artifacts

- `profile_results.json`: every measured and failed profile candidate
- `profile_inputs.json`, `environment.json`, `colab_environment.json`: input, GPU, and software provenance
- `verified_manifest.json`: immutable model snapshot receipt
- `summary.json`, `status.json`: F1 checks and terminal run state
- `manifest.json`, `dedup_audit.json`: train/dev data provenance and split audit
- `preflight.json`: CUDA kernel smoke result
- `f1_smoke_*`, `f3_profile_*`: watcher records and logs
- `run.json`, approval ledger JSON: command and budget provenance

The large model weights remain outside Git. The model snapshot receipt is committed here; the actual 8.04 GB files remain in the runtime cache until copied to persistent local storage.
