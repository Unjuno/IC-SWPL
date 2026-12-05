# IC-SWPL Qwen progress

## Current state (2026-12-05)

- The Qwen implementation and Colab/local handoff are prepared. `notebooks/03_development.ipynb` runs the model smoke, train-only performance profile, and controller training on Colab; task scoring and analysis remain local. The notebook packages completed model artifacts and the exact train/dev data for local evaluation.
- The CPU-only lock/setup change (`0174c17`) is already committed to `main`; it is not a remaining gate.
- Training optimization is not yet demonstrated on Qwen hardware. Static hot-path reductions are implemented and CPU-tested, but no GPU F1 smoke, candidate timing/VRAM profile, or measured optimization decision exists. Do not describe the Qwen model path as hardware-optimized or ready for a main training run yet.
- Source audit of `src.run.profile_training` confirms the planned optimizer profile reads only the train split, reuses fixed seed-selected eligible examples/controller initialization across candidates, records timing/VRAM/numeric diagnostics, and does not call a task scorer or save a training checkpoint. The candidates update only transient in-process controllers. This establishes code path intent, not actual kernel dispatch or performance; details and limitations are in `PRETRAIN_OPTIMIZATION.md`.
- The Colab recovery cell now labels its `--resume-from` path as best-effort continuation from a checksum-valid optimizer-update boundary and states that it is not an exact resume. It also distinguishes the inference-only final controller artifact from optimizer-bearing training snapshots.
- No Qwen checkpoint/data download or Qwen model-load/F1/profile/training/development evaluation/confirmation run has occurred in this phase. Existing pilot results remain untouched.
- Local evaluation environment preflight now passes in a dedicated WSL Linux-filesystem venv: Python 3.12.3, PyTorch 2.6.0+cu124, Transformers 4.52.4, CUDA 12.4, RTX 4060 (8,188 MiB), BF16 available. `pip check` and `src.preflight --backend local-cuda` passed with lock SHA `739eaaf7026bcdfaa79b6b68c41d52856b91d707374b3e7d2be21932484d41f9`; all 137 existing Qwen CPU/fixture tests also passed in this CUDA-enabled environment. This validates the local environment and fixture suite only, not Qwen integration or model performance.
- The checkout is on `/mnt/c`, whose filesystem has only about 602 MiB free. The `.venv-local-cuda` under the checkout contains CPU PyTorch despite the local-CUDA lock. Keep CUDA environments on the WSL native filesystem (the verified venv is under `/home/user/.venvs/`) and keep model/data artifacts off the nearly full Windows volume.
- Local-evaluation instructions now place the handoff files, clean revision-matched clone, Hugging Face cache, and evaluation outputs on WSL's Linux filesystem. They derive the training commit from the transfer manifest, validate its format, verify archive/member checksums with code from that commit, compare the verified manifest commit to `HEAD`, and only then extract. The handoff-only/preflight commands are separate from the later approved dev-evaluation command; both shell blocks passed `bash -n`. No real handoff archive has yet been received or evaluated.
- The handoff verifier now rejects malformed manifest entries/checksums, duplicate ZIP member names, Unix symlink/non-regular members, manifest-vs-embedded run provenance mismatch, and run-vs-checkpoint provenance mismatch before extraction. Synthetic handoff tests cover these cases; real Drive/browser archives have not been received.
- Handoff fixture now adds dummy `training_state.pt`, checksum sidecar, and `train_metrics.jsonl` beside the controller; it asserts the exact 13-file SWPL archive set needed by local evaluation and confirms those optimizer/log artifacts are omitted. This guards against losing required provenance or transferring non-handoff training state.
- A current local-only timing audit update records whole-process wall time and uses development evaluation artifacts to derive job overhead from process time minus the sum of completed shard loop times. Child shard provenance, status, timing records and completed index coverage are checked and hashed. Training setup plus final-save timing remains the separate training overhead candidate.
- A clean Linux CPU-only PyTorch 2.6.0+cpu virtual environment with the pinned project dependencies completed the entire Qwen suite: 137 passed. This provides stronger evidence than the earlier partial Windows suite, but remains CPU/fixture evidence and does not validate CUDA or pretrained Qwen integration.
- The `cpu` setup path previously asked PyPI's default index for `torch==2.6.0+cpu`, which cannot resolve that build. It now pins the official CPython 3.12/Linux x86_64 CPU wheel by direct URL and SHA-256, uses uv to compile the lock, and rejects other Python minors. The generated lock was installed into an isolated Linux venv and passed CPU preflight.
- `confirmation_budget.job_overhead_seconds` remains a review-only estimate. It requires completed representative development artifacts, added runtime/storage margin, and researcher review before a confirmation plan is fixed. Do not infer a confirmation budget from synthetic tests or the current timing fixtures.

## Verification evidence

- Targeted `test_timing_audit.py`: 4 passed on Windows Python 3.11.
- Linux CPU lock resolution completed in 34 seconds. A brand-new isolated venv installed solely from the generated lock; `pip check` and `src.preflight --backend cpu` passed for Python 3.12.3, PyTorch 2.6.0+cpu, Transformers 4.52.4, datasets 3.6.0, NumPy 2.3.5, safetensors 0.6.2, pytest 8.3.5.
- Local CUDA environment preflight: `setup_env.sh install local-cuda` using `QWEN_VENV_DIR=/home/user/.venvs/ic-swpl-local-cuda` passed; `pip check` and `src.preflight --backend local-cuda` reported PyTorch 2.6.0+cu124, CUDA 12.4, RTX 4060 with 8,188 MiB, and BF16 support. No model or dataset was downloaded and no model forward was run.
- The existing Qwen test suite in that CUDA-enabled WSL environment: 137 passed in 4.54s. The tests/fixtures do not load pretrained Qwen; this is not the F1 acceptance run.
- Notebook/recovery contract tests after clarifying the recovery cell: `tests/test_colab_sync.py`, 10 passed in 1.41s in the same WSL environment. This checks notebook gating/preview fixtures, not Colab runtime persistence.
- Latest handoff verifier regression: `tests/test_handoff.py`, 18 passed; full Qwen CPU/fixture suite in the CUDA-enabled WSL venv, 141 passed in 4.20s. These tests use synthetic artifacts and do not validate Colab Drive or a real Qwen model.
- Full Qwen suite in the clean locked Linux CPU environment: 137 passed in 3.85s. `compileall` passed. Targeted timing audit tests also passed: 4 passed on Windows Python 3.11.
- A full Windows collection remains unavailable: Transformers is absent from the Windows interpreter, and POSIX-style fsync on read-only handles fails in Windows handoff/resume fixtures. The Linux run covers these CPU fixtures; neither result validates CUDA/pretrained Qwen integration.

## Remaining gates

1. On an authorized Colab GPU runtime, validate the pinned Qwen revision, CUDA path, numerical invariants, peak VRAM, and one model request/update. This gate is unrun; no model or dataset has been downloaded in this phase.
2. After the F1 gate, run the predeclared train-only candidate profile on that exact runtime, inspect timing, numerical deltas, failures and VRAM headroom, then commit a reasoned optimization decision before development training.
3. Build/train only within the separately approved compute budget; hand off completed model artifacts and train/dev provenance to the local machine for task evaluation.
4. Use local development results and measured resource records to choose comparisons and budgets. Fix and approve the independent confirmation plan before accessing official test data.
5. Execute confirmation, analyze uncertainty and limitations, and preserve all outcomes and lightweight provenance in Git.

## Evaluation location audit

- Source inspection of `notebooks/03_development.ipynb` found no evaluation CLI invocation. Its final artifact handoff is limited to completed training output and corresponding train/dev data. Local evaluation commands and validation requirements are documented in `RUNBOOK.md`.
- This is a code/documentation audit only. It does not establish that Colab execution, artifact transfer, or local evaluation has worked end to end.
