# IC-SWPL Qwen progress

## Current state (2026-12-05)

- The Qwen implementation and Colab/local handoff are prepared. Training, model generation and evaluation optimization work continues before any experiment is started.
- No Qwen checkpoint/data download, GPU model check, profile, training, development evaluation or confirmation test has run in this phase. Existing pilot results remain untouched.
- A current local-only timing audit update records whole-process wall time and uses development evaluation artifacts to derive job overhead from process time minus the sum of completed shard loop times. Child shard provenance, status, timing records and completed index coverage are checked and hashed. Training setup plus final-save timing remains the separate training overhead candidate.
- A clean Linux CPU-only PyTorch 2.6.0+cpu virtual environment with the pinned project dependencies completed the entire Qwen suite: 137 passed. This provides stronger evidence than the earlier partial Windows suite, but remains CPU/fixture evidence and does not validate CUDA or pretrained Qwen integration.
- The `cpu` setup path previously asked PyPI's default index for `torch==2.6.0+cpu`, which cannot resolve that build. It now pins the official CPython 3.12/Linux x86_64 CPU wheel by direct URL and SHA-256, uses uv to compile the lock, and rejects other Python minors. The generated lock was installed into an isolated Linux venv and passed CPU preflight.
- `confirmation_budget.job_overhead_seconds` remains a review-only estimate. It requires completed representative development artifacts, added runtime/storage margin, and researcher review before a confirmation plan is fixed. Do not infer a confirmation budget from synthetic tests or the current timing fixtures.

## Verification evidence

- Targeted `test_timing_audit.py`: 4 passed on Windows Python 3.11.
- Linux CPU lock resolution completed in 34 seconds. A brand-new isolated venv installed solely from the generated lock; `pip check` and `src.preflight --backend cpu` passed for Python 3.12.3, PyTorch 2.6.0+cpu, Transformers 4.52.4, datasets 3.6.0, NumPy 2.3.5, safetensors 0.6.2, pytest 8.3.5.
- Full Qwen suite in the clean locked Linux CPU environment: 137 passed in 3.85s. `compileall` passed. Targeted timing audit tests also passed: 4 passed on Windows Python 3.11.
- A full Windows collection remains unavailable: Transformers is absent from the Windows interpreter, and POSIX-style fsync on read-only handles fails in Windows handoff/resume fixtures. The Linux run covers these CPU fixtures; neither result validates CUDA/pretrained Qwen integration.

## Remaining gates

1. Commit the now tested CPU lock, runtime record, setup path and progress evidence.
2. Validate the Qwen model, CUDA path, numerical invariants, peak VRAM, and one update/request on the authorized execution host.
3. Profile real training candidates and commit a reviewed optimization decision before building the development model.
4. Run development comparisons, derive measured timing/compute bounds, then fix and approve an independent confirmation plan.
5. Execute confirmation, analyze uncertainty and limitations, and preserve all outcomes and lightweight provenance in Git.
