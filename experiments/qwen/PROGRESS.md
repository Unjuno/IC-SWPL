# IC-SWPL Qwen progress

## Current state (2026-12-05)

- The Qwen implementation and Colab/local handoff are prepared. Training, model generation and evaluation optimization work continues before any experiment is started.
- No Qwen checkpoint/data download, GPU model check, profile, training, development evaluation or confirmation test has run in this phase. Existing pilot results remain untouched.
- A current local-only timing audit update records whole-process wall time and uses development evaluation artifacts to derive job overhead from process time minus the sum of completed shard loop times. Child shard provenance, status, timing records and completed index coverage are checked and hashed. Training setup plus final-save timing remains the separate training overhead candidate.
- `confirmation_budget.job_overhead_seconds` remains a review-only estimate. It requires completed representative development artifacts, added runtime/storage margin, and researcher review before a confirmation plan is fixed. Do not infer a confirmation budget from synthetic tests or the current timing fixtures.

## Verification evidence

- Targeted `test_timing_audit.py`: 4 passed on Windows Python 3.11.
- CPU test suite excluding Qwen Transformers integration, Windows-incompatible handoff fsync, and resume checkpoint fsync modules: 114 passed.
- Full available test collection is not clean on this Windows host: Transformers is not installed for `test_attention_backend.py`; POSIX-style fsync on read-only handles fails in handoff/resume tests. These are environment/platform blockers, not evidence of Qwen GPU compatibility.
- `git diff --check` passed before the latest small metadata addition; rerun before commit.

## Remaining gates

1. Run the complete CPU/integration suite in the pinned Linux environment, including handoff and resume checks.
2. Validate the Qwen model, CUDA path, numerical invariants, peak VRAM, and one update/request on the authorized execution host.
3. Profile real training candidates and commit a reviewed optimization decision before building the development model.
4. Run development comparisons, derive measured timing/compute bounds, then fix and approve an independent confirmation plan.
5. Execute confirmation, analyze uncertainty and limitations, and preserve all outcomes and lightweight provenance in Git.
