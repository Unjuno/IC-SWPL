# Qwen3-4B normal-development execution plan

Stage16 lost part of its runtime evidence. Stage17 completed a fresh L4 profile. The first normal launch failed before any optimizer update when the generated command used the wrong interpreter. The matrix fix and F1 mask change altered the code fingerprint. R15 completed a fresh [integration check on a dedicated T4](results/normal_t4_emulated_r15/README.md). Historical runs and ledgers stay untouched. All runtime limits below are cooperative.

## R15 operating conditions

The T4 runs BF16 through explicit emulation. The profile clock includes acquisition and starts with the original 14,400 s ceiling. A T4 training scope for one seed has its own ledger, 9,900 s per arm, 49,500 s of command reservations and 58,500 s total. At the observed account rate of 1.32 CU/hour, the profile and seed ceilings correspond to 5.28 and 21.45 CU respectively if the rate is constant throughout. These products are planning limits. Record actual elapsed times and observed account balances separately. The shorter L4 budgets below apply to native BF16.

The review compares both timed updates against the matching reference updates. Both ratios for a replacement must exceed one plus the reference range divided by its median. A candidate must have two successful measurements and peak reserved memory at most 90% of available device VRAM. Check gradient norm, diagnostic loss, repeat reproducibility and actual parameter update differences. Prefer keeping the reference attention and optimizer backends when a chunk change alone produces the measured improvement at comparable timing. Preserve all failures. No development score enters this decision.

The [first local comparison](LOCAL_EVAL_RUNBOOK.md#separate-r15-development-subset) uses a fixed development subset because the one-seed full matrix projects to over 37 CPU hours. Run the eight conditions on identical inputs. Keep the remaining development data and all official test splits out of this small comparison. The separate full evaluation and independent confirmation require their own evidence.

## Research boundary

This stage uses pinned Qwen3-4B and its train/dev splits. The input-conditioned controller is trained against the frozen pretrained base. Each input gets one effective-weight draw held fixed for its full generation. Main development arms are correlated IC-SWPL, its independent and expected-weight controls, deterministic input-conditioned correction, and LoRA. No answer-conditioned selection, best-of-N, voting, or official test data is used.

The ordinary full-model SFT arm is a separate series and is not included in the controller-profile sequence below. Its optimizer-memory feasibility and budget require a separate preflight/approval. `LOCAL_EVAL_RUNBOOK.md` implements a BF16-preserving CPU evaluation path as the primary local condition and FP32 as an optional sensitivity condition; neither has measured end-to-end inference throughput or artifact transfer for the normal arms, and local evaluation still needs its own approved budget.

## Stage A — profile the normal training shape

Use `normal_f3_profile` ledger order: `f1_smoke` (2,700 s), then `f3_profile` (3,600 s). Both use the exact pinned normal config (BF16 or explicit FP32) and the same runtime identity. The normal profile compares the measured chunk/recompute, AdamW, and attention candidates at `grad_accum=16` and `max_tokens=512`; do not reuse the minimum-profile result. Stage15's minimum profile took 540 s for the same 16 candidates × (one warmup + two measured updates) at accumulation 4. Linear accumulation scaling gives a 2,160 s candidate for the normal profile; 3,600 s leaves 67% margin for the larger shape/runtime variance. This is still an extrapolation; if the profile does not complete, preserve it and review a fresh scope.

Candidate scope arithmetic:

- Total ceiling: 14,400 s (4 h).
- Job reservations: 6,300 s (105 min).
- Setup and model/data preparation minimum: 4,200 s (70 min); bounded allocation monitoring up to 1,800 s (30 min); shutdown audit 900 s; 1,200 s remaining slack.
- Shutdown reserve: 900 s (15 min).

After profile review, commit the selected four settings and the hash-bound decision. Training requires a clean checkout after that commit.

## Stage B — native BF16 training, one seed per scope

The `normal_f3_seed_101`, `_102`, and `_103` ledgers each allow the five trainable primary arms in fixed order: `swpl_corr`, `swpl_ind`, `swpl_static`, `det`, `lora`. Each is one 100-update run with a 7,200 s cooperative deadline, executed through `src.checkpoint_watch`. The earlier 5,400 s/arm estimate extrapolated Stage15's 10-update minimum and is superseded by the direct Stage16 normal-shape profile: the selected candidate measured 21.595 s/update, or about 2,160 s/100 updates. The five arm types were not individually trained/profiled end-to-end, so retain 7,200 s as the per-arm stop ceiling until their full-run timings are observed. One scope reserves 36,000 s of job deadlines and requires exactly one seed. The matrix generator refuses mixed seeds, missing arms, noncanonical normal configs, or a config whose four profile choices do not match the reviewed decision.

Per-seed candidate scope:

- Total ceiling: 45,000 s (12.5 h).
- Job reservations: 36,000 s (10 h).
- Setup and model/data preparation minimum: 4,200 s (70 min); bounded allocation monitoring up to 1,800 s (30 min) is part of the 8,100 s pre-job remainder; shutdown audit 900 s; 2,100 s remaining slack.
- Shutdown reserve: 900 s (15 min).

The historical Stage17 candidate took 21.901 and 21.874 seconds per measured update on an L4. Multiplying the mean by 100 gives about 2,189 seconds before training-specific overhead. Do not project these observations onto another GPU without a fresh profile. The per-arm cooperative limit is 7,200 seconds.

Across Stage A and three seed scopes, the candidate ceilings sum to 149,400 s (41.5 h): 114,300 s of cooperative job reservations, 16,800 s of setup minimums, up to 7,200 s of maximum allocation monitoring, 3,600 s of shutdown reserves, plus 7,500 s of scope slack. This ceiling is not an instruction to run all seeds: use actual CU balance/rate and measured training timing to decide whether another seed is affordable. It is not evidence that runs will fit or that the provider will allocate the GPU.

## Remaining work before this stage can run

- Preserve earlier evidence. Use distinct output directories and approval ledgers for fresh launches. Recovery of a running record still requires source shutdown confirmation.
- `notebooks/06_normal_development.ipynb` provides a disabled profile and per-seed path with separate ledgers, CUDA preflight, watched commands, per-update checkpoints, independent restore audits and verified handoff. Its training-stage path is statically compiled/tested only; Colab execution remains unverified.
- Define the full SFT training/memory gate and normal local-evaluation budget/ledger.
- Bind each stage to the approved existing CU balance. Check actual account-wide drain and the stage time limits. Do not purchase additional units or attach to unrelated sessions.
- Measure the F1, profile, training, checkpoint I/O, setup/download, and local evaluation times/peak memory. Replace these static reservations only after evidence and review.

## Local scoring path status

- `src.matrix` and `src.run` now support one fixed-baseline scope plus one seven-method scope per trained seed. Frozen baseline is evaluated once rather than repeated for all three seeds; both correlation ablations reuse the correlated controller checkpoint.
- `notebooks/_qwen_handoff.py` can now verify and safely extract a packaged handoff into a new local directory, with per-file size/hash rechecks and atomic publication.
- Local scoring preserves BF16 for the primary comparison; FP32 is a separate sensitivity condition. Per-job deadlines must be measured and explicitly approved; the code's 2,700-second minimum is not evidence that an arm fits.
- The minimum R7 transfer and local BF16 scoring completed. The [local runbook](LOCAL_EVAL_RUNBOOK.md) gives separate projections for the full matrix, with one shared fixed baseline.

The [results log](RESULTS.md) distinguishes historical measurements from pending work.
