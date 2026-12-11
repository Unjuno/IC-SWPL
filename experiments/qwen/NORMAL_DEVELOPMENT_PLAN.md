# Qwen3-4B normal-development execution plan

Status: Stage16 normal-shape profile completed on dedicated L4 in 1,931.7 s; all 16 candidates × 2 measured updates completed. The watcher reports exit 0, but the runtime disappeared before ledger/full artifact/shutdown audit recovery. CLI now reports the exact dedicated session not found and the researcher stop confirmation is pending. The reviewed optimized config/decision is committed; normal training has not started. All ceilings below are cooperative deadlines, not provider-enforced limits or price quotes.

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

## Stage B — primary training, one seed per scope

The `normal_f3_seed_101`, `_102`, and `_103` ledgers each allow the five trainable primary arms in fixed order: `swpl_corr`, `swpl_ind`, `swpl_static`, `det`, `lora`. Each is one 100-update run with a 7,200 s cooperative deadline, executed through `src.checkpoint_watch`. The earlier 5,400 s/arm estimate extrapolated Stage15's 10-update minimum and is superseded by the direct Stage16 normal-shape profile: the selected candidate measured 21.595 s/update, or about 2,160 s/100 updates. The five arm types were not individually trained/profiled end-to-end, so retain 7,200 s as the per-arm stop ceiling until their full-run timings are observed. One scope reserves 36,000 s of job deadlines and requires exactly one seed. The matrix generator refuses mixed seeds, missing arms, noncanonical normal configs, or a config whose four profile choices do not match the reviewed decision.

Per-seed candidate scope:

- Total ceiling: 45,000 s (12.5 h).
- Job reservations: 36,000 s (10 h).
- Setup and model/data preparation minimum: 4,200 s (70 min); bounded allocation monitoring up to 1,800 s (30 min) is part of the 8,100 s pre-job remainder; shutdown audit 900 s; 2,100 s remaining slack.
- Shutdown reserve: 900 s (15 min).

The direct normal-shape profile is about 21.6 s per measured optimizer update for the selected candidate; this implies about 2,160 s for 100 updates before between-run overhead. This is a profile extrapolation, not training throughput evidence. The 7,200 s arm deadline remains the cooperative cap until a complete arm is measured.

Across Stage A and three seed scopes, the candidate ceilings sum to 149,400 s (41.5 h): 114,300 s of cooperative job reservations, 16,800 s of setup minimums, up to 7,200 s of maximum allocation monitoring, 3,600 s of shutdown reserves, plus 7,500 s of scope slack. This ceiling is not an instruction to run all seeds: use actual CU balance/rate and measured training timing to decide whether another seed is affordable. It is not evidence that runs will fit or that the provider will allocate the GPU.

## Remaining work before this stage can run

- Recover the complete profile runtime ledger/full artifact handoff if available; until the researcher confirms that the exact source runtime stopped, do not mutate its run or ledger or allocate a recovery runtime.
- `notebooks/06_normal_development.ipynb` provides a disabled profile and per-seed path with separate ledgers, CUDA preflight, watched commands, per-update checkpoints, independent restore audits and verified handoff. Its training-stage path is statically compiled/tested only; Colab execution remains unverified.
- Define the full SFT training/memory gate and normal local-evaluation budget/ledger.
- Obtain a new dedicated GPU/runtime approval covering the chosen stage(s), actual GPU, runtime ceiling, and cost/CU ceiling. The historical refused L4 scope is expired.
- Measure the F1, profile, training, checkpoint I/O, setup/download, and local evaluation times/peak memory. Replace these static reservations only after evidence and review.

## Local scoring path status

- `src.matrix` and `src.run` now support one fixed-baseline scope plus one seven-method scope per trained seed. Frozen baseline is evaluated once rather than repeated for all three seeds; both correlation ablations reuse the correlated controller checkpoint.
- `notebooks/_qwen_handoff.py` can now verify and safely extract a packaged handoff into a new local directory, with per-file size/hash rechecks and atomic publication.
- Local scoring preserves BF16 for the primary comparison; FP32 is a separate sensitivity condition. Per-job deadlines must be measured and explicitly approved; the code's 2,700-second minimum is not evidence that an arm fits.
- CPU fixture coverage passed, but Qwen load, local runtime, memory, artifact transfer, and any score remain unverified. See `LOCAL_EVAL_RUNBOOK.md`.

No GPU/model/data operation has been started by this planning change or by Notebook 06 preparation.
