# Normal-development local evaluation runbook

Status: implemented and CPU/fixture-tested; a pinned Qwen3-4B BF16 CPU load-only preparation probe succeeded, but no model forward, generation, scoring, or local evaluation has run. This runbook describes a later, separately approved local CPU evaluation. It does not authorize evaluation, model download, or GPU work.

## Scope and design

The training artifact is produced on a dedicated Colab run and evaluated on the researcher's local machine. The primary configuration is the pinned Qwen3-4B development config. Evaluation uses CPU FP32 as a sensitivity condition distinct from BF16 training. Each generated answer uses one weight draw, held fixed for that answer; answers are scored individually without averaging, voting, or best-of-N selection.

The fixed Qwen baseline runs once at seed 101. Each trained seed (101, 102, 103) has seven arms: correlated IC-SWPL, trained independent and static controls, deterministic correction, LoRA, and correlated-controller inference with correlation removed or expected weights. The last two reuse the correlated controller checkpoint. This is 22 evaluation jobs total (one fixed baseline plus 7 × 3 trained-arm jobs), each with 128 development examples per task and four draws. With two tasks and a 32-token output cap, the static upper bound is 1,024 generations and 32,768 generated tokens per arm; early EOS may reduce generated tokens. This is workload arithmetic, not a runtime estimate.

## Before evaluating

1. Confirm the Colab training run is complete and stop-safe according to its CLI checkpoint audit, independent watcher restore audit, Notebook shutdown audit, and approval ledger. Do not treat an intermediate optimizer-state file as a completed inference artifact.
2. Package each completed run and its exact train/dev data with `notebooks/_qwen_handoff.py pack`; verify each `.zip` and `.manifest.json` pair. Transfer them to local storage outside Git.
3. Use a clean checkout of the exact training commit recorded in each handoff. The local evaluation guard checks the model/config/code/data provenance; do not modify the training config or source before evaluation. If several runs were produced at different commits, evaluate each in a separate clean worktree at its recorded commit.
4. Put archives, extracted data, HF cache, ledgers, and run outputs on a healthy volume with adequate free space, outside the Git worktree. Ensure the pinned model revision is present in the local Hugging Face cache. Do not infer that the prior WSL filesystem/cache issue is repaired until a fresh write and checksum/loadability check succeeds.
5. Extract each handoff using `extract_handoff(archive, manifest, new_destination)` from `notebooks/_qwen_handoff.py`. It verifies archive manifest hashes, rejects a reused destination, writes to a sibling temporary tree, rechecks file sizes and SHA-256 values, then atomically publishes the destination. Preserve the archive and manifest as source evidence.
6. Inspect local CPU, RAM, disk, Python and package versions; verify adequate memory for CPU FP32 loading and capture a small real-model inference timing before fixing deadlines. These checks may download nothing and must not start the full evaluation.

### Windows CPU environment

The repository also has a hash-locked Windows CPU environment for local evaluation. It supports CPU FP32 sensitivity and the newly added BF16-preserving mode, but neither has completed Qwen inference on this host; it does not provide CUDA. Keep the virtual environment, HF cache, handoff, ledger and outputs outside the repository on a healthy NTFS volume. From PowerShell, run `experiments/qwen/setup_env_windows.ps1 -RuntimeRoot <absolute-path-outside-repository>`; the script installs managed CPython 3.12.12, syncs the Windows lock with hashes, pins pip 25.3 as installer tooling, then runs the `cpu-windows` preflight. `requirements-cpu-windows.lock.runtime.txt` records the environment used to verify this path.

Windows RAM and process working-set measurements use `GlobalMemoryStatusEx` and `GetProcessMemoryInfo`; `MEMORYSTATUSEX.ullAvailPageFile` records the maximum additional memory the current process can commit. The Qwen CPU preflight requires physical RAM and reported per-process commit allowance to exceed the raw parameter weight estimate by a headroom heuristic: 10% of the weight floor, with a 1 GB minimum. This heuristic is a fail-fast safety margin, not a measured peak or fit guarantee. A 2026-12-08T21:36:20Z read-only FP32 preflight observed 25,556,209,664 bytes physical RAM and 15,962,230,784 bytes per-process commit allowance. For FP32, the raw weight floor is 16,120,000,000 bytes and the gate requires 17,732,000,000 bytes including 1,612,000,000 bytes headroom; it correctly blocked before model/tokenizer/data load. Evidence: `results/local_qwen3_4b_cpu_fp32_preflight_2026-12-09.json`. A fresh read-only BF16 preflight on 2026-12-09 observed 25,914,232,832 bytes available RAM and 14,867,034,112 bytes available process commit versus a 9,060,000,000-byte guard threshold; memory preflight passed only. This machine reports PyTorch CPU capability `AVX2`, so BF16 CPU kernel behavior and throughput remain unknown. Evidence: `results/local_qwen3_4b_cpu_bf16_preflight_2026-12-09.json`. The pinned Qwen3-4B BF16 CPU load-only preparation probe succeeded earlier, but no forward or evaluation was run. To run an approved matrix on Windows while preserving argument boundaries and ledger order, use `python -m src.matrix_runner --execute -- <same src.matrix options>` from `experiments/qwen` with the isolated environment active. The runner first asks `src.matrix` for JSON argv arrays, then executes them sequentially without a shell and stops on the first failure. It requires the matrix's approval and persistent-ledger arguments; use `src.matrix --format json` to inspect the exact argv plan without execution. This runner has fixture tests but has not executed a Qwen workload.

Run artifacts now record `torch.backends.cpu.get_cpu_capability()`, intra-op/inter-op thread counts, MKLDNN availability and state, and `torch.__config__.parallel_info()`. A read-only inspection of this host reported AVX2, MKLDNN 3.5.3, MKL 2025.0.1, and 16 intra-op / 16 inter-op threads. These values make later timing conditions auditable; they do not establish a fast native BF16 kernel or justify changing thread counts without a measured pilot.

## Establishing the evaluation budget

Do not reuse expired GPU/Colab approvals or guessed local durations. First run only the single frozen-baseline job under a fresh local evaluation approval with CPU FP32 and a cooperative deadline chosen from an actual timing pilot. A 2,700-second deadline is only the current lower guard, not an observed safe duration. Record elapsed time, peak host memory where available, model-cache state, and output length.

For each later scope, explicitly set one per-job deadline `J` (at least 2,700 seconds in the present guard), setup allowance `S`, and total ceiling `T`. A scope must reserve exactly `job_count × J` for commands and at least `S + 900` seconds for setup plus the fixed audit reserve:

- frozen baseline scope: 1 job, seed 101;
- each trained-seed scope: 7 ordered jobs, one seed only;
- for each scope, `command_budget = job_count × J` and `total >= command_budget + S + 900`.

The baseline scope is separate because its first timing determines a more defensible deadline for subsequent arms. Every scope needs a new explicit researcher approval reference, a new non-resettable local ledger, and the exact recorded start time. These local CPU jobs do not consume Colab GPU budget, but still require the researcher's approval under the repository's budget rules.

## Print commands (does not execute them)

Run from `experiments/qwen` at the exact training commit, with `PYTHONPATH=.`. Initialize/audit the scope using the Python API `src.approval_budget.initialize_scope` and `src.approval_budget.audit`; keep its ledger outside Git. These are library functions, not a standalone CLI. Then use `src.matrix` to print the fixed baseline command or one seed's method matrix. Supply the verified handoff checkpoint directories for all five training arms in each seed matrix. The two correlation ablations source the correlated controller. The matrix emits commands only; inspect and execute each printed command manually after approval.

The baseline invocation uses `--phase eval --arms frozen --seeds 101 --device cpu --evaluation-dtype float32 --approval-scope-kind local_normal_dev_eval_baseline`. A trained-seed invocation uses the seven method arms from `src.approval_budget.NORMAL_LOCAL_EVAL_METHOD_ARMS`, a single seed, `--approval-scope-kind local_normal_dev_eval_seed_<seed>`, and five repeated `--controller-checkpoint-map ARM=PATH` arguments. To preserve the pretrained/training BF16 dtype, use `--evaluation-dtype bfloat16` with `local_normal_dev_eval_bf16_baseline` or `local_normal_dev_eval_bf16_seed_<seed>`; the corresponding first-stage name is `normal_bf16_dev_eval_frozen_101` or `normal_bf16_dev_eval_swpl_corr_<seed>`. Never mix FP32 and BF16 arms in one approval ledger. Both modes require explicit `--evaluation-job-seconds`, `--local-setup-allowance-seconds`, approval reference, total/runtime command budgets, ledger path, first approval job, and persisted scope timestamp. The matrix validates canonical model/data/training workload, CPU precision mode, exact arm order, checkpoints, and budget arithmetic before printing anything.

Run one job at a time in ledger order. Each `src.run eval` invocation independently reserves its deadline and records output/provenance. Preserve failed or incomplete outputs; a failed reservation/job does not permit retry within that one-attempt scope. Audit all evaluation records and ledgers before combining them. Do not access official test data in this workflow.

## Current limitations

- Normal local evaluation code and handoff extraction have CPU/fixture coverage. A pinned Qwen3-4B BF16 CPU load-only preparation probe passed, but no model forward, generation, scoring, or evaluation has been performed.
- CPU FP32 load peak memory, generations per second, reliable deadline, total completion time, and host cost are unknown.
- The previous WSL report recorded insufficient C: free space and filesystem/cache errors. Recheck current storage and cache integrity before any approval request.
- Windows CPU dependency preflight passes and the pinned BF16 weight load succeeded, but current FP32 memory preflight is blocked by the explicit headroom gate. Model forward/generation remain unverified. The native argv matrix wrapper has fixture coverage only.
- Notebook-to-local artifact transfer, local filesystem durability, and practical 4B inference have not been exercised end-to-end.
- This development evaluation only informs F1-F3. It does not establish H-F4, and it is not independent confirmation or a test-set result.
