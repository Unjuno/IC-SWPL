# Normal-development local evaluation runbook

The [R7 BF16 minimum evaluation](results/qwen3-4b-r7-minimum-local-eval-2026-12-12/README.md) completed locally after checkpoint transfer. This runbook covers the larger 100-update development runs. Each execution needs its own ledger, bound to the researcher's authorization.

## Scope and design

The training artifact is produced on a dedicated Colab run and evaluated on the researcher's local machine. The primary configuration is the pinned Qwen3-4B development config. Preserve the training BF16 dtype for the primary local evaluation when the host supports it; CPU FP32 is a separate sensitivity condition, not a silent cast or default. R7 measured BF16 CPU generation. A previous FP32 memory preflight failed before model load. Recheck available RAM and commit allowance in the target process. Each generated answer uses one weight draw, held fixed for that answer; answers are scored individually without averaging, voting, or best-of-N selection.

Run frozen Qwen once at seed 101. Each trained seed (101, 102, 103) has seven method jobs. Correlated IC-SWPL, trained independent and static controls, and the decorrelated inference ablation each use four independent single-draw requests per example. Deterministic correction, LoRA, and expected-weight inference use one request per example. Both inference ablations reuse the correlated checkpoint. With 128 development examples per task, there are 1,024 requests per stochastic job and 256 per deterministic job. The configured generation cap is 128 tokens. The 32-token cap applies only to the timing probe.

| Trained seeds | Evaluation jobs | Requests | Optimizer updates | Training micro-forwards | Projected serial CPU hours |
|---|---:|---:|---:|---:|---:|
| 101 | 8 | 5,120 | 500 | 8,000 | 37.36–39.72 |
| 101, 102, 103 | 22 | 14,848 | 1,500 | 24,000 | 108.53–115.62 |

[Projection inputs and counts](results/qwen3-4b-development-cost-2026-12-26.json) use the four observed R7 CPU request rates and setup times. For unmeasured methods the two scenarios apply the fastest and slowest of those observations. These scenarios carry no coverage guarantee. Actual elapsed time depends on answer lengths, host load and memory. Reproduce with `python -m tools.development_cost --out /tmp/ic-swpl-cost.json` from this directory. Report protocol and historical scores separately using the [scoring diagnostic](PROTOCOL.md#2026-12-26-開発採点の手順差).

## Separate R15 development subset

The [local panel plan](results/normal_t4_emulated_r15/local_panel_plan.json) fixes a small first comparison before generating any R15 answers. It ranks the normal development IDs without labels and takes 16 ARC and 16 GSM8K items. Selection ignores the scores obtained in earlier development work. The 32 items are a subset of the 256 development items and may overlap earlier development. No result from this subset counts as independent confirmation or as full coverage.

Each example has one baseline observation and 19 method observations per training seed. With seed 101 the total is 640 separately scored requests. The baseline is run once. The four stochastic methods each have four independent requests per item. The other methods have one. The per-request seed derivation, controller, 128-token limit and generation code come from `src.run.evaluate`. Report the bare-answer protocol first, then the recorded parser and the exploratory formatting sensitivity. Intervals are descriptive. Conditions on a single trained seed cannot estimate variation across training seeds.

The panel runner checks the full train and development files before selecting IDs, preserves the checkpoint configuration and uses the normal CPU guards and budget ledger. It stamps the subset digest on every run and writes to a separate `panel/` directory. The full-data scorer rejects these runs. Use a clean worktree of the training commit, the same pinned 4B cache as the full evaluation, an offline CPU environment and a fresh external output directory for each scope. No training artifact enters the panel until the entire five-arm notebook shutdown audit, the CLI and watcher records and the downloaded archive have been checked. A baseline uses no checkpoint.

Run the following from `experiments/qwen` in the CPU environment. Set `DATA` to the verified development directory, `TRAIN` to the verified seed directory containing `notebook_shutdown_audit.json`, `BASE` and `METHODS` to two new directories, and `REPORT` to a new JSON path. Use distinct researcher authorization references for the two local scopes. Execution requires the reviewed R15 config, even when another baseline config gives the same panel IDs in preview.

```sh
set -eu
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
CFG=configs/f3.optimized.t4-r15.json
PLAN=3f4562d782c73cf86c52868dfce5821180dbdc3b5152502a4f8ee5c0cb04027c
python -m tools.normal_panel --config "$CFG" --data "$DATA"
python -m tools.normal_panel --config "$CFG" --data "$DATA" --plan-sha256 "$PLAN" \
  --out "$BASE" --approval-reference "$BASE_REF" --execute
python -m tools.normal_panel --config "$CFG" --data "$DATA" --plan-sha256 "$PLAN" \
  --training "$TRAIN" --seed 101 --out "$METHODS" --approval-reference "$METHODS_REF" --execute
python -m tools.report_panel --data "$DATA" --baseline "$BASE" --methods "$METHODS" --out "$REPORT"
```

The CPU deadlines are 2,700 seconds for the baseline and 4,800 seconds per method, with 900 seconds for setup and 900 seconds for audit in each scope. These are limits, not measured times. An interrupted job cannot be reported as a complete panel. Retain the full log and the failed ledger for diagnosis.

## Input dependence on the fixed development IDs

After the five-arm audit, pair adjacent IDs within each task in the panel's locked order. Use the observed step-zero correlated checkpoint and the final controller from the same run. Keep the watcher archive digest independent of the ZIP and its manifest. Skip this comparison if step zero was missed. Do not substitute a freshly initialized model.

```sh
python -m tools.measure_conditioning --data "$DATA" --training "$TRAIN" --seed 101 \
  --initial "$INITIAL_ZIP" --watcher-sha256 "$WATCHER_ARCHIVE_SHA" \
  --out "$NEW_DIAGNOSTIC_DIR" --approval-reference "$DIAGNOSTIC_REF" --execute
```

Use the offline CPU environment above. The cooperative time allowance is 1,800 seconds. The diagnostic uses only prompt embeddings. It generates and scores no answers. For each controller it compares 128 fixed coordinates using 8,192 shared quantile midpoints, checks the post-cast cap, measures the rounded expectation gap against a half-grid refinement, and evaluates off-diagonal latent correlations before the Gaussian CDF. The fraction of unequal grid values describes a particular coupling on those coordinates. It cannot measure downstream accuracy, total variation distance, or dependence across the entire matrix.

## Before evaluating

1. Confirm the Colab training run is complete and stop-safe according to its CLI checkpoint audit, independent watcher restore audit, Notebook shutdown audit, and approval ledger. Do not treat an intermediate optimizer-state file as a completed inference artifact.
2. Package each completed run and its exact train/dev data with `notebooks/_qwen_handoff.py pack`; verify each `.zip` and `.manifest.json` pair. Transfer them to local storage outside Git.
3. Use a clean checkout of the exact training commit recorded in each handoff. The local evaluation guard checks the model/config/code/data provenance; do not modify the training config or source before evaluation. If several runs were produced at different commits, evaluate each in a separate clean worktree at its recorded commit.
4. Put archives, extracted data, HF cache, ledgers, and run outputs on a healthy volume with adequate free space, outside the Git worktree. Ensure the pinned model revision is present in the local Hugging Face cache. Do not infer that the prior WSL filesystem/cache issue is repaired until a fresh write and checksum/loadability check succeeds.
5. Extract each handoff using `extract_handoff(archive, manifest, new_destination)` from `notebooks/_qwen_handoff.py`. It verifies archive manifest hashes, rejects a reused destination, writes to a sibling temporary tree, rechecks file sizes and SHA-256 values, then atomically publishes the destination. Preserve the archive and manifest as source evidence.
6. Inspect local CPU, RAM, disk, Python and package versions; run the read-only memory gate for the intended dtype and capture a small real-model inference timing before fixing deadlines. On the current Windows host, do not plan FP32 evaluation unless a fresh FP32 memory gate passes; the recorded gate failed. BF16 passed only its memory preflight, so measure its CPU kernel/generation behavior before deciding whether it is practical. These checks may download nothing and must not start the full evaluation.

### Windows CPU environment

The repository also has a hash-locked Windows CPU environment for local evaluation. This CPU environment ran R7 in BF16 and has a separate FP32 sensitivity mode. Keep the virtual environment, HF cache, handoff, ledger and outputs outside the repository on a healthy NTFS volume. From PowerShell, run `experiments/qwen/setup_env_windows.ps1 -RuntimeRoot <absolute-path-outside-repository>`; the script installs managed CPython 3.12.12, syncs the Windows lock with hashes, pins pip 25.3 as installer tooling, then runs the `cpu-windows` preflight. `requirements-cpu-windows.lock.runtime.txt` records the environment used to verify this path.

Windows RAM and process working-set measurements use `GlobalMemoryStatusEx` and `GetProcessMemoryInfo`; `MEMORYSTATUSEX.ullAvailPageFile` records the maximum additional memory the current process can commit. The Qwen CPU preflight requires physical RAM and reported per-process commit allowance to exceed the raw parameter weight estimate by a headroom heuristic: 10% of the weight floor, with a 1 GB minimum. This heuristic is a fail-fast safety margin, not a measured peak or fit guarantee. A 2026-12-08T21:36:20Z read-only FP32 preflight observed 25,556,209,664 bytes physical RAM and 15,962,230,784 bytes per-process commit allowance. For FP32, the raw weight floor is 16,120,000,000 bytes and the gate requires 17,732,000,000 bytes including 1,612,000,000 bytes headroom; it correctly blocked before model/tokenizer/data load. Evidence: `results/local_qwen3_4b_cpu_fp32_preflight_2026-12-09.json`. A fresh read-only BF16 preflight on 2026-12-09 observed 25,914,232,832 bytes available RAM and 14,867,034,112 bytes available process commit versus a 9,060,000,000-byte guard threshold; memory preflight passed only. This machine reports PyTorch CPU capability `AVX2`, so BF16 CPU kernel behavior and throughput remain unknown. Evidence: `results/local_qwen3_4b_cpu_bf16_preflight_2026-12-09.json`. The pinned Qwen3-4B BF16 CPU load-only preparation probe succeeded earlier, but no forward or evaluation was run. To run an approved matrix on Windows while preserving argument boundaries and ledger order, use `python -m src.matrix_runner --execute -- <same src.matrix options>` from `experiments/qwen` with the isolated environment active. The runner first asks `src.matrix` for JSON argv arrays, then executes them sequentially without a shell and stops on the first failure. It requires the matrix's approval and persistent-ledger arguments; use `src.matrix --format json` to inspect the exact argv plan without execution. This runner has fixture tests but has not executed a Qwen workload.

Run artifacts now record `torch.backends.cpu.get_cpu_capability()`, intra-op/inter-op thread counts, MKLDNN availability and state, and `torch.__config__.parallel_info()`. A read-only inspection of this host reported AVX2, MKLDNN 3.5.3, MKL 2025.0.1, and 16 intra-op / 16 inter-op threads. Intel's [i7-13700F specifications](https://www.intel.com/content/www/us/en/products/sku/230491/intel-core-i713700f-processor-30m-cache-up-to-5-20-ghz/specifications.html) list SSE4.1, SSE4.2, and AVX2 extensions; no AVX512-BF16 or AMX extension is listed. These values make later timing conditions auditable; they do not establish a fast native BF16 kernel or justify changing thread counts without a measured pilot.

## Bounded CPU timing probe (not an evaluation result)

Before committing to the full local baseline, the `runtime-probe` command can measure the frozen Qwen3-4B BF16 generation path using only the already-cached model and tokenizer. It passes `local_files_only=True`, reads no development/test data, scores no answer, and writes a separate `runtime_probe.json` rather than `eval_items.jsonl` or an evaluation summary. The fixed workload uses a synthetic chat prompt targeting 128 tokens, greedy generation capped at 32 tokens, one warmup and two measured requests at each of 1/4/8/16 intra-op threads. It records model load time, prefill/decode/request timings, generated token count/rate, thread settings, output-token hashes, model-weight hashes, and process peak RSS. It does not choose a winning setting and does not measure IC-SWPL controller overhead or task quality.

The probe atomically saves candidate state and each completed sample. On a cooperative timeout or handled exception, it marks `runtime_probe.json` as failed, retains completed partial samples and the error, and writes resource metrics when available; the outer run status and approval ledger also record failure. An incomplete candidate is not a usable timing comparison, and a failed attempt cannot be retried under the same one-attempt scope.

This probe requires a new explicit researcher approval for 3,600 seconds total: a 1,800-second reserved command budget, a 1,740-second CLI cooperative deadline, a 1,800-second outer watcher deadline, 900 seconds setup margin, and 900 seconds shutdown reserve. The one-minute gap lets the CLI record terminal status and close the ledger before the watcher enforces its hard bound. The model and tokenizer must already exist in the pinned Hugging Face cache; if absent, the probe fails locally without downloading. Run only from a clean checkout of the committed code, with the locked Windows CPU environment active and all paths outside Git. Do not remove or modify unrelated untracked files to make the checkout clean; use a separate clean worktree. An example PowerShell sequence is shown below, but do not initialize the ledger or launch it until this exact local probe scope is approved. Replace the approval reference and paths with unique values on the local NTFS volume.

```powershell
$REF = "approved-local-probe-<unique-id>"
$LEDGER = "D:\IC-SWPL-runtime\approvals\$REF.json"
$OUT = "D:\IC-SWPL-runtime\runs\$REF"
$WATCH = "D:\IC-SWPL-runtime\watch\$REF.json"
$LOG = "D:\IC-SWPL-runtime\logs\$REF.log"
$env:HF_HUB_CACHE = "D:\IC-SWPL-runtime\hf-cache"
python -c 'import sys; from huggingface_hub import try_to_load_from_cache; repo="Qwen/Qwen3-4B"; rev="1cfa9a7208912126459214e8b04321603b3df60c"; files=["config.json","model-00001-of-00003.safetensors","model-00002-of-00003.safetensors","model-00003-of-00003.safetensors","model.safetensors.index.json","tokenizer.json","tokenizer_config.json","vocab.json","merges.txt","generation_config.json"]; missing=[name for name in files if not try_to_load_from_cache(repo,name,revision=rev)]; print("missing cached files:",missing); sys.exit(bool(missing))'
if ($LASTEXITCODE -ne 0) { throw "Pinned model/tokenizer files are not available in the local HF cache; do not initialize approval or download during the probe." }
$scopeJson = & python -c 'import json,sys; from src.approval_budget import initialize_scope; print(json.dumps(initialize_scope(sys.argv[1], approval_reference=sys.argv[2], total_seconds=3600, command_budget_seconds=1800, scope_kind="local_cpu_runtime_probe_bf16")))' $LEDGER $REF
$scope = $scopeJson | ConvertFrom-Json
python -m src.job_watch run --record-path $WATCH --log-path $LOG --deadline-seconds 1800 -- python -m src.run runtime-probe --config configs/f3.4b.json --out $OUT --device cpu --seed 101 --thread-counts 1 4 8 16 --prompt-target-tokens 128 --max-new-tokens 32 --warmup-repeats 1 --measurement-repeats 2 --max-job-seconds 1740 --approval-reference $REF --approved-total-runtime-seconds 3600 --approved-command-budget-seconds 1800 --approval-ledger $LEDGER --approval-scope-started-unix-seconds $scope.scope_started_unix_seconds --approval-scope-kind local_cpu_runtime_probe_bf16 --approval-job cpu_runtime_probe_bf16 --execute
python -m src.job_watch verify --record-path $WATCH --log-path $LOG --deadline-seconds 1800
python -c 'import sys; from src.approval_budget import audit; print(audit(sys.argv[1], approval_reference=sys.argv[2], total_seconds=3600, command_budget_seconds=1800))' $LEDGER $REF
```

Keep the runtime available until both the job watcher verification and CLI ledger audit pass. Any failed or interrupted probe consumes this one-attempt scope; preserve its artifacts and do not retry it under the same approval. A passing probe only compares frozen-model CPU throughput under the listed thread settings; it does not establish that a full evaluation is timely or that BF16 is numerically/performantly suitable for the IC-SWPL arms.

## Establishing the evaluation budget

Read-only Windows cache check on 2026-12-09 resolved all 10 required files for the pinned model/tokenizer revision through `HF_HUB_CACHE=D:\IC-SWPL-runtime\hf-cache`; D: reported 1,821.52 GB free. This confirms the no-download cache precondition at that time. It checked cache resolution/file presence, not fresh content hashes; the separate 2026-12-07 snapshot manifest hash check remains the content-integrity evidence. No model process was started in this cache check.

Do not reuse expired GPU/Colab approvals or guessed local durations. The bounded BF16 timing probe above is the candidate timing pilot for this host; it is not an evaluation result. If that probe is explicitly approved and completes, review its throughput and memory evidence, then run only the single frozen-baseline job under a fresh local BF16 evaluation approval with a deadline justified by measured timing. A 2,700-second deadline is only the current lower guard, not an observed safe duration. Record elapsed time, peak host memory where available, model-cache state, and output length. If FP32 sensitivity is desired, require a passing FP32 memory gate on the actual host and a separate FP32 timing/budget review before creating its evaluation scope.

For each later scope, explicitly set one per-job deadline `J` (at least 2,700 seconds in the present guard), setup allowance `S`, and total ceiling `T`. A scope must reserve exactly `job_count × J` for commands and at least `S + 900` seconds for setup plus the fixed audit reserve:

- frozen baseline scope: 1 job, seed 101;
- each trained-seed scope: 7 ordered jobs, one seed only;
- for each scope, `command_budget = job_count × J` and `total >= command_budget + S + 900`.

The baseline scope is separate because its first timing determines a more defensible deadline for subsequent arms. Every scope needs a new explicit researcher approval reference, a new non-resettable local ledger, and the exact recorded start time. These local CPU jobs do not consume Colab GPU budget, but still require the researcher's approval under the repository's budget rules.

## Print commands (does not execute them)

Run from `experiments/qwen` at the exact training commit, with `PYTHONPATH=.`. Initialize/audit the scope using the Python API `src.approval_budget.initialize_scope` and `src.approval_budget.audit`; keep its ledger outside Git. These are library functions, not a standalone CLI. Then use `src.matrix` to print the fixed baseline command or one seed's method matrix. Supply the verified handoff checkpoint directories for all five training arms in each seed matrix. The two correlation ablations source the correlated controller. The matrix emits commands only; inspect and execute each printed command manually after approval.

The candidate primary baseline invocation preserves BF16: `--phase eval --arms frozen --seeds 101 --device cpu --evaluation-dtype bfloat16 --approval-scope-kind local_normal_dev_eval_bf16_baseline`. A trained-seed invocation uses the seven method arms from `src.approval_budget.NORMAL_LOCAL_EVAL_METHOD_ARMS`, a single seed, `--approval-scope-kind local_normal_dev_eval_bf16_seed_<seed>`, `--evaluation-dtype bfloat16`, and five repeated `--controller-checkpoint-map ARM=PATH` arguments. The corresponding first-stage names are `normal_bf16_dev_eval_frozen_101` and `normal_bf16_dev_eval_swpl_corr_<seed>`. CPU BF16 practicality is not established until the timing pilot and baseline run complete. For a separate FP32 sensitivity analysis, use `local_normal_dev_eval_baseline` or `local_normal_dev_eval_seed_<seed>` with `--evaluation-dtype float32` only after the actual host passes its FP32 memory gate and a separate timing/budget review. Never mix FP32 and BF16 arms in one approval ledger. Both modes require explicit `--evaluation-job-seconds`, `--local-setup-allowance-seconds`, approval reference, total/runtime command budgets, ledger path, first approval job, and persisted scope timestamp. The matrix validates canonical model/data/training workload, CPU precision mode, exact arm order, checkpoints, and budget arithmetic before printing anything.

Run one job at a time in ledger order. Each `src.run eval` invocation independently reserves its deadline and records output/provenance. Preserve failed or incomplete outputs; a failed reservation/job does not permit retry within that one-attempt scope. Audit all evaluation records and ledgers before combining them. Do not access official test data in this workflow.

## Current limitations

- The normal matrix still needs its own end-to-end measurements. Only the minimum matrix has a verified transfer, CPU evaluation and analysis.
- CPU FP32 load peak memory, generations per second, reliable deadline, total completion time, and host cost are unknown.
- The previous WSL report recorded insufficient C: free space and filesystem/cache errors. Recheck current storage and cache integrity before any approval request.
- FP32 remains conditional on sufficient host memory. The CPU preflight is a necessary lower bound.
- Verify every new handoff separately. Earlier transfers do not prove that a later runtime will survive export.
- This development evaluation only informs F1-F3. It does not establish H-F4, and it is not independent confirmation or a test-set result.
