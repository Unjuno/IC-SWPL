# 2026-12-26 R15 dedicated T4 integration

**Interrupted.** The [last external copy](results/normal_t4_emulated_r15/seed_101/interruption/README.md) of the static controller covers update 50. No whole-seed handoff is available. In [two subsequent allocation windows](results/normal_t4_emulated_r15/seed_101/interruption/allocation_r16_r17.json), the CLI reported a precondition refusal six times on L4 and six times on T4. The error does not identify the underlying condition. No GPU training or test data access occurred in these two windows.

The [allocation trace and F1 receipts](results/normal_t4_emulated_r15/README.md) document a successful WSL Colab CLI T4 allocation, the initial setup failure, the clean rerun and the GPU smoke check. All ten model files matched the pinned 4B receipt. The loaded frozen model matched the local CPU hash. The train and dev hashes also matched. The new profile uses a Tesla T4 with emulated BF16. Keep the timing series separate from native BF16. The smoke test alone cannot establish any of H-F1 through H-F4.

The profile completed and the [selected compute settings](configs/f3.optimized.t4-r15.json) were committed before starting the five-arm seed-101 run. The [first external checkpoint receipt](results/normal_t4_emulated_r15/seed_101/first_update_restore.json) records a successful CPU restoration of training state and a stored CUDA RNG state. Final on-device checks are a separate gate. The [frozen CPU evaluation](results/normal_t4_emulated_r15/panel32/README.md) and the separately registered [format reminder](results/normal_t4_emulated_r15/FORMAT_PROBE.md) both completed. The [supplemental design](plans/PRIMARY_SEEDS.md) was recorded before trained responses were available.

On the dedicated T4 the first [correlated controller](results/normal_t4_emulated_r15/seed_101/swpl_corr/measurement.json) completed 100 updates at 05:14:58 UTC, followed by passing CLI and watcher restore audits. The external terminal archive SHA-256 is `b73a9a5e72b4556d9f0af991518c995987983d235b69ed8e07ad662e70c4e4d1`. The [independently trained controller](results/normal_t4_emulated_r15/seed_101/swpl_ind/measurement.json) started at 05:15:41 UTC and saved update 100 at 07:36:16 UTC. The CLI and watcher passed. The external terminal archive SHA-256 is `abb7306cbf42601dece50bfcf4f517c9fc1fc1a8fcde6df0f5521c4b6ac51f59`. Two independent host copies reproduced the [component counts](results/normal_t4_emulated_r15/seed_101/components.json) for both training arms. The separate five-condition Notebook check and external export must precede local method scoring. The original seed-101 code remains at `4266a0b`.

Offline on Ubuntu, 444 tests passed at `8746772`. On Windows, 438 passed and four were skipped at `3383109`. Before trained responses were available the [reference-likelihood diagnostic](plans/R15_ANSWER_LIKELIHOOD.md) was fixed at `6a2e2b9`. Its first tiny Qwen test exposed an inference-only tensor version counter issue during model construction. The diagnostic now loads outside inference mode and measures inside it. The test passed for all eight arms with unchanged effective weights under a changed reference.

The [training prompt reconstruction](results/normal_t4_emulated_r15/seed_101/training_input_replay.json) checked all 1,536 reference swaps and reproduced the correlated counters at every update. A [separate format study](results/normal_t4_emulated_r15/remaining_format/README.md) retained 338 single-response frozen generations. The scoring report replayed byte for byte on Windows and a clean Ubuntu checkout. Both platforms passed 26 related tests. The [budget grid](plans/R15_RESOURCE_LIMITS.md#a-fixed-cost-sensitivity-study-before-choosing-a-trial) was specified at `6011fb1` using synthetic scores only. [All 54,000 trials and the signed replay](plans/R15_RESOURCE_LIMITS.md#observed-simulation-results-and-limits) showed that the current small-seed method can miss substantial between-seed uncertainty. The tested allocations remain unapproved planning alternatives.

# 2026-12-26 Local verification and normal-development preparation

- Rechecked both local copies of the three 4B weight shards, 398 tensor names and target shape. All ten Windows snapshot files matched the prior receipt. Regenerated the pinned normal train and dev data from a clean checkout. Both digests matched Stage17. See [local evidence](results/qwen3-4b-local-verification-2026-12-26.json). No official test data were read.
- Normal train and dev have zero common row IDs and zero flagged near pairs. Three minimum-dev items occur in normal training and the remaining 61 in normal dev. Do not pool the two development stages or treat the minimum split as a new holdout.
- The [R7 scoring audit](results/qwen3-4b-r7-minimum-local-eval-2026-12-12/README.md#scoring-audit-on-2026-12-26) found a consequential answer-format discrepancy. The historical observations are preserved. H-F1 through H-F3 remain UNCERTAIN. The [CPU projections](LOCAL_EVAL_RUNBOOK.md) use the actual 128-token cap and one shared baseline.
- Windows offline suite launched on `3d6757c` with 363 passed and 4 skipped. A subsequent Ubuntu run covered the four Windows skips plus the updated allocation and workload tests (21 passed). The source under test included the five-job ledger and independent restore comparison, the full snapshot gate, and explicit attention masks for F1. These local checks do not certify the Colab runtime.
- The two older allocation timeouts left no private session and the following account usage checks showed zero assignments. The new host timeout option in `c8c608a` leaves the 30-minute window, minimum four-minute launch interval, and post-allocation budget checks intact. A timeout still suspends allocation until ownership is reconciled. GPU profiling and training require real allocation and new evidence.

# 2026-12-12 Stage18 R7 minimum training and local evaluation completed

- Dedicated Colab CLI T4 run used pinned Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`; actual model weights were fetched and used. F1 passed; a 16-candidate profile retained chunk 65,536/recompute/default AdamW/SDPA because all four recompute-off candidates OOMed and no alternate beat reference noise.
- Seed 101, 10 controller updates completed. CLI checkpoint audit, checkpoint watcher, independent Notebook restore audit, archive checksum, and three local weight-shard checks passed. BF16 was emulated on T4. See `results/minimum_t4_emulated_r7/README.md`.
- Four-arm evaluation ran locally on CPU (32 GSM8K dev + 32 ARC-Challenge dev examples; no official test split). Frozen, correlated, correlation-removed, and expected-weight conditions all scored macro 0.359375 (ARC 0.71875, GSM8K 0.0). One seed and degenerate intervals leave H-F1–H-F3 `UNCERTAIN`; H-F4 was not tested. Full raw development records and audit are in `results/qwen3-4b-r7-minimum-local-eval-2026-12-12/`.
- This completes the minimum implementation check only. Normal development sweep and fixed independent confirmation have not run; this project is not complete.

# 2026-12-12 Stage19 Qwen3-4B current-code profile completed

- An isolated Colab CLI L4 session using the dedicated session `ic-swpl-qwen3-4b-normal-seed101-l4-r9-20261212T010146Z` fetched the actual pinned Qwen3-4B model weights (revision `1cfa9a7208912126459214e8b04321603b3df60c`; three shards, 8,044,982,000 bytes) and verified the snapshot manifest. Environment: Python 3.13.18, PyTorch 2.14.1+cu130/CUDA 13.0, Transformers 4.52.4, L4 23,659,151,360 bytes VRAM, native BF16. Pinned GSM8K/ARC data revisions and training split hashes are recorded with the profile.
- Real-model F1 integration smoke passed required frozen-base, finite-gradient, bounded-perturbation, input-conditioning, fixed-per-generation-weight, and cached/uncached greedy checks. The attention-mask warning (`pad_token_id == eos_token_id`) remains a recorded limitation for generation setup review.
- The current-code 16-candidate profile completed with two updates per candidate. Selected chunk 65,536/recompute off/default AdamW/SDPA: 21.901 s and 21.874 s per optimizer update; paired speedups 1.6099x and 1.5923x versus reference, exceeding the measured 1.012225x reference-spread threshold; max reserved VRAM 18.36 GB (77.60% of L4). This is a throughput selection, not a quality result. Raw profile, environment, decision, and analysis are committed under `results/qwen3-4b-stage17-normal-profile-2026-12-12/profile_results.json` and `configs/optimization_decision.json`.
- Current profile decision and config are now committed after the profiled checkout. Five-arm 100-update training (correlated IC-SWPL, independent, input-static, deterministic correction, LoRA) is the immediate next step. It has not started yet. Runtime must remain available until CLI checkpoint audits, watcher restore audits, independent Notebook audit, and local handoff checks pass.
- First seed-101 `swpl_corr` launch was stopped before training: command generation selected `/usr/bin/python3` instead of the profile environment's `.venv-cuda/bin/python`. Run log reports a package-manifest mismatch; no run status/directory or optimizer update was created, and the approval ledger had zero job entries. The observed incident is recorded outside Git. Matrix/Notebook now pin the CUDA venv interpreter and a regression test verifies the watcher and child process both use it. The source session later returned `not found`. No run or checkpoint exists to resume. Leave that ledger and attempt untouched. After the matrix fix, a fresh launch requires a new profile for the updated training-code digest, a distinct execution scope, and an empty ledger. Recovery of a running record would separately require confirmation of source shutdown.

# 2026-12-11 Stage16 normal F3 profile complete; artifact handoff partial

## 2026-12-12 R3 ownership unresolved; GPU work paused safely

- R3 monitor ended after its allocation command returned success and its verifier reported `verified_session`; a subsequent exact-name `colab status` and `colab url` both returned `not found`. Read-only `colab usage` reported 83.41 CU, 2.73 CU/hour, and one active assignment, which does not identify the assignment owner. No setup, model/data download, training, or evaluation was started on R3.
- Rechecked only R3's former transient CLI-state path locally: the `sessions.json` file and target entry are absent. This confirms there is no saved local proxy state available for an exact target connection; it does not establish whether the remote assignment still exists or who owns it. No remote CLI command was issued in this recheck.
- Inspection of installed Colab CLI 0.8.1 source found that `status -s NAME` still invokes global assignment synchronization (`list_assignments`) before pruning local state. Earlier use of this command therefore read assignment metadata beyond the named target, though no other runtime was attached, modified, or stopped. Do not use `status`/`sessions` to monitor a dedicated runtime. The R3 `new` command used a transient `/dev/shm` HOME; after WSL/monitor exit, its local session token/state was gone, so the successful allocation cannot safely be identified or reattached.
- Do not create, attach to, or stop any runtime while the sole active assignment may belong to the researcher's separate training. Await researcher confirmation from their Colab UI. If R3 is confirmed, use the CLI state/owner details only for that exact session and continue within its original approval window if still valid; otherwise require a fresh isolated scope. If it is the researcher's own run, leave it untouched.
- Installed Colab CLI 0.8.1 source confirms `--config` selects the persistent `sessions.json`, keyed by session name and containing proxy token/URL/endpoint. The allocation watcher now requires a fresh explicit `--config`, refuses an existing state file, and after `Session READY.` checks that the file contains exactly the requested session and required fields without displaying or logging credentials. Its regression suite: **14 passed**. This is offline helper validation only; no Colab runtime, model, dataset, or training was touched. `D:\IC-SWPL-runtime` inherits Authenticated Users modify access, so private CLI state must use the user-profile `AppData\Local` directory after ACL verification; runtime logs/artifacts remain in the external D: project folder.
- Full CPU-only offline Qwen suite after the watcher and runbook changes: **349 passed in 100.40 s** using the existing WSL venv with `CUDA_VISIBLE_DEVICES` empty. This verifies repository tests only; it does not verify Colab connectivity or Qwen GPU training.
- Current experiment status: Stage16 F1/profile evidence remains complete as documented; Stage17 Qwen3-4B normal training and task evaluation are **not run**. CU balance is not treated as proof of GPU availability. No runtime stop is authorized absent exact ownership and the required CLI plus independent checkpoint audits.

## 2026-12-11 R4 fresh-scope allocation attempt

- Researcher authorization to use remaining CU was applied to a fresh isolated R4 scope, without reusing or mutating R3. Before requesting R4, the authenticated ADC-backed CLI `whoami` succeeded (identity suppressed), and read-only `usage` reported 82.59 CU and 0 active assignments.
- Prepared R4 setup/train notebook copies pinned to `be2f5e4a0a3bc10eaafca3d00c436e6303dbb9e4`; the training preview kept `RUN_NORMAL_TRAINING=False`. Local checks passed: the Stage16 profile decision validator, profiled `training_code_sha` match, approval-scope validator, and training notebook Python compilation. The fresh R4 CLI state directory is under the Windows user profile with an explicit ACL for the user, SYSTEM and Administrators only. No credentials are stored in Git or D:.
- The monitored R4 L4 request was attempted twice. Attempt 1 was a bounded transient refusal. Attempt 2 returned a nontransient CLI error; the watcher stopped without retrying. The exact R4 `sessions.json` was absent after the request. A later read-only usage reported the same 82.59 CU and 1 active assignment. This assignment may be R4 or a session started separately; no `status`/`sessions`, connect, or stop was issued. R4 has not run Notebook 01, loaded a model or dataset, trained, or evaluated.
- Updated the watcher so a nonzero CLI result with an exact matching persisted session state halts as uncertain instead of retrying; monitor logs now record only a safe error category. Related tests: **15 passed**. The nontransient R4 CLI detail was not preserved by the earlier monitor, so its cause remains unknown. Await researcher identification of the one active assignment before any further runtime action.

## Stage17 normal seed101: dedicated L4 allocation monitoring

- 2026-12-11 15:00 UTCに5回目のL4 allocation requestが成功し、専用sessionのみを確認。Colab CLI statusは `IDLE`, hardware `L4`。割当時に別sessionを列挙・操作していない。
- 固定commit `b1a3b08cc509eb2b1d79054ab26c797945611d01` を専用runtimeへclone/checkoutしてNotebook 01を実行。実測環境はPython 3.13.18、PyTorch 2.14.1+cu130/CUDA 13.0、L4 23,659,151,360 bytes VRAM、BF16対応、空きdisk 252,448,776,192 bytes。Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`、GSM8K/ARC revisionsを記録。軽量環境記録は `provenance/colab-environment-normal-train-seed101-20261211.json`。
- Colab Notebook 01: offline suite **346 passed** (44.17 s); locked overlay check passed (39 packages); metadata-only CUDA preflight passed for L4/BF16. CUDA kernel smoke, Qwen load, dataset download and training remain unrun. Pandas emitted an optional `bottleneck` 1.4.2 < 1.5.0 warning; no test or lock failure.
- 対象L4が`not found`になった後に試したread-only転送同時性probeは開始前に拒否され、remoteへのprobeファイル作成・downloadは起きていない。後続のColab statusは同じ専用名のみ確認。usageは85.22 CU、2.73 CU/hour、active assignments 1（そのassignmentのsessionは特定していない）。
- Workspace updateはcommit `8443ff1542a68e9c05a6a6f65b86f7cd39fb2dd0`でpush済み。`01_setup.ipynb`/`06_normal_development.ipynb`をGoogle Drive不要のruntime-local保存へ変更し、Notebook07 atomic export/CLI download/全体・member SHA検証を停止前必須化。関連`test_colab_sync.py`: 38 passed (41.45 s); `training_code_sha`はprofile値`f0f4756e…`と一致。変更後のColab runtime再検査は未実施。
- Colab-generated `requirements.lock`, `requirements.lock.python.txt`, and `requirements.lock.runtime.txt` were downloaded through the CLI to `D:\IC-SWPL-runtime\artifacts\setup-20261211\locks`; all three SHA-256 values exactly match the committed files.
- R2 scope `researcher-authorized-IC-SWPL-normal-train-seed101-20261211T153129Z-r2`はGit外に作成。L4要求はprecondition failed/HTTP 503を経て6回目でCLI成功終了したが、同じ専用名の直後および15:54 UTC時点の独立statusは`not found`。割当成立とは扱わず、Notebook 01も未実行。Usage 84.32 CU、2.73 CU/hour、active assignments 1だが個別assignmentは未特定。他sessionには触れず、承認済みmonitoring window内は正確な専用名のみread-only再確認する。
- R2専用名の`colab url` read-only確認も`not found`。R2 scopeの監視を終了し、16:01 UTC開始のR3専用scope `researcher-authorized-IC-SWPL-normal-train-seed101-20261211T160157Z-r3`をGit外に作成。16:20 UTCまで5回のL4要求はprecondition failed/HTTP 503、専用status `not found`。専用名だけの4分間隔/最大30分監視を継続中。16:20のusageは83.41 CU、0.00 CU/hour、active assignments 0だが、GPU availabilityは推定しない。R3 Notebook copiesはcommit `592fa73`、seed101、45,000秒総枠/36,000秒job枠/900秒監査reserveで準備済み。学習・データ取得は未開始。
- Full setup notebook output is preserved outside Git at `D:\IC-SWPL-runtime\monitor\researcher-authorized-IC-SWPL-normal-train-seed101-20261211T144227Z-r1-setup_output.ipynb` (407,669 bytes; SHA-256 `4d34ae474e569a379f03cd9754a6024a2f315700a7350cc15bf9e76f7f6f59f8`).
- Runtime usage after allocation: 86.14 CU, 2.73 CU/hour, one active assignment (this dedicated L4). Training has not started.
- Google Drive権限は要求のみで未許可。専用`drivemount` CLIを停止し、その後の専用statusは`not found`になった。学習・データ取得なし。以後はNotebook07 runtime-local bundle、CLI download、local checksum/member verifyを使う。

- Exact Stage16 target read-only status: `not found`; read-only Colab usage: 86.14 CU, 0.00 CU/hour, 0 active assignments. Other sessions were not listed or queried.
- Researcher-authorized fresh isolated scope is recorded outside Git at `D:\IC-SWPL-runtime\approvals\researcher-authorized-IC-SWPL-normal-train-seed101-20261211T144227Z-r1.json`; old Stage16 artifacts/ledger are unchanged. Ceiling 45,000 s total, 36,000 s cooperative GPU-job reservations, 900 s shutdown audit, 4,200 s minimum setup; allocation polling max 1,800 s every 240 s.
- The dedicated target `ic-swpl-qwen3-4b-normal-train-seed101-l4-20261211T144227Z` was requested five times; first four returned HTTP 503/not-found and the fifth allocated the named L4. The monitor exited successfully. Training notebook copy is prepared outside Git with training opt-in disabled for command review.

- Normal profile was independently reviewed and hash-bound to the committed config. Best selected candidate: 21.595 s per optimizer update; 100-update time extrapolates to ~2,160 s/arm (~3 h for five arms), before setup, evaluation and between-run overhead. This is a planning estimate, not observed training throughput.
- Fresh-runtime Notebook 06 now reads the committed profile, demands matching L4 model/VRAM, checks the pinned train/dev data and dedup audit, enforces a minimum setup runway, and reserves 45,000 s total / 36,000 s job deadlines / 900 s shutdown audit for exactly one seed. Five 7,200 s watcher-wrapped jobs preserve a checkpoint every optimizer update and require CLI plus independent restore audits before handoff.
- Offline verification after these changes: full Qwen suite 342 passed / 4 skipped; notebook's 7 code cells compile; `git diff --check` passes. Colab training has not started. Reopening GPU work remains gated on researcher confirmation that the prior exact runtime stopped, as required by repository AGENTS.md.
- Post-commit provenance audit caught an explanatory-only edit changing the trainer source digest; that comment was restored and pushed as `0671c00`. Current `training_code_sha` again equals the measured profile (`f0f4756e…`), the profile-decision validator passes, and the optimized config matches the selected profile. The final commit changes no trainer logic.

- Stage16-r3専用L4 F1 PASS。Qwen3-4B pinned revision、BF16、controller finite nonzero gradient/input dependence、base frozen、effective weight held across generation forwards、3-step KV-cache greedy output match。Task scoringは実施せず。
- Normal F3 profile completed: all 16 candidates × 2 measured updates, 32 records, zero failed candidates. Watcher record state complete, exit 0, elapsed 1,931.713 s. Selected 65,536/no recompute/default AdamW/SDPA: paired speedups 1.6322x/1.6152x vs required >1.0204x; peak reserved VRAM 18.36/23.66 GB=77.60%. This is optimization evidence, not efficacy evidence; normal 100-update training remains unrun.
- Complete profile JSON (57 KB), profile/run terminal status, watcher JSON and F1 summary were downloaded. Local `validate_profile_decision` passed, decision/config are committed. Full approval ledger, watcher log, environment/data bundle, full F1 run and archive were not recovered.
- After profile completion, target session `ic-swpl-qwen3-4b-normal-profile-l4-20261211T132353Z` became `Session not found`; Colab usage showed 86.14 CU, 0.00/hour, active assignments 0. This is strong evidence the runtime is gone, but project instructions require the researcher to confirm before mutating a running run/ledger or recovery. Stop confirmation requested. No other session was touched.

# 2026-12-11 Stage16 normal-profile CUDA preflight diagnosis

- A dedicated normal-profile L4 runtime was allocated at 13:24:30 UTC under a new 14,400-second scope. Stage16 setup confirmed NVIDIA L4 (23.66 GB), BF16, Python 3.13.18, Torch 2.14.1+cu130/CUDA 13.0, exact commit `da8a6b96137844579d978f95e7e0b3b6b868f021`; setup suite 344 passed.
- The initial profile notebook stopped before F1/data acquisition. Root cause: `src.preflight` returned exit 0 and `cuda_kernel_smoke=pass_compatible_cubin`, but `setup_env.sh check` emitted uv status text to stdout, and Notebook 06 parsed the entire stdout as JSON. The runtime retained a failed preflight wrapper record. Read-only inspection of the exact dedicated runtime's in-memory subprocess output confirmed the CUDA matrix kernel passed. No Qwen F1, profile, or training was run in this attempt.
- Runtime evidence also showed Notebook 06 recorded Colab base Python package versions (Transformers 5.24.1), while the actual locked `.venv-cuda` used Transformers 4.52.4. Notebook 06 is being fixed to collect environment provenance with the locked interpreter, and to parse the trailing JSON object after setup logs. A new approval reference/scope is required before rerunning preflight or progressing.

# 2026-12-11 通常開発予算の再設計

- Stage16専用L4監視は7回すべて`Allocation refused (precondition failed)`で、13:04:54 UTCに監視停止。Colab runtime・GPU実行はなし。usage観測88.06 CU、0.00 CU/時、active assignments 0はGPU空きの確認ではない。別sessionには触れていない。
- Stage15実測から通常形状の候補deadlineをprofile 3,600秒、100-update各arm 7,200秒へ修正。根拠はminimum profile 540秒（累積4→16の線形外挿2,160秒）とminimum train 10 updates/135秒（100 updates・累積4→16の線形外挿5,400秒）。いずれも4B通常形状での未測定外挿で、profileが推定を超える場合は学習を開始しない。
- Stage A scopeを14,400秒、GPU job予約6,300秒へ変更。seed scopeは43,200秒、job予約36,000秒、1 seedのみ。GPU利用可能性・CUコストの保証ではない。
- 予算ledger/config/Notebook/計画/テストを同期し、全Qwen suite 340 passed、4 skipped。`git diff --check`もPASS。新scopeのGPU割当要求は、この修正をcommit後にのみ行う。

# 2026-12-09 Colab GPU割当て経路の一次資料調査

## 2026-12-11 Stage15 corrected-source minimum development evaluation

- Local CPU BF16 evaluation completed all four planned arms on the same 64 GSM8K/ARC-Challenge development requests, seed 101, pinned Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`, and corrected source commit `29bf336ba7ef245cdde0e1061a690e53ba122caa`. Official test data was not accessed. Per-arm counts: frozen 23/64, correlated IC-SWPL 46/128 draws, correlation-removed 46/128, and expected-weight 23/64; each aggregate is macro accuracy 0.359375 (ARC 0.71875, GSM8K 0), with zero length failures. The stochastic arms use 2 independent draws per prompt; accuracy denominators are draw-level.
- Hash/provenance-gated analysis passed, found no missing shards, and reports paired effect 0.0 with CI [0, 0] for all three planned contrasts. This is `DEVELOPMENT_ONLY`, one seed and one small request set: it does not establish efficacy or equivalence. The apparent correlation/independence match is likewise low-powered. Expected-weight comparison is explicitly confounded by BF16 rounded-mean behavior (`stochasticity_attribution=UNCERTAIN`). Full per-request JSONL, configs, environment, and ledgers are held outside Git at `D:\IC-SWPL-runtime\local-eval\stage15\corrected-minimum-20261211T101024Z`; aggregate analysis and evaluation summaries are recorded under `results/qwen3-4b-stage15-minimum-dev-2026-12-11/`.
- Windows CPU BF16 total evaluation wall time was about 2.8 h (baseline 1,244 s, correlated 2,806 s, independence control 2,784 s, expected-weight 1,359 s); the matrix ledger reserves 9,000 s per arm and records actual job durations 1,247/2,810/2,788/1,362 s, no budget overruns. These timings inform CPU planning only, not Colab GPU throughput.
- The Stage15 minimum GPU training/checkpoint audit and artifact transfer had already passed on a dedicated L4. This remains a minimum implementation/development run only. Next evidence-bearing step is budget-aware normal development on train/dev splits; do not access official test until confirmation plan and compute ceiling are fixed and approved.

## 2026-12-11 現在snapshot: local runtime probeと独立checkpoint監査

### Prior checkpoint hash audit correction

- `b96dadf` Git treeのcanonical POSIX-path hash is exactly `e3ec7a6d13ec6cfc50ec64a429d1614c9ea8bc8bea2e37b9e235c421baac7193`, matching the training run's code-tree SHA; all 115 tracked code-tree files in the LF audit checkout match their Git blob bytes. Earlier mismatch came from Windows `str(Path)` separators and CRLF checkout bytes. `src.run.code_tree_sha()` now canonicalizes POSIX relative paths and LF newlines (commits `03bf123`, `408240c`); guards/resume tests and a full current Windows/Git-blob digest comparison pass.
- A fresh local CPU checkpoint audit then reached the CUDA RNG validation and could not restore the saved CUDA generator on CPU. This does not negate the original training-time CLI and watcher restore PASS, but the independent L4 Notebook shutdown audit remains outstanding.

## 2026-12-11 stage09 Colab setup (partial, session state lost)

- Dedicated L4 allocation eventually returned `Session READY`; explicit CLI state file showed the named session registered and exact status `IDLE`, hardware L4. Notebook 01 then executed remotely on that runtime.
- Actual environment: NVIDIA L4 (23,659,151,360 bytes; BF16 supported), Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.52.4. Setup resolved and checked 39 packages; offline suite 339 passed with one optional bottleneck version warning. Full environment/revision provenance is in `provenance/colab-environment-stage09-20261211.json`.
- Direct SHA-256 of the committed Git blobs matched runtime requirements lock (`9cca1a15…8aa7f7`) and runtime provenance lock (`30b66d93…71c40d`); the lock review gate was complete. The earlier apparent mismatch was caused by hashing the Windows CRLF working copy instead of Git blob bytes.
- The named session JSON had been placed under `/tmp`; after OS temporary cleanup, `colab ls` could no longer access the named runtime. Its current runtime status is UNCERTAIN; an account usage read reports one active assignment but cannot identify its owner. No other session was enumerated or touched. The full Notebook 01 output remains outside Git at `D:\IC-SWPL-runtime\monitor\stage09\01_setup_output.ipynb`.
- Future dedicated sessions must use a persistent owner-only WSL config path, e.g. `/home/user/.cache/ic-swpl-colab-private/sessions.json`, consistently for allocation, status, exec, and transfer. The watcher now accepts explicit `--config` (commit `5ed91ff`).

- Qwen3-4B CPU BF16 synthetic runtime probeが完了。Pinned revision、137-token prompt、32-token greedy generation、2 measured requests/candidate。thread数1/4/8/16のmedian throughputは0.477/1.477/1.649/2.055 tokens/s。16 threadはmedian 15.574秒/request、model load 6.747秒、peak RSS 9,199,587,328 bytes。token outputとmodel weight SHAは候補間/前後で一致。task dataなし、採点なし。watcher・budget audit PASS、464.4秒経過、1,800秒予約を計上。CPU-onlyなのでColab CUを使っていない。
- Fresh audit時点ではWindows path separatorによりrun `code_tree_sha=e3ec7a6d…`を再現できずFAILと記録したが、後日Git blob tree hashが同値で全115 source file bytes一致と確認（commit `03bf123`）。ローカルCPU監査はCUDA RNG restoreを行えず未完了。学習時CLI audit・checkpoint watcher restoreはPASS、artifact checksumも一致している。正確なtraining commitとColab Linux runtimeでのNotebook shutdown auditは未実施。
- Read-only Colab CLI usage: 2026-12-11 01:14 UTCに101.53 CU、2.73 CU/hour、active assignments 1。保存済み専用session nameはlocal CLI stateからnot found、一覧のL4 assignmentはowner/session nameに結び付けられない。接続・変更・停止はしていない。session識別とNotebook shutdown auditを解決するまでruntimeを止めない。
- Local GSM8K/ARC task evaluation、結果解析、独立確認試験は未実施。H-F1〜H-F3はUNCERTAIN、H-F4未検証。公式test split未使用。CPU synthetic timingからtask scoreや仮説判定を推定しない。

## 2026-12-10 Colab CLI L4 monitor (in progress)

- The researcher authorized one monitoring-through-execution scope. It is bounded to 14,400 total seconds, 7,200 seconds of approved GPU jobs (F1 2,700 s, minimum profile 1,800 s, and 10-update training 2,700 s), a 900-second shutdown-audit reserve, one dedicated L4 session, and a 240-second retry interval. The allocation polling window is capped at 1,800 seconds to retain setup and job time.
- WSL Colab CLI 0.8.1 authenticated with ADC. Read-only `usage` before allocation reported 111.73 CU, 0.00 CU/hour, and 0 assignments. The fifth dedicated L4 request succeeded, but the WSL ephemeral HOME containing its local session token disappeared when WSL exited. `colab sessions` then showed the sole active assignment was the just-created L4 endpoint; that exact endpoint was stopped. Read-only usage after stop showed 111.60 CU, 0.00 CU/hour, and 0 assignments, a 0.13 CU balance delta across the brief allocation. Exact account balance is retained outside Git.
- No Qwen model, dataset, training, generation or evaluation ran. Requests 1–4 and 6–8 returned HTTP 503; dedicated-name `status` after each refusal was `not found`. The second monitor uses a WSL keepalive so the `/dev/shm` session state will persist. As of 2026-12-10 10:42 UTC, read-only usage remained 111.60 CU, 0.00 CU/hour and 0 assignments. Read-only CLI usage/status do not report free GPU capacity; every 240-second `colab new --gpu L4` check is an actual allocation request. No unrelated endpoint was stopped or modified; the one read-only account session listing was used only to identify the just-created L4 endpoint. Artifacts and approval ledger remain outside Git under `D:\IC-SWPL-runtime`.

## Synthetic controller checkpoint size (CPU only)

- Used the actual `Controller(rows=2560, cols=9728, hidden=2560, d=4)` shape and `save_training_state()` serializer without loading Qwen, reading data, or using a GPU. The controller has 90,782 FP32 parameters. A synthetic step-0 payload measured 383,612 bytes; after one synthetic AdamW update the payload measured 1,115,955 bytes. A simple step-0 plus ten-update-payload estimate is 11,543,162 bytes (~11.0 MiB).
- This fixture used a 32-element synthetic order and fixed-length provenance hashes. It does not measure real training logs/order/RNG metadata, Drive durability, checkpoint I/O latency, or actual Qwen training storage. Temporary files were isolated outside the repo and removed on exit.

## Minimum-development profile setting propagation audit

- The reviewed `chunk`, `recompute`, AdamW backend and attention backend flow from profile measurements into the decision, selected config, generated training command and checkpoint provenance. Guards bind profile/dependency SHA, train split SHA and same-GPU environment, and reject any config/decision mismatch. Test fixtures also confirm the complete profile and decision records are copied into the training run.
- The hash-locked Colab Transformers 4.52.4 `Qwen3Attention.forward` dynamically reads `self.config._attn_implementation` and selects the configured attention interface; the profile mutates that config field for each variant. Two relevant CPU fixtures passed / 1.97 s. This is source/fixture evidence only; no Qwen/Colab forward, CUDA measurement or numerical comparison has validated the live path.

## Local CPU BF16 probe partial-artifact safety

- `runtime_probe()` now atomically writes a candidate before warmup and publishes each completed generation sample before the next deadline check. A handled timeout/exception marks the probe artifact `failed`, preserves partial samples and the exception, and attempts to save resource metrics before re-raising. Probe artifact schema advanced to 2. Partial candidates cannot be mistaken for a completed thread comparison; the one-attempt approval ledger remains failed.
- Added timeout regression fixture. Isolated Windows evaluation venv: `tests/test_guards.py -k runtime_probe` 3 passed / 37 deselected / 2.37 s. An initial run under system Python 3.11 lacked Transformers package metadata and failed 2 tests; rerunning in the repository's locked venv passed. No real model inference, data access, or performance probe.

## Windows BF16 local-evaluation cache read-only check

- 2026-12-09のローカル事前確認で、固定Qwen3-4B revisionのモデル・tokenizer必要ファイルがHF cacheから10/10解決し、D:空き1,821.52 GBを観測。ファイルを再hashしていないため、2026-12-07 manifest hash検証とは別の存在確認に限定する。model/data load、forward、download、generationなし。
- これにより承認済みprobeに必要なno-download cache preconditionは現時点で満たす。CPU BF16実推論速度・評価所要時間は未確認であり、CPU timing probeは承認待ちのまま。

## 2026-12-09 CUDA profile計時境界の修正

- 候補更新後のCUDA optimizer kernelが非同期で残ると、profileの`elapsed_seconds`がoptimizer backend差を正しく含まない可能性があった。`src/run.py`でoptimizer後にdevice同期してからelapsedを記録し、trainerの計時境界に揃えた。
- 新しいソース回帰テストを含む`tests/test_profiling.py`: 18 passed / 3.00秒（Windows CPU）。Qwen/CUDA profile実行や測定結果はない。今回のコード変更後にはF1/profileを新commit上で取得する必要がある。

- 2026-12-09に公式Colab CLI issue #282を確認。同じ`/tun/m/assign` HTTP 503がL4/A100/G4で続き、投稿者はCU残高・OAuth scope・active sessionなしを確認しつつWeb UIからL4接続できたと報告している。CLI 0.7.4/0.8.0の報告で、当環境の0.8.1や過去の失敗原因を確定しない。Issueは未解決で公式修正告知なし。`COLAB_CAPACITY.md`へこの根拠と判断分岐を記録した。
- 次の段階はGPU要求を繰り返すことではない。実験承認後に、retry無効・専用名でCLI要求を一度だけ診断し、再度503なら証拠を保存して停止する。ColabブラウザNotebookは別経路の候補だが、CLI専用方針からの切替は未承認で未実施。Colab Enterprise/GCP Marketplace/レンタルGPUも有料候補で、見積りと新しい予算承認が必要。調査中にruntime/session/課金GPUは起動していない。

## Qwen評価の主要条件をソース静的監査

- `src/run.py`の入力条件は`prompt_condition()`が入力token embeddingの平均だけから作り、評価経路では各例・各抽出で`h.effective()`を一度呼び、`h.bind(eff)`を自己回帰生成全体へ適用する。各出力は生成後にreference scorerで個別採点するため、答えを重み選択へ渡す経路は見つからなかった。
- `swpl_corr_ind_eval`と`swpl_corr_mean_eval`はcheckpoint validation/load両方で`swpl_corr`の同一controller artifactを使う。`distribution.Controller`は`ind`で依存係数`b`を0化し周辺knotsを保ち、`mean`は同じknotsの期待値を使う。評価ログに各drawの応答を保持し、draw平均・投票・best-of-Nは選択に使わない。
- これはソース経路の確認であり、Qwen/CUDA integration、runtimeにおける一回bind、実重みの有効性、数値/性能、公平な成果物転送は未検証。静的監査では修正必要な逸脱を確認していない。local CPU runtime-probeは研究者承認待ちで未起動。

- WSLで公式Colab CLI `0.8.1`を確認。`colab --auth=adc usage`が成功し、その時点の対象ADCアカウントについて残高あり・使用率0.00 CU/時・Active assignments 0を報告。残高の具体値は公開Gitに保存しない。`colab new --help`でT4/L4/G4/H100/A100要求構文を確認したが、GPU要求は実行していない。`colab sessions`も呼んでおらず、他sessionにアクセスしていない。
- WSLにある実際のCLI 0.8.1ソースを読み取り専用で追跡。`colab new`はlegacy assignment tunnelの`Client.assign()`を使い、既定で502/503/504/ReadTimeoutに対して最大3回retry（10秒から指数backoff）。412はactive-session/usage/capacityの総称、503はToS承認またはtemporary capacityという一般案内へ変換される。応答bodyはprivate CLI logに記録される実装だが、前回ログと当時の環境変数はrepository evidenceにないので実際のretry数・原因は不明。次の承認済み一回要求では`COLAB_CLI_ASSIGN_RETRIES=0`を使い、response bodyをGit外で保存する方針を追記。
- RUNBOOKの一回要求例をself-containedにし、揮発CLI HOME・既存ADC file・retry無効化・timestamp付き専用session名を初期化する。`git diff --check` PASS。これは手順文書の整形のみで、CLI command、GPU request、testsは実行していない。commit `74a34c4`。
- Google public Colab REST APIの`ErrorInfo`説明は、過去のCLI 0.8.1 `new`が使ったtunnel経路と混同できないことを明記。今回の調査はinstalled sourceのread-only inspectionのみで、runtime作成・session一覧・再試行はない。
- この結果はADCでColab usage APIを照会できた証拠であり、表示アカウントのメール確認・全アカウントの稼働状況・GPU割当て成功は証明しない。前回の専用G4要求はHTTP 503だが、詳細response bodyが未保存で拒否理由は未確定。
- 履歴上の専用G4要求に対して同じ要求名のstatusは`Session not found`だった。今回のusage確認では割当てを再要求していない。過去のG4拒否は`COLAB_CAPACITY.md`にも明記し、要求なしの現在照会と区別した。
- Colab CU予算は公開第三者の固定GPU単価を使わず、割当て後の`colab usage` live rateで残高とruntime ceilingを計算する手順を追加。no-session時の0.00 CU/時はGPU料金見積りではない。Google FAQはCU/availabilityをdynamicとしており、公式CLIは現在のusage rateと残高を表示する。
- Google公式FAQ・Colab CLI・runtime create API・Compute Engine quota・Colab Enterprise pricingを確認し、`COLAB_CAPACITY.md`に要点と運用順を記録。公式Colab CLIはLinux/macOSをサポートし、handoffで実施したADC scopeはCLIの公式例と一致する。認証成功はGPU割当ての証拠ではなく、CU残量もGPU容量の保証ではない。
- Google public runtime-create REST APIの`FAILED_PRECONDITION`には詳細理由とrequest-rate quotaがある。一方CLI 0.8.1の`new`はlegacy tunnel経路のため、そのstructured errorを前回失敗に当てはめない。過去response bodyがなく原因は未確定。将来の単一CLI要求ではauto-retryを0にし、CLI response bodyをGit外へ保存する。
- Colab Enterprise / GCP MarketplaceまたはGPU VMは代替候補だが、地域・GPU構成・稼働時間を決めた実見積りと承認が必要。Compute Engine GPU quotaは必要条件であり、zone容量保証ではない。専用runtime経路でDrive mountを永続化手段にできないため、実施する場合は永続object storageと検証済みhandoff packを使う。
- 今回の調査中にGPU runtime、Colab session、課金リソースは起動していない。ADC usage照会は成功したが、表示アカウントのメール、subscription tier、個別拒否のresponse body、現在のGPU容量は不明。研究者承認前のGPU実験は未実施。

## 2026-12-09 Windows CPU FP32 preflight headroom update

- A read-only preflight on the Windows CPU environment observed 25,556,209,664 bytes available physical RAM and 15,962,230,784 bytes per-process commit allowance. The FP32 Qwen3-4B raw-weight floor is 16,120,000,000 bytes; this snapshot was 157,769,216 bytes below that raw floor.
- Hardened the host guard to require the raw floor plus max(10% of the floor, 1 GB). For FP32 this is 17,732,000,000 bytes, leaving the observed commit allowance 1,769,769,216 bytes below the guard. The guard blocked before model/tokenizer/data load. Evidence: `results/local_qwen3_4b_cpu_fp32_preflight_2026-12-09.json`.
- Focused guard tests: 4 passed / 0.14 s; complete `tests/test_guards.py`: 32 passed / 6.02 s on Windows CPU. This is not a measured inference peak or fit guarantee. No Qwen forward, generation, local evaluation, GPU, or Colab runtime was used. A new local evaluation approval is still required.

## 2026-12-07 Windows CPU local-evaluation environment

- WSL `/mnt/d` imports failed with EIO, so created an isolated Windows CPython 3.12.12 CPU environment on `D:\IC-SWPL-runtime` (outside Git and HF cache). Added a Windows-specific hash lock for Torch 2.6.0 CPU, Transformers 4.52.4, datasets 3.6.0, NumPy 2.3.5, safetensors 0.6.2 and pytest 8.3.5; pip 25.3 is pinned separately as installer tooling.
- `uv pip sync --require-hashes` installed 45 locked packages; `uv pip check` passed. `src.preflight --backend cpu-windows` passed and recorded 2.6.0+cpu, no CUDA build, package versions and lock SHA. No Qwen checkpoint or benchmark data was fetched or loaded, and no evaluation ran.
- Local RAM observed via Windows API: 68,542,832,640 bytes total, 28,454,440,960 available; process working-set APIs returned values. The 4B FP32 weight floor is ~16.12 GB, so it clears the necessary raw-weight floor at this snapshot only; peak load/generation fit and performance are unmeasured.
- Added `setup_env_windows.ps1`, `requirements-cpu-windows.in/.lock`, Python ABI and runtime provenance. Added Windows RAM/process memory collection and a `cpu-windows` preflight backend.
- Focused Windows tests: 9 passed after fixing a test-injection binding issue; the broader related set had 43 passes and 2 initial runner-fixture failures, which were corrected and passed in the focused rerun. `git diff --check` passed. Re-running `setup_env_windows.ps1` reproduced dependency sync and `cpu-windows` preflight. A baseline-only matrix JSON dry-run emitted one native Windows argv array with placeholder approval fields; no ledger, model, data or run was created. The native argv runner has fixture coverage only and has not executed a Qwen workload. Colab G4 allocation is still refused; no GPU runtime exists.

## 2026-12-07 update-boundary continuation recheck

- On the current Windows CPU environment, reran the continuous-vs-split synthetic resume test for both default and fused AdamW, plus controller weight restore and independent-process checkpoint restore: 4 passed in 6.74 s. It validates fixture state/RNG/order/cursor/log restoration only; exact Qwen/CUDA/Drive continuation remains unproven and is not claimed.
- No model/data, GPU, Colab session, training or evaluation was accessed. Full evidence is in `VERIFICATION.md`.

## 2026-12-07 repeated frozen-weight preparation optimization

- Code inspection found each IC-SWPL micro-forward reconverted the unchanged 24,903,680-element Qwen3-4B base matrix to FP32 for coordinate normalization and bounded rounding, and recomputed its RMS. Added a controller-local cache keyed by storage pointer, tensor version, device, dtype and shape; it invalidates on mutation/replacement and is excluded from checkpoints. FP32 cache adds about 99.6 MB for the 4B target matrix and must be included in real VRAM profile results.
- Combined loss/gradient diagnostic readback into one stacked host transfer per optimizer update. Fake/CPU exact-output, bounded-cast equivalence and invalidation tests passed with the existing chunk/recompute equivalence checks: 6 passed; compileall passed.
- This is a code-path optimization hypothesis, not measured speedup. No Qwen/benchmark data or GPU was used. Current commit requires fresh code-matched F1/profile before any training.

## 2026-12-08 normal-F3 Colab execution surface

- Added `notebooks/06_normal_development.ipynb` as a separate, default-disabled Colab path. It records environment/config provenance, requires new stage-specific profile or single-seed approval, performs CUDA kernel preflight before data/model access, verifies train/dev data and dedup audit, profiles the normal Qwen3-4B shape, and generates five `src.matrix` commands for a reviewed profile decision.
- Training remains behind a second explicit opt-in and uses the existing checkpoint watcher; the final cell requires the five expected arm outputs, CLI and watcher checkpoint records, independent restore audit, and approval-ledger review before it can report stop-safe. It then packages and verifies each arm with its data/provenance for local scoring. It never shuts down the Colab VM.
- Notebook cells compile and static regression tests cover disabled defaults, stage budget arithmetic, preflight ordering, five watcher-wrapped arms, and shutdown audit. Colab, model/data downloads, GPU, and Drive durability have not been tested. Normal local evaluation scope is now implemented but unrun; SFT scope remains unfinished.

# IC-SWPL Qwen progress

## 2026-12-09 Colab CLI allocation read-only check

- WSL ADC-authenticated CLI read-only commands report 111.73 CU, 0.00 CU/hour, zero active assignments, and no active server sessions. No new runtime/allocation was requested in this check. A positive CU balance is not a GPU allocation guarantee.
- Google’s current FAQ states that Colab resources and GPU types are not guaranteed and availability/usage limits fluctuate; paid access also depends on availability and CU. Prior G4 HTTP 503 therefore establishes an allocation failure at that attempt, not that the account lacks CU or that all GPU allocation is impossible.
- If an experiment is authorized, the next bounded action is one short allocation probe under a separately reviewed budget; only after successful allocation should environment inspection and the already-defined checkpointed profile begin. No automatic retries or accelerator fallback. If allocation fails, compare a GCP Marketplace/Colab Enterprise VM (requires regional/global GPU quota and direct cloud billing) with an independent GPU host. No probe, purchase, or new charge was made here.
- Official sources: [Colab FAQ](https://research.google.com/colaboratory/faq.html), [Colab on GCP Marketplace](https://research.google.com/colaboratory/marketplace.html).

### Allocation refusal cause classification correction

- Google’s official Colab API documentation lists GPU capacity shortage, exhausted usage quota, and too many active runtimes as examples of `FAILED_PRECONDITION`. Therefore the prior CLI `Allocation refused (precondition failed)` / HTTP 503 does not identify one cause; do not conclude CU shortage, regional GPU shortage, or terms acceptance from that response alone. The current read-only CLI snapshot reported 111.73 CU, 0.00 CU/hour and no active sessions, but does not reveal backend quota or future capacity.
- Future allocation attempt is a resource request that may consume CU if it succeeds, not a free availability probe. Under a new explicitly approved scope, make at most one uniquely named request; on explicit refusal record and stop. If outcome is ambiguous, query only that exact requested session and do not issue a duplicate. No other-session inventory/status and no automatic GPU fallback/retry. See `RUNBOOK.md` and `PRETRAIN_OPTIMIZATION.md` for the detailed gate.
- Source: [Google Colab API runtime creation failure semantics](https://developers.google.com/colab/api/reference/mcp).

## 2026-12-08 Qwen3-4B local snapshot preparation

- Downloaded the pinned Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c` into the external `D:\IC-SWPL-runtime\hf-cache`; all 10 requested snapshot files are present (8,060,896,856 bytes). The HF CLI returned exit 1 because Windows could not create a symlink for the small index file. Copied that file from its completed Hub cache blob, then independently verified its SHA-256 and all 10 manifest file hashes.
- Offline metadata inspection passed: Transformers read the Qwen3 config (36 layers, hidden 2560, vocab 151936) and tokenizer; safetensors opened all three shard headers and found 398 tensor entries total. Weight tensors were not materialized into RAM. No generation, scoring, training, benchmark/test data, GPU, or Colab session was used.
- Manifest: `results/local_qwen3_4b_snapshot_2026-12-07.json` (download timestamp is UTC). This makes the snapshot file-complete and metadata-readable, not a proven model-load or inference fit. Next: preserve the CPU local-eval lane and, after its explicit evaluation scope is approved, measure real load/peak RAM/runtime without touching the researcher's other session. No official test split was accessed.

## 2026-12-09 Local RTX 4060 feasibility gate

- Researcher selected the local GPU lane. Read-only precheck observed RTX 4060 8,188 MiB total, 5,765 MiB in use, 2,192 MiB free; host RAM 63.8 GiB total / 22.9 GiB free. Existing GPU consumers were left running and untouched.
- Reused the existing WSL CUDA environment (Torch 2.6.0+cu124, Transformers 4.52.4) for a 2x2 CUDA matmul only: PASS. GPU reports CC 8.9 and BF16 support. This proves basic local CUDA kernel execution, not Qwen integration.
- The reviewed Qwen3-4B BF16 configuration has a conservative raw-weight floor of 8,060,000,000 bytes (~7,687 MiB, computed from the code's 4.03B parameter upper estimate), before model-loading overhead, activations, controller state, optimizer state, or generation cache. Current free VRAM is far below this; the existing `load_model()` preflight should refuse before download/load. No Qwen tensors were loaded, and no training/evaluation was started.
- Even reclaiming all other GPU allocations would leave at most about 501 MiB below the 8,188 MiB device capacity after the estimated BF16 raw-weight floor. This does not prove a load failure by itself, but it leaves no credible room for forward/backward activations or temporary tensors. Decision: the 8GB RTX 4060 is unsuitable for the current full 4B BF16 training path; waiting for this card to become idle is not a viable fix. Do not stop another process or attempt a model load. Use a dedicated GPU with substantially more memory under a separately approved scope, or redesign precision/offload as a distinct, validated research condition. No process was stopped. The unchanged temporary `pytest-of-user/` and `tmpoxq9jsw_/` directories remain untouched.

## 2026-12-09 Qwen3-4B CPU load and Windows commit guard

- Offline CPU BF16 load-only probe of the verified local snapshot succeeded in 74.67 s (4,022,468,096 parameters; parameter storage 8,044,936,192 bytes; Transformers 4.52.4 / Torch 2.6.0+cpu). Qwen config was 36 layers, hidden size 2560. No forward, generation, scoring, dataset, CUDA model work, or training ran. The probe did not capture process peak RSS; system commit availability decreased from 14,791,753,728 to 5,940,355,072 bytes while loaded. Evidence: `results/local_qwen3_4b_cpu_load_probe_2026-12-09.json`.
- Local CPU FP32 evaluation uses a BF16 base load followed by an FP32 cast. At a separate fresh snapshot, physical RAM available was 25,289,322,496 bytes but Windows per-process commit allowance was 15,613,247,488 bytes, below the 16,120,000,000-byte conservative FP32 raw-weight floor by 506,752,512 bytes. We did not attempt FP32 load. The previous guard only checked physical RAM and could admit a load that exceeds Windows per-process commit allowance.
- Fixed Windows `host_memory()` to record `ullAvailPageFile` as per-process commit allowance and made the Qwen host weight-floor gate reject when either physical RAM or reported commit allowance is below the requested dtype floor. Linux environments without an equivalent measured commit field retain the existing physical-available check. Added synthetic regressions for sufficient and insufficient commit; `tests/test_core.py::test_host_memory_includes_process_rss_snapshot` plus `tests/test_guards.py`: 32 passed in 4.38 s on the Windows CPU environment.

## 2026-12-07 WSL Colab CLI and model-cache recheck

- Rechecked host storage without stopping or modifying WSL: C: 0.13 GiB free; D: 1,894.48 GiB free and Windows reports both volumes healthy. WSL root has a reported 838 GiB free, but writes under `/tmp` fail with `EROFS`. A uniquely named temporary write/read/delete probe on `/mnt/d` passed; no WSL shutdown, VHDX move/compaction, or cache deletion occurred.
- Read-only inspection of the exact pinned Qwen3-4B snapshot found its index expects three safetensors shards. Shards 1 and 3 are present (3,957,900,840 and 99,630,640 bytes); shard 2 is absent. The cache has a 2,546,528,822-byte `.incomplete` blob. This is not a loadable model; no download/load was attempted.
- Colab CLI 0.8.1 default invocation failed because it could not write `/home/user/.config/colab-cli/colab.log` on the read-only WSL filesystem. Created an external D: CLI home at `D:\IC-SWPL-runtime\colab-cli-home`, pointed `GOOGLE_APPLICATION_CREDENTIALS` to the existing ADC JSON read-only, and ran `--auth=adc version` and `whoami`: both exit 0. Identity output was captured only in process memory and not recorded. No session enumeration, status, creation, connection, or GPU operation occurred.
- Updated `RUNBOOK.md` and `GOAL.md` with the recovery path. At that diagnostic checkpoint (before the G4 request recorded below), the prior rejected L4 scope was expired and no new runtime had been requested; the read-only WSL root and missing model shard still block local model setup.

## 2026-12-07 authorized G4 profile allocation attempt

- Used the researcher's previously approved six-hour total cap for one dedicated G4 request, limited to the normal F1 smoke + training-shape profile stage. The approval record is outside Git at `D:\IC-SWPL-runtime\approvals\profile-20261206T202416Z.json`: total 21,600 s, GPU job reservations 2,700 + 1,800 s, audit reserve 900 s, setup/download/overrun allowance 16,200 s.
- WSL HOME was read-only; D: HOME allowed `version`/`whoami` but the CLI's auto-update settings SQLite lock failed with EIO on `new --help`. `/dev/shm` HOME passed `new --help`. Using the pinned CLI 0.8.1 and existing ADC, requested only `G4` once under unique session name `ic-swpl-qwen4b-prof-20261206T202416Z`.
- Colab backend returned HTTP 503 while allocating G4. A status query for that exact new session returned `Session not found`. No runtime was created and no model/data/download/GPU training ran. No session listing or other session query was performed. The allocation refusal suggests unavailable capacity, but the CLI also reports first-time terms acceptance as another possible 503 cause.
- Do not retry this G4 scope or fall back to another GPU. Resume only after the researcher confirms the account's Colab terms are accepted or capacity changes, then create a new approved scope. No conclusion about model fit, GPU performance, or cost was obtained.

## 2026-12-08 normal local evaluation preparation

- Added a dedicated normal-development local scoring path: one shared frozen Qwen3-4B baseline and seven method arms for each of the three trained seeds. The two correlation ablations reuse the correlated controller checkpoint. This is 22 evaluation jobs, each with 128 dev examples/task and four independent draws; the 32,768 generated-token-per-arm figure is a static maximum at the configured 32-token cap, not measured work time.
- Added distinct persistent approval-ledger scopes, explicit per-job CPU FP32 deadline and setup-allowance inputs, matrix checkpoint mapping/validation, and run guard checks. No duration is claimed as measured; 2,700 seconds is only the fail-closed minimum accepted by the current guard.
- Added safe verified handoff extraction (verify archive, reject existing destination, extract into temporary tree, recheck sizes/SHA-256, atomic publish) and `LOCAL_EVAL_RUNBOOK.md` covering artifact transfer, exact-commit evaluation, budget measurement, and current limitations.
- Offline validation: `tests/test_approval_budget.py`, `test_guards.py`, `test_handoff.py`: 78 passed; `test_colab_sync.py`, `test_job_watch.py`: 41 passed, 1 skipped. An initial pytest invocation from repository root failed collection because this suite requires `PYTHONPATH=.` in `experiments/qwen`; rerun from the documented project directory passed. No model, task data, local full evaluation, Colab session, or GPU was accessed.
- Still unverified: local Qwen3-4B load/generation, RAM/runtime, handoff transfer durability, actual per-job deadline, and scores. The prior WSL disk/write/cache issue must be rechecked before any evaluation. No test split was read.
- Repository update: commit `909e75ec52c6325be6a46a28a14ea095f1a20a13` pushed to `origin/main`; `git ls-remote` matched the local HEAD. Existing untracked `pytest-of-user/` and `tmpoxq9jsw_/` directories were left untouched.

## 2026-12-07 current gate snapshot (HEAD `c61bdfbc5588eeeb4ff0ec9bbe25f8bb6c75bfe3`)

- Research target remains Qwen3-4B to measure practical runtime, VRAM, and budget at a larger scale. The method samples one input-conditioned distribution over actual target weights per input, then holds that effective weight fixed for the whole autoregressive generation. F1/F2/F3 require distinct fixed, decorrelated, and expected-weight controls; no answer-conditioned selection, best-of-N, or voting. No Qwen result supports a hypothesis judgment yet.
- Read-only Windows volume check: C: 259,895,296 bytes free (~248 MiB); D: 2,023,219,228,672 bytes free. WSL home still has the recorded `EROFS` write failure and cache traversal `EIO`; its guest-reported free capacity is not usable evidence. The pinned 4B cache has an incomplete blob and no verified complete/loadable snapshot. No retry, deletion, WSL shutdown, or Colab session operation was performed.
- GPU/Colab F1, profiles, minimum training, and local real-model evaluation remain unrun. The old allocation-refused L4 scope is expired; no fresh GPU approval/runtime is available. To resume local preparation safely: restore host C: headroom and filesystem health, verify WSL writes and cache integrity, then recover the pinned model to a volume with adequate capacity. For Colab work, obtain a new dedicated-runtime scope and leave all other sessions untouched.
- This is a documentation/current-state reconciliation only; no experiment or test was run in this update. Earlier timestamped entries remain historical evidence.

## 2026-12-07 pre-experiment compute-path optimization

- Source audit found Notebook 03 and the `development` ledger required the normal-F3 profile before the minimum 10-update training, even though the minimum train command consumes only the minimum profile. That extra profile has 16 candidates × (one warmup + two measured updates), up to 48 optimizer updates / 768 micro-forwards and a separate 1,800-second cooperative reservation. This delayed the viability check without supplying evidence needed by it.
- Added a `minimum_development` approval sequence (`f1_smoke` → `minimum_profile` → `minimum_train`) and CLI scope guard. Its proposed job reservations are 7,200 seconds; under the former 21,600-second total ceiling, setup/download/overrun reserve increases from 11,700 to 13,500 seconds, with 900 seconds still reserved for shutdown. No scope has been approved or started.
- Notebook 03 now retrieves only minimum train/dev data in this stage; it no longer spends the first-stage budget on normal-F3 profiling. The normal profile remains a required separate optimization before normal F3 training, after reviewing minimum artifacts and local evaluation; its dedicated later-stage approval workflow is implemented in Notebook 06, but not executed. The minimum profile decision instructions now apply all four measured axes (`chunk`, `recompute`, `optimizer_backend`, `attention_backend`) so the optimized config can satisfy the train CLI's exact decision check.
- This is an execution-plan/code-path change, not a measured speedup. Final targeted Windows CPU/fixture suites for guardrails, approval accounting, and Colab Notebook sync passed: 80 passed / 57.75s. No Qwen model, task data, Colab runtime, or GPU was used; CUDA/Drive behavior remains unverified.

## 2026-12-07 normal-F3 budgeted CLI preparation

- Added independent approval-ledger scopes for normal-F3 profiling (`f1_smoke` → `f3_profile`) and one-seed primary training. Each seed scope permits exactly five ordered arms (`swpl_corr`, `swpl_ind`, `swpl_static`, `det`, `lora`), 100 updates/arm, and 2,700 seconds/arm. `src.matrix` emits watcher-wrapped commands bound to seed/arm/scope; the train guard requires the canonical Qwen3-4B full-development config with only the four reviewed profile settings changed. Existing minimum and legacy scope paths remain available.
- The static deadline plan is substantial: profile plus three seed scopes = 86,400 seconds (24 hours) of total ceilings, including 45,000 seconds job reservations, 37,800 seconds setup/overrun allowances, and 3,600 seconds shutdown. This exceeds the historical six-hour scope and is neither approved nor measured. Full-model SFT and normal local evaluation are excluded pending their own memory/budget plan.
- Focused Windows CPU/fixture guard, matrix, ledger, and Notebook suites: 82 passed / 50.15s. No Qwen model/data, CUDA, Colab runtime, or Drive operation. SFT scope, local-normal-eval scope, actual resource measurements, and Colab execution remain outstanding.

## 2026-12-06 local evaluation readiness snapshot

- WSL local-CUDA metadata read at 2026-12-06 19:23 JST: RTX 4060, 8,188 MiB total / 2,039 MiB free, CC 8.9, BF16 supported; 8 logical CPU, 25.20 GB RAM total / 23.78 GB available; Python 3.12.3, PyTorch 2.6.0+cu124, CUDA 12.4, Transformers 4.52.4. The pinned Qwen3-4B revision is absent from the local HF cache. Snapshot: [`results/local_eval_readiness_2026-12-06.json`](results/local_eval_readiness_2026-12-06.json).
- The observed free VRAM is below the configured BF16 weight-only floor, so the local GPU cannot currently load this model under the reviewed path. CPU FP32 is a candidate sensitivity route because available RAM is above its approximate 16.08 GB weight floor, but model load/cast peak, inference rate and total local minimum-eval duration remain unmeasured; no model was downloaded or loaded.
- Static path review confirms controller conditioning uses prompt token embeddings only, one effective weight is bound once for the complete generation call, and optional target NLL is computed after generation under that same binding. `CUDA_VISIBLE_DEVICES=` WSL CPU/fixture tests for core, handoff, checkpoint monitor and notebook synchronization: 114 passed / 8.11 s. This is not Qwen or CUDA integration evidence. No other GPU process/session was inspected.

## 2026-12-06 local evaluation gate repair

- Replaced the nonexistent `configs/f3.minimum.optimized.json` local evaluation path with the checksum-verified handoff's `checkpoint/config.json`, so local evaluation uses the exact committed training config.
- Fixed an executable defect in the CPU FP32 sensitivity path: `--evaluation-job-seconds >2700` was accepted by CLI/matrix guards, but the sequential approval ledger enforced a hardcoded 2700-second reservation and would reject the run. The scope now persists one common per-arm deadline, incorporates it into all remaining wall-clock reservations, and rejects changing it mid-scope. Audit binds any extended reservation to run.json evidence for `device=cpu`, `evaluation_dtype=float32`, and the exact job deadline.
- Fixed dev evaluation provenance omitted from `run.json`; local evaluation ledger audits now have the required approval reference, stage, ledger entry/path and deadline evidence.
- WSL CPU-only full Qwen suite: 281 passed / 31.69 s; `compileall` and `git diff --check` pass. These are CPU/fixture checks only; no Qwen model/data, GPU, training or evaluation was run. CPU timing remains unknown and any runtime/budget still needs fresh researcher approval.

## 2026-12-06 4B setup provenance and pre-F1 memory gate

- Removed the confirmation Notebook's implicit `configs/f5.json` selection, which belonged to the legacy 0.6B series. It now requires an explicit config filename under `configs/`, displays model/tokenizer IDs/revisions and config SHA, and still reads only train/dev. Fixed the missing `json` import used when writing the candidate plan. The 4B confirmation config remains intentionally pending development results and pre-registration.
- WSL CPU-only `test_colab_sync.py`: 32 passed / 2.69s; all confirmation Notebook code cells compile and the explicit config guard is asserted. No test split or model/data was read.

- Added the same fail-before-download raw-weight VRAM floor to the shared Qwen3-4B CLI model loader. Local evaluation now stops with required/free/total byte evidence if the selected dtype's estimated weights alone exceed current free VRAM; passing remains necessary, not sufficient. A regression fixture asserts model and tokenizer loaders are never called below the floor.
- Model loading now resets CUDA peak counters immediately before `from_pretrained(...).to(device)` and records pre-load free/total VRAM, load-time peak allocated/reserved memory, and post-load allocated/reserved memory separately from the later training/evaluation peak. Controller/SFT checkpoint loading has its own peak record. Data flows to `resource_metrics.json`, F1 smoke/train, profile inputs, and eval batch artifacts.
- Failed model loads write `model_load_failure.json` with the failing phase, exception, structured preflight floor where available, and CUDA memory state/peaks when the runtime can still report them. This preserves evidence after an OOM instead of relying only on a console traceback.
- If writing the failure diagnostic also fails (for example, Drive disconnect), the original load exception remains primary and the artifact-write error is attached as an exception note.
- Full WSL CPU-only Qwen test suite: 269 passed / 31.45s, including fixtures for pre-download refusal, load-memory capture, OOM diagnostics, atomic artifact storage, and original-exception preservation. This is code/fixture evidence; no GPU, Colab, Qwen weights, task data, training, or evaluation ran.

- Fixed the 4B experiment notebooks recording the legacy 0.6B model/data revisions: setup lock provenance now references `f3.minimum.4b.json`; the offline planner uses the 4B minimum config; development chooses BF16/FP32 from current hardware, then records the selected 4B precision config.
- `environment_record` now records total and currently free GPU VRAM separately. F1 runs only the `swpl_corr` smoke arm, so setup checks the conservative 4.03B parameter weight-only floor for that selected dtype; it does not require the FP32 SFT control that F1 never loads. Other arms are checked by the shared loader when actually selected. Passing is explicitly not treated as proof that activations or execution fit.
- Corrected the setup guard so a BF16 F1 smoke is not rejected solely because a later FP32 SFT control is listed in the config. `test_colab_sync.py`: 32 passed / 2.74s, including a 16 GB/free 10 GB BF16 case that passes its 8.06 GB weight floor while the unrelated FP32 floor fails.
- Aligned the manual RUNBOOK F1/profile/planner commands and PRETRAIN_OPTIMIZATION static memory examples with the 4B target. Explicitly marked the existing F5 config as 0.6B-only; a 4B confirmation config is not yet implemented and must be fixed after development review before test access.
- WSL CPU-only tests: `test_colab_sync.py` + `test_preflight_environment.py`, 33 passed / 3.07s. These cover notebook JSON/source syntax, selected config provenance, memory-floor arithmetic, and fail-closed behavior. No Colab runtime, GPU allocation, model, dataset, training, generation, or evaluation was used.

## 2026-12-06 GPU eligibility and checkpoint-gate audit

- Static device eligibility review: Colab CLI 0.8.1 accepts T4, but the current Qwen3-4B BF16 F1 path rejects a device without BF16. T4 is compute capability 7.5 and has 16 GB; BF16 is unsupported there, while the alternate FP32 model weights alone are estimated at 16.08 GB. Current Qwen3-4B F1/profile are therefore not eligible on T4 without a separately implemented and reviewed precision path. No T4 runtime was requested. Sources: NVIDIA [T4 specs](https://www.nvidia.com/en-us/data-center/tesla-t4/), [compute capability table](https://developer.nvidia.com/cuda/gpus), and [CUDA feature table](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html).
- Rechecked checkpoint monitoring, checkpoint preflight, CPU fixture resume, and the independent Notebook shutdown audit with CUDA hidden: 43 tests passed in 26.53s and `tests/test_colab_sync.py` passed 25 in 2.71s. These validate fixture recovery and fail-closed comparisons only; Colab Drive durability and Qwen/CUDA restoration remain unverified.
- No model/data download, GPU allocation, Qwen execution, training, generation, or evaluation occurred. `PRETRAIN_OPTIMIZATION.md` and `RUNBOOK.md` record the T4 eligibility boundary before any future allocation request.

## 2026-12-06 current 4B readiness recheck

- Updated `IMPLEMENTATION.md` to distinguish the retained Qwen3-0.6B example matrix (3,145,728 coordinates) from the separate pinned Qwen3-4B target `[2560,9728]` (24,903,680 coordinates). The previous generic table exposed only 0.6B dimensions and could understate 4B memory/workload by about 7.92x. Config regression: 3 passed / 0.21s; this is a documentation/config consistency check, not a model or GPU measurement.
- Re-audited the local minimum evaluation and confirmation/analysis handoff: the matrix is limited to the fixed four arms and seed-101 minimum checkpoint, requires a real checkpoint directory and a separate approved local budget, and the CLI rechecks checkpoint/profile/config/data provenance before model loading. The confirmation notebook only builds a candidate plan from train/dev; test analysis requires the exact plan SHA and an external approval sidecar. Related WSL CPU/fixture suites: 48 passed / 2.79s. No model or test data was loaded.
- Re-ran the offline `f3.minimum.4b.json` planner: 10 optimizer updates, 40 training micro-forwards, 384 local development scoring requests, and at most 12,288 generation forward calls. The current config SHA-256 (`c197794296944c0106716150532151f61e366a2d38807cfc380b7fb12d7da12f`) matches the saved static plan. Measured wall time, VRAM peak, USD, and Colab compute units remain unavailable; this is not an execution estimate.
- Read-only audit of all six `*4b.json` configs passed: model and tokenizer share pinned Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`; GSM8K and ARC revisions are pinned; layer 14 and `[2560,9728]` target shape agree. This checks config consistency only, not that Hub artifacts are available or the target layer works on GPU.
- Audited the profile-to-train gate: profiles read only the train split and record paired update time, peak VRAM, and numerical diagnostics; they do not score task answers or auto-select a winner. Training requires a manually reviewed profile-bound decision in a fresh commit, and local handoff revalidates the recorded evidence. Related WSL CPU/fixture suites (`test_profiling`, `test_guards`, `test_checkpoint_preflight`, `test_handoff`): 61 passed / 3.28s. No Qwen, data, GPU, Colab or test split was accessed.
- Restored explicit Colab Notebook wording for capturing a fresh Unix scope timestamp immediately before requesting the dedicated runtime, the 11,700-second setup/overrun allowance, 900-second orderly shutdown reserve, and ledger retry/deadline behavior after a full-suite check exposed stale documentation assertions.
- Full WSL CPU/fixture suite: 257 passed / 33.60s with CUDA hidden. Qwen weights/data, GPU, Colab CLI/runtime, and test split were not accessed; no experiment was started. Dedicated L4 availability and current execution approval remain unresolved after the prior allocation refusal.

## 2026-12-06 local CPU/RAM measurement instrumentation

- Qwen eval resource output previously recorded CUDA peak allocation but omitted process RAM high-water, so the 4B CPU FP32 sensitivity path lacked measured model/evaluation peak RSS.
- Added Linux `/proc/self/status` `VmRSS`/`VmHWM` byte snapshots before model load and at resource-metric finalization. Values are optional and explicitly unavailable outside compatible procfs environments; system RAM available remains recorded separately.
- Targeted WSL core tests: 4 passed / 44 deselected. No Qwen/model/data load or inference occurred. These counters measure process resident-set high-water, not system-wide contention or GPU VRAM; actual 4B RAM peak and speed remain unmeasured.
- Timing audit now carries each development evaluation source's process peak RSS, pre-load process RSS, and pre-load system available RAM into a separate `resource_measurements` report section. The speed-based budget candidates are unchanged; a fixture asserts this explicitly. This is resource context only, not peak system RAM or VRAM.

## 2026-12-06 Qwen3-4Bローカル評価のVRAMゲート

- ソース監査で`src.run.load_model`を確認。CPU評価はFP32 configのみ許可され、Qwen評価では基準モデル全体をロードする。チェックポイント読込も学習config/provenanceを検査するため、BF16学習成果物を`--device cpu`へ変えるだけでは妥当な代替にならない。
- Qwen3-4B約4.02BパラメータのBF16重み理論量は約8.05 GB（約7.50 GiB）。既存のWSL検査記録のRTX 4060は8,585,216,000 bytes（約8.00 GiB）。この比較は重み単体の概算で、ロード可能性・ピークVRAMの実測ではない。
- RUNBOOKに4Bローカル評価前の空きVRAM/他プロセス利用量、実モデルload・最小一要求・ピーク割当の受け入れゲートを追加。量子化、offload、dtype変更を無断で通常評価へ混ぜない手順も明記。
- この更新ではGPU、Qwen重み、datasetにアクセスせず、評価・学習を起動していない。ローカルQwen CUDA実機検査とColab割当は未完了。次は、Colab専用runtimeの可用性変化後に新規scopeを承認し直すこと、または承認済みローカル評価枠でVRAMゲートを実測することが必要。

## 2026-12-06 評価dtypeと学習provenanceの分離

- `validate_checkpoint_bundle`はcheckpointの学習`config_sha`とBF16 training-base hashを引き続き検査した上で、開発評価だけCPU FP32 castを許可する明示flagを追加。モデルは最初にtraining dtypeでhashされ、その後FP32化されて評価base hashを別記録する。
- CLIとmatrixに`--evaluation-dtype float32`を追加。BF16開発config、CPU、全主要armに限定し、公式test・SFT・CUDA上の暗黙castは拒否する。CPU速度未計測のまま45分で切らないよう、matrixに`--evaluation-job-seconds`を必須化し、4ジョブのdeadline・ledger予約・scope予算へ反映する。matrix出力は分離したFP32感度分析出力先を使う。
- eval run/summary/batch manifestとanalysis/timing auditが評価dtype/base fingerprintを保持・照合するよう変更。CPU人工線形層fixtureでtraining/evaluation hashの分離とBF16値のFP32往復一致を確認する検査を追加。
- 最終Qwen offline CPU/fixture suite: 255 passed（28.76s）、`compileall`もPASS。4B model RAM需要は重みだけで約16.1 GB、実際のQwen CPU load、RAM余白、推論速度は未計測。したがって実測または承認根拠なしにCPU実験の時間scopeは作らない。GPU/Colab/model/dataへの実アクセスは行っていない。
- 変更は`src/run.py`を含むため`training_code_sha()`も変わる。学習前にはこのコード版でF1とprofileをやり直し、最適化decisionをcommitし直す必要がある。過去のprofileがこの実装を承認した証拠にはならない。
- WSL資源の読み取り専用snapshot: `/proc/meminfo` MemTotal 24,612,496 KiB（23.47 GiB / 25.20 GB）、MemAvailable 23,084,360 KiB（22.02 GiB / 23.64 GB）。WSL Linux filesystemは845 GB空き、Windows C: volumeは`df -h`表示5.9G空き。FP32の4B重み理論量はmemory snapshot内に収まるが、runtime/activation余白、BF16→FP32 load時peak、Qwen推論速度・実ロード可否は未確認。model cacheと大容量handoffをWindows volumeへ置かない。

## 2026-12-06 Colab notebook clarification

- `notebooks/01_setup.ipynb` now states at the top that Qwen computation runs in the hosted Colab runtime and the local CLI only provisions/mounts/forwards execution. It links the researcher to the runbook and warns against attaching an unrelated training runtime.
- `tests/test_colab_sync.py`: 25 passed / 2.13s; notebook remains valid JSON and `git diff --check` passed. The UI notebook is open but no runtime is connected and no cell has run.
- WSL pinned CLI `whoami` is still waiting for OAuth authorization-code entry. The previous 14,400-second compute scope is expired; no new GPU scope is approved.

## Colab runtime execution clarification

- Repository inspection confirmed that `colab exec -f notebooks/03_development.ipynb` forwards the notebook to a remote Colab kernel; Qwen loading/training are intended to run there, while task evaluation is local. GPU Control is not used.
- Verified the local Windows CLI is 0.8.0 and WSL CLI is 0.8.1. Their credential/config stores are separate. RUNBOOK now directs identity checks and all CLI runtime operations to the pinned WSL/Linux CLI, with an optional PowerShell `wsl.exe -e ... whoami` entry that remains interactive in the same terminal. This prevents Windows auth state from being mistaken for WSL auth.
- `tests/test_colab_sync.py`: 25 passed / 2.50s after running from the repository's WSL working directory. An initial invocation outside the repository failed 2 imports (`src` not found); rerun from the correct working directory passed. No CLI auth, runtime/session query, model/data access, or GPU operation occurred.
- Current execution remains unapproved: the prior budget scope expired and the CLI identity is still unverified.
- Current `configs/f3.minimum.json` offline planner: 10 optimizer updates, 40 training micro-forwards, 384 evaluation requests, and at most 12,288 generation forward calls. NLL extra forwards are 0. Time and compute-cost estimates are null because real per-update/request timing and provider quote are unavailable; no jobs were launched.

## 2026-12-06 repository and CLI recheck

- Current repository HEAD and `origin/main` both resolve to `b82ec6748ef3e67d1a00d0baa22f29cff3c113ce`; worktree was clean before this status update.
- Read-only Windows Colab CLI `whoami` again requested OAuth authorization-code input and was aborted without providing a code. Identity remains unverified; no runtime/session listing or status was queried.
- No GPU/CU operation was started. The previously approved compute window is expired; Qwen F1/profile/training and local real-model evaluation remain unrun.

## 2026-12-06 pretraining evidence gate and CLI status

- `src.matrix` now validates profile/decision files before printing any training command: full profile schema/decision evidence, current training-code hash, train-manifest hash, profile environment record, training-relevant config keys, configured seed, and selected optimization settings must agree. This keeps the generator fail-closed before the CLI's independent pre-model-load GPU guard.
- Synthetic profile/data fixture drives the matrix path only. WSL full CPU/fixture suite: 247 passed / 26.76s; related guard/handoff suite: 37 passed. No Qwen, dataset, Colab runtime, Drive, or GPU operation.
- WSL Colab CLI 0.8.1 `whoami` did not find its OS keyring integration and stopped at an authorization-code prompt; no code was supplied or credential saved. Identity remains unverified.

## 2026-12-06 local-evaluation handoff gate

- `src.matrix` local minimum dev-evaluation planning now requires the selected handoff checkpoint directory to exist and contain `checkpoint.json` and `controller.safetensors`; a typo or missing unpack step fails before emitting four GPU commands. The CLI still performs full provenance/checksum validation before model loading.
- Added an offline fixture that packages and verifies a synthetic completed-run handoff, unpacks it, then confirms the four local-evaluation commands point to its checkpoint directory; added missing-artifact rejection coverage. Related handoff/guard suite: 37 passed; full WSL CPU/fixture suite: 247 passed / 26.09s. Notebook/Colab/GPU/Qwen/test data were not accessed.
- Committed and pushed as `1502f2ad8fd1bb156cfa672d2f73e70963f50fe4`. This verifies command wiring and filesystem preconditions only; it does not prove that a real Qwen artifact can be loaded or evaluated.

## 2026-12-06 confirmation approval gate and local plan notebooks

- Audit found that the confirmation plan SHA was checked, but test data preparation, test evaluation, and test analysis did not require a separate recorded researcher approval. Added a timestamped approval sidecar schema bound to the exact canonical plan SHA; confirmation commands now fail closed without it. Run artifacts retain the approval reference, plan SHA, and UTC timestamp for traceability. This is an accidental-access guard and attestation record, not a security boundary against manual data access or file forgery.
- Notebook 04 now creates only a train/dev-derived candidate plan, never an approval or test-data artifact. Notebook 05 and RUNBOOK require the separate sidecar for test analysis and CLI operations. No approved sidecar was created.
- Local verification: targeted gate/notebook tests 47 passed; final full WSL CPU/fixture suite 245 passed in 27.00s after run-artifact provenance assertion; changed notebook JSON/Python syntax and `git diff --check` passed. This entry is committed and pushed at `8ca3d9815c588fb12c65780ee34d476b5ffa2bab`. No test examples, Qwen weights, Colab session, Google Drive, or GPU were accessed.

## 2026-12-06 watcher artifact re-audit gates

- Added `verify_watched_job` to validate a successful terminal watcher record, exact expected deadline, command/log SHA format, PID, elapsed duration and the actual saved log bytes. Notebook F1 verification and the paired-profile review cell now rerun this check, so restarting the notebook at a later gate cannot rely only on the earlier in-memory return value.
- Watcher classifies completion observed at/after its cooperative deadline as `timed_out`. Added fixtures for expected-deadline mismatch and post-run log tampering; Notebook 03's 22 code cells compile. Related watcher/Notebook tests: 30 passed / 5.46s; full WSL CPU/fixture suite: 235 passed / 26.21s.
- Local fixtures only. Colab/Drive runtime, remote durability, Qwen/GPU F1, profiles, and training remain unverified/unrun.

## 2026-12-06 watcher SIGKILL fallback check

- Added a POSIX child-process fixture that ignores SIGTERM. After the configured grace period, the watcher sends SIGKILL and records `state=timed_out`, `forced_kill=true`, and a nonzero exit code. Normal cooperative timeout records `forced_kill=false`. Targeted watcher suite: 6 passed / 3.21s; full WSL CPU/fixture suite: 235 passed / 28.79s.
- Synthetic process tests only. No Colab, Drive, model/data, or GPU operation; real CUDA calls can still outlive the grace and require runtime/operator handling.

## 2026-12-06 non-training GPU job watcher

- Added `src.job_watch` for F1 and both train-only profiles. It streams unbuffered child output, emits 15-second heartbeat status, saves an atomic status record and combined log hash on the Drive mount, rejects reuse of a watch attempt, and terminates only the child process group at the cooperative deadline. It does not stop the Colab VM. Notebook 03 routes F1/minimum/F3 profile through it; training remains under the checkpoint-specific watcher. `training_code_sha` excludes both watcher modules while the full code-tree SHA includes them.
- Timeout/forced termination leaves CLI status or approval-ledger entries untrusted until audited; RUNBOOK instructs preserving artifacts and disallows retry under the same scope. Google Drive FUSE remote durability and Colab runtime behavior remain unverified.
- Added success/failure/timeout/retry and Notebook-routing fixtures; related tests 37 passed. Full WSL CPU/fixture suite: 234 passed / 23.78s. No model/data download, Colab/Drive access, or GPU execution.

## 2026-12-06 H-F3 BF16 decision attribution

- Confirmation analysis now keeps the CI-based `statistical_decision` separate from the hypothesis-level `decision`. For the BF16 sampled-weight versus rounded pre-cast mean contrast, the statistical contrast remains visible while H-F3 attribution is classified `UNCERTAIN` because rounding is a known confound. Added synthetic confirmation-log coverage; Qwen suite: 229 passed / 26.01s at commit `9888403`. No test dataset, model, Colab runtime, or GPU was accessed.
- Current profile design measures 16 chunk/recompute/optimizer/attention combinations twice, with one discarded warmup update per combination (48 optimizer updates total; 192 micro-forwards at grad accumulation 4, 768 at 16). This is a planned CUDA workload, not a measured optimization result. The winning settings remain unselected until the dedicated runtime profile is actually run and reviewed; the prior GPU approval scope has expired.

## 2026-12-06 independent handoff provenance checks

- `verify_handoff` now checks config digest against run/checkpoint metadata; profile and optimization-decision canonical hashes and selected chunk/recompute/optimizer/attention against the config; pinned 40-hex model/tokenizer revisions; data source revisions/counts against config; archived run/data manifest equality; and controller or SFT file bytes against artifact hashes. RUNBOOK documents this pre-extraction verification.
- Handoff/timing tests: 28 passed / 0.66s. Full WSL suite: 228 passed / 28.30s. All exercised archives/models/data are synthetic; no real Qwen, dataset, Colab, or CUDA model operation.

## 2026-12-06 data completion marker and handoff audit

- Dev data preparation now writes `dedup_audit.json` before `manifest.json`; manifest is the completion marker, so interruption during audit publication cannot leave a manifest that advertises incomplete provenance. Notebook 03 now requires both files before reuse and uses explicit `DATA_ATTEMPT` paths; partial data is preserved and a new attempt is selected instead of overwriting it.
- Local handoff now includes the train/dev duplicate audit (15 files for the SWPL minimum archive). Verifier checks the required audit, run-vs-data manifest equality, and split bytes against the archived split hashes.
- Failure-injection test confirms audit-write failure leaves no completion manifest. Handoff fixture tests verify audit packaging and independent split hash rejection. WSL full suite: `pytest tests -q`: 228 passed / 28.30s; affected data/handoff/Notebook suites: 51 passed / 2.98s. No dataset download or GPU/Colab operation.

## 2026-12-06 ローカルdev評価のCLI承認ゲート

- 監査で`eval --split dev --execute`が承認ledgerなしで実行可能な抜けを確認。run guardとmatrixを変更し、最低条件（seed 101、frozen/correlated/independent/expected-weightの4 arm、各2抽出、1 shard、各job 2700秒）だけに独立の`local_minimum_dev_eval`承認scopeを追加した。固定順序・重複禁止の既存persistent ledgerへ4評価jobを記録し、dev eval-shardsおよび他条件はfail closed。通常学習承認とは別scopeで、confirmation test plan/hash gateは維持。
- RUNBOOKの直接eval例を承認付きmatrix例へ置換。4×2700秒のjob budgetに900秒shutdown reserveと最低1800秒のsetup余裕を要求する。記載数値は例であり承認ではない。過去の失効承認を再利用せず、実モデル評価は未実行。
- WSL全suite `pytest tests -q`: 225 passed / 26.62s。4-stage local eval ledgerの順序・予約秒数・wrong command拒否、4 armごとのguard受入、CPU device条件拒否もfixture検査した。CPU/fixture試験のみ。Qwen load/forward、GPU generation、Colab/Driveは未実施。
- Base minimum configでmatrix dry-runを行い、4つの順序付きCLI行とhandoff checkpoint引数を確認した（実行なし）。現HEADにはprofile後に作られる`f3.minimum.optimized.json`、decision/profile結果、学習済みhandoffがまだ無いため、このdry-runは実artifactでの実行可能性を証明しない。
- ローカル評価後のledger audit手順をRUNBOOKへ追加。temp run.json/status.json付き4-job fixtureでauditが順序・approval provenance・全terminal-completeを受理し、`tests/test_approval_budget.py`: 16 passed / 0.90s。
- 2026-12-06 code HEAD `9a99c11`で全suiteを再実行: `pytest tests -q`: 225 passed / 27.73s。Colab NotebookのF1→2 profile→承認/decision→minimum train構成とCLI固定job予約を静的に照合。Colab/Qwen/CUDA実機profileは未実施。

## 2026-12-06 学習attention mask除去

- 1-example/forwardのunpadded training/profile sequenceにall-ones attention maskを渡さない経路へ変更。Transformers 4.52.4 Qwen3 SDPAの `torch.all(mask == 1)` と暗黙GPU-host同期、および常駐int64 mask bufferを避け、token stagingを4から3 bufferへ削減。
- Qwen3 tiny CPU fixtureで可変長4/6 token・train/eval mode・eager/SDPAのlogit/loss/gradient一致を検証し、任意NLL評価もmask省略へ統一。WSLのPyTorch 2.6.0+cu124 / Transformers 4.52.4全suite 214 passed / 27.71s、関連63件passed。CUDA上の速度/VRAM改善、実Qwen weightsの動作は未測定。profile schemaは6へ更新した。

## 2026-12-06 unpadded Qwen3 generation

- Transformers 4.52.4の`generate()`が自動生成するall-ones maskについて、未paddingが分かっているpromptだけcausal-mask builderへ`None`を渡す一時contextを実装。original bound methodをfinallyで復元する。位置ID等のGenerationMixin処理とweight bind期間は維持。
- Tiny Qwen3 CPU fixtureでeager/SDPAのgreedy token列一致、最適化中にcausal-mask builderがNoneだけを受け取ること、例外時に元methodへ戻ることを検査。attention suite4 passed、全suite216 passed / 32.82s。実Qwen/CUDA latency・VRAMは未測定。

## 2026-12-06 CLI OAuth2認証の導線

- `colab --auth=adc whoami`はcredentialなしで失敗し、Windows `gcloud`も未導入。
- 隔離WSL CLI 0.8.1でもADC `whoami`を再確認し、default credentialsなし。2026-12-05開始の4時間承認scopeは期限切れ。新しい明示的な予算承認より前にGPU実験を開始しない。
- CLI同梱の`auth.py`とREADMEから、`--auth=oauth2`はブラウザーURLと同一terminalへのコード入力を用いると確認。PowerShell向けにRUNBOOKへ手順を追加した。
- 認証フローはコード入力前に中断。コードやtokenを取得しておらず、認証identity、runtime状態、GPU実行のいずれも未確認。別学習中のColab sessionへは触れていない。

## 2026-12-05 Colab実行枠とcheckpoint停止条件

- 研究者は別のColab L4 sessionで進行中の学習があると明示したため、そのsessionには接続・照会・停止などの操作をしない。別sessionで実行する方針。
- Google Colab CLI ADCで専用L4 session作成を試みたが、Colab側が `Allocation refused (precondition failed)` を返した。指定した新規session名のstatusも `Session not found`。IC-SWPL用runtime作成、モデル/データ取得、GPU実行、checkpoint生成はいずれも行われていない。別GPUへの切替や再試行はしていない。
- 4時間の総runtime上限と「停止前にcheckpointを確認する」条件を前提に、RUNBOOKへ停止手順を明記。正常終了・終端status・世代checkpoint checksum・学習metrics prefix hash・成果物manifestを確認し、可能なら別runtimeから復元preflightを通す。検証できないときは止めない。Colab強制終了はこの手順を保証しない。
- CPU人工モデルの再開一致テストは存在するが、Google Drive FUSEのremote永続性、Qwen/CUDA/Colab復元は未実証。今回のallocation拒否により実機確認・学習は未開始であり、学習checkpointも存在しない。

## 2026-12-05 停止前監査と復元loaderの世代一致

- 停止前監査と再開loaderが、checksum-validだが構造不整合な最新checkpointに対して同じ世代を選ぶか検査。監査側にもnon-SFT Controllerのstate key/shape、AdamW parameter mapping・moment shape検証を追加し、loaderとvalidatorを共有。run.jsonの基準重みfingerprintも必須にした。
- checksumを付け直した破損fixture（controller shape、optimizer moment shape、base fingerprint）で監査とloaderがともに前世代step 1へfallbackすることを確認。fixtureのログ境界も実際の追記動作に合わせた。
- Windows `tests/test_resume.py`: 25 passed, 2 POSIX-only skipped。WSL `/home/user/.venvs/ic-swpl-local-cuda`: 27 passed。Colab/Drive/Qwen実checkpointは未実行・未確認。
- 追試としてWSL全suiteを再実行: 180 passed in 12.93s。`notebooks/03_development.ipynb`の停止前監査セル配置とNotebook JSONも確認。これはローカルfixtureまでの証拠で、Colab/Drive耐久性や実Qwen checkpointは未確認。

## 2026-12-05 Colab CLI setup経路の整合

- Colab CLIの公開仕様とColab runtime version FAQを照合。CLI `new`はGPU種別を指定するがpast runtime versionは選択できない。またDrive mountはCLIの`drivemount` commandとして提供されている。
- `01_setup.ipynb`が`google.colab.drive.mount()`とUIからの過去runtime選択を前提にしていたため、専用CLI runtime上で事前mountされたDriveを検査する方式へ変更。実runtimeのPython/OS/base Torch/CUDAを記録してlockする流れを明記し、RUNBOOKへ専用session限定の`new/status/drivemount/exec`例を追加。
- CLI setup回帰testを追加。Colab sync tests 15 passed、全WSL CPU/fixture suite 181 passed、Notebook JSONと`git diff --check` PASS。GPU runtime/Drive mount自体は起動・実行していない。
- 続けて公式CLI execution docsで`colab exec`の既定30秒idle timeoutを確認。03 notebookの長時間subprocessはセル完了まで沈黙する場合があるため、RUNBOOKのCLI実行例を`--timeout 0`へ修正し、無出力timeout解除と計算予算/remote停止保証を混同しない注意を追記。Colab sync regression suite 16 passed。実機実行は未実施。
- 4時間承認計画の予算再監査でminimum train 2,700秒が従来の6,300秒集計から漏れていたため、Notebook gateを9,000秒超へ更新（F1 2,700 + profiles 3,600 + minimum train 2,700）。この承認で出すtrain commandをminimumの1 jobに絞り、通常F3 training・評価・confirmation・retryを除外。RUNBOOKに範囲と15分停止前audit reserveを記録。Colab sync tests 16 passed、全suite 182 passed。4hはprovider hard capではなく、CUDA/model loadの協調deadline overrunもあり得るため実行時監視が必要。実GPUは未起動。
- WSL側の現状を読み取り、Colab CLIが未導入でWindows側CLI 0.8.0のみ存在することを確認。Qwen環境とWindows側設定から分離した`/home/user/.venvs/ic-swpl-colab-cli`へGoogle公式CLI 0.8.1を導入し、`pip check`、`colab version`、`exec --help`（`--timeout 0`）を確認。RUNBOOKをWSL専用CLI venv経由に修正。認証照会・session一覧・runtime操作は行っていない。Colab sync tests 16 passed、全suite 182 passed。

## 2026-12-05 停止前checkpoint監査セル

- `src.run.audit_training_checkpoint`を追加し、terminal run status、Git commit/config/code/data provenance、最新のchecksum-valid optimizer snapshot、controller/optimizer/RNG/cursor state、checkpoint記録metrics prefix/hashをCPUで検査する。完了runではtarget stepと推論artifactのprovenance/checksumも必須。
- 初回optimizer update前にもstep-0 controller/optimizer/RNG/data cursor snapshotを保存するようにし、最初のupdate中断時も新規runに復旧開始点が残るようにした。initial snapshot時間・bytesはsetup resource recordに含める。
- `03_development.ipynb`にColab runtimeを止める前に実行する監査セルを追加。training processが`running`、runが無い、または監査失敗の場合は停止しない。破損/不整合世代を検出した場合は有効な直前世代を検査候補にする。
- 合成run fixtureでfailed/complete状態、未checkpoint log tail、running拒否、log改変、破損した最新世代から前世代へのfallbackを検査するテストを追加。WSL CPU/fixture suite 158 passed、`compileall`、Notebook JSON parse、`git diff --check` PASS。Drive remote durabilityおよびQwen/CUDA実復元は未検証。
- `.latest` pointerが不正UTF-8で読めない場合も、世代ファイルをchecksum scanして前世代へfallbackし、pointer読み取り例外だけで監査を止めないよう修正。最新のQwen CPU/fixture suite 158 passed、`compileall`、`git diff --check` PASS。
- 監査対象metrics prefixについてSHAだけでなく、JSONLの各`step`が1からcheckpoint stepまで連続することも照合。不一致内容を正しいSHAで包み直した合成ログも拒否するfixtureを追加。全suite 158 passed。
- step-0 checkpointを監査関数で検証した直後に既存`load_training_state`でCPUモデルへ実際に復元し、監査結果のstepと復元step・重みが一致することもfixtureで確認。全suite 158 passed。
- 監査はPython/NumPy/CPU RNG状態を局所generatorで復元可能性検査し、CUDA RNG stateのdevice数、optimizer state構造、data orderの完全なindex permutationも確認する。不正Python RNGをchecksumごと再生成したfixtureでも拒否を確認。WSL全suite 158 passed。
- CUDA RNGについて各device generatorにstateを設定して復元可能性も確認するよう強化。CPU suite 158 passed。CUDA実stateの実機fixtureはGPU runtime不在のため未実施。
- 停止前Notebook監査がIC-SWPL runだけを確認し、F3の他arm/seedを見落とし得た。minimum/F3両train rootの全run directoryを列挙し、run.json欠落を停止条件にし、全checkpointを監査してarm/seedとdirectory名を照合する。Colab同期・checkpoint関連fixture 24 passed。Drive実行は未実施。
- 停止前Notebook監査セルをsynthetic minimum/F3の複数runディレクトリで実行し、全run監査とrun.json欠落の拒否をfixtureで検査。Qwen CPU/fixture suite 159 passed、`compileall`、Notebook JSON parse、`git diff --check` PASS。
- 統計校正CLIのFWER fieldが「全null比較同時棄却」を計算していた不整合を修正。FWER（いずれかの両側CI棄却）と同時全棄却を分離し、確認候補例数・20 seed・16 drawで課題効果+8/-8ptの合成校正を実行。97.5% CI family FWER 17/300=5.7%（Wilson .036–.089）でUNCERTAIN。詳細と旧fieldの扱いはPROTOCOL/VERIFICATIONに記録。モデル・実データ・GPU未使用。
- current FWER-any vs all-null-joint semanticsの回帰fixtureを追加。Qwen CPU/fixture suiteは161 passed。確認候補shapeのtask-heterogeneity校正出力とpre-fix joint-exclusion結果を別々に保存し、後者はFWER証拠に使わないと記録。
- confirmation予算の`timing_source`を実在schema-3 timing audit report path+canonical SHAへ結び付ける。モデル/実行条件、100 update/requestのsource最低数、候補値のreport内部整合性を検査し、明示されたruntime marginと理由を要求。相対pathをplan provenanceに保持する。全suite 163 passed、`compileall`/diff-check PASS。実測レポート未生成のため確認予算・計画は未作成。
- timing identity gateを単位に合わせて修正。per-update候補では不要なdraw/shard settings、per-draw候補ではaggregate draw数/total shard数の差を許容し、model/generation条件とper-process shard groupは引き続き照合する。F3 4 draw/1 shardからF5 16 draw/32 shardsの計画へ同一条件の単位レートを移せるsynthetic fixtureを追加。
- timing identity gate変更後の全suite 164 passed、`compileall`と`git diff --check` PASS。

## Current state (2026-12-05)

- Confirmation template remains deliberately non-runnable: `confirmation_budget` is null. Official-test-free offline planning with only the planned count argument (2,491) reports 20,000 updates, 320,000 training micro-forwards, 1,693,880 evaluation requests, up to 54,204,160 generation forward calls, and 2,560 evaluation processes at the current group size. Estimated hours/cost remain null; no test file or provider was accessed.
- Colab CLI ADC is authenticated, but the latest dedicated L4 allocation attempt was refused (`Allocation refused (precondition failed)`), and the requested new session name returned `Session not found`. The researcher said their separate L4 session is running another training; this work does not connect to, query, or stop it. No IC-SWPL runtime is currently available from the evidence collected here. The older CPU-only `automation(drivemount)` observations below are historical and must not be read as current session inventory.
- Local CUDA preflight was rerun on 2026-12-05: `pip check` reported no broken requirements; `src.preflight --backend local-cuda` passed with PyTorch 2.6.0+cu124, Transformers 4.52.4, CUDA 12.4, RTX 4060 (8,188 MiB), BF16 support, and lock SHA `739eaaf7026bcdfaa79b6b68c41d52856b91d707374b3e7d2be21932484d41f9`. This only rechecks the local evaluation environment and device attributes; it did not load Qwen or run a model forward, training, generation, or task evaluation.
- Current profile workload audit: the implementation has 16 candidate combinations, each with one warmup plus two measured optimizer updates (at most 48 updates/profile). Notebook profiles both minimum and F3 settings separately, totaling at most 960 micro-forwards and 3,600 seconds of cooperative profile deadlines; F1 adds its 2,700-second configured deadline (6,300 seconds/105 minutes combined). Corrected stale Notebook limits (900s) to match RUNBOOK (1,800s each), documented that data/model setup and non-interruptible overrun are additional and the deadline is not a hard cap, and added an offline regression for candidate count/workload/deadline drift. This is arithmetic/source verification only; no GPU profile was launched and wall time/cost remains unknown.
- The train-only profile now samples one eligible train row from each equal-rank full-sequence-length stratum, with a fixed seed and no replacement. This reduces the chance that the minimum profile's four micro-forwards all land in a narrow length range while keeping every compute variant paired on the exact same rows. Deterministic/coverage validation is CPU-only; no Qwen profile or speed result was produced.
- Profile schema is now 5 and requires the sampling method ID `length_stratified_full_sequence_v1`; pre-change schema-3/4 results cannot be reviewed/selected for training. This makes the profile input design explicit in the hashed artifact in addition to code/data provenance. Historical suite counts are preserved in dated entries; current full Qwen CPU/fixture suite: 164 passed. No Qwen/GPU execution occurred.
- The main-generation preflight is the existing minimum local dev evaluation: 384 real Qwen requests with per-request controller/generation/end-to-end timing and peak CUDA memory. RUNBOOK now makes review of these measurements (and any dev-only code optimization/re-measurement) a gate before large-scale generation/confirmation. This does not provide a separate synthetic profile or a measured result; local Qwen eval has not run.
- The Qwen implementation and Colab/local handoff are prepared. `notebooks/03_development.ipynb` runs the model smoke, train-only performance profile, and controller training on Colab; task scoring and analysis remain local. The notebook packages completed model artifacts and the exact train/dev data for local evaluation.
- The CPU-only lock/setup change (`0174c17`) is already committed to `main`; it is not a remaining gate.
- Training optimization is not yet demonstrated on Qwen hardware. Static hot-path reductions are implemented and CPU-tested, but no GPU F1 smoke, candidate timing/VRAM profile, or measured optimization decision exists. Do not describe the Qwen model path as hardware-optimized or ready for a main training run yet.
- Source audit of `src.run.profile_training` confirms the planned optimizer profile reads only the train split, reuses the same fixed-seed length-stratified eligible examples and controller initialization across candidates, records timing/VRAM/numeric diagnostics, and does not call a task scorer or save a training checkpoint. The candidates update only transient in-process controllers. This establishes code path intent, not actual kernel dispatch or performance; details and limitations are in `PRETRAIN_OPTIMIZATION.md`.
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

- 2026-12-05 read-only Colab connectivity recheck: WSL Colab CLI ADC `sessions`, `status`, and `usage` calls succeeded. One CPU `automation(drivemount)` session was BUSY and was not modified because ownership/purpose was unknown. GPU Control Site status independently returned `GOOGLE_COLAB_OAUTH_NOT_CONFIGURED`; neither observation provides a Qwen GPU runtime or authorizes compute.
- 2026-12-05 rerun in `/home/user/.venvs/ic-swpl-local-cuda`: `pip check` passed (“No broken requirements found”); `src.preflight --backend local-cuda` passed and recorded Python 3.12.3, PyTorch 2.6.0+cu124, Transformers 4.52.4, CUDA 12.4, RTX 4060, 8,585,216,000 VRAM bytes, BF16 support, and lock SHA `739eaaf7026bcdfaa79b6b68c41d52856b91d707374b3e7d2be21932484d41f9`. No Qwen checkpoint or dataset was accessed, and no forward/training/evaluation was run.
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

- The main-generation preflight is the existing minimum local dev evaluation: 384 real Qwen requests with per-request controller/generation/end-to-end timing and peak CUDA memory. RUNBOOK now makes review of these measurements (and any dev-only code optimization/re-measurement) a gate before large-scale generation/confirmation. This does not provide a separate synthetic profile or a measured result; local Qwen eval has not run.
- Offline planning audit of `f3.minimum.json` reports 64 examples per arm/seed and 384 total requests across the configured arms (12,288 upper-bound generation forwards). This matches the documented pilot workload; it is configuration arithmetic, not a model run or measured forecast.
- Fixed a timing-bias risk before real eval: `src.timing_audit` previously pooled cheap length-failure requests into generation p95. Eval artifacts now retain prompt length/fit status, separate all-request from generated-request timing, and track generated-request loop mean. The budget audit verifies these counts against `eval_items.jsonl`, requires at least 100 actually generated requests per source, and builds its request candidate only from generated requests while retaining length-failure and JSONL overhead in the loop mean. Added synthetic regressions where 2,000 fast failures cannot hide 100 slow generated requests and where 99 generated requests fail the sample-size gate. Targeted `test_timing_audit.py`: 6 passed. This changes timing code/provenance hashes; no prior Qwen profile or model result exists in this phase.
- Re-ran local evaluation environment preflight after the timing changes: `pip check` clean; Python 3.12.3, PyTorch 2.6.0+cu124, Transformers 4.52.4, CUDA 12.4, RTX 4060 8,585,216,000 bytes VRAM, BF16 available. This only inspected the environment/device; no model, data, or CUDA model operation was accessed.
- Extended the CPU artificial-model interruption comparison across 19 updates with an 8-item shuffled data order (save at update 7, restore for 12). The test checks exact model weights, AdamW state, order/cursor and order-RNG, Python/NumPy/PyTorch CPU/CUDA RNG state, plus metrics log bytes/SHA-chain against uninterrupted training. The interruption fixture includes complete uncheckpointed rows and a torn trailing line; restore uses only the saved byte offset/hash prefix. Full suite: 144 passed in 5.88s; compileall and `git diff --check` passed. This does not establish exact Qwen/CUDA/Drive recovery; the trainer's documented guarantee remains best-effort continuation.
- Storage durability audit: checkpoint payload and checksum files call `fsync`, then generation files and advisory `latest` pointers use same-mount replace; parent-directory fsync is absent, and no Colab Drive remount test exists. Clarified that RUNS is a Drive-mount write location, not a proven remote-durability guarantee. Recovery now explicitly requires validation after a new runtime can reread the checkpoint and log prefix. This remains a static/source claim only; actual Drive behavior is untested.
- Local evaluation hot-path optimization: added explicit `compute_nll=false` to all experiment configs. The primary generated-answer score no longer requires a second teacher-forced full-sequence Qwen forward per request; NLL remains opt-in and must be fixed consistently across arms. Summary records whether NLL was enabled, and timing-source identity includes the flag. Focused CPU tests: 61 passed. No Qwen evaluation or speedup measurement was run; measured effect remains unknown.

## 2026-12-05 latest preparation gate check

- Current checkout before this record: `895a2adbe32106cd36eb1a34627ff29b13f8af97`, clean and aligned with `origin/main`. Read-only GPU Control Colab connection/capability calls report `configured=false`, `connected=false`, `GOOGLE_COLAB_OAUTH_NOT_CONFIGURED`, no eligible GPU specs, and no admission. Because OAuth is absent, the capability endpoint did not call Google APIs. No runtime, model, data, or compute was started.
- The gate remains concrete: obtain/authorize Colab connection through the intended route, generate and commit a runtime-specific lock, obtain the researcher's explicit bounded compute approval, then run F1 and the same-runtime train-only profile. The local model-evaluation handoff path is prepared but no trained artifact exists. Repo/source setup alone does not mean Qwen training is ready to launch.
- WSL `colab --auth=adc sessions` is currently authenticated and returned one `map44m-drive-setup-20261205` session. Its read-only status is CPU / Standard / DEFAULT, `BUSY (automation(drivemount))`; this work did not create it and left it untouched because its owner/purpose is unknown. It is not a GPU experiment. GPU Control OAuth remains separately unconfigured.
- Fixed offline planning to respect `compute_nll`: the minimum profile now reports 0 optional NLL forwards (previously incorrectly reported 384 despite NLL being disabled); an enabled fixture reports 384. `tests/test_readiness.py`: 15 passed. This is count accounting only, not a GPU cost estimate.
- Re-polled the same CLI session ID: it remains CPU / Standard / DEFAULT and `BUSY (automation(drivemount))` with no execution later than 2026-12-05 07:49:41 shown. No stop/mutation was attempted. This is only an observation of that existing session, not evidence it is a current research run.
- Closed a train-command generation bypass: `src.matrix` previously emitted runnable-looking train commands without profile/decision inputs even though execution would reject them. Direct command generation now raises, and CLI reports parser error; eval-only generation stays available. Targeted guard/Colab fixture tests: 22 passed; full CPU suite 147 passed; compileall and diff check passed.
- Repaired a hard F1→profile gate mismatch: profile result serialization omitted baseline `chunk`/`recompute` although F1 validation compares them, so profile startup would reject every valid F1 result. A shared profile-config serializer now records them; validation requires baseline 65536/True. Decision and selected training config are separately validated against the measured candidate. Targeted tests 26 passed; full CPU suite 147 passed in 4.95s, compileall and diff check passed. No runtime/profile/GPU operation was performed.


## 2026-12-05 profile-selection gate update

- Profile result schema 5 now binds a predeclared selection rule to measured paired timings, baseline repeat spread, peak reserved VRAM, and a written numerical review. The train guard rejects a non-reference candidate unless both paired speedups exceed the baseline's observed range/median, its peak reserved VRAM is at most 90% of total device VRAM, and the numerical review is acceptable. The measured reference itself also must meet the VRAM ceiling. Total VRAM is cross-checked against the environment artifact. No profile, model, GPU workload, or task evaluation was run.
- Targeted Windows CPU tests: 32 passed. compileall and git diff --check passed. Broad Windows CPU suite excluding the Transformers-dependent test: 136 passed, 16 failed in existing POSIX fsync-on-read-only-handle paths in handoff/resume fixtures; full collection is also blocked because Windows Python lacks Transformers. These failures are environment-specific and unrelated to the profile-selection changes; Linux/WSL suite evidence remains the earlier recorded run.
- Colab F1 and train-only profile remain required before model construction; model training remains unstarted. A measured profile must be reviewed and its decision committed before training.


## 2026-12-05 training-loop static I/O optimization

- Cached the immutable run code-tree SHA once after initialization and reuses it for resume validation and update-boundary checkpoints. The prior loop hashed 65 source/config/doc/lock files totaling 1,155,133 bytes per optimizer update. At 1,000 updates, the avoidable read/hash workload was about 1.16 GB (4.62 GB at 4,000 updates); this is a source-size calculation, not measured wall-time or storage traffic. It preserves every-update checkpointing and checkpoint provenance.
- Related Windows CPU tests: 35 passed. Full Linux locked CPU suite: 153 passed in 4.35s. compileall and git diff --check passed. The run remains unexecuted on Qwen/GPU; profile speed and VRAM remain unknown.


## 2026-12-05 Colab GPU approval guard

- `notebooks/03_development.ipynb` now defaults its GPU approval record to false/empty and checks for an approval reference plus a total runtime ceiling above the 6,300 seconds of cooperative F1/profile deadlines before Qwen/CUDA F1, train/dev data retrieval, and each train-only profile. The researcher must include setup/download/overrun margin in that approved ceiling. This prevents an accidental run-all from entering GPU/model/data operations; it does not provide provider admission or a hard provider timeout.
- Added a regression checking the default-deny value and guard placement ahead of each subprocess call. Full Linux locked CPU suite: 154 passed in 9.44s; compileall and git diff --check passed. Notebook cells were not executed in Colab; no OAuth, model, dataset, GPU, training, or evaluation was accessed.

## 2026-12-05 Colab CLI approval propagation

- Researcher selected Colab CLI/ADC, not GPU Control. Read-only WSL `colab --auth=adc whoami` succeeded; `sessions` reported none. No runtime command was called. GPU Control connection status remained unconfigured, and its connection-start returned blocked without initiating OAuth; that path is not used.
- Added approval reference and total runtime ceiling requirements/provenance for smoke, profile and train CLI actions. Matrix requires the selected set's aggregate train job deadlines to fit within the approved seconds. Notebook passes those values through F1/profile and generated train/resume commands; RUNBOOK examples were updated.
- Targeted tests 29 passed; full locked Linux CPU suite 154 passed; compileall, CLI `--help`, and diff checks passed. No GPU work occurred.

# 2026-12-05 Windows checkpoint fsync回帰修正

- 停止前監査/resumeの対象テストをWindows Pythonで再実行したところ、checksum一時ファイルをread-onlyで開いたまま`fsync`するため9件が失敗した。書込可能モードで開くよう修正（内容は変更しない）。
- `python -m pytest tests/test_resume.py tests/test_colab_sync.py -q`: 25 passed。これはWindows CPU fixtureでの保存・復元・停止監査検査であり、Colab/Drive durabilityやQwen/CUDA実機検査ではない。
- Qwen実験checkpointはまだ存在せず、学習は未開始。修正commit: `65288559d4ae370de98ad50d27efd8ce37344f0a`。

## 2026-12-05 人工checkpointの別プロセス読戻し

- 一時ディレクトリに小型線形モデルのstep-1 optimizer checkpoint・metrics prefix・provenanceを保存し、別Pythonプロセスから終端run監査と`load_training_state`を実行。step一致、controller tensor SHA-256一致、checkpoint SHA-256検証がPASS。
- 実験成果物ではなく一時fixtureによるCPU保存/読戻し検査。Colab/Driveの切断後durability、CUDA RNG topology、Qwen統合は未検証。Qwen実験checkpointは未作成。
- 修正後の現HEADでWSL専用venvから全CPU/fixture suiteを再実行: 164 passed in 58.80s。Windows既定Python 3.11での全suiteは`transformers`未導入によりcollection不可、Windows側では関連25件を別途PASS。

## 2026-12-05 別プロセスcheckpoint復元の回帰テスト化

- `test_checkpoint_restores_in_independent_process`を追加。親プロセスが人工run/checkpointを保存し、子Pythonプロセスが終端run監査・optimizer/controller復元・重みSHA-256一致を確認する。
- WSL専用venvの全suite 165 passed in 71.45s。Windowsで別プロセス復元/停止監査2 testsもPASS。Colab/Drive durabilityとQwen/CUDA実機は未検証。
- 追試で子プロセス内のAdamW各parameter stateがstep 1まで復元したこともassertするよう強化。Windowsの別プロセス回帰1件PASS、WSL全suite 165 passed in 80.31s。

## 2026-12-05 再開候補checkpoint sidecar破損fallback

- Notebookの再開previewがchecksum sidecarの非ASCII破損を読み飛ばせず、前世代へfallbackしない不具合を修正。sidecarに記録されたfilenameとSHA-256の形式も確認し、不正候補を個別にskipする。
- fixtureで最新sidecar非ASCII破損、およびbasename不一致の双方から直前の有効stepへfallbackすることを確認。関連2 tests PASS、WSL全CPU/fixture suite 165 passed in 85.58s。Colab/Drive実機検証は未実施。

## 2026-12-05 resume loaderのrestorable世代fallback

- latest generationがchecksum-validでも、`torch.load`不能・controller/optimizer state不整合・provenance/RNG不正・学習ログprefix破損なら、前世代を検証して再開できない不具合を修正。候補ごとにpayload/state/RNG/log境界を検証し、初めて復元状態を適用する。
- 5種のchecksum-valid payload破損と、checksum-validだがログprefix不一致のfixtureを追加。関連20 tests PASS、Windows `test_resume.py` 18 passed、WSL全suite 171 passed in 55.30s。Colab/Drive/Qwen/CUDA実機は未検証。
- 再開時に実際に採用したgeneration filenameとSHA-256をloaderから返し、新runの`run.json`へ保存。fallback時に開始stepと元artifactのchecksumを追跡可能にした。Windows `test_resume.py` 18 passed、WSL全suite 171 passed in 78.24s。

## 2026-12-05 resume provenanceの停止前再照合

- `audit_training_checkpoint`が再開runに記録された元generation名/SHA、元runのchecksum sidecar、Drive上の実artifact hashを再読して照合する。欠損/改変時はshutdown auditを失敗させる。
- 元artifact改変を検出するfixtureを追加。Windows resume suite 19 passed、WSL全suite 172 passed in 71.49s。実Driveでのdurabilityは未検証。

## 2026-12-05 train SIGTERM checkpoint handling

- `train` CLIに限りSIGTERMを`KeyboardInterrupt`として捕捉し、outer run handlerがterminal `failed` statusを書いてから終了する。optimizer update途中の未保存in-memory stateは採用せず、直前の更新境界checkpointがshutdown audit/resume候補として残る。反復SIGTERMはstatus書込み中に無視する。
- CLI `main()`経路fixtureに加えLinuxの実プロセスへSIGTERMを送るfixtureで、failed status記録とsignal handlerの動作を確認。追加で実プロセスSIGTERM後にshutdown auditがstep 1 checkpointを選ぶことを確認。Windows `tests/test_resume.py`: 20 passed, 2 POSIX-only tests skipped; Linux/WSL resume suite: 22 passed; WSL CPU/fixture全suite: 175 passed in 13.26s。SIGKILL/VM強制終了やColab Drive remote durabilityは保証せず、実機検証も未実施。

## 2026-12-05 sidecar遅延時のcheckpoint保持

- Drive FUSE等でchecksum sidecarの可視性が遅れた状態で次世代を保存すると、cleanupが最新/直前payloadを孤立ファイルと誤認し得る。保存開始時の旧latest pointerを取得し、新世代とともに保持集合へ加える。通常は直近2世代、sidecar可視性が遅れた間は旧latest候補も一時保持する。
- sidecarを連続2回遅延させるfixtureで、新payloadと旧latest payloadを保持し、step 2 payload破損後にstep 1へfallbackすることを検証。Windows resume 21 passed/2 POSIX-only skipped、Linux/WSL resume 23 passed、全suite 176 passed in 15.75s。実Drive挙動は未検証。

## 2026-12-05 checkpoint cleanup途中失敗の復元検査

- 古いgenerationの削除が失敗する場合も確認。新payloadとlatest pointer発行後のcleanup失敗でCLI状態がfailedとなる状況を模擬し、step 2 restoreと、その後step 2破損時のstep 1 fallbackを検査。
- Windows resume 22 passed/2 POSIX-only skipped、Linux/WSL resume 24 passed、全suite 177 passed in 10.75s。実Driveでのdelete/rename耐久性は未検証。

## 2026-12-05 停止前チェックポイント監査と総時間ゲート

- 研究者が承認した4時間scopeの開始Unix時刻を、GPU/data操作前にDrive台帳へ固定する仕組みを追加。再接続時の時計リセットを拒否し、残り全jobの固定予約と停止前監査用15分を確保できない場合は次jobを拒否する。data準備は残余時間のみ利用。
- 協調作業deadlineを過ぎても、終了済みrunのterminal status確認とcheckpoint監査を実施できるよう超過を台帳へ記録。Notebook停止前監査セルがtraining checkpointとscope超過を表示する。
- Qwen CPU/fixture suite: 193 passed。Colab Notebook実行・認証・GPU・Drive durability・実checkpointは未確認。学習は未開始で、ユーザーの別sessionにはアクセスしていない。

## 2026-12-05 Colab CLI認証状態の再確認

- 専用WSL CLI venvから`colab --auth=adc whoami`を読み取り実行し、研究者が以前確認したGoogle accountでADC tokenが有効であることを確認。メールアドレスはリポジトリへ記録しない。
- 他session一覧・状態確認、runtime作成、モデル/データ取得、GPU計算は行っていない。実験用Qwen checkpointは未作成。既存L4割当拒否後の再試行条件は未確認のため、Colab実機ゲートは未通過。
- 現HEADでWSL CPU/fixture suite 193 passed。停止前Notebook監査・checkpointのColab/Drive実証は未実施。

## 2026-12-05 training CLI自動checkpoint shutdown audit

- 学習CLI終了時に、終端run status・予算台帳の確定後、optimizer/controller/RNG/data progress/log boundary/provenanceを含む最新有効checkpointを監査し、`checkpoint_audit.json`をatomic writeする経路を追加。正常完了runでauditが失敗すればCLIは非ゼロ終了し、中断/失敗runではaudit失敗記録と元の失敗状態を残す。
- Notebookには自動監査記録の説明を追加し、ランタイム停止前の独立再監査セルは維持。人工run fixtureでpass/fail記録、破損検出、CLIの終端status→予算確定→shutdown audit順を確認。
- WSL Qwen CPU/fixture全suite: 195 passed。`compileall`、Notebook JSON parse、`git diff --check` PASS。GPU/Colab/Drive上での実checkpointは未作成・未検証。

## 2026-12-05 handoffに停止前checkpoint監査を必須化

- audit失敗後も`status.json`が`complete`であればlocal evaluation packageを作れていたため、handoffに未監査runが流れる穴を修正。`pack_handoff`はPASS audit、completed step、optimizer generation payload/sidecar SHA、metrics log prefix chain、inference artifact SHAを梱包直前に再照合する。
- `checkpoint_audit.json`をchecksum manifest付きhandoff archiveに含め、archive verifierもaudit statusとrun/checkpoint metadataの一致を確認。Notebookのpackage案内にもゲートを記載。
- fixtureでaudit欠落/失敗、optimizer checkpoint破損を拒否し、通常/SFT packageとarchive検証を確認。WSL Qwen CPU/fixture全suite: 196 passed。Colab/Drive/Qwen実機は未実施。

## 2026-12-05 非学習runの停止手順修正

- F1 smokeおよびminimum/F3 train-only profileはoptimizer checkpointを生成しないが、Notebookは失敗時にtraining checkpoint auditを指示していた。run種別に応じてF1のrun/status/summary/resource/ledger、profileのpartial profile/run/status/ledgerを保持・確認し、training checkpoint auditを呼ばない手順へ修正。
- Regression testを追加。Notebook同期関連17 passed、WSL Qwen CPU/fixture suite 197 passed、compileall/Notebook JSON/diff check PASS。GPU実機検査は未実施。

## 2026-12-05 中断runの予算復旧と独立承認scope

- 強制runtime終了でrun statusとapproval ledgerがともにrunningのまま残る場合に備え、元runtime停止を明示確認したときだけ予約をfailedへ確定し、最低予約時間または実経過時間を課金する復旧関数を追加。ledger lock、run/ledger provenance、entry ID・run pathを照合し、再実行は冪等。
- 通常4時間scopeと別の`minimum_train_resume` scopeを追加し、デフォルト無効・単一minimum_trainのみ許可。元scopeの承認を引き継がず、独立承認・新しい開始時刻・専用ledgerを必須とする。Notebookのpreview順を「停止確認→別承認確認→元run/ledger失敗確定→終端checkpoint audit→再開CLI表示」に修正し、自動実行はしない。停止前監査は全runでterminal statusとcheckpoint auditを要求し、再開runも台帳・対象一覧へ含める。
- 合成fixtureで未確認時拒否、lock拒否、再開台帳の一回限りtrain、失敗復旧/冪等性/超過課金、Notebook preview/監査を確認。関連Windows suite 69 passed, 2 skipped。WSL CPU/fixture全suite 200 passed。Windows全suiteの直接実行は`transformers`未導入でcollection不可だが、依存が揃ったWSL環境で全件通過。Colab/Drive実験は未実施。Qwen学習checkpointは未作成。

## 2026-12-05 ADC identity read-only再確認と復帰手順のrunbook同期

- 追跡確認として`colab update`をread-onlyで実行し、固定CLI 0.8.1が現時点のlatestと報告された。ADC `whoami`も有効で承認済みidentityと一致。session作成/列挙/接続/停止は行っていない。前回L4 allocation refusal後の可用性変化は未確認。
- WSL専用CLI venvのColab CLI 0.8.1で`whoami`を読み取り実行。研究者が以前確認・承認したidentityに一致し、ADC tokenが有効期限内であることを確認した。個人メールアドレスは記録しない。`colab sessions`、session status/接続/stop、runtime作成は未実施。
- `colab new --help`でL4指定optionをローカル表示だけで確認。これは現在の割当可用性の証拠ではない。前回allocation refusal後にavailability changeを確認できていないので再要求せず、GPU実験も未起動。
- RUNBOOKの中断復旧記述を現実装へ同期。正常停止時はSIGTERM→CLI終端status/ledger/checkpoint audit→Notebook独立監査PASS→runtime stop。強制終了時は研究者が元runtime停止を確認し、新しい独立14,400秒scopeを承認した後だけ、失敗確定・checkpoint再監査・再開previewを行う。復旧はbest-effort continuationでexact resumeではない。

## 2026-12-05 実験前limitations文書

- ルート`LIMITATIONS.md`を追加し、実機実験前に証拠から述べられる範囲だけを記録。Qwen/GPUの性能結果や仮説判定は含めず、対象行列・初期分布実装・有限精度・データ範囲・profile/統計校正・Drive checkpoint永続性・best-effort resumeの限界を明記した。実験後に実測された失敗と仮説別結論を追記する。root READMEから参照し、GOALでもdraft状態を記録。
- 認証状態の更新後に古いtoken未確認表現を要求していたNotebook同期regression testを修正。正しいQwen working directoryから全CPU/fixture suiteを再実行し、200 passed。
- この文書とテストはColab/GPU実機証拠ではない。runtime・Qwen checkpoint・F1/profile・学習は未実施。

## 2026-12-05 Qwen結果台帳の事前作成

- root `RESULTS.md`を実験前の台帳として追加。F1・profile・minimum train・local task eval・independent confirmationを未実施と明記し、H-F1〜H-F3は計算資源制約による「UNCERTAIN — 未実施」、H-F4は拡張段階として区別した。CPU人工fixtureを仮説の経験的証拠から除外する。READMEから参照。
- この台帳は成果や実験数値を含まない。GPU実験開始後にrun commit/config/model/data/GPU/seed/checkpoint audit/hashと原記録を結び付けて更新する。

## 2026-12-06 train checkpoint watcher

- `src.checkpoint_watch`を追加し、`src.matrix`のtrain commandを監視ラッパー経由で出力する。実行時は公開checkpoint generation・optimizer step・checksum sidecar・サイズを記録し、cooperative job deadlineでSIGTERMを一度送信する。
- 学習CLI終了後、保存済み`checkpoint_audit.json`と独立の完全復元auditがterminal status、step、checkpoint hash、metrics prefixを一致確認するまでstop-safeを返さない。SIGTERM後もworkerが残る場合、監査欠損・不一致、最新checkpointと復元候補不一致なら監視失敗としてDriveログを保持する。
- `*.checkpoint-watch.jsonl`、`*.training.log`とrun内`checkpoint_watch.json`へ証跡を保存。全コードcommit hashは監視コードを含むが、training-profile SHAからwatcherだけを除外し、学習アルゴリズムの一致条件と性能profileを分離した。
- 対象CPU/fixture 18 tests PASS（monitor、matrix guard、SIGTERM回帰）。1回目はfixtureの短時間終了をwatcherが最終世代としてしか記録しない不具合を検出し、終了直後のgeneration観測を追加して再通過。SIGTERM回帰の時間上限はWSL `/mnt/c`の遅延に合わせ15秒から60秒へ拡張。
- 実Colab/Drive、Qwen CUDA、runtime stop/reconnect耐久性、watcher実GPU負荷は未検証。本Qwen学習・実モデル評価も未実施。
- `checkpoint_watch.py`の終了直前generation取得・CLI/独立audit一致、matrix生成command、Notebook working directory/同期検査を反映後、全suite 206 passed in 90.00s。monitor/matrix/Notebookに絞った最終関連suiteは35 passed。compileall、Notebook JSON parse、`git diff --check`もPASS。
- shutdown監査parityを全provenance/recovery fieldへ拡大。`test_checkpoint_monitor.py tests/test_resume.py`: 35 passed in 69.21s。fallback marker不一致の拒否もfixture assertionへ追加。実Colab実行なし。
- Generated monitor CLIの`--` delimiter越しにtrain argvが変わらず転送されることも確認。`test_checkpoint_monitor.py`: 7 passed。
- READINESS_AUDITをHEAD `d24c405`時点へ更新。隔離Colab CLI 0.8.1 ADC token確認と通常PATH 0.8.0との差、runtime lock3ファイル未生成、前回L4 refusal後にavailability照会/再要求していない点を記録。`test_readiness.py tests/test_colab_sync.py`: 32 passed。
- READMEの古い「current 177 tests」記録を、最新full-suite206件と後続の重複する対象suiteへ訂正。Colab/Qwen実機未実施も明記。
- watcherがtraining CLI終了後に最大30秒sleepする挙動を修正。子process終了で即座にwakeし、wait timeoutをpoll間隔/残りjob deadlineで上限化する。monitor専用8 testsと全suite208 tests PASS; `compileall` PASS。GPU/Drive上の計時とhard-stop能力は未検証。
- 2026-12-06 Windows Python 3.11.9上で `tests/test_checkpoint_monitor.py` を専用basetempで再実行し、8 passed / 14.50s / exit 0。試験は世代pointer/sidecar観測、期限wait、worker終了wake、CLI・独立復元audit一致、実子processのcheckpoint記録とstop-safe監査を含む。Colab/Linux・Drive durabilityの実証ではない。
- 追加監査でNotebookのbest-effort再開previewだけが`src.run train`を直接出力し、恒久規則のcheckpoint watcherを通らないことを発見。期限を再開scope内に検査し、`src.checkpoint_watch --run-dir ... --deadline-seconds ... -- <train command>`を出力するよう修正。Notebook同期テスト2件（preview gate、再開fixture/コマンドpreview）PASS、Notebook JSON parseと`git diff --check` PASS。Windows上の全17件suiteは別のtemp/I/O停滞で完走を確認できず中断し、全体PASSとは記録しない。Colab/Drive実機・再開実行は未実施。
- 停止前Notebook監査が最新独立restore auditだけを確認し、CLIの`checkpoint_audit.json`およびwatcherの`checkpoint_watch.json`の存在/PASS・全監査一致を要求していなかった。両ファイルのPASSとfresh Notebook auditに対する全provenance/recovery field一致を追加し、欠損/失敗・hash不一致fixtureで停止を拒否する回帰を確認。`test_development_pre_shutdown_cell_audits_every_run_and_rejects_orphans`: 1 passed; Notebook JSON parseと`git diff --check` PASS。Colab/Drive durabilityは未検証。

- 2026-12-06の強制切断回復ケースを停止前auditに統合。正常監視runはCLI/watcher監査を両方要求し、元runtimeが明示確認後に終了したfailed sourceは、`recovery_audit.json`の確認フラグ・fresh audit parityが一致した場合に限り受け入れる。再開先は通常監視run条件を維持。欠損/失敗/hash不一致/未確認を含む `test_development_pre_shutdown_cell_audits_every_run_and_rejects_orphans`: 1 passed。fixture検査のみでColab Drive復旧は未実施。

- Setup依存lockの実行前監査で、Colab runtimeの更新頻度とlatest runtimeの動的選択をGoogle公式FAQで確認。依存lockを開発機のPython/Torchから推測せず、実Colab runtimeを記録してから解決する現行Notebook設計を検査し、`test_setup_notebook_uses_pre_mounted_cli_drive_and_actual_runtime`: 1 passed。これはColab runtime/lock生成の実測ではない。

- 2026-12-06に専用Colab CLI L4を新規要求したがprovider HTTP 503で拒否された。scope開始値`1796495359`を保存し、runtime/model/data/GPU計算/checkpointなし。session一覧・別session操作・代替GPU・再要求なし。4時間budgetはこの開始時刻からの経過を反映し、再開時に起点をリセットしない。

- 監視器の停止範囲を再監査し、学習子プロセスのみをdeadline/SIGTERMで制御しColab VM/session自体は停止しない点をRUNBOOKとNotebookへ明記。CLI停止は全checkpoint監査PASS後に研究者が専用sessionだけへ明示実行する。監査失敗時はruntime保持、総14,400秒前の停止、900秒reserveはprovider hard-stopでないことを明示。実機未割当のためruntime stop実動作は未検証。
- 2026-12-05専用Colab CLI L4の2回目割当が成功し、L4/Standard 23,034 MiB、Driver 580.82.07、CUDA 13.0、Python 3.13.16、PyTorch 2.14.1+cu130を実測。Google Drive authorization後、`/content/drive` mount成功。setup実測は引き継ぎHEAD `0ce3edc`で実行。
- 最初の01_setupはColab標準Pythonに`ensurepip`がないためresolver venv作成で失敗。`requirements.lock*`未生成、後続はFileNotFound。Qwen/データ取得・GPU学習なし。実runtimeにはsystem pip 26.2.2とuv 0.13.4が存在。Python3.13の`venv --without-pip`は成功すること、system-site-packages venvがbase Torch/pipを引き継ぐことを確認。
- `pip check`はbase IPython 7.34.0の不足`jedi`を検出し、`jedi==0.19.2`をoverlayへ加えたfixture venvでは`pip check` PASS。固定uv 0.10.0のpip `--target`導入とCLI起動、hash付きlock向け`uv pip`経路をruntime上で確認。
- `setup_env.sh`をColabのpip-less Pythonに対応させ、resolver toolは一時targetに閉じ、CUDA venvは`--without-pip --system-site-packages`で作成、hash lockのインストールは固定uv経由とした。CLI実行時のMissingIDFieldWarningを受け、01-05 Notebook 48 cellsへ安定したIDを追加。対象CPU検査2件PASS、`bash -n`、5 Notebook JSON parse PASS。Colabでの修正版setup/lock生成はこれから。
- 承認scope起点`1796495359`（2026-12-05 18:29:19 UTC）は保持。2026-12-05 20:27:18 UTC時点で約2時間経過、残り約2時間。起点をリセットせず、9,000秒の全GPU job sequence（2.5h）は現scopeの残余に収まらないため、F1/profile/trainは未起動。追加予算承認なしに範囲を延長しない。


## 2026-12-05 Colab setup retry: dependency check failure

- 修正版 `e3b88ab`を専用L4 runtimeへ同期し、実環境記録とhash付きoverlay lockを生成。Lockとprovenance三ファイルはGoogle Driveへ保存されたが、repoへ回収・commitは未完了。実測環境はPython 3.13.16、PyTorch 2.14.1+cu130、L4 23,034 MiB、driver 580.82.07/CUDA 13.0、BF16対応。CPU RAM 56.9 GB、空きdisk 252.3 GB。モデル/データのrevisionはconfigから記録しただけで、重み・dataset downloadはない。
- install後の `pip check` がsystem-site-packages経由でColab base全体を検査し、google-colab/pandas、requests、python-dateutil、fsspec等の既存base依存不整合で失敗。offline testsとpreflightは未到達。Qwen load/generation、F1/profile/train、checkpointなし。Notebook出力 `notebooks/01_setup_output.ipynb` に失敗記録を保持。
- 対策としてCUDA overlayだけを検査する `setup_env.sh check cuda` を追加。固定uv 0.10.0の`pip list/check`はvenv内の配布物だけを見る。WSLのsystem-site-packages fixtureではbase pipが64 packageを見た一方、uvは継承packageを0件として扱った。pyvenv設定を書き換えずbase Torchを常時可視にする。Drive三ファイルは不変のまま保持。WSL `bash -n`、Notebook JSON 5件、対象 `test_colab_sync.py` 19 passed。Colab上での修正版check/install/preflightは未検証。
- Colab CLIのDrive認証完了表示は確認。一方、専用session status/execに必要なCLI ADC credentialはこのWSL環境に存在せず、別のGoogle公式CLI認証が `cloud-platform`/Colab/`drive.file` scopeを要求。現在の認証試行はコード入力前で、追加scopeの判断待ち。runtime停止済みかは未確認のため停止操作はしていない。


## 2026-12-05 Drive lock回収とCUDA preflight修正

- Google Driveの該当lock archiveから三ファイルとColab environment JSONを読み取り、内容をworktreeへ回収。`requirements.lock` SHA-256 `9cca1a15a6fd019c0ec5f356cf519d2f4549aab12e32810fabe9ba48bd8aa7f7`、runtime record SHA-256 `36847ab0462012931fb95e9b944cd3219fde4f548755db5c322708982b05bbc0`をarchive名と照合。Python 3.13、Torch 2.14.1+cu130、L4/BF16、Qwen・GSM8K・ARC revisionsも環境記録と照合。`requirements-colab.in`はlock生成commit `e3b88ab`から不変。lockのhash付き依存入力と軽量環境記録をGit対象にする。
- Notebook実出力でQwen3 architecture import、CUDA可用性、Torch/CUDA revision比較まで通過後、`src.preflight`内の広域 `pip check` がColab baseの任意パッケージ競合で失敗すると確認。このためCUDA preflightも `setup_env.sh check cuda` に接続し、locked overlayだけを検査する。CPU/local-CUDAのpip checkは引き続きisolated venv内で実行する。モデル重みloadやCUDA forwardは未実施。
- `test_colab_sync.py` + `test_preflight_environment.py`: 21 passed。`bash -n setup_env.sh`と`git diff --check` PASS。修正済みpreflightのColab実機再実行はCLI認証を確認後。
- Drive artifact回収後もColab CLI ADCの認証状態照会はできておらず、専用runtime statusは不明。停止・実験開始なし。


## 2026-12-05 pinned uv check経路の簡素化

- uv 0.10.0を使い、system-site-packages付きの一時venvで実際の挙動を検証。base Pythonのpip listは64 distributions、同venvを指定した`uv pip list`は継承package 0件、`uv pip check`は`Checked 0 packages`でPASS。別途local-CUDA venvでは59 locked packagesのcheckがPASS。
- uvがvenv内の配布物を独立に検査し、Colab base全体の任意package競合を取り込まないことを確認。pyvenv.cfgを書き換える処理を削除し、base Torchを最初から最後まで可視にする。CUDA preflightも同じ固定uv check modeを使用。Colab上の修正版checkは未実施。
- 関連tests 21 passed、`bash -n setup_env.sh`、local-CUDA `uv pip check` 59 packages、全Notebook JSON 5件、`git diff --check` PASS。


## 2026-12-06 Colab lockとCPU suiteの現状再照合

- 現checkoutにColab lock三点が存在し、Git管理されていることを確認。commit `643899b`でDriveから回収済み。runtime provenanceはPython 3.13.16 / PyTorch 2.14.1+cu130 / CUDA build 13.0。SHA-256: lock `9cca1a15a6fd019c0ec5f356cf519d2f4549aab12e32810fabe9ba48bd8aa7f7`、Python `02e735b3dfe1c32833eb550b7ff8ffa17f5f2bc3fa1e7bae61a8f5a3883ce398`、runtime `36847ab0462012931fb95e9b944cd3219fde4f548755db5c322708982b05bbc0`。過去の「未生成」は回収前snapshotである。
- 実Colabでの最初のlock install/checkはColab base package依存競合で失敗。その後overlay-only check/preflightに修正したが、Colab上での再実行と現在runtimeとの互換性確認は未実施。従ってColab setupは未完了。
- HEAD `8c8a106`のWSL full CPU/fixture suiteは216 passed / 26.17秒、`tests/test_checkpoint_monitor.py`は8 passed。実Qwen/CUDA/Drive検証ではない。OAuth identityは未確認、4時間scopeは期限切れ。GPU学習・評価は未開始。


## 2026-12-06 runtime lockのtracked refresh同期

- Colab setupの既存lock三点がGit追跡済みになった後、runtime mismatchで再resolveしてcommitしたlockがColab clone同期時に拒否される欠陥を再現。
- 同期helperは、三点lockのみがworktree変更で、fetched originの各blobと完全なDrive archiveが一致する場合だけ、tracked worktreeを旧版へ戻してfast-forwardする。staged、無関係、欠損、ハッシュ不一致は拒否。Notebook 01の運用説明を更新。
- 追跡済み再生成の同期・staged変更保持を追加fixture化。同期suite 21 passed、全suite 218 passed / 29.48s、bash構文・diff check PASS。Colab/Drive実機は未検査。commit `fffbf46`。


## 2026-12-06 mismatch後の旧lock保全と再resolve

- Notebook 01に既定OFFのopt-in lock refresh cellを追加。provenance mismatch時のみ使用し、三点lockを一意のDrive archiveへcopy・SHA照合後にColab clone内の三点のみ削除して再resolveを可能にする。通常のdependency-check失敗では使わない。
- helper/Notebook回帰はpartial source setと改変archiveを拒否し、元lockを維持する。同期/退避suite 23 passed、全suite 220 passed / 30.32s、`bash -n`/diff check PASS。Drive FUSE durability・Colab runtime実行は未確認。commit `9a6f5df`。


## 2026-12-06 lock refresh full-path fixture

- bare Git remoteとtemporary Drive archiveを使い、旧tracked lockの退避・clone削除から、新runtime lockの再生成・別checkout commit・archive・元clone fast-forwardまで一連で検査するtestを追加。
- 同期/退避suite 24 passed、全Qwen CPU/fixture suite 221 passed / 29.48s。cloneが新しい三点lockを取り込みcleanになり、旧archiveが変更されないことを確認。test-only commit `e76bec4`。実Drive/Colabは未検証。


## 2026-12-06 重複test定義の整理と再実行

- archive helperの同名test定義2件を重複削除。別個の同期/refresh testsは24件残存。
- 同期suite 24 passed / 2.60s、全WSL Qwen CPU/fixture suite 221 passed / 27.58s。削除後も総数は同じで、重複実行によるfull-suite件数水増しはなかった。
- READMEの最新時間を更新。Colab/Drive FUSE実機耐久性、Qwen/CUDA実行、学習・評価は未確認。


## 2026-12-06 RUNBOOK承認scopeの再監査

- 過去の4時間/14,400秒GPU scopeは期限切れと確認し、現行承認ではないこと、旧時刻・ledger・job内訳を再利用しないことをRUNBOOKに明記。
- 2026-12-05の初回allocation拒否より後にColab専用runtimeでlock/provenanceを生成・回収した履歴がある一方、Qwen/CUDA F1/profile/trainingは未実施で、現在runtimeの状態は照会していないと訂正。
- このturnはファイル監査・文書更新のみ。CLI認証、session一覧/status照会、Google Drive、GPU実験は実行していない。研究者の別sessionを調べたり操作したりしていない。
- Notebook 03へも、旧14,400/9,000秒は期限切れscopeの実装条件であり、新規承認が同じ上限・job構成を明記しない限りGPU操作を有効化しない、と追記。異なる予算はNotebook/guardを更新しCPU検証・commitしてから扱う。
- Notebook JSON parseと`git diff --check`を確認。Notebook説明文のみの変更のためtest suiteは実行せず、GPU/Colab操作もしていない。
- RUNBOOKの通常F3/continuation記述とNotebookのtrain command commentも同じ期限切れ/new-approval条件に統一。変更は文章のみ、testsは未実行。

## Colab/ローカルNotebook静的ゲート監査（2026-12-06）

- 01_setupから05_analysisまで全5 Notebookが存在し、JSON parse PASS。
- 02_validationは実行フラグなし、04_confirmationは開発データによる計画reviewのみ、05_analysisのtest解析はplan fileと全SHA-256の指定・再照合を要求することをNotebook本文で確認。
- Notebookに対する確認は静的のみで、Colab/Drive/Qwen実機/公式test/Notebookセルは未実行。local-CUDA venvのdevice preflightは別途次項のとおり。
- WSL local evaluation venvをread-only照合し、`pip check`と`src.preflight --backend local-cuda`がPASS。Python 3.12.3 / Torch 2.6.0+cu124 / Transformers 4.52.4、lock SHA `739eaaf7026bcdfaa79b6b68c41d52856b91d707374b3e7d2be21932484d41f9`、RTX 4060、VRAM 8,585,216,000 bytes、BF16対応を記録。`bash -n setup_env.sh` PASS。model load/forwardなし。これはlocal evaluation環境のみの確認で、Colab/Torch 2.14.1+cu130との互換性は未確認。
- checkpoint/resume targeted regressionを現HEADで再実行: `pytest tests/test_resume.py -q` 29 passed / 18.03秒。人工モデル・local fixtureのみで、Qwen/CUDA/Colab Drive上の永続化やexact resumeを保証しない。
- 予算ガードの欠けていた境界として、scope全体期限後に同じapproval ledgerを初期化しても拒否し、保存済み開始時刻が変わらない回帰testを追加。`pytest tests/test_approval_budget.py -q`: 14 passed / 1.37秒。人工時刻・一時ledgerのみ。
- minimum開発経路のNotebook handoff/checkpoint watcher/budget/guard関連4 suitesをまとめて実行。approval markdownのtimestamp instructionと既存regression assertionの不一致を修正後、58 passed / 8.33秒。Notebook JSON parseとdiff checkもPASS。Colab/Qwen実機実行はなし。
- 数値readiness regressionsをWSLで再実行し15 passed / 2.27秒。有限grid BF16/FP32丸め診断と行層化sample helperのCPU fixture。実モデル全行列/CUDA検査は未実施。
- 統計解析と仮説比較provenanceの関連suiteをWSLで再実行し48 passed / 2.65秒。Satterthwaite CI・多重比較family・prespecified H-F比較をCPU fixturesで確認。公式test/Qwen実験なし。


## 2026-12-06 Qwen3-4Bの6時間scope準備

- 研究者がQwen3-4Bで計算予算・速度・VRAM・限界を測る目的を明示し、WSL Colab CLIから専用runtimeで約6時間の開発試験を承認。ADC `whoami` exit 0、承認済みaccountとの一致は研究者確認済み。
- 4B configsはHF commit `1cfa9a7208912126459214e8b04321603b3df60c`、layer 14 down_proj `[2560,9728]`を固定。元0.6B configs/pilotは維持。Notebook 03の既定approvalはFalseのまま、別の新scope上限21,600秒を受け付けるようguardとbudget arithmetic testsを整備。
- WSL CPU/fixture suite 249 passed / 33.43秒。4B minimum planningは10 updates、40 micro-forwards、384 scoring requests、generation forward上限12,288。runtime/model/data/CUDAは未起動・未取得、速度・VRAM・費用は未計測。


## 2026-12-06 専用L4割当拒否

- Colab CLI ADC `whoami` exit 0、研究者確認済みaccountで専用L4を一度要求。21,600秒scope開始 `1796538858`（06:34:18 UTC）、対象commit `a44df9ab35e2c05804a781966b2dda240aab2010`。
- Colabは`Allocation refused (precondition failed)`。その要求名だけstatusを確認し`Session not found`。runtimeは作成されず、他session一覧/status/接続/停止、別GPUへの切替、再試行はしていない。
- モデル/データ取得・GPU実機検査・profile・学習・評価・checkpointなし。旧scopeの開始時刻とreferenceは再利用禁止。再開条件はprovider availability変化と新scope承認。


## 2026-12-06 静的workload scale estimate

- `plans/qwen3-4b-static-plan.json`はminimum/normal configのplanner出力とconfig SHAを保存。target matrixは24,903,680要素、0.6B target比7.9167倍。BF16 target単体49,807,360 bytes、FP32 noise単体99,614,720 bytes。
- Minimum計画は10 updates/40 micro-forwards/384 local dev scoring requests。通常開発は1,500 updates/24,000 micro-forwards/15,360 local dev scoring requestsで、6h GPU scopeに含まれない。時間・USD・peak VRAMは未測定。


## 2026-12-06 post-commit suite確認

- HEAD `8dd9991f874ca41dfdd61f314f00118383c8f41c`、WSL `CUDA_VISIBLE_DEVICES=`、`pytest -q tests`: 251 passed / 30.80秒。CPU/fixtureのみ。Colab runtime allocation blockerは継続し、Qwen/CUDA実機証拠ではない。

## 2026-12-06 confirmation notebookの明示選択回帰検査

- `04_confirmation.ipynb`が暗黙の既定値から旧0.6B用configを選ぶ事故を防ぐため、config選択環境変数・config SHAとmodel/tokenizer revision表示を要求する経路をfixtureで実行。
- WSL `CUDA_VISIBLE_DEVICES=`、`pytest tests/test_colab_sync.py -q`: 33 passed / 2.75秒。開発データfixtureだけで候補計画JSONのSHA保存を確認し、公式testファイルを読まないことを確認。GPU・Qwen・Colab実行ではない。

## 2026-12-06 Qwen3-4B CPU評価の取得前RAM gate

- ローカル評価監査で、CUDA loaderにはraw-weight VRAM floorがある一方CPU側には取得前RAM下限がない点を修正。Linux `MemAvailable`がQwen3-4Bの選択評価dtypeの推定raw-weight floorを下回る場合は、model/tokenizer取得前に停止し`model_load_failure.json`へphase・floor・可用RAMを記録する。CPU FP32感度評価はBF16 source dtypeでなく評価側FP32 floor（16.12 GB）を照合する。
- `pytest tests/test_guards.py -q`: 22 passed / 2.15秒。全suite `CUDA_VISIBLE_DEVICES= pytest -q tests`: 271 passed / 34.31秒。いずれもCPU/fixtureのみで、floor通過は実RAM fit保証ではない。Colab/Qwen/データ/CUDA実験なし。
- 追加でfloor通過時に評価dtypeと`execution_fit_proven=false`がartifactに保持され、モデルがsource BF16のままロードされる回帰を追加。guard suite 23 passed / 2.12秒、全suite 272 passed / 34.60秒。実モデル/RAM/CUDAは未検査。

## 2026-12-06 次回F1/profileの実装fingerprint

- `be59648b9eff21d2efcce0b323844f71dfa3cb75`で`training_code_sha=d2b354842bfac732d67ce06c5a695b488594340ff9f7c896229e31c3e658adec`、`f3.minimum.4b.json` SHA `ef1a10f303c7d3a5c8122cab04a1bb25cd96e9f7161994952ce944684bb6c815`をWSL固定venvから算出。CPU評価RAM gateを含む実装版で、Qwen3-4B F1/profileをまだ実行していない。
- F1とprofileは後続の最終commitに対して同じcheckoutで採取し、profile後に設定とdecisionを別commitとして固定する。古いprofileや期限切れbudget scopeを流用しない。

## 2026-12-06 Colab G4候補をread-only確認

- 固定WSL `google-colab-cli==0.8.1`の`version`と`new --help`を照会し、G4がGPU選択肢としてCLIに実装されていることを確認。Colab subscription tierごとに利用可能性が異なるとCLIは説明する。
- Google Cloud公式G4仕様ではRTX PRO 6000 Blackwellを搭載。shapeによりGPU memoryは12/24/48/96 GBで、Colabがどのshapeを渡すかは分からない。4B BF16実験の有力候補としてNotebook/RUNBOOK/optimization planを更新し、runtime内で実機とVRAMを検査する条件を追加。
- 読み取り確認のみ。Colab session一覧/status、GPU割当、CUDA実行、CU/費用確認は行っていない。L4拒否済みの6時間scopeは引き続き失効・再利用禁止。新規GPU操作には新budget承認が必要。
- 研究者提供settings画像ではG4 radio optionとpremium GPU upgrade bannerを確認できる。これはColab UI上の表示で、account entitlementや割当保証ではない。RUNBOOKの将来向け例をG4要求に更新し、fresh approved budgetが条件のままにした。
- Notebook/CLI guidance regression: `pytest tests/test_colab_sync.py -q` 34 passed / 2.67秒。Colab/GPU実行なし。

## 2026-12-06 compute capability provenance

- `environment_record()`とCLI `environment()`に`gpu_compute_capability=[major,minor]`を追加。F1 smokeとtrain-only profileはcapabilityまでhardware equalityを要求し、timing auditも異なるcapabilityのGPU測定を同一runtime扱いしない。
- NVIDIA公式GPU表でRTX PRO 6000 Blackwell=12.0を確認。NVIDIA/PyTorch/CUDA actual Colab runtime適合の実測は未実施。`test_colab_sync.py`, `test_guards.py`, `test_profiling.py`, `test_timing_audit.py`: 82 passed / 4.89秒、CUDA不可視。
- 変更後`training_code_sha=cd1cb61958fba1dc1428f2677c21728af4f6f3afd71329d153f3ca7baa5b1718`（commit `6dd4495`作業時）。このfingerprint版のQwen4B F1/profileは未実施であり、実験前に最終commitで再採取する。

## 2026-12-06 GPU compute capabilityのprovenance記録

- G4候補のCUDAアーキテクチャ適合を実機で誤認しないよう、Colab setupとCLI run environmentに`gpu_compute_capability`を追加。F1/profile hardware identityとlocal timing source identityでも比較し、同名GPUや同VRAMでもcapabilityが違えば別hardware扱いにする。NVIDIA公式表はRTX PRO 6000 BlackwellをCC 12.0としているが、Colabの割当実測はない。
- fixtureではCC 12.0のenvironment capture、F1/profile不一致拒否、timing identity分離を検査予定。変更は`src/run.py`等の学習fingerprint対象を含むため、次回F1/profileは変更commit上で取り直す。
## 2026-12-06 20:06 JST: 4B最小評価CLI dry-run

- 既存の隔離CPU環境（Python 3.12.3、torch 2.6.0+cpu、transformers 4.52.4、CUDA無効）を利用。workspace上のQwen matrix CLIから、BF16/CUDA経路とCPU/FP32感度分析経路の評価コマンドをそれぞれ4本生成できた。両方とも固定・相関IC-SWPL・独立化・期待重みの順で、CPU経路には3600秒のジョブ期限とfloat32指定が入る。
- 合成チェックポイント形式のfixture、存在しないデータパス、明示的なdry-run用承認文字列で実施。CLIはジョブ未起動の表示と終了コード0を返したが、生成コマンドは一つも実行していない。モデル・データ・GPU・Colab sessionにはアクセスしていない。確認できたのはコマンド生成のみで、実験承認、データやチェックポイントの妥当性、処理速度、モデル動作は未確認。
- CPU lockのオフライン導入では固定PyTorch wheelがcacheになく失敗。既存のCPU環境を見つけたため、ネットワーク導入は完了前に中断し、今回作成した空の一時venvを削除した。プロジェクト依存関係と追跡対象ファイルへの変更はない。

## 2026-12-06 20:21 JST: CPU-only regression gate

- `CUDA_VISIBLE_DEVICES=`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`で、既存CPU環境からQwen実験suiteを実行。281 passed / 31.64秒。GPU不可視かつHub offlineを指定したfixture/unit testの結果で、Qwen重み・task dataset・CUDA統合の証拠ではない。
- 現在の成果物確認ではQwen4B F1、profiling result、controller checkpointが見つからない。記録済みColab L4 allocationはprovider 503で未作成、旧4時間scopeも有効な新規実行許可として再利用しない。GPU実験は未開始。
- CPU環境のHugging Face local-cache-only lookupで、f3.minimum.4b.jsonが固定するQwen/Qwen3-4B revisionのconfig・safetensors index/shard・tokenizer file計5種がすべて未cache（None）と確認。ネットワーク要求は行っていない。したがって現時点ではローカル4B評価も、model downloadと有効なcontroller checkpointが揃うまで起動できない。

## 2026-12-06 20:26-20:47 JST: local Qwen 4B download stopped by host storage failure

- Began retrieving the exact Qwen/Qwen3-4B revision configured by f3.minimum.4b.json into the WSL Hugging Face cache for local CPU evaluation. I incorrectly relied on free space reported inside the dynamic WSL filesystem and did not recheck host C: capacity before the multi-gigabyte download. Windows now reports C: free space = 0 bytes; Ubuntu ext4.vhdx on C: grew to 136,394,571,776 bytes. The download showed 13/13 files but failed at the final cache write with OSError EROFS. The cache contains incomplete model shards and is not a valid loadable snapshot.
- WSL kernel log now records repeated read I/O errors on /dev/sdf; mount output includes errors=remount-ro. Existing WSL processes remain active. The download process is terminal. No model was loaded, no GPU used, and no local model evaluation occurred.
- I have not stopped/restarted WSL or deleted the partial cache because other WSL/Colab sessions may be in use and the root filesystem has I/O errors. Recovery is gated on restoring host C: free space and then checking filesystem health before any further WSL writes. This storage failure was caused by my capacity-check error.


## 2026-12-06 12:02:41 UTC: Windows CPU-only core and checkpoint verification

- C: remains at 0 GB free, so local Git cannot create `.git/index.lock`; no local tracked/untracked files were edited in this turn. I left WSL and Colab runtimes untouched.
- A D:-isolated Windows Python 3.11.9 run used the already-installed `torch 2.10.0+cpu`, `numpy 2.4.6`, and `pytest 9.2.0`. `tests/test_core.py`: 48 passed / 3.98 s. `tests/test_resume.py`: 27 passed, 2 skipped / 27.74 s. Pytest temp data and TEMP/TMP were directed to D:. These are CPU/fixture tests with a different Torch version from the project lock; they do not verify locked-environment behavior, Qwen loading, Colab, CUDA, or Drive persistence.
- Attempted to install the pinned Transformers/datasets stack into a separate D: venv; the installer made no observable progress for over two minutes and was canceled. That venv has CPU Torch 2.6.0+cpu but not Transformers; no model/data download or experiment was started.

## 2026-12-06 12:18 UTC: Windows CPU environment and handoff durability fix

- Cloned the verified GitHub main HEAD `4114af667fcd405d05baa562e236d7d8f02d5880` to `D:\IC-SWPL-current` because C: had about 20 MB free. The C: checkout was left untouched. In the D: venv, Python 3.11.9, CPU Torch 2.6.0+cpu, Transformers 4.52.4, Datasets 3.6.0, NumPy 2.3.5, safetensors 0.6.2, pytest 8.3.5; `pip check` and Qwen3 architecture import passed.
- Latest-main CPU/fixture suite initially produced 265 passed, 3 skipped, 13 failed, all in handoff tests. Twelve reached Windows `os.fsync` on a read-only descriptor and failed with `Bad file descriptor`; one fixture used text-mode newline conversion so its byte count no longer matched the audited LF metrics prefix. Changed manifest sync to use a write-capable descriptor and made the fixture write the exact LF bytes. Handoff suite: 23 passed. Full suite after the fix: 278 passed, 3 skipped / 142.52 s. `compileall`, `git diff --check`, and `pip check` passed.
- Committed and pushed as `f68cbffe781b4ae85c28c3533d1f96b3e4703286`. This is Windows CPU fixture evidence, not Linux/Colab Drive durability, Qwen weights, CUDA integration, training or inference. No model/data was downloaded and no GPU job was started. C: remains nearly full; WSL was not accessed.

## 2026-12-06 12:27 UTC: Offline pre-training profile path audit

- Static review found `profile_training()` read `input_preparation_seconds` via `+=` before assignment, which would stop the GPU-only profile after data preparation with `UnboundLocalError`. Removed the redundant addition because the existing interval already spans tokenization, condition-cache construction and device token staging.
- Added a CPU AST regression for assignment-before-read. `test_profiling.py`: 17 passed; profile + readiness suites: 31 passed; full CPU/fixture suite: 279 passed, 3 skipped / 128.63 s. Environment: Windows Python 3.11.9 / Torch 2.6.0+cpu, CUDA unavailable, Hub offline. Static analysis reports no remaining unbound local in `src/run.py`; one existing unused import warning remains.
- No Qwen/model/data download, F1, CUDA, Colab profile or training occurred. Actual profile speed/VRAM and Colab runtime integration remain unknown. Fix and test are prepared for commit after final diff checks.

## 2026-12-06 12:41 UTC: handoffにwatcher独立復元監査を含める

- 現行Notebook停止監査はCLI `checkpoint_audit.json`とwatcher `checkpoint_watch.json`のPASSおよび新しい独立restore auditとのfield一致を要求していたが、local-evaluation packer/verifierはCLI側だけを梱包・照合していた。この証拠経路の抜けを修正。
- 新規handoff manifest schema 2はwatcher JSONを必須・checksum対象とし、独立restore auditのterminal status、step、generation/hash、metrics prefix、artifact等の主要fieldをCLI auditと照合する。既存schema 1 handoffは引き続き検証可能。RUNBOOKに互換性と新しい要件を記載。
- D:のWindows Python 3.11.9 / Torch 2.6.0+cpu / Hub offline / CUDA非表示環境で全Qwen suite: 281 passed, 3 skipped / 120.40秒。handoff単体suite、compileall、diff checkは別途記録する。これはsynthetic CPU fixture証拠で、Colab/Drive durability、Qwen/CUDA実機、学習・推論は未検証。

## 2026-12-06 12:41 UTC: 最新状態・minimum workloadの再照合

- GitHub mainとD: checkoutは`a9688394ce18ea80bbe87b4ae65459d78d17c715`で一致。最新変更は状態文書のみで、直近コードcommit `dba64a15eff9b1925f9d1911025717df492618e1`の全Qwen suite 281 passed / 3 skipped、handoff 25 passedを有効な検査証拠として保持する。
- `src.planning`を`configs/f3.minimum.4b.json`でオフライン実行し、1 training run・10 updates・40 micro-forwards、4 evaluation processes・384 requests・最大12,288 generation forwards、各process deadline 2,700秒（training reserve 2,700秒、評価reserve合計10,800秒）を再照合。経過時間・USDはnullのまま。これは静的計数で、性能・fit・予算承認ではない。
- 4B独立確認configは未作成。公式test予定数等を使う確認計画と予算は、開発実測と研究者承認なしに固定・実行しない。新しいColab実験は起動せず、GPU/他session/WSLにもアクセスしていない。

## 2026-12-06 データ分割・公式testアクセスゲート再監査

- `src/data.py`のprepare経路を確認。developmentではrevision固定のtrain/validationのみを読んでtrain/devを分け、test artifactを生成しない。exact normalized prompt重複は黙って除外せず、dedup監査を残してtest保存を拒否する。公式test prepareはCLI側でconfirmation plan/approval SHAを検証してからのみ実行可能で、task別予定件数と総数も取得・保存前に照合する。
- Windows CPU / Hub offline環境で`test_data_preparation.py`と`test_guards.py`: 30 passed / 5.25秒。Dataset呼出しは合成fixtureに置換され、公式データは取得・閲覧していない。GitHub mainと作業ツリーは開始時点で`4bad906399f9d5ef78cf6fcc052aaf01e0dbf1b6`一致。GPU/Colab/WSL/他sessionにはアクセスなし。

## 2026-12-06 Colab overlay lock静的整合性監査

- shallow cloneに欠けていたlock生成元として記録されたcommit `e3b88abacdaf0db57aa0e3a15d26fd7962f54a30`をGitHubからread-only fetchし、直接依存入力と現行lockの生成根拠を比較。lockは39 entries、全entryにSHA-256 pinあり、6 direct pinsは`requirements-colab.in`と一致。overlayにTorchは含まず、Python ABI pin `3.13`はruntime provenanceのPython `3.13.16`と一致。
- これはlockファイル内の静的整合性のみ。Colab install/import、現在のruntime/base Torch/CUDAとの一致、GPU/Qwen動作は検証していない。setup notebookはruntime mismatch時にinstall前停止し、現runtimeでlock再解決・commitを要求する設計を維持。

## 2026-12-06 本学習前profile selection / Colab同期回帰

- profile decisionのvalidatorを再監査。全候補×反復、共通初期controller、F1一致、2回の成功paired update、再現した速度利得がreference repeat spreadを超えること、reserved VRAM <=90%、数値レビュー・理由、測定profile hash/commitへのbindingを要求し、自動winner選択をしない。
- D: Windows CPU / CUDA不可視 / Hub offlineで`test_profiling.py`と`test_colab_sync.py`: 52 passed / 48.33秒。これはprofile計測/Notebook同期ゲートのfixture検査で、GPU speed/VRAMやColab install/runtimeは未検証。
- GitHub mainとworktreeは開始時点で`bba340593a8d24775914ec3bb053a66eb55b94c8`一致。Colab lock内訳の静的確認は39 hashed packages、6 direct pin一致、Torch重複なし、Python ABIと記録runtime一致。現runtimeでの再解決・install/importは未実施。

## 2026-12-06 F1 smokeの検査範囲確認

- 現行smoke sourceは固定短文promptでzero-delta一致、nonzero/bound、cached/uncached greedy token/raw logits、各経路の一回bindと複数forwardでの実効重みobject固定、有限/非ゼロcontroller勾配、基準weight/grad不変を検査する。task採点・optimizer更新なし。
- source inspectionであり、Qwen3-4B/CUDA/Colab受入れPASSではない。単一短文prompt smokeは実モデル課題性能や長文・全生成経路の証拠にはならない。

## 2026-12-06 checkpoint resume fixture再検証

- Windows D: CPU / Hub offlineで`test_resume.py`: 27 passed, 2 skipped / 35.17秒。両skipはWindowsの`terminate()`がPython SIGTERM handlerを通らないという明記済み理由。中断なし/再開後の人工モデル状態一致、optimizer・RNG・data-order/cursor・metrics prefix復元や破損checkpoint fallbackをfixtureで検査。実Qwen/CUDA/Colab Drive durabilityや強制VM終了後復旧を証明しない。
- source監査で、resumeは同一config/base/data/code hashと有効世代sidecar、checkpoint内容、metrics log prefixを照合し、新しいrunと別途承認scopeを要求するbest-effort continuation。exact resumeを保証しない。停止前Notebook監査は元runtime終了確認を復旧時に要求する。

## 2026-12-06 checkpoint watcher / approval ledger回帰監査

- D: Windows CPU / Hub offlineで`test_checkpoint_monitor.py` + `test_approval_budget.py`: 27 passed / 20.86秒。独立restore監査不一致・未終端・latest generation mismatchではstop-safe証拠を作らず、予算ledgerの順序・reservation・run provenance不整合は拒否するfixtureを再確認。
- watcherはCLI終了後に監査を行い、PASS後だけ`checkpoint_watch.json`を発行する。監査が失敗する場合はNotebook shutdown auditも停止を拒否しruntime保持する設計。Drive/Colab実耐久性やGPU jobは未検証。検査対象コードcommit `93650f783dece4d095ae294786965d005caf4f26`。

## 2026-12-06 有限精度診断fixture再検査

- D: Windows CPU / Hub offlineで`test_readiness.py`: 15 passed / 4.23秒。midpoint quadratureによる丸め後分布平均と理想期待摂動/rounded-mean pathの差、grid refinement、BF16/FP32条件、row-stratified coordinate samplingを人工fixtureで再確認。
- 実Qwen診断は各行列128座標の層化sampleと有限grid quadratureで、全24.9M座標の誤差上界ではない。F1は値を記録するがこのfixtureだけでBF16の因果交絡は解決しない。GPU/Qwen実測・統計レビューは残る。

## 2026-12-06 統計判定・解析provenance fixture再検査

- D: Windows CPU / Hub offlineで`test_core.py` + `test_provenance.py`: 53 passed / 25.96秒。H-F1の95% CIと二比較H-F2/H-F3の各97.5% CI、missing shard/不足seedのUNCERTAIN、BF16 H-F3 attribution保留、dev結果をhypothesis PASSにしないprovenance処理をfixtureで再確認。
- 合成/人工fixture上の実装検査で、Qwen性能・実データ上の被覆/検出力・研究結論ではない。Satterthwaite近似のcoverage/FWERは限定合成DGPでUNCERTAIN記録、統計レビューは未実施。

## 2026-12-10 Colab CLI L4確保・Drive認可待ち

- 4分間隔の読み取り監視で専用 `ic-swpl-qwen4b-l4-run-20261210` を確認。割当sessionはL4 Standard、endpoint `gpu-l4-s-ass1a1-1w905hb4x5cl4`。現時点のColab表示はBUSY (`automation(drivemount)`)、CU残高111.27、表示消費速度2.73 CU/時、割当1。
- `colab drivemount` はTTYでDrive認可要求を出したが、Google OAuth認可はまだ完了していない。重複していた認可待ちを整理し、現在はTTY付きプロセス1本のみ稼働。URL・認可token・個人メールは記録しない。
- モデル/データ取得、F1実機検査、profile計測、学習、評価はいずれも未開始。Drive認可後、同じ専用sessionでNotebookのF1 smokeとminimum profileを順に実施し、profile決定ゲート通過後にのみ10-update最小学習へ進む。総4時間上限、承認済みjob枠7,200秒と停止監査reserveを維持。
- Drive mountの認可は、画面上の要求scopeを研究者が確認・承認する必要がある。許可を得るまでは認可ボタン操作・実験起動を行わない。

## 2026-12-10 Colab CLI kernel接続・Drive不要の成果物回収

- 既存のDrive認可待ちを解除。Drive OAuthは実験に不要と判断し、Google Driveへの認可は行わず、他sessionにも触れていない。Colab CLIの`ls /content`と`download`は専用sessionだけに対して成功。
- CLI 0.8.1の初回`exec`がkernel接続で停止した。remote statusがIDLEでモデル/データ処理が始まっていないことを確認し、Google Colab CLIのprimary issue #285にあるcold WebSocket対策`REQUEST_TIMEOUT=60`を設定すると`colab exec`が成功。公式CLI READMEとissueをRUNBOOKへ記録。CLIのREADME.md downloadはNotebook形式へ変換され、SHA試験には不適だった。
- 専用L4上に39-byte binary probeを作成し、CLIでlocal D:へdownload。remote/local SHA-256が両方`45c1eff6e959919f870884a7de5b065a2a09b05661c2f8b4ef04cd20a46991a5`となることを確認。Qwen、dataset、研究checkpoint転送はまだ未検証。
- Google Drive依存のsetup/development notebookをruntime-local `/content/IC-SWPL/artifacts`保存へ切替。部分・失敗runのcheckpointも包含するmanifest/SHA-256付きatomic artifact bundle (`src.artifact_transfer`) と`notebooks/07_artifact_export.ipynb`を追加。CLI transfer後にZIP全体・全memberを検証し、安全に新規directoryへ展開する。
- `tests/test_artifact_transfer.py`: 5 passed, 1 skipped。`tests/test_colab_sync.py` + artifact transfer suite: 42 passed, 1 skipped。Notebook JSON 4件・`compileall`・`git diff --check` PASS。Colab artifact bundleの実出力/再読込は未試験。
- 実験scope開始`2026-12-10T10:07:45Z`、絶対期限`14:07:45Z`、承認job枠7,200秒、停止監査reserve900秒。2026-12-10 11:37Z時点では残り約2時間30分であり、job枠+監査後に準備・profiling decision commitへ使える余裕は約15分。期限を変更せず、各gateで実測余裕が足りない場合は後続stageを開始しない。
- Qwen/model/data取得、F1、profile、最小学習、local evaluationはいずれも未開始。専用L4はIDLE、表示残高109.91 CU、2.73 CU/時、割当1。
- 追加のCLI転送ゲート検証: synthetic 2-file bundle ZIP/manifestをlocalで生成し、専用L4へ`colab upload`、別local directoryへ同じbasenameで`colab download`。`src.artifact_transfer verify`が全file/hashをPASSし、安全な`extract`でcheckpoint相当binaryとstatusを復元。異なるbasenameはmanifest identity検証により拒否され、basenameを合わせた転送ではarchive/manifestのSHA一致を確認した。synthetic artifactだけで、実Qwen checkpointの転送証明ではない。

## 2026-12-11 Stage10 Qwen3-4B 実機開始・profile decision再固定

- Colab CLI専用session `ic-swpl-qwen3-4b-stage10-l4-20261211T025642Z`のみ使用。Notebook 01でL4 (23,659,151,360 bytes VRAM)、Python 3.13.18、PyTorch 2.14.1+cu130/CUDA 13.0、Transformers 4.52.4、BF16対応を記録。39 package lock audit PASS、offline suite 340 passed/1 warning。Colab runtimeのbottleneck 1.4.2に対するpandas警告が残る。
- CUDA kernel preflight PASS (`pass_compatible_cubin`, L4 sm_89上で互換sm_86 cubin)。Qwen3-4B固定revision F1 smoke PASS: zero摂動基準一致、入力依存変化、有限勾配、凍結基準重み、生成中同一実効重み、KV cache整合性の各ゲート通過。
- 最小profile 16候補×2 update=32/32成功、OOM/失敗なし。stage10結果は`results/qwen3-4b-stage10-minimum-profile-2026-12-11.json`。chunk=65536, recompute=false, default AdamW, SDPAは両paired updateでreference controller updateと完全一致 (max_abs=0, RMS=0)、再測定差も0。中央値5.4269秒/update、reference 9.0952秒、paired speedup 1.6675x/1.6845x、最大reserved VRAM 18,228,445,184/23,659,151,360 bytes (77.05%)。
- 旧optimization decisionは以前のprofile hash/証拠に固定されていたため、stage10の測定結果とvalidatorが拒否した。測定値を保持し、上記選択に対するdecisionとconfigをstage10 profileへ結合して再生成・検証した。選択規則はprofileのpaired gain基準を維持。task efficacyを示すものではない。
- stage10承認台帳はF1/profile/trainの3 job complete、各予約2700/1800/2700秒、実測113/557/136秒、合計7200秒請求、scope超過なし。10-update run `f3_minimum_qwen3_4b_bf16/train/swpl_corr_101`はstep10、checkpoint SHA256 `f86ca5aeba3de97da2f513352030a46df42d4f4424fb69b105e6f818a7a6ba1d`、CLI auditとwatcher audit一致、uncheckpointed log 0 bytes。推論artifact SHA256 `ed7ee3afd4c2925b1c86d8e89b80fcbafdf00147780b85bb831143b57cbbce0c`。
- stage10 local BF16 baseline評価jobは、Qwen読み込み後・最初の評価項目出力前に`generate_wall_timed`の`forward_calls=None`が`partial_flops`へ渡りTypeErrorで終了。`eval_items.jsonl`は0 bytes、task scoreは記録されていない。単一試行scope ledgerをfailedとして保持し、同scopeで再試行しない。
- 原因は`generate_wall_timed`が`generate_timed(detailed=False)`を既定のまま呼び、評価側が要求するforward回数を返さないこと。評価用呼出しを`detailed=True`に修正し、追加fixture `test_generate_wall_timed_requests_forward_counts_for_evaluation_flops`を含む関連3件PASS、`compileall`と`git diff --check` PASS。`src.run.py`がtraining code fingerprint対象のため、この修正後はstage10のprofileを新しい学習へ流用せず、F1・profile・学習を新commit/新scopeで再実行する。
- stage10 handoff ZIP SHA256 `f9b711f977480d39a473ecef7ecd23f175ead4f28580fc10faba8b7b662cef47`。handoff専用verifierで16 member PASSし、外部runtimeへ展開済み。モデルcacheは固定revisionの10/10ファイルがローカルに存在。GPUは他学習が稼働中のためlocal evalはCPU BF16経路を選択。

## 2026-12-11 Stage11 評価修正後のprofile再実施

- stage11は専用stage10 L4 sessionのみ使用し、commit `78a551899878c00f50cc4db3c39e134a1f8bec21`でF1 PASS。CUDA preflightは`pass_compatible_cubin`、BF16対応。stage10で保存・検証済みのGSM8K/ARC train/dev artifactを再利用し、追加ダウンロードや公式testアクセスなし。
- minimum profileは16候補×2 update、32/32成功、失敗/OOMなし。raw profileは`results/qwen3-4b-stage11-minimum-profile-2026-12-11.json`。`chunk=65536, recompute=false, default AdamW, SDPA`はreferenceとcontroller updateが両方完全一致し、repeat差も0。中央値5.5574秒/update、reference 8.9323秒、paired speedup 1.6197x/1.5948x（事前規則のreference spread閾値1.0202x超）、reserved VRAM 18,228,445,184 bytes/23,659,151,360 (77.05%)。
- stage11 external approval ledgerは現時点でF1/profileがcomplete、実測時間は別途ledgerに保持。profile decision/configはstage11 raw profileから作成し、別commitでpushしてから10-update再学習を行う。stage10の不適合baseline evalはtask scoreなしのfailed outcomeとして保存し、ローカル評価は修正後checkpointで新しいapproval scopeを使う。

## 2026-12-11 Stage14 Qwen3-4B minimum evaluation complete

- Dedicated Colab L4 F1 smoke, profile and 10-update controller training completed. The 16-variant profile passed 32/32; training reached step 10. Handoff archive, manifest, checkpoint CLI audit, watcher audit and independent Notebook shutdown audit were verified before local evaluation.
- Exact pinned Qwen3-4B checkpoint/data and commit `0f85f56ca8f611127f301bf48bd9d01d31bd6702` were evaluated locally on Windows CPU BF16, offline, seed 101, dev only. Four arms completed: frozen (64 requests, 617 s), correlated stochastic (128, 1,547 s), independentized correlated controller (128, 1,546 s), and expected-weight (64, 733 s). Each covered the same 64 examples (32 GSM8K + 32 ARC-Challenge); no length failures. All four macro and per-task accuracies were 0/64 (0%). This is descriptive minimum-run output, not evidence that the methods are equivalent or ineffective.
- The first local scope's third arm was interrupted after 108 of 128 rows; the partial output and failed ledger are preserved outside Git and excluded. A fresh four-job ledger scope reran all four arms to terminal completion. Ledger audit passed: 10,800 seconds charged as four 2,700-second reservations, 4,443 seconds measured process time, no command/work/scope overrun. Successful raw run folders and summaries are committed under `results/qwen3-4b-stage14-minimum-dev-2026-12-11/eval/`.
- `src.run analyze` first exposed a deterministic-vs-stochastic draw-axis mismatch. The analyzer now repeats each deterministic baseline outcome across the target's draw indices for pairing; it does not create extra baseline observations. It permits a later analysis-only revision only when all evaluation arms share one source commit/tree and records both hashes. Regression coverage was added. Full Qwen test suite: 340 passed, 4 skipped. Final analysis JSON and the four-job approval-ledger audit are stored with the raw outputs.
- No official test data was read. The initial one-seed/32-example scores are invalid for efficacy because ARC parsing and GSM8K generation length were inadequate; H-F1–H-F3 remain untested/UNCERTAIN. The 4B CPU timing remains valid as a workload-cost observation for the previous output cap only, not a GPU or larger-scale efficacy result.

## 2026-12-11 Stage15 corrected-source F1 and minimum profile

- New dedicated session `ic-swpl-qwen3-4b-stage15-l4-20261211T092418Z` was allocated through the approved Colab CLI monitor after one transient precondition refusal. No unrelated session was listed, queried, attached, or stopped. New four-hour scope started before the first allocation attempt; reserved GPU job sequence is F1 2700 s, profile 1800 s, training 2700 s, with 4200 s setup, 900 s shutdown audit and bounded 1800 s allocation monitoring.
- Colab L4 inspection: 23,659,151,360 VRAM bytes, compute capability 8.9, Python 3.13.18, PyTorch 2.14.1+cu130/CUDA 13.0, Transformers 4.52.4, BF16 available. Lock SHA `9cca1a15a6fd019c0ec5f356cf519d2f4549aab12e32810fabe9ba48bd8aa7f7`; offline suite 344 passed, one pandas/bottleneck warning. CUDA preflight `pass_compatible_cubin`.
- F1 passed for the pinned frozen Qwen3-4B revision and corrected-source commit `eea6f63e64be8fa711785f36b451a28b0c1717c7`. The F1 run was terminal exit 0 and the following profile provenance gate passed.
- Minimum profile completed 32/32 measurements with no candidate failures. Selected 65536 / no recompute / default AdamW / SDPA: median 5.3316 sec/update, paired speedups 1.6405x and 1.6229x against 8.6992 sec reference, above 0.3606% repeat spread; exact controller update equality in both pairs; max reserved VRAM 18,228,445,184 bytes (77.05%). The near-equal fused candidate had max_abs update delta 5.96e-8 and was not chosen. Hash-bound raw profile is `results/qwen3-4b-stage15-minimum-profile-2026-12-11.json`.
- These profile measurements establish a compute setting, not hypothesis efficacy. Profile decision/config are being committed before the approved minimum training step; corrected local evaluation and its measured CPU/runtime budget remain outstanding.

## 2026-12-11 Colab CLI T4 / Qwen3-4B実機検査・通常形状profile (R6)

- ADC認証のColab CLI 0.8.1でCU残量を確認し、専用L4 requestはGoogleからprecondition失敗で拒否。専用T4 requestはREADY。利用前の割当0からR6 1割当となり、別ランタイムへ接続・停止・一覧照会していない。プロファイル終了後の残量79.68 CU、使用量表示1.32 CU/時。
- Colab実機: Tesla T4、VRAM 15,637,086,208 bytes、CC 7.5、Python 3.13.18、PyTorch 2.14.1+cu130、CUDA 13.0、Transformers 4.52.4、CPU RAM 13.6 GB。BF16はPyTorchのemulation込み判定がtrueだがnative BF16はfalse。承認された作業コピーでBF16 emulationを明示選択し、FP32と混同しない別条件として記録。
- Qwen3-4Bの固定revision `1cfa9a7208912126459214e8b04321603b3df60c` を実機上に取得。8,044,982,000-byteの3 safetensors shard全てについてindex key一致とSHA-256、tokenizer local-only読み込みを確認。軽量manifestを保存。大容量重み本体はGit外。
- CUDA kernel preflight PASS。F1 smoke exit 0、127.31秒。zero exact、KV-cache greedy一致、入力依存、生成中同一実効重み、有限勾配、基準重み凍結を全て確認。研究タスクの性能採点はしていない。
- T4通常形状profile watcher exit 0、3,020.91秒、status `complete_with_failures`。再計算あり12 candidate全て2反復更新完了。再計算なし4候補はwarmup OOMでrepeatをskip。選択: chunk131072、recompute=true、default AdamW、SDPA。16 micro-forward/updateで78.5958・78.6105秒、peak reserved VRAM 9,653,190,656 bytes (61.73%)。参照比speedup 1.0140x/1.0113x、基準反復幅0.247%を超過。反復update差0、参照との差max_abs 1.1921e-7。これは計算設定だけの測定で、効用の証拠ではない。
- 生profile、OOM記録、F1、モデルmanifest、環境、data manifest/dedup、preflight、watcher log/record、budget ledgerを`results/normal_t4_emulated_r6/`に保存。T4専用config/decisionを追加し、`validate_profile_decision`で検証。実装更新後の関連CPUテスト3件PASS。Colabセットアップ時の全suiteは350 PASS / Notebook cell ID 1 FAIL、cell IDを直し関連試験を再実行済み。修正後の全suite再実行は未実施。
- 現在の段階: Qwen 4Bの実機F1と性能限界profileまで完了。10-update minimum training、通常開発学習、ローカル開発評価、独立確認は未実施。R6専用ランタイムは監査前停止を避けて保持中。次は4B minimum条件でprofile/学習し、チェックポイント・CLI監査・独立restore監査を確認後、成果をローカルへ転送して評価。
