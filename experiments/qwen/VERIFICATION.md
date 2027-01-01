# Phase F 準備検査記録

## Pinned Qwen3-4B snapshot integrity and offline metadata inspection (2026-12-08 JST)

- Downloaded revision `1cfa9a7208912126459214e8b04321603b3df60c` to the external D: Hub cache. The CLI exited 1 after Windows denied symlink creation for `model.safetensors.index.json`; all payload files had completed. Copied only the index from its completed cache blob and verified the copied hash.
- Rehashed all 10 snapshot files against `results/local_qwen3_4b_snapshot_2026-12-07.json`: PASS. Offline `AutoConfig`/`AutoTokenizer` load and safetensors header inspection also passed. Config reports Qwen3, 36 layers, hidden 2560, vocabulary 151936; all three shards' headers expose 398 tensors. This inspected only tensor metadata, not tensor payload materialization.
- No model weights were loaded, no inference/scoring/training or dataset access occurred, and no GPU/Colab/session was accessed. Therefore load fit, peak RAM and local throughput remain unknown. Snapshot is outside Git; the small provenance/hash manifest is tracked.

## Update-boundary continuation recheck on Windows CPU (2026-12-07)

- Ran `tests/test_resume.py::test_interrupted_resume_matches_uninterrupted` on both default and fused AdamW backends, plus controller sampled/mean-weight restore and independent-process checkpoint restore: 4 passed in 6.74 s under the hash-locked Windows CPython 3.12.12 / Torch 2.6.0+cpu environment.
- The synthetic continuous-vs-split trajectory fixture verifies model/optimizer state, Python/NumPy/Torch RNG, data order/cursor and metrics prefix on CPU. It is not Qwen, CUDA, Colab Drive durability, forced VM-loss recovery, or proof of exact production mid-training resume. Production remains documented as best-effort update-boundary continuation.
- No model/data were downloaded or loaded; no GPU, training, evaluation, Colab runtime or session was accessed.

## Task effect offset sensitivity calibration (2026-12-12 JST)

- Added three CPU synthetic calibration records for opposite task-specific effect offsets of ±4, ±8 and ±16 percentage points. Each used 20 seeds, 1,319/1,172 examples, 16 draws, 250 simulation replicates, 100 bootstrap replicates, 97.5% intervals and two independently generated null comparisons.
- Null coverage was 96.4–97.2%; familywise any-null-exclusion point estimates were 6.8–7.2%, with Wilson 95% Monte Carlo intervals spanning approximately 4.3–11.1%. At a true 5-point average effect, current protocol PASS rates were 52.0–54.4%; at 7.5 points, 250/250 in these limited scenarios. These are synthetic sensitivity outcomes, not model evidence or power guarantees.
- Missing shards were not simulated because production analysis rejects incomplete shards and reports UNCERTAIN. The three raw artifacts share identical executable source SHA-256 values. Later raw runs have `git_worktree_dirty_at_launch=true` because earlier outputs were already present; this provenance limitation is retained.
- Aggregate: `results/task_effect_offset_sensitivity_summary.json`; raw files and complete invocation/environment records are referenced there. No Qwen/model/data/test split, GPU, Colab or other session was used.

## Shared comparison-arm dependence calibration (2026-12-06 JST)

- Added an optional `shared_target` family DGP to `src.calibrate`: two null contrasts reuse the exact same proposal outcome arrays and have independently sampled baseline arms. The default independent-family path is unchanged; the shared-target sensitivity currently requires exactly two comparisons.
- Ran the same confirmation-shape synthetic DGP twice on Windows CPU: 20 seeds, task examples 1,319/1,172, 16 draws, opposite task effect offsets ±8 points, 500 simulations × 100 bootstrap replicates, 97.5% interval, simulation seed 20261213. Independent-family FWER was 34/500=6.8% (Wilson Monte Carlo 95% interval 4.9–9.4%); its null CI coverage was 482/500=96.4% (94.4–97.7%). Shared-proposal-arm FWER was 16/500=3.2% (2.0–5.1%); null CI coverage was 483/500=96.6% (94.6–97.9%).
- The two conditions reuse the same RNG seed but consume random draws differently, so their 2.0-point FWER difference is not a paired estimate or evidence that shared-arm dependence reduces true error. Both Monte Carlo intervals include the nominal 5%; this remains an UNCERTAIN synthetic implementation sensitivity, not a validity guarantee or Qwen evidence. The data-generating process is an abstraction, not a fit to Qwen residual dependence. Bonferroni’s upper-bound argument itself does not assume comparison independence.
- Both raw JSON files record dirty-at-launch=true (working code was uncommitted), commit `eb84342f58d132789d8b8fbd89d76e31498366f`, identical `analysis.py` SHA `6ccbc4a5bff3f04563739048b1274eb431f52c1c2b080f9970ee441f66615f74`, identical `calibrate.py` SHA `f1fff34580c43468ece5bf26ab17f43460860c22bd0afe609beee245e1889ed8`, Python 3.11.9 / NumPy 2.3.5 / Windows CPU, and wall time 229.91s / 349.65s. Raw files: `results/shared_target_family_independent.json`, `results/shared_target_family_shared_target.json`.
- Focused regression tests: 5 passed, 45 deselected; `compileall` passed. No Qwen, benchmark data, official test split, GPU, Colab, or training/evaluation was used.
- The initial Windows full-suite attempts used the default temp directory on D: and appeared stalled in temporary-Git tests; the WSL run on `/mnt/d` also blocked on DrvFS I/O, and WSL `/home` and `/tmp` were read-only, so that alternate checkout attempt was abandoned. With `TEMP` and `TMP` set to `C:\Users\user\AppData\Local\Temp`, the full Windows CPU suite completed twice: 284 passed / 3 skipped in 58.16 seconds and 284 passed / 3 skipped in 40.90 seconds (`-rs`). The three skips were confirmed as one POSIX process-group signal test and two SIGTERM-handler tests unsupported by Windows `terminate()`. `test_checkpoint_monitor.py` also passed 8/8 in 32.75 seconds and the independent-process checkpoint restore passed 1/1 in 35.68 seconds. `compileall` and `git diff --check` passed. These checks use CPU/fixtures only and are not Qwen evidence.

## Confirmation decision seed floor and historical budget audit (2026-12-06 JST)

- Audit found the confirmation CLI passed `len(configured_seeds)` as the decision minimum, so any plan with at least two seeds could return PASS/FAIL. Added `minimum_decision_seeds` to the confirmation template (candidate value 20), validate it during config read, pass it into analysis, and emit a reason when the observed complete seed count is below the prespecified floor. The value is part of config/plan hashes. It remains a candidate, not a power-validated minimum.
- CPU fixture checks cover config rejection, plan guard, insufficient-seed UNCERTAIN, BF16 attribution limitation, and PASS/FAIL decision boundaries: 7 focused tests passed. Full Windows CPU/Hub-offline suite: 282 passed, 3 skipped in 167.41 s; `compileall` passed. No model, benchmark, test split, Colab or GPU was used.
- Re-audited the refused historical 21,600-second scope. Correct arithmetic is 9,000 seconds for the F1/two profiles/minimum training Colab jobs and 10,800 seconds for four separate local evaluation reservations, or 19,800 seconds if all jobs are serialized; the earlier 18,900-second figure was an addition error. Local evaluation is outside Colab runtime/CU and requires a separate local resource/time scope. The 21,600-second Colab window separately reserves 900 seconds for shutdown and leaves 11,700 seconds for setup/download/overrun, none of which is measured. If the six-hour limit is instead interpreted as one end-to-end serial wall-clock cap, only 900 seconds remain after all job reservations and shutdown, which does not establish setup/download fit. Allocation was refused and this scope is not reusable. Static JSON, RUNBOOK and readiness audit state the separated budgets and uncertainty.
- Verification source started from GitHub main `de35241c0c3ac8091791030090d321ad44f2bd67`. The implementation and audit corrections were committed and pushed as `3b075ce1a9086f4b03f0caa46bfdcf4480689297`; subsequent changes to status wording are documentation-only.

## Update-boundary continuation fixture recheck (2026-12-06 JST)

- On the current implementation, `CUDA_VISIBLE_DEVICES=` WSL CPU run of `tests/test_resume.py`: 29 passed / 22.07 s. It includes continuous 19-update training compared with 7 updates + state restore + 12 updates for synthetic linear-model fixtures, plus checkpoint checksum, provenance, log-prefix recovery, RNG/order/cursor, optimizer-state and inference-weight restore checks.
- This evidence is limited to CPU artificial models and checkpoint file semantics. It does not show Qwen3, CUDA, Colab Drive durability, or exact production mid-training resume; production continues to be described as best-effort update-boundary continuation.

## Qwen3-4B workload plan regeneration check (2026-12-06 JST)

- Re-ran `src.planning.workload` for `f3.minimum.4b.json` and `f3.4b.json`, then compared both complete JSON results and each config SHA-256 against `plans/qwen3-4b-static-plan.json`; both matched exactly. Minimum: 10 optimizer updates, 40 train micro-forwards, 384 dev scoring requests, and 2,700 seconds reserved for its single training job plus 10,800 seconds for four local evaluation processes. Normal development: 1,500 optimizer updates, 24,000 train micro-forwards, 15,360 dev scoring requests, up to 491,520 generation forward calls, 40,500 seconds reserved across 15 training jobs plus 64,800 seconds across 24 local evaluation processes.
- Both plans correctly retain wall time and USD as `null` because no target-GPU timing/rate exists. Planner ran on CPU, with no model/data access, GPU, Colab request, scoring or experiment. Deadline totals are conservative configured reservations, not measured runtime, provider hard stops, one combined GPU/local cost, speed, peak-VRAM or fit measurements.

## CUDA architecture preflight initial implementation (2026-12-06 JST; superseded below)

- Colab lock records Torch `2.14.1+cu130`. PyTorch v2.14.1 source lists CUDA 13.0 x86_64 targets `{sm_75, sm_80, sm_86, sm_90, sm_100, sm_120}`. The pinned wheel line statically includes G4/CC 12.0 code; this does not prove Colab installs that exact build or Qwen kernel integration.
- The initial implementation required the detected architecture in `torch.cuda.get_arch_list()` and executed a deterministic 2×2 FP32 matmul. A later authorization audit found that setup/validation notebooks reached this kernel without a fresh GPU budget gate; the behavior and notebook paths were corrected in the section below.
- Targeted Windows CPU fixture suite: `python -m pytest tests/test_preflight_environment.py tests/test_guards.py tests/test_profiling.py tests/test_colab_sync.py tests/test_timing_audit.py -q` → 86 passed (61.63 s). The CUDA probe was mocked; it was not run on a GPU. No Colab session, model or dataset was started or fetched.

## CUDA smoke authorization correction (2026-12-06 JST)

- Default `src.preflight --backend cuda` now checks device and compiled architecture metadata only and reports `cuda_kernel_smoke: not_run`. Kernel execution requires the explicit `--cuda-kernel-smoke` flag.
- Notebooks 01_setup and 02_validation no longer request CUDA or run a CUDA kernel. Notebook 03 runs the tiny smoke only in F1 after a fresh GPU approval check, caps it by the remaining approved setup time, writes its output and runtime report to Drive, and stops F1 on failure or timeout. Training and profile commands remain routed through `src.checkpoint_watch`.
- Targeted CPU/fixture tests for the preflight and Notebook paths passed: 40 passed. The full WSL CPU/fixture suite then passed: 279 passed in 32.32 s. An outdated watcher regression assertion was narrowed to permit only the separately approved, time-bounded F1 preflight command; training/profile commands remain watcher-only.
- No CUDA operation, Colab session, model or dataset was started or fetched during this correction.

## Current Colab CLI authentication and 4B workload audit (2026-12-06 JST)

- Read-only `colab --auth=adc whoami` in the configured WSL venv succeeded. ADC was valid at observation time and included `cloud-platform` and `colaboratory` scopes. The email and client audience are intentionally not stored. This confirms CLI authentication only; no Colab runtime/session or GPU allocation was inspected or requested.
- Re-ran the offline planner against current Qwen3-4B configs with CUDA hidden. Minimum: 10 optimizer updates, 40 train micro-forwards, 384 evaluation requests, upper bound 12,288 generation forwards. Normal F3: 15 train runs, 1,500 optimizer updates, 24,000 micro-forwards, 15,360 evaluation requests, upper bound 491,520 generation forwards. Time and USD remain null without measured throughput and a provider rate.
- The current approval ledger sequence and `src.matrix` deliberately allow only one seed-101 `swpl_corr` 10-update training run after F1 and both profiles. Normal F3 training is blocked until a reviewed job sequence/deadline and a new explicit compute budget are implemented and approved; this distinction is documented in RUNBOOK. No model, data, GPU or runtime was accessed.

## Cooperative deadline budget accounting (2026-12-06 JST)

- Extended the offline workload planner with separate upper-bound reservations for training jobs and evaluation processes using each config's `max_job_seconds`. The report labels these as cooperative deadline reservations, not measured runtime, provider hard stops, or one combined GPU/local cost.
- Regenerated the Qwen3-4B plan from code commit `54b12ddb2e186944698526ea7aac5d45b4431f89`. Minimum: 2,700 training-job seconds and 10,800 local evaluation-process seconds. Normal F3: 40,500 training-job seconds and 64,800 local evaluation-process seconds. Time and USD estimates remain null.
- WSL CPU/fixture full suite: 279 passed in 28.97 s with `CUDA_VISIBLE_DEVICES=`. Focused planner/config/sharding suite: 22 passed. No model, data, CUDA kernel, Colab runtime, or experiment was accessed.

## 現行snapshot（2026-12-06、文書同期前の基準HEAD `d8dad7cec96559434d340f78614f5cfaa40309d9`）

`CUDA_VISIBLE_DEVICES=`を設定したWSL CPU/fixture suite: 255 passed / 28.76秒。`compileall` PASS。これは人工fixture中心のオフライン結果であり、Colab、Qwen重み、実験dataset、CUDA/GPU実機を検査していない。下記の古い件数・認証記録は各時点の履歴として保持する。

## 2026-12-06 推論時重み固定のsource audit

- `src.run.evaluate`は各evaluation drawで`Harness.effective(prompt, rng)`を一度呼び、answer/reference/labelsを渡さない。続く`h.bind(eff)` contextは自己回帰`generate_wall_timed`全体と、任意の生成後NLL forwardまでを覆う。`score_answer(answer)`はcontext終了後に実行され、重み生成へ結果を戻さない。
- `Harness.effective`はcontrollerをprompt condition・固定base weight・事前定義arm/mode・seed RNGだけで呼び出す。`BoundLinear`はcontext内のeffective tensorをQwen対象層の各forwardで使う。runtime trace validatorはbind count=1、複数forward、同一tensor objectを検査する。
- 既存`test_generation_keeps_one_effective_weight_across_all_forwards`と`test_generation_weight_trace_requires_one_bind_and_same_tensor_for_multiple_forwards`は人工autoregressive model上のfixture契約である。これはこのturnで再実行しておらず、またQwen3の実モデル/CUDA/KV cache統合を証明しない。実機F1の受け入れゲートは引き続き未達。

## 2026-12-06 確認testアクセスsource audit

- `src.run.main`はdata/eval/analyzeなどのdispatch前に`guard`を実行する。test splitまたはconfirm configでは、current config・data pathのtrain/dev provenanceから再計算したplanの完全一致、plan SHA、timestamp付きresearcher approval sidecarを必須にする。`plan_payload`はtrain/dev manifestだけを読み、test rowsを開かない。
- `src.matrix`もconfirmのtrain/eval command出力前に同じapproval sidecar引数を要求する。`src.data.prepare(..., "test")`はCLI guard通過後に初めて公式test splitをloadし、固定総数・task別件数・train/dev完全一致重複監査を満たすまで`test.jsonl`を書かない。
- 既存`test_test_data_cli_requires_confirmation_plan_before_prepare`等のfixtureは拒否順序を検査するが、今回は未実行。これはCLIの操作ガードのsource auditであり、Python APIを直接呼ぶ人へのセキュリティ境界ではない。公式test未アクセスを実機証拠として扱わない。

## 2026-12-06 training checkpoint fallback source audit

- `save_training_state`は固有世代payloadを書いてchecksumを付け、最後に`.latest` pointerを置換する。通常は最新2 checksum-sidecar世代と今回/直前pointer候補を保持し、checksum未公開のorphanをfallback slotとして数えない。
- `load_training_state`はpointerだけに依存せず、step/timestamp降順の各世代をchecksum、schema、config/base/data/code provenance、controller/optimizer形状、progress、RNG topology/state、metrics prefix hash・step列で検証する。候補探索中はcheckpoint tensor stateをcontroller/optimizerへ反映せず、全validationを通過した一世代だけを適用する。不適合・破損の最新世代は次の保持済み世代へfallbackする。
- 終了監査はterminal runのみ受け付け、現checkoutのGit commit/source-tree、data/config/base hash、最新のrestorable checkpoint、metrics prefixを照合する。complete runでは推論artifact manifest/checksumも検証する。
- 既存`tests/test_resume.py`にはchecksum-validでもunreadable/controller/optimizer/RNG/provenance不正なlatest、ログprefix改変、latest pointer欠落/破損/stale、書込中断、別プロセスCPU復元のfixtureがある。ここでは再実行していない。既報の255件PASSはCPU/fixture証拠であり、Google Drive FUSEの遠隔耐久性やQwen/CUDA復元の証拠ではない。Colab runtimeを使ったreadback・再接続・復元検査は別途必要で、exact mid-training resumeは保証しない。

## 停止前checkpoint監査（2026-12-05 JST）

- `audit_training_checkpoint`は終端状態のみを受け付け、Git/config/code/data provenance、最新checksum-valid世代、pickle payload内のcontroller/optimizer/RNG/data cursor、checkpointが記録したmetrics log prefixのoffset/SHAを検査する。complete runでは最終controllerまたはSFT model manifestとファイルchecksumも検査する。
- trainerは初回optimizer update前にstep-0 snapshotを保存する設計へ変更し、初回update中断時にも復旧開始点を残す。初回snapshot I/Oをsetup timingとresource metricsへ計上する。
- CPU synthetic fixtureでfailed runの未checkpoint log tailを報告、complete artifactを検証、`running` status拒否、log tampering拒否、破損した最新世代から有効な前世代へのfallbackを確認。
- `notebooks/03_development.ipynb`にColab runtime shutdown前の監査セルを追加。WSL CPU/fixture suite 158 passed、`compileall`、Notebook JSON parse、`git diff --check` PASS。これはCPU/filesystem fixtureであり、Google Drive remote durabilityやQwen/CUDA復元の証明ではない。
- 破損最新世代に加え、`.latest` pointerが不正UTF-8の場合も前世代を選べることをfixtureで検査。更新後もWSL CPU/fixture suite 158 passed、`compileall`、`git diff --check` PASS。
- Checkpoint stepとmetrics JSONLの行数・連続`step`を照合し、正しくhashされたがstep不一致のログを拒否する合成fixtureを追加。全WSL CPU/fixture suite 158 passed、`compileall`、`git diff --check` PASS。
- Step-0の監査済みcheckpointを`load_training_state`でCPU人工モデルへ復元し、step・controller weightの一致を検査。全suite 158 passed。
- 停止前checkpoint監査でPython/NumPy/CPU RNG状態の復元可能性、CUDA RNG topology、optimizer state形状、data orderの完全なpermutationを検査。不正Python RNGをchecksum付きで作ったfixtureを拒否。全WSL CPU/fixture suite 158 passed。
- CUDA RNG stateをdeviceごとのlocal `torch.Generator`へ設定して復元可能性も検査する。全WSL CPU/fixture suite 158 passed。CUDA checkpoint stateを使う実GPU実証は未実施。
- 停止前Notebookセルがminimum/F3双方の全training run directoryを監査し、欠落run metadataとarm/seed不一致を拒否するよう修正。関連Colab sync/resume suite 24 passed。実Drive上での実行は未実施。
- Notebookセルを複数runのsynthetic rootsで直接実行し、各runを監査することとorphan directory拒否を検査。全WSL CPU/fixture suite 159 passed、`compileall`、Notebook JSON parse、`git diff --check` PASS。Drive/Qwen/CUDA実行は未実施。

## checkpoint書込時SHAによる再読込I/O削減（2026-12-04 JST）

- 各updateでatomic `torch.save`後に同一checkpoint全体を`file_sha`で再読込していた経路を、append-only serializer writesと同時にSHA-256計算する方式へ変更。非連続writeは誤hashを作らず例外で停止する。resource metricsに書込bytesと同量のhash再読込回避bytesを別々に保存する。
- Windows CPU人工checkpointでstreaming SHAと保存後file SHAが一致し、write例外を注入してもtmpを除去し既存snapshot bytesを維持。Windows/Python 3.11 CPUで関連33 tests PASS、全suite 86 passed、`compileall`と`git diff --check`もPASS。
- この変更はcheckpoint payload全量をdiskから再読込する一回のI/Oを削る。Driveのwrite/rename/fsync耐久性・実測時間や、Qwen規模checkpointでのCUDA/Drive動作は未検証。serializerが非逐次writeを行うbackendでは明示的に停止する。

## BF16監査座標の行列内サンプリング偏り修正（2026-12-04 JST）

- 旧`arange(n) * numel // n`は、Qwen対象行列1024×3072を128点取るとindex strideが24,576=8 rows分ちょうどとなり、全座標が列0に偏る欠陥があった。これは列方向のweight scaleを監査せず、代表サンプルと見なせない。
- 新方式はmatrix rowsを層化し、列をwidthと互いに素なgolden-ratio近傍strideで巡回する決定的サンプル。監査JSONにflat indexと(row,col)を保存。
- `tests/test_readiness.py`: 12 passed。Qwen形状では128 distinct rows/columns、128 unique coordinatesを確認。小型4×7では全28座標を一度ずつ列挙。controller監査結果のindex/座標対応も確認。
- これは決定的な層化診断サンプルで、無作為代表サンプルやモデル全体の誤差上限ではない。最終的なBF16実機所見ではsampled base-weight magnitude分布を併記する。

## BF16丸めquadrature resolution感度（2026-12-04 JST）

- Windows CPU / Python 3.11.9 / PyTorchで、seed `20261204`の16座標BF16 base（`Normal(0,.05)`を丸め）、10 logits由来の不均等9 knot、cap=.0125を固定し、midpoint grid 1,024 / 8,192 / 65,536を比較。人工条件のみでモデル・データ・GPU不使用。
- 1,024→65,536の選択座標期待値誤差RMSは約`4.06e-7`、8,192→65,536は約`9.00e-8`。coordinate changed probabilityの対reference最大誤差はそれぞれ`7.32e-4`、`7.63e-5`。単一のsynthetic seed/分布の結果なので一般保証ではない。
- `tests/test_readiness.py`に不均等knotsでgridを上げると期待値および変化確率推定誤差が減る回帰テストを追加。低解像度での期待値差は小さいが、変化確率はgrid幅で量子化される点を実機診断で考慮する。

## BF16の座標別丸め交絡・scale感度（2026-12-04 JST）

- `rounding_audit`がaggregate RMS/probabilityだけでなく、選択座標ごとのbase weight・摂動後変化確率・理想期待値との差・mean-pathとの差も保存するよう拡張した。実機診断で重みscale/ULPに沿った丸め交絡を識別できる。
- synthetic診断: BF16 base `[0.5, 1, 2, 4, -0.5, -1, -2, -4]`、各座標の分位点 `[0, 0.000875, ..., 0.007]`、cap=0.01、midpoint grid=65,536。`tests/test_readiness.py`: 10 passed。changed probabilityは座標ごとに `[0.7210, 0.4420, 0, 0, 0.8605, 0.7210, 0.4420, 0]`。base=2/4は摂動が半ULP未満でこの分布の抽出重みが一度も変わらず、ideal expectationとの差は−0.0035。base=1では丸め後平均とmean-pathの差が+0.003453。全realized deltaはcap内。正負対称の丸め方向には小さい浮動小数誤差が残る。
- これはscale感度を示す人工座標診断で、Qwenの実重み分布・生成器出力・H-F3効果を示さない。実機ではbase値とcontroller knotsを複数行列座標で抽出し、BF16とFP32、sampled expectationとrounded mean pathの対照を同じ分位点で評価する。GPU処理と研究評価は未実施。

## Batched prompt condition cache CPU検査（2026-12-04 JST）

- promptごとのsingle embedding lookupを最大8 prompt単位のpadding+length mask付きbatch lookupへ変更。平均はembeddingをFP32化した後に計算し、順序とprompt-only条件ベクトルを保つ。
- Windows 10 CPU / Python 3.11.9 / PyTorch環境で `python -m pytest -q tests`: 82 passed。FP32とBF16 embedding、長さの異なるprompt、token ID 0の有効なprompt token、端数batchを含む既定batch経路でsingle例実装と完全一致。3 prompt/batch size 2でlookup回数3から2となることを検証。
- `compileall`と`git diff --check`もPASS。Colab/CUDA kernelでの値・速度・VRAMは未確認。GPU実測改善を主張しない。

## 副次比較ファミリーの探索的合成校正（2026-12-05 JST）

> 2026-12-05再監査: 初期CLI field `familywise_null_exclusion_rate`は「全比較が同時にnullを除外」の割合で、FWERではなかった。旧数値は履歴として残すがFWERの根拠に使わない。修正版の実装・校正は下記「task効果異質性とFWER集計の再検査」を参照。

- `src.calibrate` に比較ファミリーサイズを指定できるようにし、複数のnull比較が同時に0を除外する割合とWilson Monte Carlo区間を記録する指標を追加。対応テストを含む `tests/test_core.py`: 24 passed。
- Windows 10 / Python 3.11.9 / NumPy 2.4.6 CPUで、seed=10、task例数120/100、8 draws、80 simulation反復、各区間100 bootstrap反復、異質効果DGP、独立null比較ファミリー2件を実行。elapsed 2.55秒。全条件とsource SHA-256は [`results/secondary_family_synthetic_calibration.json`](results/secondary_family_synthetic_calibration.json)。
- 真の効果0では、95%個別区間の被覆78/80、単一区間のnull排除2/80、二比較同時排除0/80（95% Wilson上限4.58%）。97.5%区間は被覆80/80、単一区間と同時排除はいずれも0/80（同上限4.58%）。真の効果5%では現行PASS率37/80（95% CI条件）、41/80（97.5%条件）。反復数が小さく信頼区間が広いため参考値に限る。
- これは独立比較・縮小例数の合成DGPである。実際のH-F2/H-F3の依存性・候補test例数・Qwen由来の効果分散を校正せず、FWER保証、確認試験の検出力、統計的妥当性を証明しない。20 seed・実候補例数・多数反復での校正と統計レビューは確認計画固定前に残る。
- 以前試みた候補例数×200 bootstrapの実行はCPU競合により中断し、数値として採用していない。モデル、ベンチマーク実データ、GPU、学習、評価は未使用。

## task効果異質性とFWER集計の再検査（2026-12-05 JST）

- `src.calibrate`のtask効果offsetを追加し、2固定課題に+8/-8ポイントの反対向き効果差を与える合成DGPを実装。平均効果0/.05/.075、対応確認候補の例数1,319/1,172、20 seeds、16 draws。効果異質性（shared seed/example probability shifts）も有効。
- 監査で旧family集計が「全比較同時棄却」であり、FWERの「一つ以上の棄却」ではないと判明。修正後は全nullシナリオでfamily内の2比較の両側CIのいずれかが0を除外する率をFWERとして保存し、同時全棄却を別fieldへ分離。修正前のDGP生結果は`results/task_effect_heterogeneity_joint_exclusion_preliminary.json`へ退避し、修正版の生JSONを`results/task_effect_heterogeneity_confirmation_shape.json`へ保存した。
- 修正版実行: 300 simulation × 300 interval-bootstrap反復、seed 20261205、base MC mode、elapsed 419.54秒。null平均効果で95% CI被覆283/300=94.3%（Wilson .911–.964）、97.5% CI被覆289/300=96.3%（.936–.979）。2つの97.5%両側null CIのFWER 17/300=5.7%（Wilson .036–.089）。点推定は名目5%と整合するがMonte Carlo不確かさが広く、FWER妥当性はUNCERTAIN。
- 平均効果5%の現行PASS率は95% CIで53.3%、97.5%で48.7%、7.5%は双方100%。このDGPのみの限定校正で、任意のtask効果異質性・実Qwen性能を保証しない。CPU人工計算のみで、モデル、ベンチマークデータ、GPUは使用していない。
- Deterministic regression fixture verifies that a family with one rejected and one retained null counts as one FWER error but zero joint rejections. Full WSL CPU/fixture suite: 161 passed; `compileall` and `git diff --check` passed. Calibration JSON `calibrate.py` source SHA was cross-checked against the exact run file.

## FWER校正のMonte Carlo反復数拡大（2026-12-06 JST）

- 直前と同じ候補形状のnull条件（task N=1319/1172、20 seeds、16 draws、task効果offset +8/-8ポイント、shared seed/example heterogeneity、97.5%両側CIの2比較family）で、simulationを1,000回、各回のinterval bootstrapを500回に拡大。seed 20261206、base MC mode。WSL2 CPUのみ、所要507.55秒。コマンド・環境・commit・source SHAは [`results/task_heterogeneity_fwer_1000.json`](results/task_heterogeneity_fwer_1000.json) に保存。
- 主CI coverageは970/1000=97.0%（Monte Carlo Wilson 95%区間 .957–.979）。2比較familyのFWERは54/1000=5.4%（Wilson .042–.070）、MC標準誤差約0.71ポイント。前回300回の5.7%（区間 .036–.089）より区間は狭まったが、名目5%をまたぐため校正判断は引き続きUNCERTAINであり、FWER保証ではない。全2比較の同時棄却率は1/1000=0.1%（.00018–.00564）。
- この追加反復はMonte Carlo精度を改善するだけで、独立比較を仮定する限定合成DGPの外的妥当性は改善しない。実際の比較間依存、Qwen由来の分散、実testデータでの被覆・検出力、統計レビューは未確認。モデル、ベンチマークデータ、GPU、Colab、学習・評価は使用していない。worktreeは出力JSON作成時点でdirtyと記録されたが、commitと`analysis.py`/`calibrate.py`のSHAは保存され、実行コードを特定可能。

## 確認予算の開発計測report provenance gate（2026-12-05 JST）

- `confirmation_budget.timing_source`はschema-3 `timing_audit` JSONのpath+canonical SHAを要求し、report SHA、model/tokenizer/model-configとtrain/eval timing identity、reviewフラグ、source sample数、report内のmeasurement/candidate一致を検査する。相対pathはQwen experiment root基準で読み込むがplanには元の相対pathを保持し、Colab/ローカル間の絶対path差を避ける。
- train-step、eval-draw、job-overheadへ正の`runtime_margin_fraction`と理由を必須化し、それぞれ測定候補×(1+margin)を下回る設定を拒否。これは研究者の承認やprovider hard-limitの代替ではない。`f5.template.json`はnullの実行禁止状態のまま。
- 合成report fixtureでSHA改変、config不一致、余裕不足、相対path維持を検査。全WSL CPU/fixture suite 163 passed、`compileall`と`git diff --check` PASS。実計測report/確認planは未作成。
- F3とF5間の4→16 draws、1→32 shardsの差はper-draw timingのidentity照合から除外し、model/generation settingsとper-process shard group sizeの一致は維持する回帰fixtureを追加。これはaggregate計画数で正規化する時間候補だけを移す検査。
- 全WSL CPU/fixture suite 164 passed in 8.89s、`compileall`と`git diff --check` PASS。

2026-12-04 JST / **本実験未実施**。

## 検査結果

| 検査 | 結果 | 環境 |
|---|---|---|
| tests/test_core.py（分位点・数値積分、勾配、copula、chunk、BF16上限・重み固定、採点、対応bootstrap） | 7 passed | Linux x86_64, Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, pytest 9.0.2, OMP/MKL各1スレッド |
| tests/test_guards.py / tests/test_diagnostics.py（設定・matrix、起動禁止、計画hash、近重複、部分FLOPs） | 5 passed | Linux, Python 3.12.3, pytest 8.3.5（純Python単体検査） |
| Pythonソース構文、JSON設定、bash -n | PASS | ソース取得後にcompile/json.loads/bash -n |
| CLIの --execute なしでのデータ作成拒否 | PASS | 実行終了コード非ゼロ、出力ディレクトリ未生成 |

検査対象実装commit: 73a768969c7a858ac0f397d4f391e92f1fb00b98。CPU側はGitHub上の対象ファイルのSHA-256と、コンテナへ復元したファイルのSHA-256を一致させて実行した。ガード側は対象commitのソースを一時ディレクトリに取得して検査した。後続の準備commitでの変更はデータローダにstreaming=Trueを追加（開発時に未使用splitの実データを取得する可能性を減らす）、本検査記録とドキュメントの追加。実データ・モデルによる検査ではない。

参照した公式Qwen config（revision c1899de289a04d12100db370d81485cdf75e47ca）: num_hidden_layers=28, hidden_size=1024, intermediate_size=3072, vocab_size=151936, tie_word_embeddings=true, torch_dtype=bfloat16。対象down_projの形状は1024×3072。モデルの重みは取得していない。

## 未完了とゲート

- T08 KV cache診断はF1 smokeに追加済み。Transformers 4.52.4の固定tagは`generate(..., output_logits=True, return_dict_in_generate=True)`でgreedy生成の各step raw logitsを返す（公式ソース参照）。cache/uncachedの生成列・stepごとのargmax一致とlogit有限性を強制し、max abs/RMS差とtop1 marginを保存する。CPUユニットテストは診断器の正常・不一致・欠落logits経路のみ検査。実QwenでのKV cache統合と許容差は未検証で、実測後F4前に固定する。
- GPU用とCPU用の完全hash lockは未生成。直接依存候補と生成・インストールスクリプトを保存した。実際のLinux/Python 3.11/CUDA 12.4環境で依存解決・pip check・preflightを実施する。
- PyTorch/Transformers/Qwen実機統合検査、実際のtokenizerとデータセットの読込・採点検査、CUDA/BF16上限・KV cache・ピークVRAM・リソース計測は未実施。
- GPU ControlのGitHub Appは未設定との直近の接続確認結果。専用マニフェスト、費用・時間の承認、GPU環境が必要。
- F-C共同学習、多層摂動、機能容量拡張は後続の研究段階。初期の1行列主実験はコードを用意したが、動作保証や有用性の実証ではない。
- 実際のQwenモデルのダウンロード、学習、推論、実験用データの取得、GPUジョブは0件。単体検査における小型テンソルや解析用サンプルの演算は、本実験の性能測定ではない。

外部boxでrepoをcloneする試みはストレージ不足により失敗したため、公開ソースの直接取得と一時メモリ領域による純Python検査に切り替えた。既存のファイル削除やユーザー環境の清掃は行っていない。

次の実験開始時には [RUNBOOK.md](RUNBOOK.md) の順序を遵守し、F1に入る前に依存ロックとGPU予算を確定する。

## 再監査の追記（2026-12-04 JST）

- CPUコンテナ: Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, pytest 9.0.2, OMP/MKL各1スレッド。test_core.py、test_readiness.py、test_sharding.py、test_guardrails.pyを実行し20件PASS（最終再実行2.64秒、CPUクロック未測定、速度比較用ではない）。ローカルで検査した追加コアファイルはGit blob hash一致を確認して登録。
- 外部box: Python 3.12.3、pytest 8.3.5、GitHub commit ef5ecd1a585673468303f648d1668077c4043add のソースを一時メモリ領域に取得し、test_guards.py、test_diagnostics.py、test_sharding.py、test_guardrails.py、test_provenance.pyの15件PASS。provenanceの3件は実際のanalyzeの制御フローを疑似データで検査し、統計計算本体だけをstub化した。統計計算本体はCPU test_coreで検査。
- 重複6件を除き、異なる単体検査29件PASS。元の7+5件から17件追加。後続commitではtiming_sourceのNone拒否とそのテストケースを追加しCPU側20件を再実行してPASS、ドキュメントを追加。
- Python構文、JSON、bash構文、--executeなしの起動拒否、未予算確認templateのplan拒否、dry workload 384評価要求を確認。実際のQwen、実験データ、学習・推論・GPU実験は行っていない。
- GPU接続は再確認して未設定。新しい設計・残件は[READINESS_AUDIT.md](READINESS_AUDIT.md)。

## Colab/commit provenance再監査（2026-12-04 JST）

- Colab persistence再監査で実験Notebookがrepo内一時`runs/`へ書いていた経路を発見。02–05はdev/test data、計画、学習checkpoint、評価shard、解析報告をDriveのRUNS rootへ直接書くよう修正。Drive FUSE上のI/O、atomic rename、実復元は未検証。
- 全CLIの`--execute`経路でclean git checkoutを要求。dirty/untracked lock/config/codeからのdata/plan/model実験開始を拒否する。Notebook 03/04にもclean gate。生成lockをcommit/push後、runtime再起動でそのcommitをcloneする。
- 独立する32単体テストがWindows CPUとWSL Linux CPUでPASS。WSLの最終実行32 passed / 2.35秒。Linux `bash -n setup_env.sh` PASS。Pythonソースcompileall、5 NotebookのJSON/Pythonセル構文PASS。最小planは40 train micro-forwards / 384 eval requests。dirty checkoutでconfirmation plan CLIを呼び、data/planアクセス前の拒否を確認。
- いずれもoffline準備検査。Colab runtime、GPU、実Qwen、実データによる学習・評価・checkpoint復元は未実施。確認計画・予算承認も未実施。
- 確認Notebookのmatrix経路はf5.templateから1 seed・2 armを指定してdry-runし、shard付きDrive出力コマンド66行を表示、ジョブ未起動を確認。承認済み実plan/hashやtest dataは使っていない。確認解析Notebookのtest経路は静的構文のみで実行していない。


## 統計解析入力契約の修正（2026-12-04 JST）

- 旧 `paired_bootstrap` は群間のdraw数が違うとbroadcast失敗し得る一方、同一群内のseed/exampleごとにdraw数が異なる場合も固定長配列構築時に例外となる暗黙前提だった。
- seed/task/example/draw indexを検証してから矩形配列を構築し、同じtask/example/seedと等しいdraw countを両群に要求する。欠損、重複、非連続draw ID、異数drawは明示的に拒否する。
- seedと例は群間で対応再標本化する。既定では観測されたseed×例セル平均にMCばらつきを含め、追加のMC分散項は加えない（任意の正規近似感度モードあり）。
- WSL Linux CPU隔離環境で `pytest -q tests`: 33 passed / 2.03秒、`compileall` PASS、`git diff --check` PASS。新規テストは異数drawと非連続draw IDの拒否を確認。
- 初期CI被覆率・判定率校正は次節に記録。実データ解析、Colab/Qwen実機、GPU実験は未実施。追加の効果異質性・欠損・不均衡校正は確認試験前に要する。

## 合成bootstrap calibration（2026-12-04 JST）

- コードcommit `9f12c1e8d4706e221bd91551dd158bbc90a5eabb`。WSL2 Ubuntu 24.04.3 x86_64、Python 3.12.3、NumPy 2.5.5、PyTorch 2.6.0+cpu。CPUのみ、Qwen・実データなし。
- DGP: 固定2 task、共有seed Uniform(-.04,.04) / example Uniform(-.06,.06) probability shifts、arm間独立Bernoulli outcomes、効果0/.05/.075/.10、20 seeds、各task/seed 128 examples、16 draws/cell、各条件200 simulation replicates・500 bootstrap replicates。bootstrap replicate RNG seedは各simulation内に固定記録。全raw summaryは `results/bootstrap_calibration_synthetic.json`。
- 既定MC追加分散なしの被覆回数: 名目95%で200/200、199/200、200/200、200/200。名目97.5%で198/200、200/200、200/200、200/200（効果順0/.05/.075/.10）。nullでCIが0を除いた回数は0/200。真の5%効果でPASSした回数は95% CIで90/200、97.5% CIで98/200。7.5%・10%では200/200。全てWilson 95% Monte Carlo区間をraw JSONに保存。
- MC分散を正規近似で追加するとCI幅が広がった。観測セル平均のcrossed再標本化がすでにdraw noiseを含むため、追加項は二重計上懸念として既定から外し、感度比較専用とした。
- これはbalanced Bernoulliの限定条件で、200 simulationの粗い初期校正。確認計画のtest例数と異質性・missingness等を反映した追加校正が必要。研究仮説の結果や実験検出力を証明しない。

## 確認候補例数による合成校正とworkload dry-run（2026-12-04 JST）

- 校正コードcommit `4206887`。Ubuntu 24.04.3 WSL2 / Python 3.12.3 / NumPy 2.5.5 / PyTorch 2.6.0+cpu。Qwen/model/datasetを取得せず、Bernoulli合成値のみ使用。
- task別N=1319/1172、20 seeds、16 draws、100 simulation × 200 bootstrap反復、16条件（効果0/.05/.075/.10、CI .95/.975、MC normal sensitivity on/off）。合計263.01 CPU秒。raw summary、seed、Wilson区間、設定は `results/bootstrap_calibration_confirmation_shape.json`。
- 既定法のcoverageは名目95%で99/100、100/100、100/100、99/100、97.5%で100/100、99/100、100/100、100/100。効果0のfalse CI exclusionは0/100。+5%効果でprotocol PASSは両CIとも53/100、+7.5%/+10%では100/100だった。全条件のWilson Monte Carlo CIはreportを参照し、100反復なので低精度と扱う。
- `src.planning`のoffline dry-runはf5.template、N=2491、20 seeds、4 primary armsで1,693,880 evaluation requests、最大54,204,160生成forward、2,560独立eval shard runs/processes（group size=1）を算出。trainは20,000 updates/320,000 micro-forwards。実測レート・費用なしのためserial hours/compute costはnull、予算判定NOT_SPECIFIED。JSONは `results/confirmation_workload_dryrun.json`。データ取得・plan作成・job起動なし。

## 対応不確かさ成分のmethod-of-moments診断（2026-12-04 JST）

- paired analyzerがtaskごとにtraining seed、example、seed×example interaction、within-cell MC varianceを推定し、rawと0以上に切った成分、各grand mean分散寄与をreport JSONへ含める。interaction mean squareからdraw内分散を差し引く二要因random-effects法。単一seed/example/drawでは `UNCERTAIN`。
- 合成DGPテスト（30 seeds × 40 examples × 30 draws、共有seed/effectとexample/effect、独立Bernoulli outcomes）でseed/input/MC推定値が正になり、CLI出力が元seed IDを維持することを確認。可変task長ではrow APIとarray APIのbootstrap効果・CIが一致。
- WSL CPUで全37 tests PASS、compileall PASS、diff check PASS。推定量の被覆・componentsのバイアス・効果異質性条件での校正は未実施。これは探索診断でありcomponent CIではない。

## Satterthwaite-t CI校正（2026-12-04 JST）

- 修正版解析commit `8c41f392b07dcad2f241d2156d48eef8d31b6bbc`、source SHA256はPROTOCOLとJSON参照。WSL2 Ubuntu / Python 3.12.3 / NumPy 2.5.5 CPU。`pytest tests -q`: 40 passed、`compileall -q src tests`: PASS。
- task N=1319/1172、20 seeds、16 draws、heterogeneous Bernoulli DGP、null 500反復。新t CIのcoverage 94.6% (95% Wilson MC .923–.963) / 96.6% (.946–.979)、false exclusion 3.2% / 1.6%。percentile sensitivityのcoverage 93.2% / 95.8%、false exclusion 4.2% / 2.2%。修正版CLIのwall time 175.62秒。
- 効果5%/7.5%を各300反復。coverage 95% CI: 93.3%/95.3%、97.5% CI: 96.7%/97.0%。既定PASS率（点推定>=5%、CI下限>0）は効果5%で47.0%/51.7%、7.5%で300/300。修正版実行所要217.66秒。
- raw JSONにgit commit、dirty-at-launch、analysis/calibrate SHA256、CLI、Python/NumPy/OS、wall timeを保存。2結果は [`results/satterthwaite_null_heterogeneous_confirmation.json`](results/satterthwaite_null_heterogeneous_confirmation.json) / [`results/satterthwaite_power_heterogeneous_confirmation.json`](results/satterthwaite_power_heterogeneous_confirmation.json)。旧percentile CIは過去の結果として保存し、新t CIが主要CI。
- 合成DGPの限定校正。Wilson区間はMonte Carlo誤差を反映し、妥当性の保証ではない。Qwen/GPU/公式データ/確認試験は未実施。
- 再監査でseed間分散から共有example主効果も誤って控除していた前版を発見。共有example主効果はseed平均間の変動に含まれないため控除対象外とし、interaction/MC成分のみをseed sampling noiseとして控除する。関連テストを追加し、両校正を修正版で再計算。coverage率は同じで、CI幅はごくわずかに変化。旧JSONはGit履歴に残るが、現在の結果JSONは修正版。

## BF16/FP32の期待重み有限精度CPU検査（2026-12-04 JST）

- `tests/test_readiness.py::test_bf16_rounded_expectation_and_fp32_control`で、base=1、摂動分位点[0,.007]、cap=.01を65,536点中点積分。BF16の抽出後期待摂動は0.00345278、理想期待値0.0035との差は4.72e-5、mean-path摂動は0。変化確率44.1956%、最大実現摂動0.0078125でcap内。
- 同条件FP32では変化確率99.9985%、丸め後期待値と理想平均との差1.09e-10、mean-pathとの差1.53e-8、最大実現摂動0.00699997。
- CPUの合成1座標診断に限る。Qwen対象層の実測ではなく、積分解像度差は厳密な誤差証明でない。`pytest tests -q`: 40 passed / 2.69秒、compileall PASS。

## Colab artifact static/runtime-helper audit（2026-12-04 JST）

- 5 notebooksは全てJSONとして解析でき、nbformat 4、合計41 cells / 24 code cells、保存済み実行結果なし。全Qwen JSON configを解析。これはColab kernelでの実行検査ではない。
- `_qwen_colab_utils.assert_clean_checkout`はGitHubのsparse clean cloneでcommit検査を通過。`environment_record`はLinux CPU環境でPython/Torch/CUDA、Git commit、config/model/dataset revision・hash、GPU/VRAMとdiskを記録。psutilが無いCPU venvではRAMが未記録となるケースを発見し、POSIX `sysconf` fallbackを追加。追加後のRAM値は25,203,195,904 bytes total / 14,755,557,376 availableの実値を取得。
- 現在のCPU runtimeはTorch 2.6.0+cpu、CUDA利用不可。`nvidia-smi`のRTX 4060表示はあるがCUDA PyTorchで利用しておらず、GPU実機検査とはみなさない。

## Interrupted checkpoint pointer recovery（2026-12-04 JST）

- 再開コード監査で、世代checkpoint本体とchecksumの永続後、`latest` pointer更新前に停止した場合やpointerを喪失した場合に、復元がbase pathだけを見て失敗する経路を発見。
- 復元はstep順の数値世代ファイルを走査し、checksum-validな最新世代を選択。pointer欠落・不正path・古いpointerを模擬したCPU回帰テストを追加し、いずれもstep 2を復元。最新世代のpayload破損や空sidecarでは直前の有効世代を選ぶ。
- `pytest tests/test_resume.py -q`: 3 passed、全体41 passed、compileall PASS。実Qwen/Colab Driveのatomic rename・I/O・電源断特性は未検証。
- 2026-12-04のGPU Control Colab capability APIはread-onlyで `GOOGLE_COLAB_OAUTH_NOT_CONFIGURED`、connected/configured=false、eligible GPUなし、admission=falseを返した。APIはGoogleに問い合わせず、runtime/runは存在しない。接続OAuthや実験は開始していない。手動Notebook経路は別途利用可能。

## Transformers Qwen3 generation CPU integration probe（2026-12-04 JST）

- HEAD `72c46300ead224ca98aa74dc695e2dc3324b25a2` のソースを、repo外の一時WSL venv（Python 3.12.3、PyTorch 2.6.0+cpu、Transformers 4.52.4）で検査。ランダム初期化した小型 `Qwen3ForCausalLM`（2 layers、hidden 32、vocab 64）に既存Harness/BoundLinearを接続し、同一の実効重みで3 token greedy生成を実行。
- `generate(output_logits=True, return_dict_in_generate=True)`はcache on/off両方で成立。生成系列は一致し、各3ステップのraw logitsを比較できた。最大絶対差 `5.960464477539063e-08`、RMS差 `1.5083760018796966e-08`、最小top-1 margin `0.057578712701797485`。比較関数はbackend-independentな許容差を仮定しない。
- TransformersがSDPA時のQwen3 sliding-window attentionについて「not implemented」と警告した。ゆえにこの数値は小型合成CPU/SDPA経路に限定したAPI統合証拠であり、sliding-window挙動、Qwen配布重み、対象層形状、BF16/CUDA、実GPU、KV cache実機適合性の合格を意味しない。F1で実際に使うattention backend上の診断を引き続き必須とする。
- モデル重み・データセットの取得、GPUアクセス、学習、予算消費はなし。実行時一時環境は `requirements-cpu.in` のpinと一致しない（同ファイルはNumPy 2.3.5/safetensors 0.6.2/pytest 8.3.5、今回はNumPy 2.5.5/safetensors 0.8.0/pytest 8.3.5）。この差異も対象環境再現前の制限として記録する。

## Colab Python 3.13 overlay lock resolution audit（2026-12-04 JST）

- Googleのruntime FAQはPast Runtime 2026.10としてUbuntu 24.04.5 / Python 3.13.18 / PyTorch 2.11.0を掲載。Colab release notesは2026-09-16のruntime更新でPython 3.13.15への移行を記載している（[runtime FAQ](https://research.google.com/colaboratory/runtime-version-faq.html), [release notes](https://colab.research.google.com/notebooks/relnotes.ipynb)）。runtime選択肢・GPU imageの版差があり得るため、実行時値はNotebookが採取する。
- `requirements-colab.in`の現在の5 pinを、隔離WSL resolverで `uv==0.10.0`, `--python-version 3.13`, `--python-platform x86_64-manylinux_2_28`, PyPI indexによりhash lock解決。37 packages、lock 137,182 bytes。主要pin (Transformers 4.52.4, datasets 3.6.0, NumPy 2.3.5, safetensors 0.6.2, pytest 8.3.5)を維持して解決成功。
- lockはrepo外の一時領域にのみ生成し、repoへは追加していない。これはresolverのPython/ABIターゲット解決証拠で、Colab runtimeでのwheel install/import、base PyTorch 2.11との実行互換性、CUDA/GPU適合を証明しない。実Colabでlockを再生成し、Torch/CUDA provenance照合、pip check、preflightを実行する必要がある。

## Colab CLI ADC/session status recheck（2026-12-04 JST）

- WSLのColab CLI 0.8.0で `colab --auth=adc whoami` が成功。ADC identityのemailは表示から除外し、openid / cloud-platform / userinfo.email / colaboratory scopesと約59分の有効期限を確認。`colab --auth=adc usage` はread-onlyで正のCU balanceとactive assignments 0を返した。CU残高は予算承認とはみなさず、アカウント残高の数値はGitへ保存しない。
- 認証方式を明示した `colab --auth=adc sessions` は `No active sessions found on server`、`status --session map44m-opt` は `Session not found`。従前のGPU Control OAuth未接続は別認証経路であり、Colab CLI未認証を意味しない。

## Colab CPU Drive-mount residue stop（2026-12-05 JST）

- WSL Colab CLI 0.8.0のADC経路でread-only `sessions`を実行し、`map44m-drive-capacity-final-20261205`がHardware CPU / Standard / `BUSY (automation(drivemount))`であることを確認。read-only `usage`は停止前に0.08 CU/hour・active assignments 1を示した。session名・状態からQwen/研究モデルの実験ではなくDrive-mount確認用と識別。
- `colab stop --session map44m-drive-capacity-final-20261205`が`Session terminated`を返した。停止後の`colab sessions`は0件、`colab usage`は0.00 CU/hour・active assignments 0。対応するWSL `colab drivemount`および親shell processも終了。別の古いcapacity session名を持つlocal helperも残らないことを確認。
- GPU Control SiteのColab OAuthは未設定で、これはWSL CLI ADCとは別経路。Qwenモデル・データを取得せず、GPU runtime・学習・生成・評価を開始していない。Colab用lockも未生成。この記録は安全な停止と認証経路の現況であり、Colab GPU動作検証ではない。

## Colab connection recheck (2026-12-04 later, Windows workspace)

- The Windows `colab.exe` CLI is installed, but `colab.exe --auth=adc whoami` now fails with Google `DefaultCredentialsError` before identity lookup. `sessions` fails for the same missing ADC credentials. No email or credential material was recorded.
- The WSL PATH has no `colab` executable. GPU Control's read-only capability and connection-status tools return `GOOGLE_COLAB_OAUTH_NOT_CONFIGURED`, disconnected, no eligible GPU and no admission. These are separate auth paths; neither currently proves an available Colab session.
- No OAuth flow, Google API session listing, runtime creation, or GPU work was started in this recheck. Previous successful ADC observation above remains historical evidence only.

## Local-evaluation handoff packaging audit (2026-12-04 JST)

- Added `notebooks/_qwen_handoff.py` to package only completed run metadata/checkpoint files and the exact train/dev data used by that run. Controller and SFT manifests, base run/checkpoint provenance, data source/split hashes, archive integrity and per-member SHA-256 are checked. Failed/incomplete runs are rejected; the notebook leaves them on Drive without presenting them for evaluation.
- Notebook 03 exposes a post-training packaging cell. It writes an archive and adjacent manifest to Drive; the local evaluator can download both with the Drive Web UI, verify them without extraction, then unpack the `checkpoint/` and `data/` roots for the existing CLI preflight.
- Four focused CPU tests cover controller handoff, SFT manifest/model-file checksums, failed-run/data mismatch rejection, archive tampering and unsafe paths. Full Qwen tests: 65 passed; 5 notebooks/18 code cells parsed, helper/test AST parsed, `git diff --check` passed.
- This only verifies local temporary fixtures. Actual Colab Drive filesystem writes/downloads and a real Qwen checkpoint handoff remain untested.
- 既存の `colab --auth=adc drivemount --session map44m-opt` プロセスは読み取り時点で約6時間37分稼働、しかしsessionなし、mount表にもColab/Drive mountを確認できず。所有者の対話TTYに関わるため停止・入力はせず、成功したmountとも判定しない。新しいColab VM、GPU、Qwen/data、実験は開始していない。
- 次に必要なのは明示的なCU/runtime予算上限と実験開始承認。アカウントに残高があることだけでは利用承認とみなさない。

## ローカルCUDA評価環境の導入（2026-12-04 JST）

- WSL2 Ubuntu / Linux x86_64で `requirements-local-cuda.in` から専用hash lockを解決。Python 3.12.3対象、PyTorch 2.6.0+cu124、Transformers 4.52.4、datasets 3.6.0、NumPy 2.3.5等を固定した。PyTorch wheelのflat `find-links`経路でresolverがtorch hashを出力しなかったため、取得wheelのSHA-256 `a393b506844035c0dac2f30ea8478c343b8e95a429f06f3b3cadfc7f53adb597` を生成スクリプトとlockへ追加し、`pip --require-hashes`による検証を通した。
- 初回はWSLのWindows mount上へCUDA依存を展開し、約13分間9P I/O待ちで停滞。該当install processを終了し、生成途中のvenvのみ削除。`setup_env.sh`に `QWEN_VENV_DIR` を追加し、Linux home `~/.venvs/ic-swpl-local-cuda` へ再導入した。Git管理対象のモデル・データ・既存結果は削除していない。
- installと `pip check` はPASS。`src.preflight --backend local-cuda` はtorch 2.6.0+cu124 / CUDA 12.4 / NVIDIA GeForce RTX 4060 / VRAM 8,585,216,000 bytes / BF16 supported=trueを報告。preflightはデバイス利用可否・属性を読むだけで、モデル読み込みやCUDA演算は実施していない。
- 専用CUDA環境の `pytest -q tests`: 50 passed / 5.02秒。bash -n、compile/importを含むテスト、`git diff --check`を確認。実Qwen/実データ/生成/学習/性能測定は未実施。
- このbackendはColab環境とは別のローカル評価用基準。venvはC:空き容量を圧迫しないようGit checkout外のWSL Linux filesystemへ置く。次段階はF1実機受け入れと、本生成・本学習前のtrain-only性能/VRAM profile。GPU実行前に予算上限の承認が必要。

## 本学習前profile CLI実装（2026-12-04 JST、当時の候補構成）

- `src.run profile`は実行未実施のコード準備。seed固定で長さ適格train rowsを抽出し、同一controller初期状態/RNG/inputを使って4候補（chunk 32768/65536/131072 recompute on、baseline 65536 recompute off）を各2回、一optimizer updateずつ比較する。公式test/devの例をロードせず、task scoreも計算しない。出力は時間、peak allocated/reserved VRAM、gradient norm、診断loss、controller state hashとbaseline更新差。winnerの自動選択や数値差の自動合否は行わない。
- 実行前にcompleted F1 smoke artifactのstatus/config/code/seed/runtimeおよび全base weight hashを照合し、同じモデル・tokenizer revision、対象層、摂動設定、Python/PyTorch/CUDA/GPU/VRAM/driverでなければ停止する。profileはtrain splitのみを使い、model-load/tokenize準備時間をupdate時間と分ける。CLI既定 `--max-seconds=900` のcooperative deadlineを持つ（model load等で到達した場合は後続checkで停止）。OOM/非有限値等はpartial resultsに失敗条件を記録してrunをfailedとする。
- helper testsはcontroller hash/difference、F1 gate、hardware/driver比較を検査。WSL CUDA venvで `pytest -q tests`: 54 passed、`compileall`とCLI `--help` PASS。Qwen/profile用GPU forwardやoptimizer updateは行っていない。
- Controller chunkのactivation checkpoint入力indexをint64からint32へ変更し、PyTorch 2.6.0+cu124 CPUで出力・全controller勾配の完全一致をテスト。official v2.6.0 `Embedding` APIはIntTensor/LongTensorを明記し、ATen implementationは`kInt`/`kLong`を受ける（[API](https://raw.githubusercontent.com/pytorch/pytorch/v2.6.0/torch/nn/modules/sparse.py), [ATen implementation](https://raw.githubusercontent.com/pytorch/pytorch/v2.6.0/aten/src/ATen/native/Embedding.cpp)）。Qwenの実CUDA kernelでの動作は未確認でF1に残す。対象3,145,728座標のindex一式の理論サイズは24 MiBから12 MiB。GPUピークVRAM削減量ではない。
- ローカル評価handoffを監査し、checkpoint provenanceの検証は`controller.safetensors`単体では通らず、同一train/dev split manifestとの一致が必要であることをRUNBOOKへ反映。dev artifact一式とcontroller run directoryを別zipで運び、clean同commitのWSL checkoutから`eval --split dev --device cuda`を起動する手順を追加。test artifactの作成・移送はconfirmation承認後のみ。

## ローカルcheckpoint preflight（2026-12-04 JST）

- `eval`はモデルロード前に`run.json`/`checkpoint.json`/`status.json`のarm・seed・config・commit・code hashを照合し、checkpoint artifact checksumとローカルtrain/devファイル本体のhashを照合する。SFTでは`model_manifest.json`配下の全モデルファイルをhash検証する。Qwen全重みhashはモデルロード後に照合する。
- `tests/test_checkpoint_preflight.py`は正常bundle、未選択train splitの改変検出、誤ったcommit provenance拒否を検査。WSL CUDA venvの全体は57 tests PASS、compileall PASS。実Qwenロード・ローカル評価は未実施。

## Resume claim scope correction（2026-12-04 JST）

- 既往のCPU検査で小型人工モデルのAdamW状態を3+5 updateに分けた場合の一致を確認したが、Qwen trainerのexact mid-training resumeを示すものではない。実装のupdate-boundary `training_state.*`はbest-effort continuation snapshotで、最終`controller.safetensors`はoptimizer stateを含まない完了後artifact。
- `RUNBOOK.md`の再開手順をこの区別に修正。PyTorch/CUDA/GPU kernel環境をまたいだ軌跡一致、Colab Driveでのdurability、Qwen上の更新境界復元は未実証。既往のCPU一致値は取り消さず、適用範囲を限定した。

- Local-eval handoff examples now select the exact optimized config used to train the checkpoint. A regression test confirms a changed config is rejected by checkpoint provenance preflight. This prevents the documented eval command from failing at config SHA validation.

- Notebook 03's F1/data/profile commands now run through `subprocess.run(check=True)` so a failed CLI invocation aborts the cell sequence. Syntax and local tests pass; this has not yet been exercised in Colab.

- Notebook 03 result-review cells now check F1 and both profile artifacts against the current commit/code tree, config, seed and data-manifest SHA before showing results. Static syntax and CPU tests pass; Colab behavior remains unverified.

- Notebook 03 now uses separate attempt IDs/output paths for F1, minimum profile, and F3 profile. Existing train/dev data is reused only after manifest and file hash validation; partial data stops without overwrite. Profile stages are separate cells for targeted retries. CPU/static checks pass; Drive behavior is still unverified.

- Training now enforces exact profile-to-training runtime identity before loading Qwen (Python/platform, PyTorch/CUDA, device/GPU/VRAM, BF16, package versions and driver). This protects the hardware-specific optimization selection across Colab reconnects. A guard regression test passes; no GPU job was started.

- Profile candidate validation now allows partial failures in unselected variants but still requires two successful paired updates for the chosen and reference variants. Candidate construction/optimizer setup is inside per-candidate failure handling; OOM cleanup avoids an extra sync that could mask the recorded failure. Full offline suite: 67 passed.

- Fixed partial-repeat handling: if repeat 0 fails, repeat 1 can still be recorded without inventing a repeat-difference statistic, while the candidate remains unselectable. Warmup causes no longer retain exception tracebacks; tracebacks are cleared before CUDA cache cleanup. Parameterized tests cover either repeat failing.

## 2026-12-05 Colab dependency-lock path re-audit

- At HEAD `477459c1ebb27a1e3a5155cee5c1e51431b44141`, `requirements-colab.in` intentionally contains only the project overlay; the base Colab Torch/CUDA runtime is inherited by the isolated venv. `setup_env.sh` records Python/OS/Torch/CUDA provenance and requires the lock's Python minor and Torch/CUDA build to match before install. No Colab lock triplet is committed because it must be resolved in the actual selected runtime.
- Read-only Colab connection status returned `configured=false`, `connected=false`, `GOOGLE_COLAB_OAUTH_NOT_CONFIGURED`. The three lock artifacts are absent in this checkout. No OAuth flow, Google API, runtime, model, or data access was started.
- Offline verification: `bash -n setup_env.sh` passed; `tests/test_colab_sync.py` plus `tests/test_provenance.py` passed (13 tests); `python -m src.preflight --help` passed. These checks do not establish Colab package installation, base-runtime compatibility, or CUDA execution. Next lock evidence must come from the researcher-connected target Colab runtime; commit the resulting files and recheck preflight there.

## 2026-12-05 Qwen3 attention backend profile preparation

- Starting HEAD `7bfa45dd412ff377281e5191d125bcd18cc60c2d`. The pinned Transformers 4.52.4 Qwen3 attention forward dispatches from its shared config `_attn_implementation`; changing it between calls changes dispatch without reloading weights. Added `sdpa` and `eager` to the measured candidates and wired the selected value through training config, checkpoint provenance, handoff and resume preview. Profile reference/F1 remains SDPA. Result schema is 3; 16 candidates × warmup/2 measurements = at most 48 optimizer updates. The profile itself was not run.
- A tiny randomly initialized Qwen3 CPU model (`use_sliding_window=False`, 1 layer) produced finite logits with both backends; logits and all parameter gradients matched within explicit `allclose` tolerances. This validates the pinned library's dispatch path on a synthetic CPU model, not pretrained Qwen weights, CUDA kernels, runtime performance, or VRAM.
- Focused profiling/guard/checkpoint/handoff/Colab/attention tests: 48 passed. Full Qwen CPU suite: 128 passed. `compileall` and all config/Notebook JSON parsing passed. Read-only Colab status remained `configured=false`/`connected=false`; no OAuth flow, model/data download, CUDA, training, or evaluation was performed.

## Minimum local generation pilot workload audit (2026-12-05)

- `python -m src.planning --config configs/f3.minimum.json` reports 64 examples per arm/seed, 384 total evaluation requests, and 12,288 upper-bound generation forward calls. This matches the RUNBOOK gate for the first local Qwen generation/resource pilot. The estimate includes no observed timing.
- Code inspection confirms evaluation records per-request `controller_seconds`, synchronized `generation_seconds`, `evaluation_request_seconds`, and forward-call count in `eval_items.jsonl`, request summaries and setup in `summary.json`, and CUDA peak allocation/reservation in `resource_metrics.json`. GPU/pretrained Qwen evaluation remains unrun.
- Regression suite after profile workload, deadline, and local-generation gate documentation: 142 passed in 4.17s in the WSL CUDA-enabled venv. Notebook JSON and `git diff --check` passed. These remain offline/source/fixture checks only.

## Generated-request timing audit fix (2026-12-05)

- Review found that the old timing audit used all evaluation requests for generation p95, including requests that exceeded the prompt+generation token limit and skipped Qwen generation. That could bias the conservative budget candidate downward.
- Eval records now include prompt token count and fit evidence; summaries preserve all-request timings while adding generated-only request timing/count and loop seconds per generated request. The source audit validates raw eligibility, forward-call and timing counts, uses generated-only p95/max, requires at least 100 generated requests per source, and keeps all loop work (including length-failure and JSONL overhead) divided by generated requests as a conservative cross-check. Timing audit schema advanced to 2.
- Synthetic regression with 100 10s generated requests and 2,000 0.01s skipped requests yields a 10.2s loop-per-generated-request candidate, not the pooled 0.01s p95; a 99-request source is rejected. Targeted `test_timing_audit.py`: 6 passed. No Qwen model or dataset was loaded.

## Multi-epoch interruption fixture audit (2026-12-05)

- Strengthened `test_interrupted_resume_matches_uninterrupted`: an 8-item shuffled order runs 19 updates continuously versus 7 updates, snapshot/restore, then 12 updates. Exact model weights, AdamW tensor/scalar state, current order/cursor, order-RNG and Python/NumPy/PyTorch CPU/CUDA RNG state all match for default and fused CPU AdamW fixtures. The fixture compares full metric-log bytes and chain SHA; a source log with complete rows beyond the snapshot offset plus a torn trailing record is recovered using only the recorded prefix.
- Full suite in the CUDA-enabled WSL venv: 144 passed in 5.88s; `compileall` and `git diff --check` passed. The fixture has no Qwen forward, CUDA model tensor, Colab Drive or runtime interruption; exact production resume remains unverified and is not claimed.

## Checkpoint storage durability scope audit (2026-12-05)

- `atomic_torch_save` fsyncs the temporary payload file before replace; `save_training_state` fsyncs the checksum sidecar before publishing its generation, then atomically replaces the advisory latest pointer. No parent-directory fsync occurs. These calls establish file-level intent on ordinary filesystems but cannot prove Drive FUSE remote persistence or reconnect visibility.
- RUNBOOK and Notebook recovery wording now distinguish writes to the Drive mount from proven remote durability and require a new runtime to reread/checksum the state and log prefix before suggesting continuation. The Colab persistence path remains untested; no runtime, model, or GPU operation was started.

## Evaluation NLL hot-path audit (2026-12-05)

- Static inspection found every eligible evaluation request ran an additional teacher-forced full-sequence Qwen forward after generation solely for answer-token NLL. Added explicit boolean `compute_nll=false` across experiment configs and made that forward conditional; NLL mode is recorded in summary and timing-source identity, so estimates from different modes cannot be combined. NLL-missing counts are emitted only when requested.
- Added CPU regressions for config type validation, timing identity, and disabled/enabled NLL accounting. Focused suite: `tests/test_guards.py tests/test_timing_audit.py tests/test_core.py`, 61 passed. Full CPU suite: 147 passed in 5.72s; `compileall` and `git diff --check` passed. This proves configuration/accounting logic only; no model execution or wall-time reduction has been measured. The flag changes the code/config fingerprints; any prior optimization decision must be regenerated after profile.

## Latest Colab readiness status recheck (2026-12-05)

- Read-only GPU Control Colab connection status: `configured=false`, `connected=false`, blocker `GOOGLE_COLAB_OAUTH_NOT_CONFIGURED`. Read-only capabilities report no eligible GPU specs/admission; since OAuth is absent, no Google API call was made. This is distinct from the previously used WSL Colab CLI ADC route and does not establish that route's current login state.
- No runtime/session, model/data download, GPU, training, or evaluation was started. The next compute gate remains researcher Colab authorization/connection, runtime-specific dependency lock creation and commit, explicit bounded compute approval, then F1 before train-only profile. Current code readiness does not establish a runnable trained model.

## WSL Colab CLI authenticated session recheck (2026-12-05)

- `colab --auth=adc sessions` succeeded and returned `map44m-drive-setup-20261205`, CPU / Standard / DEFAULT. Read-only `status` reports `BUSY (automation(drivemount))`, last execution `automation:drivemount` at 2026-12-05 07:49:41. This session was not created by this task; owner/purpose is unknown, so no stop or mutation was attempted. This is CPU-only and is not evidence of Qwen/GPU work.
- This distinguishes the active WSL CLI ADC login from the separately unconfigured GPU Control Site OAuth. No Qwen, model/data download, or GPU operation was initiated.

## NLL-aware workload planning (2026-12-05)

- Offline planning previously counted one extra NLL forward for every evaluation request even when `compute_nll=false`. Planner now validates the flag type and counts zero when disabled, or one/request when enabled. The minimum plan prints `Answer NLL extra forwards are disabled by compute_nll=False`; `tests/test_readiness.py` 15 passed, including 384-request enabled/disabled fixtures. No model, data, or GPU work was performed.
- Rechecked the same WSL Colab CLI session on the next goal turn; it still reports `BUSY (automation(drivemount))` with last execution `2026-12-05 07:49:41`. No additional execution has been initiated from this workspace; no session mutation was performed.

## Train command generation gate (2026-12-05)

- Source audit found `src.matrix.commands(..., phase="train")` could print train commands without profile and decision paths, although execution guard would later reject them. Command generation now rejects such a request; CLI converts the missing-gate condition to an argument error. Evaluation-only dry-run remains permitted. `tests/test_guards.py tests/test_colab_sync.py`: 22 passed; full suite: 147 passed in 4.79s; compileall and diff check passed. No command was executed and no model/GPU work occurred.

## F1-to-profile artifact contract fix (2026-12-05)

- Static path audit found `validate_f1_artifacts()` requires profile config fields `chunk` and `recompute`, but `profile_training()` did not serialize them. Thus a completed valid F1 artifact could never pass the profile gate. Added shared `profile_config_record()` to serialize all contract fields, and required reference profile config `chunk=65536`, `recompute=true`; the post-profile selected settings remain separately checked against decision/train config. Updated F1/profile/guard fixtures. Targeted profiling/checkpoint/guard tests: 26 passed; full suite 147 passed in 4.95s, compileall and diff check passed. No GPU or profile run was performed.
- Post-change local environment check: `pip check` reported no broken requirements and `src.preflight --backend local-cuda` passed for Python 3.12.3, PyTorch 2.6.0+cu124, Transformers 4.52.4, CUDA 12.4, NVIDIA GeForce RTX 4060 / 8,585,216,000 VRAM bytes, BF16 supported. The preflight read device/package attributes only; no model/data download, model load, or forward pass occurred.

## Colab CLI approval propagation (2026-12-05)

- The researcher selected WSL Colab CLI/ADC as the execution route; GPU Control is not used. Read-only `colab --auth=adc whoami` succeeded (email omitted) and reported the Colab scope; `colab --auth=adc sessions` returned no active sessions. CLI `new`/`run` was not called. A separate GPU Control status/connection-start attempt returned `GOOGLE_COLAB_OAUTH_NOT_CONFIGURED` without opening OAuth or allocating a runtime; it is not needed for the chosen CLI route.
- Audit found that notebook approval state was not carried into the training commands printed by `src.matrix`, and direct smoke/profile/train CLI invocations lacked durable approval provenance. These commands now require approval reference plus approved total runtime seconds; training matrix validates the selected jobs' aggregate cooperative deadlines, and each run records the approval metadata. Notebook F1/profile/train/resume commands forward the approval fields. RUNBOOK command examples now include them.
- Targeted guard/Colab/checkpoint tests: 29 passed; full Linux locked CPU suite: 154 passed; compileall, CLI help checks and `git diff --check` passed. No Colab CLI runtime, model, dataset, GPU operation, training or evaluation was started. Runtime-specific dependency lock and F1 remain pending.

## Checkpoint fsync and independent-process restore (2026-12-05)

- Windows checkpoint tests exposed that `fsync()` on a read-only checksum descriptor fails with `OSError: [Errno 9] Bad file descriptor`. The checksum temp file is now opened writable before fsync; checksum contents and Linux/Colab save semantics are unchanged. Commit `65288559d4ae370de98ad50d27efd8ce37344f0a`.
- Added `test_checkpoint_restores_in_independent_process`: one process creates a failed terminal synthetic run and checkpoint, another audits and restores optimizer/controller state and checks the tensor SHA-256. Current WSL full CPU/fixture suite: 165 passed in 71.45s; Windows separate-process restore and shutdown-audit tests: 2 passed. Commits `677c7d7e1972337de9a50aea541114ee142b1e1e` and subsequent progress-only updates.
- Strengthened the child-process check to require both AdamW parameter states to restore at optimizer step 1. Windows regression: 1 passed; WSL full CPU/fixture suite: 165 passed in 80.31s.
- This is a CPU synthetic checkpoint test. Colab/Drive disconnection durability, Qwen/CUDA state restoration, and an actual Qwen training checkpoint remain unverified/unavailable. The default Windows Python 3.11 lacks Transformers, so full-suite collection there fails; focused checkpoint tests run successfully.

## Resume fallback from checksum-valid but unrestorable generations (2026-12-05)

- `load_training_state` now iterates newest-to-oldest and validates torch deserialization, provenance, controller/optimizer compatibility, progress/RNG state, and (for actual run directories) the checkpointed metrics prefix before mutating live state. Invalid candidates fall through to the next retained generation.
- Added checksum-valid corruption fixtures for unreadable serialization, malformed controller/optimizer/RNG state, provenance mismatch, and a tampered training-log prefix. Notebook preview labels the newest checksum-valid file as a candidate because CLI payload/log validation may choose an older generation.
- Related tests: 20 passed; Windows `tests/test_resume.py`: 18 passed; full WSL CPU/fixture suite: 171 passed in 55.30s. Colab/Drive/Qwen/CUDA resume remains unverified.
- The loader now returns the selected generation filename and SHA-256, and resumed training records both in the new `run.json`. Revalidation after this provenance addition: Windows resume suite 18 passed; full WSL suite 171 passed in 78.24s.

## Shutdown audit re-reads the selected resume source (2026-12-05)

- For resumed runs, `audit_training_checkpoint` now verifies that `run.json` has a well-formed selected generation name/SHA, that the source checksum sidecar matches, and that the source file remains readable with that exact SHA. A fixture mutates the source after resume and confirms that the shutdown audit refuses it.
- Windows `tests/test_resume.py`: 19 passed. Full WSL CPU/fixture suite: 172 passed in 71.49s. Drive remote durability and Qwen/CUDA restore remain unverified.

## Train SIGTERM checkpoint handling (2026-12-05)

- The `train` CLI installs a SIGTERM handler that raises `KeyboardInterrupt`; the outer run handler records terminal `failed` status, leaving the latest completed optimizer-update checkpoint eligible for pre-shutdown audit and best-effort continuation. Repeated SIGTERM is ignored during status writing. A hard kill, VM loss, or Colab forced termination can bypass the handler.
- CLI `main()` path fixture verified failed status recording and restoration of the prior signal handler. Windows `tests/test_resume.py`: 20 passed, 2 POSIX-only tests skipped; Linux/WSL `tests/test_resume.py`: 22 passed, including SIGTERM followed by audit of the retained checkpoint; full WSL CPU/fixture suite: 175 passed in 13.26s. No Colab/Drive/Qwen/CUDA signal or durability test was run.


## Checkpoint cleanup under delayed sidecar visibility (2026-12-05)

- save_training_state now pins the just-published payload and the generation named by the previous latest pointer while pruning. This avoids deleting a just-written payload or its prior recoverable checkpoint when a remote mount temporarily reports the checksum sidecar as absent. Under ordinary local visibility, the existing two-generation retention remains; delayed candidates may remain temporarily.
- Failure-injection fixture delays sidecar visibility on consecutive saves, then corrupts the newest payload and confirms fallback to step 1. Windows resume: 21 passed, 2 POSIX-only tests skipped; Linux/WSL resume: 23 passed; full WSL suite: 176 passed in 15.75s. Google Drive FUSE behavior remains unverified.


## Recovery after checkpoint retention cleanup failure (2026-12-05)

- A failure-injection test makes deletion of an old generation fail after the new checkpoint and latest pointer have been published. Restore still selects step 2; after corrupting step 2, it falls back to step 1. Windows resume: 22 passed, 2 POSIX-only tests skipped; Linux/WSL resume: 24 passed; full WSL suite: 177 passed in 10.75s. Drive FUSE rename/delete behavior remains unverified.


## Padding-free Qwen3 training attention (2026-12-06)

- Training token batches contain one unpadded example per forward. Removed the redundant all-ones attention-mask tensor from staged training/profile caches, reducing the resident token cache from four buffers to three. The fixed Transformers 4.52.4 Qwen3 SDPA implementation checks a supplied all-ones mask with `torch.all`; converting the resulting CUDA scalar to a Python condition synchronizes the host. Passing no mask lets Qwen3 produce its causal attention path directly.
- Tiny Qwen3 CPU regression with variable sequence lengths 4 and 6 compared explicit all-ones masks against omitted masks for eager and SDPA in train/eval mode. Logits, loss, and every gradient matched within fixed tolerances. The optional local NLL evaluation uses the same unmasked forward. Related tests: 63 passed. Full WSL suite with PyTorch 2.6.0+cu124 / Transformers 4.52.4: 214 passed in 27.71 seconds. No pretrained Qwen weights or CUDA workload was used; latency/VRAM gains remain unmeasured.
- Profile artifact schema increased from 5 to 6 and the training gate now requires three token buffers, preventing reuse of profile evidence generated under the prior cache/mask path.


## Unpadded Qwen3 generation causal-mask fast path (2026-12-06)

- Transformers 4.52.4 `generate()` constructs an all-ones mask when none is supplied. For known unpadded evaluation prompts, `generate_timed(..., assume_unpadded=True)` now temporarily routes Qwen3's causal-mask builder a `None` mask. This bypasses the per-forward all-ones reduction while retaining GenerationMixin's mask/position bookkeeping; other callers keep the default path. The original Qwen3 method is restored in `finally`.
- Tiny Qwen3 greedy generation produced identical token sequences with and without the fast path for eager and SDPA. An instrumented causal-mask builder observed all-ones tensors on the baseline path and only `None` during the optimized path. A failure-injection fixture confirmed the original bound method is restored after a generation exception. Attention suite: 4 passed; full WSL suite: 216 passed in 32.82 seconds. CPU fixture only; pretrained Qwen and GPU latency/VRAM were not tested.


## Runtime-specific Colab lock refresh sync (2026-12-06)

- Found that the notebook sync helper accepted the initial three untracked lock files but refused tracked worktree-only lock regeneration after a runtime-specific lock had already been committed. That prevented the documented resolve/commit/return-to-Colab path from synchronizing the new lock.
- The helper now resets only lock worktree changes that match all three fetched remote blobs and a complete matching Drive archive, then fast-forwards. Staged lock changes, unrelated modifications, missing files, or partial/mismatched archives are rejected without discarding artifacts. Notebook 01 and RUNBOOK document the workflow.
- WSL `tests/test_colab_sync.py`: 21 passed. Full CPU/fixture suite: 218 passed in 29.48 seconds. `bash -n setup_env.sh` and `git diff --check` passed. This does not test Colab runtime refresh, Drive FUSE durability, or Qwen/CUDA execution.


## Explicit opt-in lock refresh after runtime mismatch (2026-12-06)

- Notebook 01 now provides a default-off refresh cell for a confirmed Python/base Torch/CUDA provenance mismatch. It archives the three existing lock files to a unique Drive folder, verifies the copied SHA-256 values, then removes only the Colab clone copies so the regular setup cell can resolve/install for the selected runtime.
- Shared helper tests verify success and fail-closed behavior for a mismatched existing archive and a partial source set. Colab sync/refresh suite: 23 passed; full WSL CPU/fixture suite: 220 passed in 30.32 seconds. Shell syntax and diff checks passed.
- This is local fixture evidence only. Drive copy/rename/readback durability, actual Colab runtime lock refresh, preflight, and Qwen/CUDA tests remain unverified.


## Runtime lock archive, re-resolution, commit, and sync fixture (2026-12-06)

- Added one end-to-end fixture that starts from a clone tracking the prior lock, archives/verifies the old three files, removes only the clone copies, simulates runtime-specific lock resolution, commits the new files from a second checkout, archives the new set, and fast-forwards the original clone.
- The fixture verified the refreshed clone is clean and uses all three new files while the previous Drive archive remains unchanged. Colab sync/refresh suite: 24 passed. Full WSL CPU/fixture suite at code commit `e76bec4`: 221 passed in 29.48 seconds.
- This uses a local bare Git remote and temporary filesystem archive; it does not establish Colab/Drive FUSE durability or runtime compatibility.

## 2026-12-06 duplicate test definition removal and rerun

- Removed a duplicate copy of two archive-helper tests from `tests/test_colab_sync.py`; the suite still contains 24 distinct passing tests.
- Reran `tests/test_colab_sync.py`: 24 passed in 2.60 seconds. Reran the full WSL CPU/fixture suite: 221 passed in 27.58 seconds. The earlier full-suite count was not inflated by these duplicate definitions; the observed runtime changed.
- These are local CPU/fixture results only. No Colab, Drive durability, Qwen/CUDA, training, or evaluation claim follows.

## 2026-12-06 current checkpoint/resume regression rerun

- At code HEAD `9e31676`, WSL `pytest tests/test_resume.py -q`: 29 passed in 18.03 seconds.
- The suite covers synthetic checkpoint publication/validation, corruption fallback, checkpoint audit and artificial-model resume behavior. It does not exercise Qwen weights/forward, CUDA model execution, Colab, or Google Drive remote persistence; production resume remains best-effort and unverified on target hardware.

## 2026-12-06 expired approval scope regression

- Added `test_expired_scope_cannot_be_reinitialized_or_clock_reset`, which advances a synthetic ledger beyond its approved wall-clock window, verifies scope reinitialization fails closed, and confirms the persisted start timestamp remains unchanged.
- WSL `pytest tests/test_approval_budget.py -q`: 14 passed in 1.37 seconds. This uses a local temporary ledger and mocked clock; no Colab, session, GPU job, model, or dataset access occurred.

## 2026-12-06 minimum development execution path regression

- Ran the related Notebook approval/CLI handoff, checkpoint watcher, approval ledger, and training guard suites: `pytest tests/test_colab_sync.py tests/test_checkpoint_monitor.py tests/test_approval_budget.py tests/test_guards.py -q`: 58 passed in 8.33 seconds.
- An initial run caught a mismatch between the Notebook's fresh-scope timestamp wording and an existing operational assertion. The wording was corrected without weakening the assertion; the final rerun passed. Notebook JSON parsing and `git diff --check` passed. No Colab session or Qwen model was accessed.

## 2026-12-06 finite-precision diagnostic rerun

- WSL `pytest tests/test_readiness.py -q`: 15 passed in 2.27 seconds. The tests exercise synthetic BF16/FP32 rounding quadrature, rounded expected-weight versus rounded mean-path differences, perturbation disappearance, quadrature refinement, and deterministic stratified coordinate sampling.
- This validates the CPU diagnostic implementation on fixtures only. It is not a model-wide error bound, Qwen weight/CUDA measurement, or empirical evidence for H-F3.

## 2026-12-06 statistical analysis and hypothesis provenance rerun

- WSL `pytest tests/test_core.py tests/test_provenance.py -q`: 48 passed in 2.65 seconds. The covered fixtures include crossed variance-components Satterthwaite intervals, familywise null-exclusion aggregation, and prespecified H-F1/H-F2/H-F3 comparison metadata.
- This does not rerun the synthetic calibration campaigns or establish Qwen effect sizes, official-test performance, independent confirmation, or statistical guarantees beyond the documented DGP limits.

## 2026-12-06 local development evaluation approval gate

- Closed a direct CLI gap: `eval --split dev --execute` previously bypassed the durable researcher approval ledger. The CLI and dry-run matrix now accept only the fixed seed-101 minimum four-arm, one-shard development evaluation in a dedicated `local_minimum_dev_eval` scope. Each 2,700-second job is reserved in order; retries, unsupported development shards, and other conditions fail closed. Confirmation test plan/hash handling remains separate.
- `pytest tests -q`: 225 passed in 26.62 seconds on the WSL local-CUDA Python environment. Added direct fixtures for all four accepted local eval stages, rejection of CPU/incorrect command conditions, ordered ledger reservations, and a complete terminal ledger audit (`tests/test_approval_budget.py`: 16 passed in 0.90 seconds). These tests use CPU fixtures and synthetic ledgers only; no pretrained Qwen load/forward/generation, Colab session, or Drive operation occurred.

## 2026-12-06 local evaluation deadline and provenance repair

- Source audit found the documented CPU FP32 sensitivity override accepted per-job limits above 2,700 s, but `approval_budget.reserve()` still required the fixed 2,700 s reservation. Thus any extended CPU job failed before evaluation. The local evaluation scope now persists one `local_eval_job_seconds` value across all four ordered arms, includes it in remaining wall-clock reservations, checks it against each ledger entry, and rejects changing the deadline after scope creation.
- Completed extended jobs are audited against `run.json` (CPU device, FP32 evaluation dtype, exact job deadline), `environment.json` (CPU device), `summary.json` (FP32 evaluation dtype), plus the existing terminal status and approval-ledger identity. Dev eval `run.json` now writes its approval reference/stage/ledger path/entry; these fields had been omitted, making terminal ledger audit fail. The test uses an extended 3,600-second synthetic job; this is a schema/fixture check, not a measured runtime or recommended budget.
- RUNBOOK had pointed to nonexistent `configs/f3.minimum.optimized.json`. Local instructions now select the exact `checkpoint/config.json` packaged in the checksum-verified handoff, avoiding config drift.
- Current WSL CPU-only Qwen suite: 281 passed / 31.69 s. `compileall` and `git diff --check` passed. No model/data acquisition, CUDA operation, Colab runtime, training, or evaluation was performed. WSL CPU performance and the required per-job duration remain unmeasured.


- Re-ran the full suite on code HEAD `9a99c11`: `pytest tests -q`, 225 passed in 27.73 seconds. The Notebook F1/profile/minimum-training sequence was cross-checked against the fixed CLI reservation stages. No Colab, pretrained Qwen, or CUDA model operation was run.


## 2026-12-06 dataset completion marker and handoff provenance

- Injected an audit-write failure during synthetic train/dev preparation and verified that no completion manifest is published. Notebook 03 now refuses reuse without the dedup audit and selects a new tagged attempt for partial data.
- Handoff now carries the duplicate audit and independently checks it exists, compares archived run/data manifests, and hashes both archived split bytes against their manifest. WSL full suite: 228 passed in 28.30 seconds; affected suites: 51 passed in 2.98 seconds. All data/model contents were synthetic fixtures; no external dataset, Qwen weights, Colab, or CUDA workload was accessed.


## 2026-12-06 independent handoff model/data identity validation

- Handoff verifier cross-checks the run/config/checkpoint hash, selected optimization profile/decision/config tuple, pinned model and tokenizer revisions, dataset revisions/counts, run/data manifests, and actual controller/SFT artifact bytes. Handoff/timing suites: 28 passed in 0.66 seconds; full WSL suite: 228 passed in 28.30 seconds. Tests use synthetic artifacts only; no external data/model or GPU was accessed.

## 2026-12-06 current HEAD CPU/fixture recheck

- At commit `e78796d0fe14568f660f7c4ab1207520550b7f0b`, ran `CUDA_VISIBLE_DEVICES= /home/user/.venvs/ic-swpl-local-cuda/bin/python -m pytest -q tests` from WSL against the current checkout: 247 passed in 32.77 seconds.
- CUDA was hidden for the command. This verifies the offline CPU/fixture suite only; it does not establish Qwen weight loading, CUDA integration, Colab/Drive behavior, performance/VRAM, training, or model quality. No model or dataset was downloaded and no GPU session was requested.

## 2026-12-06 Qwen3-4B preparation

- Added six isolated Qwen3-4B smoke/minimum/full-development configs, all pinned to HF commit `1cfa9a7208912126459214e8b04321603b3df60c`; retained all 0.6B configs. HF `git ls-remote` returned this exact `main` commit. Its official [config](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json) reports 36 layers, hidden size 2560, intermediate size 9728; [model metadata](https://huggingface.co/Qwen/Qwen3-4B) reports 4,022.5M parameters and Apache-2.0.
- The 4B minimum offline plan succeeds: 10 updates, 40 micro-forwards, 384 planned dev-scoring requests, upper bound 12,288 generation forwards. Estimated serial hours and USD remain null because no measured per-update/request timing was supplied; tensor byte estimates explicitly are not additive peak VRAM or a fit guarantee.
- WSL CPU/fixture suite after these changes: 249 passed in 33.43 seconds with `CUDA_VISIBLE_DEVICES=`. Related notebook/config tests were 27 passed. The six-hour budget arithmetic was tested at exactly 21,600 total seconds, 9,000 job reservations, 11,700 setup allowance, and 900 shutdown reserve. No Colab runtime, model/data, CUDA, or GPU resource has been started/accessed in this preparation step.


## 2026-12-06 Colab allocation attempt

- From WSL, authenticated CLI `colab --auth=adc whoami` returned exit 0; the researcher confirmed the account. Requested one new dedicated L4 session under the six-hour scope at Unix start `1796538858` / 2026-12-06 06:34:18 UTC.
- Colab returned `Allocation refused (precondition failed)`. Read-only status for that exact newly requested session returned `Session not found`. This is evidence that the requested session was not created; no other session was enumerated or touched.
- No GPU runtime, model/data download, CUDA call, experiment, evaluation, or checkpoint resulted. No accelerator fallback or retry was attempted. The run scope timestamp/reference is preserved as consumed and must not be reset/reused.


## 2026-12-06 Qwen3-4B static workload plan

- Ran `src.planning` offline for `f3.minimum.4b.json` and `f3.4b.json`, with CUDA hidden and no model/data access. Saved reports plus config SHA-256 and the explicit budget assumptions in `plans/qwen3-4b-static-plan.json`.
- Minimum plan: 10 optimizer updates, 40 micro-forwards, 384 planned local development-scoring requests, generation upper bound 12,288. Normal development plan: 1,500 updates, 24,000 micro-forwards, 15,360 local dev requests, generation upper bound 491,520; it is excluded from the current six-hour GPU scope.
- Target matrix: 24,903,680 coordinates (7.9167x the retained 0.6B target); target BF16 tensor 49,807,360 bytes; FP32 full-coordinate noise tensor 99,614,720 bytes. These are per-tensor sizes, not additive peak VRAM. Planner correctly leaves serial hours and USD null without measured rates.


## 2026-12-06 post-plan commit regression check

- At HEAD `8dd9991f874ca41dfdd61f314f00118383c8f41c`, reran `CUDA_VISIBLE_DEVICES= /home/user/.venvs/ic-swpl-local-cuda/bin/python -m pytest -q tests` from WSL: 251 passed in 30.80 seconds. This is an offline CPU/fixture check only; no Colab, Qwen, data, or GPU was accessed.

## 2027-01-01 Windows and WSL offline regression

Windows CPU, Hub and datasets offline, CUDA hidden: 501 passed, 4 skipped. The skips cover symlink creation and POSIX signal behavior.

WSL Ubuntu CPU, Hub and datasets offline, CUDA hidden: all 43 tests covering resume, job watching and artifact transfer passed in 92.15 seconds with no skips. This exercises synthetic interrupted/uninterrupted training and operating-system behavior including process-group shutdown and artifact handling. Production Qwen interruption/restart, GPU determinism and Drive durability remain unverified.
Tested commit: cec55c6d24cb63f206bfa2dbc30bbf10c09a906d.

## Qwen3-0.6B local CPU forward check

The [fixed snapshot receipt](results/qwen3-0.6b-local-model-receipt.json) and [FP32 forward check](results/qwen3-0.6b-cpu-forward.json) record one synthetic prompt, seed 101 and four CPU threads. The check loaded the pinned local snapshot through Transformers, froze the base and used the repository Harness with configs/f3.minimum.json in FP32. The target logits were bitwise identical at zero perturbation. A single nonzero weight draw stayed within the cap, the bound tensor identity stayed fixed across three generation forwards, cached and uncached greedy token sequences matched, and the target weight hash was unchanged. Training and Colab CUDA validation remain outstanding for this series.

The [FP32 and BF16 gradient check](results/qwen3-0.6b-cpu-gradient.json) used four local CPU threads and one synthetic supervised prompt. Both paths gave finite, nonzero controller gradients and no gradient or hash change in the base model. Switching the reference answer while preserving the prompt and random stream left the sampled weights identical. Changing the prompt under the same random stream altered the sampled weights. Approximately 17.53% of weights retained their base value in the observed BF16 draw. Both draws stayed within the configured absolute cap. The record includes the coordinate-sampled rounding audit. No optimizer updates ran.
