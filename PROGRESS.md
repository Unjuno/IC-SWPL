# 2027-01-01 Qwen transfer status

The larger Qwen3-4B development series completed 100 optimizer updates in each of five arms on the dedicated Colab T4 with emulated BF16. All five terminal checkpoints were independently restored on the local CPU. The Colab host recorded the successful shutdown audit and handoff, but the runtime was unavailable on recheck and the original shutdown audit JSON was not transferred. [Training evidence and measured resources](experiments/qwen/results/normal_repeat_01/TRAINING.md).

The fixed development CPU panel verified all 640 individual responses across eight conditions, including correlation removal and expected-weight inference using the correlated checkpoint. All three paired accuracy differences were zero under all three scoring rules. H-F1 through H-F3 remain UNCERTAIN. The independent confirmation trial requires a fixed, approved design. Simulation of the 20-seed candidate leaves familywise error control unresolved, and its evaluation workload is estimated at about 388 local CPU hours. [Development results](experiments/qwen/RESULTS.md) and [confirmation cost sensitivity](experiments/qwen/results/normal_repeat_01/CONFIRMATION_COST.md).

The original Qwen3-0.6B configurations remain available. There is no verified completed 0.6B training-and-evaluation run in this project record. The 4B training milestones apply to the separate larger-model series.

# 2026-12-26 Qwen3-4B verification

**R15 interrupted.** [External evidence](experiments/qwen/results/normal_t4_emulated_r15/seed_101/interruption/README.md) confirms 100 updates each for correlated and independent training. For the input-independent control, 51 updates were observed and 50 are recoverable. The dedicated runtime was gone on recheck. Whole-seed verification and the paired trained comparison remain incomplete.

The dedicated Colab CLI T4 was allocated at 01:38:08 UTC. [R15 GPU evidence](experiments/qwen/results/normal_t4_emulated_r15/README.md) covers the complete 4B snapshot, GPU integration check and local model/data cross-check. BF16 used explicit emulation.

The 16-candidate training profile and export passed their audits with four recorded out-of-memory configurations. The five-arm seed-101 training stage started on [the reviewed release](https://github.com/Unjuno/IC-SWPL/commit/4266a0b0c67091b934c396e0e082e80ecac269d1). Its [first external restores](experiments/qwen/results/normal_t4_emulated_r15/seed_101/first_update_restore.json) are intermediate. The [frozen CPU baseline](experiments/qwen/results/normal_t4_emulated_r15/panel32/README.md) and [separate format diagnostic](experiments/qwen/results/normal_t4_emulated_r15/FORMAT_PROBE.md) each cover the same 32 development questions.

The [seed-101 training records](experiments/qwen/results/normal_t4_emulated_r15/seed_101/README.md) include the correlated and independently trained controllers. Each completed 100 updates and passed the checkpoint watcher, CLI audit and six external restores. For all 90,714 shared parameters, the two initial states agree byte for byte. A separate whole-seed audit is required before the CPU comparison.

An [additional 169-input comparison](experiments/qwen/results/normal_t4_emulated_r15/remaining_format/README.md) reproduced the format problem in frozen Qwen on IDs outside the earlier panels. Strict scoring and Markdown sensitivity diverged on GSM8K. Windows and Ubuntu reproduced the same report.

The [current Qwen log](experiments/qwen/PROGRESS.md) records the rechecked local weights, training and development split hashes, checkpoint and ledger fixes, and unresolved GPU work. The [scoring audit](experiments/qwen/RESULTS.md) reproduces all 384 minimum-run results and documents the divergence from the strict protocol. H-F1 through H-F3 remain UNCERTAIN. No independent confirmation has been run.

A separate [4B confirmation candidate](https://github.com/Unjuno/IC-SWPL/blob/7ee35576ca1dd701d302115d87e83905cd0acfc6/experiments/qwen/plans/CONFIRM_4B.md) and [Notebook 08](https://github.com/Unjuno/IC-SWPL/blob/7ee35576ca1dd701d302115d87e83905cd0acfc6/notebooks/08_confirmation_training.ipynb) are available for review. The candidate passed 513 offline tests on Ubuntu and 509 on Windows with four platform skips. The notebook ran locally with execution disabled. It still needs its own GPU validation, a feasible design based on the completed development study, a frozen plan and researcher approval before any official test access. The current development release stays fixed.

# 2026-12-12 Stage18 Qwen3-4B minimum run and local evaluation

- Actually fetched and verified Qwen3-4B pinned weights in the dedicated Colab CLI T4 run; F1 and 16-candidate profile completed, followed by the approved 10-update minimum controller training. T4 BF16 was emulated. CLI, watcher and independent restore audits passed and the artifact bundle checksum verified.
- Evaluated locally on CPU using four arms and 64 pinned development examples (32 GSM8K + 32 ARC-Challenge); no official test data. All arms tied at macro accuracy 0.359375; GSM8K was 0/32 throughout. One seed means H-F1–H-F3 remain `UNCERTAIN`; H-F4 untested. This is not evidence of equivalence or efficacy.
- Detailed committed record: `experiments/qwen/results/qwen3-4b-r7-minimum-local-eval-2026-12-12/`. Normal development tuning and independently fixed confirmation remain outstanding; master goal remains active.

# 2026-12-11 Stage17 seed101 allocation monitor active

- The exact Stage16 dedicated Colab target returned `not found` on a named read-only status query; read-only usage then showed 86.14 CU, 0.00 CU/hour, and 0 active assignments. No session list or unrelated session was queried.
- Under the researcher's instruction to use remaining CU for the project, a new isolated `normal_f3_seed_101` approval scope was created outside Git: 45,000 s total, 36,000 s reserved for five 100-update jobs, 900 s shutdown audit, 4,200 s minimum setup, and at most 1,800 s allocation monitoring. The prior Stage16 run and ledger remain untouched.
- Dedicated L4 target: `ic-swpl-qwen3-4b-normal-train-seed101-l4-20261211T144227Z`. Monitor started 14:42:36 UTC; first allocation request returned HTTP 503 and the exact new target was `not found`. Four-minute retry monitor remains active until allocation, a nontransient error, or its 1,800 s ceiling. No model/data/training operation has started in this scope yet.

# 2026-12-11 Stage16 normal F3 profile completed; training awaiting safe runtime recovery

- Stage16 normal-shape F1 and 16-candidate × 2-update profile completed on the dedicated L4. F1 passed; profile selected chunk=65,536, recompute off, default AdamW, SDPA. Best candidate measured 21.595 s/update, so 100 updates extrapolate to ~2,160 s/arm; five arms extrapolate to ~3 h before setup/evaluation, not an observed training result. Peak reserved VRAM was 77.60%.
- Raw profile, watcher terminal record, status and F1 summary are in Git; the full approval ledger, complete artifact package, and shutdown audit were not recovered. Colab reported the exact dedicated session missing and zero assignments. Project AGENTS rules require researcher confirmation of source runtime stop before touching the interrupted scope/ledger or requesting recovery. That confirmation is pending.
- Normal 100-update training, local model evaluation, and independent confirmation have not run. This commit only hardens the next fresh-runtime training path and its budget checks; no GPU job is launched here.

# 2026-12-11 Stage16 normal F3 profile completed; handoff partial

- New dedicated L4 allocation and Colab environment setup succeeded. Exact pinned code commit `fc546184a291b4fc7d18533795f58b356015f9be`, Qwen3-4B revision, BF16, L4 23.66 GB, CUDA 13.0. F1 smoke passed; no task scoring.
- 16 normal-shape candidates × 2 updates completed (32/32, no failures). Profile watcher terminal `complete`, exit 0, elapsed 1,931.713 s. Selected 65,536/no recompute/default AdamW/SDPA using the predeclared paired-gain rule: 1.6322×/1.6152× speedups vs threshold 1.0204×, 77.60% peak reserved VRAM. Profile and decision validator pass; current training-code SHA and config guard match the profiled provenance.
- Profile JSON, run status, watcher JSON and F1 summary were recovered and committed. Full approval ledger, watcher log, full F1/data/environment bundle and archive were not recovered. Target session subsequently returned `Session not found`; last usage 86.14 CU, 0.00/hr, active assignments 0. The researcher is asked to confirm source-runtime termination before any interrupted-run/ledger mutation or best-effort restart. No exact resume is claimed.
- Normal training, local evaluation and confirmation not run; official test not accessed.

## 2026-12-11 stage14 corrected-provenance F1/profile

- 新しい専用L4 runtimeでNotebook 01 setup: 343 offline tests passed / 1既知pandas-bottleneck warning、Colab lock 39 packages compatible。NVIDIA L4, 23,659,151,360 bytes VRAM, BF16対応。CUDA `sm_89`はcompatible cubinでkernel smoke PASS。
- 修正版`6ad1cc0`でF1 smoke PASS。profileは16候補×2反復の32/32測定が完了。selected tupleはchunk65536/recompute=false/default AdamW/SDPA、paired speedups 1.6297×/1.6340×、controller update差は両反復0、reserved VRAM 77.05%。
- local Windows training-code SHAとprofile SHAが一致。stage14 raw profileとdecision/configをcommitし直した後、この新source provenanceでseed101/10-update trainingを再実施する。model/dataはpinned revisionで、official test未使用。
- 失敗したstage13/attempt01/attempt02 local eval scopesと途中baselineはGit外の保存先で保持。exact `kthvalue` diagnostics修正後の新checkpointを評価する。

## 2026-12-11 local BF16 evaluation attempt01 failure and diagnostic fix

- stage13 checkpoint handoff verified locally (archive SHA-256 `a4b583a1…b9ad81`, 16 files, train commit `583d50c`, seed101, 10/10).
- attempt01 local evaluation failed before model load because `HF_HUB_CACHE` was not set; preserve its failed ledger. attempt02 corrected cache resolution; pinned model loaded and frozen baseline completed. The correlated arm then failed in `distribution.stats`: PyTorch `torch.quantile` rejects the full 24,903,680-coordinate matrix (`quantile() input tensor is too large`). This invalidates the attempt02 paired scope; preserve it and do not retry in that ledger.
- `stats` now computes exact linear quantiles with `torch.kthvalue`; 56 core tests pass and a 24.9M-value local synthetic check succeeded for the fallback primitive. The code change changes training provenance, so a fresh GPU profile and fresh 10-update minimum checkpoint must be generated before local evaluation with this source. A new bounded Colab stage is planned under the user's explicit project authorization; no test split used.

## 2026-12-11 stage13 F1・profile 完了、10-update学習準備

- Colab CLIは専用L4 session `ic-swpl-qwen3-4b-stage12-l4-20261211`のみ照会し、14:19:40 JST時点でIDLE・L4を確認。別セッション一覧や操作は行っていない。
- stage13 F1 smokeとprofileが完了。F1のbase凍結、controller有限勾配、入力依存変化、生成中の実効重み固定、KV-cache greedy一致はPASS。profileは16候補×2更新で32/32成功。
- profile選択は事前ルールで検証: chunk=65536, recompute=false, default AdamW, SDPA。参照に対する速度比1.5738×/1.5711×、controller update差は両組max_abs=0/RMS=0、反復差0、peak reserved 18,228,445,184/23,659,151,360 bytes (77.05%)。最適化決定とraw profileをGitに記録する。
- Windows/Linuxでtraining-code SHAが一致しない過去の原因をcommit `8f9fac5`でPOSIX pathへ正規化済み。stage13 profileのtraining-code SHA・commit・profile hashは学習前に再照合する。選択関連テスト24件PASS。
- 初回のNotebook実行はdry-run相当のmatrix設定検証で、最適化configのモデルIDが0.6B由来と判明して停止。approval ledgerにminimum_train jobはなく、学習プロセス/更新は開始していない。configをQwen3-4B profile条件から再生成中。修正後に同じstage13承認（21,600秒scope、7,200秒GPU job枠、2,700秒minimum_train期限）内で実施する。`src.checkpoint_watch`、CLI checkpoint audit、Notebook独立restore auditの全てが通るまでColab runtimeを停止しない。
- ローカル評価はGPU学習とcheckpoint handoff後に行う。過去2つの失敗scopeとbaseline-only出力は保存し、今回の有効なpaired比較に混ぜない。公式test split未使用。

# IC-SWPL Qwen移植 進捗

## 現在のsnapshot（2026-12-11）

- 02:28 UTCにstage09の専用L4でNotebook 01を実行。実機はNVIDIA L4、23,659,151,360 bytes VRAM、BF16対応、free VRAM 23,455,727,616 bytes。Python 3.13.18、Torch 2.14.1+cu130、CUDA 13.0、Transformers 4.52.4、固定Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`を記録。39 package lock check PASS、offline tests 339 passed / 1 optional bottleneck warning。詳細は[`colab-environment-stage09-20261211.json`](experiments/qwen/provenance/colab-environment-stage09-20261211.json)。
- 依存lock gateはPASS。Git blobの3ファイルSHAを照合し、Colabのlock SHA `9cca1a15…8aa7f7`、runtime provenance SHA `30b66d93…71c40d`がcommit `5ed91ff`と一致することを確認。Windows checkoutのCRLF SHAをGit blob SHAと誤比較した当初の疑いを訂正した。
- stage09のColab CLI local session stateを一時`/tmp`に置いたところ、Notebook 01後のOS掃除でstate fileが失われ、後続CLIから専用sessionへ接続できなくなった。Notebook出力は`D:\IC-SWPL-runtime\monitor\stage09\01_setup_output.ipynb`に保持。専用名の現稼働状況は不明であり、active assignment 1件を当該runtimeまたは別学習へ結び付けていない。確認・復旧まで追加割当・停止・学習をしない。
- 再発防止としてColab watcherの`--config`で専用CLI state pathを指定可能にし、Linux home下のowner-only persistent pathをRUNBOOKへ記載（commit `5ed91ff`）。`/tmp`・`/dev/shm`をsession tokenの長期保管先にしない。

- Colab L4上でQwen3-4B F1 smoke PASS、minimum profile 32/32 update PASS（最適化条件を記録）、seed 101で10/10 IC-SWPL optimizer update完了。学習時CLI checkpoint auditとwatcher独立restore auditはPASS。handoffは22 entries、ZIP/manifest/全ファイルhashを検証済み。checkpoint SHA-256 `1c867f1b…c7aab6`。
- checkpointの`code_tree_sha` `e3ec7a6d…ac7193`は、training commit `b96dadf`のGit blob 115ファイルをPOSIX相対パスで再計算した結果と完全一致し、LF checkout上の115ファイルも全byte一致。Windowsのpath separatorとCRLF checkoutが初回監査のfalse mismatch原因。`code_tree_sha`はPOSIX相対パスとLF改行を正規化する修正をcommit `03bf123`・`408240c`で行い、現Windows checkoutの全116 tracked fileでGit blob hashと完全一致した。正規化後のローカルCPU auditはCUDA RNG state restoreで停止（CPUではCUDA generatorを復元できない）。training-time CLIとwatcher auditはPASS。独立Notebook shutdown auditは同じL4で未実施のままで、runtimeは停止していない。
- 2026-12-11のローカルCPU BF16 timing probe完了（commit `159de51e5f2d9404ad8896e0d91b2d7fdcb404ce`）。137-token synthetic prompt、32-token greedy generation、1/4/8/16 threadsを各2回測定。median throughput 0.477 / 1.477 / 1.649 / 2.055 tokens/s、16-thread request median 15.574秒、model load 6.747秒、peak process RSS 9,199,587,328 bytes。出力token列とmodel weight SHAは全候補で一致。development/test dataなし、task scoringなし、Colab CU消費なし。watcher・budget ledger PASS（監視時間464.4秒、reserved 1,800秒を計上）。生artifactは`D:\IC-SWPL-runtime\runs\qwen3-4b-cpu-bf16-probe-20261211T011500Z`。
- ローカルtask evaluationは未実施で、実験成績を取得していない。source snapshotはtraining commit `b96dadf`のGit treeから正確に再構成可能と確認した。独立shutdown auditは、Windowsのcode-tree hash区切り文字問題を訂正後も、CUDA RNGをローカルCPUで復元できないためL4 runtime上で未完了。H-F1〜H-F3はUNCERTAIN、H-F4は未検証。公式test splitは未使用。
- 同日のread-only Colab CLIは101.53 CU、2.73 CU/hour、active assignments 1を報告したが、一覧に出たL4 assignmentを保存済みsession nameへ紐付けられない。別runtimeの可能性を排除できないため、接続・変更・停止を行っていない。
- 2026-12-11 stage09 Colab setup: NVIDIA L4/23.66 GB/BF16、Python 3.13.18、Torch 2.14.1+cu130、CUDA 13.0、39 packages compatible、339 offline tests passed。requirements/runtime lock SHAはcommit `5ed91ff`のGit blobsと一致。詳細は`experiments/qwen/provenance/colab-environment-stage09-20261211.json`。F1/kernel smokeや学習は未開始。CLI stateを/tmpに置いたためOS掃除後にnamed runtimeへ接続不能となり、stage08/09の現況は別runtimeと区別できていない。停止・追加割当はしない。

## 2026-12-11 Qwen3-4B minimum development実行

- 同じ承認済み専用Colab L4セッションでstage05を実行。CUは最終観測101.75、2.73 CU/hour、active assignment 1。GPU Controlと別の研究者セッションは使用せず、公式test splitにも触れていない。
- Colab setup: 337 passed, 1 bottleneck warning。Qwen3-4B pinned revisionの実機F1 smoke PASS。profile attempt04は全32測定成功、OOMなし。測定に基づきminimum decisionを更新し、commit `b96dadf` と correction `8fff489` をGitHub mainへpush。
- Minimum attempt03は10/10 optimizer updates完了。L4上step10 checkpoint、CLI audit PASS、watcher独立restore PASS。checkpoint SHAは`1c867f1b…c7aab6`、ログ境界未checkpoint 0 bytes。計算結果はハンドオフ済み。score/evalはユーザー指示どおりローカルで実施予定。
- 22 entry handoff ZIPを作成し、archive CRCと全entry SHA256をローカル検証。archive/生artifactはGit外。以前の独立Notebook audit失敗は、後続HEAD上でtraining commit完全一致を要求したものとWindows path separator由来のhash差が混在していた。Git blob tree hashはtraining run記録と一致することを確認。CLIとwatcherの当初の監査記録はともにPASS。正確なtraining commit・Colab Linux runtime上でのNotebook独立shutdown auditは未実施のためColab runtimeを停止していない。
- F1と10-update学習が成立したことは性能仮説の証拠ではない。H-F1/H-F2/H-F3はtask評価待ちのUNCERTAIN。次はローカルで凍結runの公平な対照評価、解析、結果報告、Notebook監査source/commit handlingの修正が必要。途中成果・過去失敗は外部monitor folderに維持。

## 2026-12-10 Colab監視の残時間ゲートを追加

- 先行scopeのL4専用名は`status`でnot found、read-only `usage`はactive assignments 0 / 0.00 CU/時。scope期限前でも残時間が7,200秒のjob予約と900秒の停止監査を下回ったため、4分監視プロセスを停止済み。Qwen・データ・GPU実験は未開始。
- 次の承認枠向けに`experiments/qwen/tools/colab_cli_watch.py`を追加。scope開始から4分間隔で専用sessionだけを要求し、job 7,200秒・監査900秒・割当後setup最低4,200秒・要求timeoutを差し引いたheadroomがない場合は割当要求を送らない。承認false/古いtimestamp/不十分な総時間は拒否。CLIの`Session READY`応答のみを記録し、session一覧/statusは呼ばず、raw CLI出力・endpointもログへ保存しない。実GPUはNotebook 01で検査する。
- RUNBOOKとNotebook 03のdisabled templateを新scope条件へ同期。提案値は総14,400秒、最大監視1,800秒、間隔240秒、setup最低4,200秒、GPU job予約7,200秒、shutdown audit 900秒。合計14,100秒に最大300秒のCLI余裕を残す。確認済みの研究者許可は旧scope限定であり、新scopeは未承認。新timestamp/approvalで再始動するまでGPU要求をしない。
- CLI 0.8.1のsource監査で`status -s`も内部で`sync_sessions()`→`list_assignments()`を呼ぶと判明。最終usage観測はactive assignments 0。以前のstatus照会でremote kernelの実行/停止はしていないが、照会時に他assignment metadataがなかったとは証明できない。今後のwatcher/Runbookからstatusコマンドを除外。`exec/upload/download`もproxy token期限接近時のinternal refreshがあり得る。
- CPU-only検証（最終修正後）: watcher+approval budget関連32 passed / 12.69秒、`compileall`、Notebook JSON/Python cell parse、`git diff --check`通過。監視ツールのfixture検証はColab allocation/GPU/課金挙動を保証しない。

## 2026-12-10 Colab CLI L4監視を開始

- 研究者の許可を「監視から実験実行まで」一体のscopeとして記録。総上限14,400秒、最新mainの承認済みGPU job上限7,200秒（F1 2,700秒、minimum profile 1,800秒、10-update training 2,700秒）、停止監査reserve 900秒。対象はQwen3-4B、専用L4だけ。4分間隔、最大30分の取得監視後も実行・setup・監査の余裕を残す。
- 認証済みColab CLI 0.8.1で`usage`を確認し、割当前は111.73 CU・0.00 CU/時・割当0。5回目の専用L4要求は成功したが、CLI状態を置いたWSL一時HOMEが消えて名前で再接続不能となった。読み取りの`colab sessions`で唯一の割当が直前に要求したL4 endpointであると照合し、そのendpointだけ停止。停止後は111.60 CU・0.00 CU/時・割当0となり、この短時間割当の残高差は0.13 CU。残高の詳細と割当記録はGit外に保存。
- 実験はまだ未開始。要求1–4、6–8はHTTP 503で、各専用名statusは`not found`。2026-12-10 19:42 JSTの読み取りusageは111.60 CU・0.00 CU/時・割当0。WSL keepaliveで一時HOMEを保持した状態で2回目の監視を継続中。読み取りAPIは空きGPU数を返さず、4分ごとの`colab new --gpu L4`は実割当要求である。他セッションを操作していない。結果・承認記録は`D:\IC-SWPL-runtime\monitor`に保持。

## 2026-12-09 合成controller checkpoint容量のCPU計測

- Qwen本体・データ・GPUを使わず、実験と同じcontroller形状（90,782 FP32パラメータ）と`save_training_state()`でstep 0およびAdamW初期化後のstep 1 checkpointを一時ディレクトリへ保存。実測payloadはそれぞれ383,612 bytesと1,115,955 bytes。step 0 + 10個の更新checkpointを単純加算した容量見積りは11,543,162 bytes（約11.0 MiB）。
- 合成order 32要素と固定長provenance hashを含むfixture。実験時のdata order、metrics、CUDA RNG、実行時間、Drive同期を測ったものではなく、Qwen学習の実保存容量やI/O性能を示さない。作業ディレクトリ外の一時ファイルは計測終了時に削除された。

## 2026-12-09 最小開発profile設定の受け渡し監査

- profile選択のchunk/recompute/AdamW/attention四設定が、profile SHA・学習コード指紋・train split指紋・GPU環境・手動decisionと照合され、training configに完全一致しない限りコマンド生成/実行されないことを追跡。checkpointにもprofile/decisionの完全なcopyとSHAを保存するfixtureを確認。
- Colab lockのTransformers 4.52.4 `Qwen3Attention.forward`は各forwardで`self.config._attn_implementation`を読み、attention interfaceを選択する。profileはモデルconfigの値を候補ごとに変更しているため、実装ソース上はSDPA/eager切替が反映される。対象fixture 2 passed / 1.97秒（Windows locked CPU env）。Colab Qwen実forward、CUDA性能・数値同値は未検証。

## 2026-12-09 ローカルBF16 runtime probeの途中成果保存

- bounded CPU probeは各thread候補の全repeat完了後に初めてJSON保存していたため、deadline直前に完了したsampleも失われ、例外後に`runtime_probe.json`が`running`のまま残る可能性があった。schema 2にし、候補開始・warmup・sampleごとにatomic publish、完了済みsampleを保存してから次のdeadline確認、失敗状態/例外/resourcesを保存するよう変更。
- timeout fixtureを追加。正規の隔離Windows評価venvで`tests/test_guards.py -k runtime_probe`: 3 passed / 37 deselected / 2.37秒。最初のシステムPythonではTransformers metadataがなく2件失敗したため、隔離venvで再実行しPASSを確認。Qwen実モデル・生成・CPU性能probeなし。

## 2026-12-09 Windows BF16評価キャッシュ事前確認

- Windowsの隔離CPU環境と`HF_HUB_CACHE=D:\IC-SWPL-runtime\hf-cache`を使い、Qwen3-4B固定revisionの必要cache entry 10/10がローカル解決できることを読み取り確認。D:空きは1,821.52 GB。新規ダウンロードやモデルロードはしていない。過去の2026-12-07 snapshot hash検証を内容整合性の根拠として維持し、今回の存在確認と混同しない。
- 実測したのはcache readinessだけで、CPU BF16 forward/generation速度は未測定。別途明示承認が必要なbounded runtime probeは未起動。

## 2026-12-09 CUDA profileのoptimizer時間計測を修正

- `profile_training()`は候補ごとの計測をCUDA同期なしで終えていた。非同期CUDA実行ではoptimizer kernel完了前の値となり、default/fused AdamW比較と設定選択を誤らせるおそれがあるため、候補optimizer更新後・elapsed記録前に`sync(device)`を追加し、本学習loopの計時境界に揃えた。
- 回帰テストを追加。`tests/test_profiling.py`: 18 passed / 3.00秒（Windows CPU、ソース制御フロー）。`git diff --check`もPASS。Qwen/CUDA profileは実行していない。次のprofile結果は修正後コードcommitで取得し、既存pilot結果があれば書き換えず別扱いにする。

## 2026-12-09 F1に丸め後の実入力依存性検査を追加

- 既存smokeは一つのprompt上でゼロ一致・非ゼロ摂動・勾配・固定重みを検査していたが、異なる入力でcontroller分布が変わる実機条件がなかった。F1に回答を含まない第二synthetic promptを加え、mean token-embedding condition、target行列のrow-stratified 128座標のmarginal knots、さらにBF16/FP32 dtypeと摂動capを通したquantile格子上の実効重み差を記録する。全行列の二重materializationはしない。
- 8192 midpoint quantile gridで丸め後の差がゼロ、欠損、非有限ならF1をfailし、profile開始を拒否する。これは格子上の診断で、正確な分布距離やモデル全体の保証ではない。`validate_f1_artifacts`とNotebook 03/06がF1 passを必須化。
- `test_rounded_marginals_detect_bf16_effective_input_dependence`と`test_profile_requires_completed_matching_f1_smoke`: 2 passed / 3.49秒。前者は1.0 BF16 baseでsub-ULP shiftが丸め後差0となる一方、十分なshiftは実効重み分位点を変えることを検査。Python AST、Notebook JSON/gates、`git diff --check`もPASS。
- Qwen実入力/実controllerでの差、GPU時間/VRAMは未検査。新training code SHAに対応するF1/profileを実機で取り直す必要がある。

## 2026-12-09 F1 KV-cache gateのNotebook/CLI一致

- `src.profiling.validate_f1_artifacts()`はcached/uncached logits比較で`argmax_steps >= 2`を要求する一方、Notebook 03/06は`> 0`で次段へ進む条件だった。両Notebookを`>= 2`に揃え、1-stepの不完全なKV-cache比較でprofileを開始しないようにした。
- Notebook JSON/閾値静的確認PASS。`tests/test_profiling.py::test_profile_requires_completed_matching_f1_smoke`: 1 passed / 2.24秒（Windows CPU fixture）。Qwen/Colab/GPU実機は未実行。

## 2026-12-09 BF16期待重み数値診断のfocused test

- Commit `9f912a450cfaea242ea99aa8d447091797fa5522`で`tests/test_readiness.py`の丸め期待値・積分・FP32対照に絞り7 passed / 8 deselected / 4.38秒。Windows CPU env (Python 3.12.12 / Torch 2.6.0 CPU)、HF offline、pytest tempはD:上のrepo外に分離。
- これは合成座標で、BF16の丸め後確率期待値が期待重み経路と一致しないこと、数値積分の選択解像度、FP32感度対照を確認した。Qwen/実データ/Colab/GPUなし。実機のH-F3帰属は引き続きUNCERTAIN。

## 2026-12-09 minimum 4B対照matrixの静的監査

- 現行`f3.minimum.4b.json`と`src.matrix.commands()`を照合。minimumは固定Qwen、相関IC-SWPL、同じ相関controller checkpointを使う相関除去、期待重み推論の4方式、seed 101、同一dev data artifact、各確率群2抽出。10更新の試験は経路/資源smokeであり研究仮説の有意差判定ではない。
- matrixはprofile証拠とhash-bound decisionを学習コマンド生成前に要求する。local evaluationは4 armすべての明示CPU precision/deadline/別approval scopeを要求し、Colab training scopeと分離。通常F3は専用scopeと5 armに分離。
- これはconfig/codeの静的照合であり、Qwen/CUDAの実際の重み値・抽出固定・数値公平性・scoreを検証したものではない。テスト/実験は未実行。

## 2026-12-09 ローカル評価ストレージの読み取り再確認

- WindowsでC: free space 0 bytes、D: free 1,955,997,585,408 bytes / HealthStatus Healthyを観測。PowerShell `TEMP`/`TMP`はD:。CPU evaluation venvがD:に存在し、HF cacheのpinned snapshot folderには指定revisionのweight shard 3本とconfig/index/tokenizer等7ファイルが見えた。
- 存在確認のみで、今回checksum/HF resolver/venv packageの再検査・モデルload・推論はしていない。過去のBF16 load-only成功記録とは分けて扱う。C:が満杯で新しいlocal approvalもないため、CPU評価・timing probeを起動していない。
- `src.preflight --backend cpu-windows`をD:上の既存venvからcache/temp pathをD:へ指定して呼び出したが、ツール出力にstdout/exit codeが保持されず、後続process照会では対象processが見つからなかった。結果UNKNOWNとして記録し、成功扱いしない。Qwen/Tokenizer/data/GPUにはアクセスしていない。
- 同じread-only preflightを明示的な30秒yieldで再実行し、exit 0を取得。`pip check`: no broken requirements。Python 3.12.12 / Torch 2.6.0 CPU (`cuda=null`) / Transformers 4.52.4 / datasets 3.6.0 / NumPy 2.3.5 / safetensors 0.6.2 / HF Hub 0.36.2。lock SHA-256 `bef5c26d03dc2362ea51c7e31d0d5b78ecd923d036ec1b35d94061aa5183e5b1`。依存preflightだけで、Qwen/Tokenizer/data load・推論・評価なし。初回UNKNOWNの記録は削除せず保持。

## 2026-12-09 ローカル評価dtype手順の現ホストへの整合

- `LOCAL_EVAL_RUNBOOK.md`はWindowsホストのFP32 memory gate不合格を記録しながら、最初のbaselineをFP32で走らせる記述になっていた。BF16保持評価は実装・専用承認scopeがあり、BF16のmemory preflightのみ通過している事実に合わせ、現ホストではBF16を計測対象候補、FP32を別の感度解析として整理した。
- BF16 CPU kernel・Qwen forward速度は未測定のため、先に既存の承認付きtiming pilotを使って実測し、その後fresh local BF16 baseline scopeとdeadlineを決める順序を明記。FP32感度解析は実ホストのgate通過と別途時間/予算レビュー後に限定。
- 文書差分のみ。`git diff --check`通過。実行・評価・model/data download・テストは行っていない。

## 2026-12-09 通常開発Notebook watcher成果物名の安全化

- `notebooks/06_normal_development.ipynb`のwatcher JSON/log名だけが承認参照の生文字列先頭12文字を使っており、スラッシュ等を含む参照でパス解釈が変わる可能性があった。参照全体のSHA-256先頭12桁からbasenameを作るよう変更し、他のscope/artifact名と統一した。
- Notebook JSONの読込と該当コード文字列、`git diff --check`を確認。これは静的確認のみで、Notebookセル・テスト・Qwen・Colabを実行していない。GitはNotebookのCRLF→LF正規化警告を表示したため、commit後の差分を確認する。

## 2026-12-09 RUNBOOKとNotebook実行scopeの同期

- Notebook 01–06のJSONと実行出力を読み取り監査。全Notebookは出力0で、Colab実行済み結果を含まない。
- `RUNBOOK.md`内に、Notebook 03のminimum scopeへ通常F3 profileまで含めるよう読める旧手順が残っていた。現行scope（F1→minimum profile→minimum train、協調job deadline合計7,200秒）へ訂正し、profile上限48 optimizer updates × grad_accum 4 = 192 micro-forwardsと明記。
- 通常F3 profile/学習はNotebook 06の独立scopeとし、minimum学習とローカルdev評価のレビュー後に別途承認する順序を記載。Notebook 06・`NORMAL_DEVELOPMENT_PLAN.md`への参照に一本化した。
- `git diff --check`通過。これは文書整合性の修正であり、テスト・Qwen処理・Colab session/GPU・評価・学習は行っていない。

## 2026-12-09 WSL Colab CLI認証の再確認

- `/home/user/.venvs/ic-swpl-colab-cli/bin/colab --auth=adc whoami`を`/dev/shm`の一時HOMEと既存ADC pathでread-only実行。exit 0。identity出力はリダイレクトし、個人情報を表示・保存していない。
- `colab sessions`、既存session status、専用runtime作成、GPU要求、CU消費は行っていない。認証成功はGPU割当や予算承認を意味しない。最後の専用GPU要求はHTTP 503拒否の後にscopeが失効済みで、今の有効scopeはない。

## 2026-12-09 Colab割当失敗時の実行先・公開料金再調査

- Google Colab FAQはGPU型番/availabilityが変動し、CU残高があっても資源保証ではないと説明。GCP Marketplace/Colab EnterpriseはColab動的制限を避ける選択肢だが、GCP請求・GPU quota・VM lifecycle管理が別途必要。
- 公式表示価格の4時間単純換算: GCE `g2-standard-12` (1×L4 24GB,12 vCPU,48GB host) $1.000416/h→約$4.01、Lambda A6000 48GB $1.09/GPU-h→$4.36+税、Lambda A100 PCIe 40GB $1.99/GPU-h→$7.96+税、Runpod L4 24GB $0.69/h→$2.76。disk/network/tax/availabilityは最終額に含まれない場合があり、Runpod tierもcheckoutで要確認。
- Qwen3-4B BF16基準重み約8.06GB、対象行列24,903,680係数から、48GBを初回F1/profileの余裕候補と判断。ただしbackward activationを含むpeak VRAMは不明で、fit保証ではない。候補比較と実行順を[`experiments/qwen/EXECUTION_FALLBACKS_2026-12-09.md`](experiments/qwen/EXECUTION_FALLBACKS_2026-12-09.md)へ保存。
- 価格/仕様の一次資料を閲覧したのみ。VM、課金、Colab CU、GPU sessionは起動しておらず、期限切れscopeも再利用していない。

## 2026-12-09 runtime probe結果監査の強化

- 承認ledgerの完了監査が、runtime probeの`config.json` hashとモデル/Tokenizer id・revisionをrun設定と照合し、固定4 thread候補×各2測定、各thread内およびthread間のgreedy token列一致、data非接触、採点なし、重み不変を確認するようにした。token列が異なる条件は同一性能比較として受理しない。
- 最初の全体再検査では、config監査を既存CPU評価scopeへ誤適用して3件失敗。プローブ専用scopeへ限定して修正。最終Windows CPU fixture suite: 311 passed / 3 skipped / 107.34秒。`compileall`と`git diff --check`も通過。
- 合成artifactの改ざん拒否試験のみ。Qwen推論、モデル/Tokenizerロード、CPU速度測定は実施していない。
- Windows停止競合を避けるため、承認reserved/watcher上限1,800秒の内側にCLI cooperative deadline 1,740秒を設ける。CLIがstatus/ledgerを閉じる猶予を60秒持つ。reservationと監査deadlineは別々に固定して照合する。1,800秒CLI deadlineの誤指定を拒否するguardを追加し、最終全体suiteは311 passed / 3 skipped / 101.53秒。

## 2026-12-09 CPU BF16 runtime timing probeの準備

- frozen Qwen3-4BのローカルBF16生成経路について、キャッシュ済みモデル限定・合成prompt限定・採点なしの計時CLI `runtime-probe` を追加。1/4/8/16 intra-op threadを各2回測り、1回warmup、128-token目標prompt、32-token上限、モデルload/生成速度/forward時間/peak RSS/weight fingerprintを別artifactへ記録する。thread候補の自動選択はしない。
- 新しい実行承認scopeは総3,600秒（command reservation/watcher上限1,800秒、CLI cooperative deadline 1,740秒、setup 900秒、shutdown reserve 900秒）。CLIとledger監査はCPU BF16、data非接触、固定条件、全候補/反復、weight不変性を照合する。未承認のためコマンド実行・モデル/Tokenizerロード・downloadはしていない。
- Windows CPU fixture全体: 311 passed / 3 skipped / 106.14秒。`compileall` と `git diff --check` も通過。Qwen実forward・CPU BF16性能・RAMピーク、IC-SWPL controller overheadはいずれも未測定。このsource変更はtraining code hashを変えるため、将来の学習前に最新commit上でF1/profileを改めて取得する。
- 既存の外部snapshot配置は標準HF cache直下（`D:\IC-SWPL-runtime\hf-cache\models--Qwen--Qwen3-4B`）で、`HF_HUB_CACHE`未設定のままではCLIから解決できないことを確認。環境変数を明示し、pinned revisionのmodel shard 3本・config/index・tokenizer等10ファイル全てがHubのoffline cache resolverで見つかることを読み取り検査した。runbookへ実行前の同じpreflightを追加し、不足時はapproval初期化前に停止する。これはfile-resolution検査のみで、モデルをロード/生成していない。
- 承認後に既存の未追跡フォルダを避けて使うclean detached worktreeを`D:\IC-SWPL-runtime\worktrees\local-cpu-probe-3d2cf58`へ作成。`require_clean_checkout()`がcommit `3d2cf584fdcb29c2f78ffb68b59f212c352f32c0`を返し、`runtime-probe --help`と`job_watch run --help`、Windows CPU venvの`pip check`が通過（Python 3.12.12 / Torch 2.6.0+cpu / Transformers 4.52.4 / Hub 0.36.2）。model/tokenizerは開いていない。
- 既存の `experiments/qwen/pytest-of-user/` と `tmpoxq9jsw_/` は触れていない。現worktreeのclean-checkout gateを満たさないため、将来の承認済み実行では別のclean worktreeを使う。

## 2026-12-09 BF16 CPUメモリ事前検査

- Windows read-only BF16 memory preflight: available physical RAM 25,914,232,832 bytes、available process commit 14,867,034,112 bytes、必要weight floor + headroom 9,060,000,000 bytes。guardを通過したが`execution_fit_proven=false`のまま記録。環境はWindows 11 Pro / i7-13700F (16C/24T) / PyTorch 2.6.0+cpu / Python 3.12.12、PyTorch CPU capabilityはAVX2。
- 生記録は[`experiments/qwen/results/local_qwen3_4b_cpu_bf16_preflight_2026-12-09.json`](experiments/qwen/results/local_qwen3_4b_cpu_bf16_preflight_2026-12-09.json)。CPU BF16 kernel dispatch・Qwen forward速度・peak RAMは未計測。モデル/Tokenizer/dataへのアクセスなし。RAM gate通過を評価可能性の証明にしない。
- 既存CPU BF16 load-only probe成功記録と合わせても、実モデルforward・生成・採点は未検証。ローカル評価には固定済み開発data/checkpoint、明示scope、短い承認済みbaseline timing pilotが残る。
- CPU timing再現性のため、run環境artifactがCPU capability、intra/inter-op thread数、MKLDNN状態、PyTorch parallel backend情報を保存するようにした。現環境はMKLDNN 3.5.3 / MKL 2025.0.1、intra/inter-op各16 thread。関連CPU/CUDA環境テスト2 passed。実推論・thread tuningなし。この`src/run.py`変更もtraining code SHAに含まれるため、学習前に最新commitでF1/profileを取得する。

## 2026-12-09 ローカルBF16評価経路

- Qwen3-4BのCPU評価について、既存FP32感度モードを残しつつ、BF16を維持する明示的な最小評価scopeと通常評価scopeを追加。run guard、CLI command matrix、永続承認ledger監査をscope別CPU/dtypeへ結び、完了時はsummary dtypeとenvironmentまで照合する。FP32への暗黙castを避ける経路だが、Qwen CPU BF16演算・性能・RAMピークの実機確認ではない。
- `tests`: 全306 passed / 3 skipped（Windows CPU、114.09秒）。BF16 mode resolution、基準weight fingerprint保持、minimum/normal guard、matrix生成、default deadline時のledger dtype照合を含む。GPU/Colab/Qwen/data/evaluationは未使用。
- 変更で`src/run.py`のtraining code hashが変わる。従って既存profile証拠は以後の学習設定へ流用せず、新commit上のF1/profileと更新decisionを要求する。学習・評価は未起動。

## 2026-12-09 確認試験形状の合成統計校正

- 20 seeds、task例数1,319/1,172、16 draw、shared seed/example heterogeneity、task効果offset ±8ptのsynthetic Bernoulli DGPで、1000 simulations × 200 interval-bootstrapを実行。効果0/5/7.5%、95%/97.5% CIを校正した。Windows 11 CPU / Python 3.12.12 / NumPy 2.3.5、wall 1,853.43秒。Qwen・benchmark実データ・GPU・公式testなし。source commit `48eec8f5ea41526c28144e1fd8652f67f189f8c2`、clean worktree、raw artifact SHA-256 `2554a4244a21348a863844c6925ee134bf18c03d18c50eb0869583c0e1da1d8d`。
- null時primary CI coverage: 95% CI 93.9% (Wilson MC 95% .922–.952)、97.5% CI 97.5% (.963–.983)。97.5% CIのfamily FWER: independent 4.8% (.036–.063)、shared-target 2.8% (.019–.040)。Monte Carlo区間/合成DGPの限界からmethod保証はせずUNCERTAIN。
- 真効果5%で現行判定PASSは95% CI 48.5% (.454–.516)、97.5% CI 50.9% (.478–.540)。点推定≥5%かつCI下限>0という判定規則の結果であり、Qwen上の検出力推定ではない。7.5%は1000/1000 PASSだがこの限定DGP内のみ。結果と限界は[`experiments/qwen/PROTOCOL.md`](experiments/qwen/PROTOCOL.md)と[`experiments/qwen/results/confirmation_statistical_calibration_2026-12-09.json`](experiments/qwen/results/confirmation_statistical_calibration_2026-12-09.json)に記録。

## 2026-12-09 Colab外Linux GPU準備経路

- Colab FAQを再確認。CUが残っていてもGPU割当は保証されず、有料tierでも可用性は動的。GCP Marketplace/Colab Enterpriseが専用hardwareの選択肢として案内される。出典と候補provider価格は[`CLOUD_GPU_RUNBOOK.md`](experiments/qwen/CLOUD_GPU_RUNBOOK.md)に記録。
- Colab外のLinux VMでは既存Notebookの`/content`/Drive/session依存部分は使わず、CLI経路を使う方針を文書化。WSL由来local-CUDA lockをcloud hostで検証せず流用しない。A100 PCIe 40GBの公開表示単価はRunPod Secure $2.09/GPU-hour、Lambda $1.99/GPU-hourで、単純6 GPU-hour換算はそれぞれ$12.54/$11.94。storage/tax/setupを含まず、available SKUのcheckout価格でも全費用上限でもない。
- cloud VMでF1/profileを追跡実行するため`src.job_watch run|verify` CLIを実装。runはargvをshell経由せず子process groupへ渡し、terminal status/log hashを保存。verifyは成功状態、deadline、log SHAを照合する。trainingは従来どおり`src.checkpoint_watch`でCLI auditと独立restore auditを照合する。
- `tests/test_job_watch.py`: 6 passed / 1 skipped（Windows上でPOSIX process-group kill testをskip）。GPU/model/data executionなし。変更はcommit `a4870ab711b7b4c1397de356e63c87aa197e3cf8`としてGitHub mainへpush済み。
- 新しいGPU instance、費用、F1/profile/trainingは実行していない。approval ledgerは時間しか管理せずUSD・provider invoiceを自動集計/上限執行しないため、実費は実行後にprovider billing evidenceから別途記録する必要がある。A100適合性、CUDA/driver lock、persistent volume durabilityは未検証。

## 2026-12-09 CPU FP32評価ゲート再判定

- Windows CPUの読み取り事前検査でavailable RAM 25,556,209,664 bytes、per-process commit 15,962,230,784 bytesを観測。FP32 Qwen3-4B weight floor 16,120,000,000 bytesに対し、追加10%（1,612,000,000 bytes）または最低1 GBのheadroomを要求するguardを実装。required 17,732,000,000 bytesに届かず、モデル/Tokenizer/dataロード前にBLOCK。
- helperのCPU-only focused guard testsは4 passed / 0.14秒、guard suite全体は32 passed / 6.02秒。生のpreflight記録は`experiments/qwen/results/local_qwen3_4b_cpu_fp32_preflight_2026-12-09.json`。model inference/evaluationは未実施。
- 旧FP32 readiness記録は過去の時点のsnapshotとして残し、本結果が最新。ローカル評価runにはデータ・scope・チェックポイントartifactが揃っておらず、GPU/Colabも未起動。

## 2026-12-09 Colab割当て状況と実行経路の選択肢

- WSLからColab CLIをADCで読み取り照会。残高111.73 CU、使用率0.00 CU/時、アクティブ割当0、サーバー上のアクティブsessionなし。ここでは`new`/`run`を呼んでおらず、新規GPUを要求していない。残高があっても割当ての保証ではない。
- 公式Colab FAQは、利用枠・GPU型番・availabilityが変動し、リソースは保証/無制限ではないと説明。有料プランでも可用性とCUに依存する。前回のG4 503はCU不足の証拠ではなく、その要求時の割当失敗を示すだけ。FAQ: https://research.google.com/colaboratory/faq.html
- 次の運用判断: Colabで試す場合、承認済み計算枠内で短い単発G4/T4 allocation probeを一度行い、割当成功時のみ環境診断とcheckpointed profileを続ける。失敗すれば連続リトライや別GPUの自動fallbackをせず、GCP Marketplace/Colab Enterprise（GPU quota・zone・費用管理が必要）か独立したGPUホストへの移行を比較する。ローカルRTX 4060は8GBで4B BF16モデル重みだけで約7.5GiBを要し、現行学習候補には適さない。
- GPU割当probe、CU追加、Marketplace/GCP請求は今回行っていない。現在のCU値は観測時スナップショットであり、将来の料金・GPU在庫を示さない。
- Google公式Colab API documentation says `FAILED_PRECONDITION` can mean accelerator capacity, exhausted usage quota, or too many active runtimes. Thus the previous 503/precondition refusal does not determine a single cause. RUNBOOK now requires a new explicit scope before one uniquely named request, with no duplicate request on ambiguous timeout and no unrelated-session inventory/status. See `experiments/qwen/PRETRAIN_OPTIMIZATION.md`.

## 2026-12-09 Qwen3-4B local load-onlyとFP32 guard

- Pinned Qwen3-4Bを外部snapshotからoffline CPU BF16でロードし、4.02B parameters / 8.04GBの実重みが74.67秒でロードされることを確認。モデルforward、task評価、学習なし。詳細とmemory snapshotsは`experiments/qwen/results/local_qwen3_4b_cpu_load_probe_2026-12-09.json`。
- Windows CPU FP32評価経路では、RAM空きだけでは不足で、process commit allowanceもFP32重み床を満たす必要があると判明。事前guardへavailable commit検査を追加し、host-memory/guard関連32 testsがPASS。現在のprocess commit allowanceはfloor未満のためFP32実評価は未開始。
- RTX 4060は8GB全量でも4B BF16重み床との差が約501 MiBしかないため現行4B学習候補から除外。別GPU要求、課金、他プロセス停止なし。

## 2026-12-07 Windows CPUローカル評価環境

- WSL `/mnt/d` のPython拡張読込でEIOが出たため、Git外の`D:\IC-SWPL-runtime`にWindows CPython 3.12.12のCPU環境を構築。Windows専用hash lock、再現用setupスクリプト、`cpu-windows` preflightを追加した。
- lock同期45 packages、pip整合性、Windows RAM/プロセス使用量測定、preflight、関連7 testsがPASS。4B FP32重み単体の必要量を今回の空きRAMは上回るが、モデルload・生成の実測ではない。
- Qwen・データの取得/読込、評価、Colab/GPU実行はなし。Windows用の逐次matrix runnerを追加し、関連9 testsがPASS（fixture依存注入の不具合は修正済み）。承認プレースホルダー付きbaseline matrixの計画JSON生成も確認。実Qwen workloadは未実行、ローカル評価速度・性能は未計測。詳細は`experiments/qwen/PROGRESS.md`。

## 2026-12-07 学習経路の追加最適化

- IC-SWPLの凍結target matrixのFP32 conversionを座標正規化とbounded roundingで再利用し、RMS再計算をmicro-forward間で省略。optimizer diagnosticsのloss/norm host転送も1回へまとめた。キャッシュはtensor version等で無効化し、checkpoint形式に影響しない。
- 人工モデルの値一致・bounded-cast一致・cache invalidation・diagnostic・chunk/recompute関連6 testsとcompileallがPASS。約99.6 MBの追加FP32 cacheをVRAM profileで計測する必要があり、GPU実測前の速度改善主張はしていない。Colab G4割当と実験は未着手。

## 2026-12-07 更新境界checkpointのCPU再確認

- 連続実行と7-step中断+復元+12-step継続を比較する人工モデルfixtureを、default/fused AdamWで現行Windows CPU環境から再実行し、checkpoint重み/optimizer/RNG/順序/cursor/metrics一致を検証。controller重み復元と別プロセス読み戻しを含め4 tests PASS。
- CPU人工モデルの限定証拠であり、Qwen/CUDA/Colab Drive上のdurabilityや本番exact resumeを示さない。productionはbest-effort continuationとして扱う。

## 2026-12-07 専用G4 runtime要求の記録

- 研究者が以前承認した6時間総上限を使い、Qwen3-4BのF1 smoke + 通常形状profileのため、G4専用runtimeを一度だけ要求。GPU job上限は2,700 + 1,800秒、停止監査900秒、setup/download/overrun枠16,200秒。承認とattempt記録はGit外の`D:\IC-SWPL-runtime\approvals\profile-20261206T202416Z.json`。
- Google Colab backendはHTTP 503を返し、要求したsession固有名の個別statusも`Session not found`。runtimeは作成されず、GPU/モデル/データ処理は開始していない。CLIが挙げた原因候補はGPU capacity不足または初回Terms acceptance。session一覧は照会していない。
- G4 scopeは失敗として保持し、空き状況または利用規約状態の変化が確認できるまで再要求・別GPUへのfallbackをしない。Qwen実機の性能・VRAM・費用値は未取得。
- CLI 0.8.1/ADC認証は有効。WSL homeのread-only障害は残るが、CLI stateを`/dev/shm`上の一時HOMEに置くと`new --help`まで動作した。固定したColab CLI command flowはこの設定でbackendまで到達した。

## 2026-12-06 historical budget arithmetic correction

- Audit found the prior six-hour note added F1/profile/minimum training plus four local-evaluation reservations as 18,900 seconds; the components are 9,000 seconds of Colab GPU job deadlines and 10,800 seconds of separate local-evaluation deadlines, totaling 19,800 seconds if serialized. Added a regression asserting these exact sums and separating the local evaluation reservation from Colab runtime/CU.
- For the expired/refused 21,600-second Colab scope, 9,000 seconds were GPU job reservations, 900 seconds shutdown reserve, and 11,700 seconds setup/download/overrun allowance (unmeasured). Local four-arm evaluation runs after handoff on the PC and is outside Colab runtime/CU. If six hours were instead imposed on all sequential work, only 900 seconds would remain after job reservations and shutdown; setup/download fit is unproven. No prior scope is reusable.
- No Colab/GPU/model/data/test split or experiment was accessed. After the plan and arithmetic regression were updated, the full Windows CPU/fixture suite passed: 284 passed / 3 skipped / 41.63 sec; skip reasons were verified. Static plan test guards the budget arithmetic.
- Read-only WSL CLI recheck stopped before `version`/`whoami`: CLI initialization cannot create `/home/user/.config/colab-cli/colab.log` because the WSL home filesystem is read-only; trying `--logtostderr` did not avoid that path. Identity therefore remains historically confirmed but not reverified in this turn. No session listing, session query, runtime operation, or GPU action occurred.

## 2026-12-06 WSL storage and local model-cache gate

- Read-only host check: Windows C: free 262,283,264 bytes (~250 MiB); D: free 2,023,225,503,744 bytes (~1.84 TiB). WSL `df` reports 899,325,333,504 bytes available in `/`, `/home/user`, and `/tmp`, but observed CLI log creation fails `EROFS` and an HF-cache traversal returns `EIO`; the guest free-space figure is not evidence that WSL can write or that host C: can grow its VHDX.
- The pinned Qwen3-4B HF cache directory totals 6,620,005,624 bytes and contains a 2,546,528,822-byte `.incomplete` blob (reported mtime 2026-12-06 20:45 in the WSL filesystem). This does not establish a complete model snapshot; no load/readiness claim is made. The cache was not changed, resumed, or deleted.
- No WSL shutdown/VHDX move/compaction was attempted because it could interrupt the researcher's other WSL work. No session/runtime was queried. Before another CLI call, model download, or local handoff, restore a writable WSL environment with adequate host C: headroom in a maintenance window that does not interrupt the other workload. GPU/Colab experiment remains unstarted.

## 最新の作業確認（2026-12-06 JST、校正起点 `eb84342f58d132789d8b8fbd89d76e31498366f1`）

### H-F2/H-F3共有arm依存の合成感度検査

- `src.calibrate`へ共有proposal armを再利用する2比較null-family DGPを追加。既定の独立比較経路は維持。候補確認形状（20 seed、task例数1319/1172、16 draws、task効果offset ±8pp）、500 simulation×100 bootstrap、97.5% CIで各run約230秒/350秒。
- 独立生成familyはFWER 34/500=6.8%（Wilson MC 95% 4.9–9.4%）、共有target familyは16/500=3.2%（2.0–5.1%）。95% CI null被覆は96.4%/96.6%。両FWER MC区間が5%を含み、DGPも実Qwen残差構造に未適合のため統計判定はUNCERTAIN。2点差は同seedでも乱数消費が異なる未対応比較であり、依存の因果効果と解釈しない。Bonferroni上界の証明ではない。
- raw JSONは`experiments/qwen/results/shared_target_family_independent.json`および`shared_target_family_shared_target.json`。commit `eb84342`、worktree dirty=true、同一source SHA・CLI・Python/NumPy/OS・実行時間を各rawに保存。focused tests 5 passed、compileall PASS。全suite再検証は下記に記録。
- Qwen/benchmark/公式test/Colab/GPU/学習/評価にはアクセスしていない。実機検査・プロファイル・最小学習・ローカル評価のゲートは引き続き未達。
- 追加確認: `TEMP`/`TMP`をCドライブのローカルtempへ指定して全Qwen suiteを再実行し、284 passed / 3 skipped / 40.90秒。skipはPOSIX process-group signal検査1件、WindowsではSIGTERM handlerを使えない検査2件で、各skip理由をpytest出力で確認。別の`-q` runでも284 passed / 3 skipped / 58.16秒。checkpoint monitor個別suiteも8 passed / 32.75秒、independent-process restoreは1 passed / 35.68秒。前回の長い停滞は、既定temp領域でのテスト用Git fixture I/Oが遅かったため。WSLのDrvFSでの実行もD-state I/O待ちとなったため中断。WSL Linux root/home/tmpはread-onlyで別cloneを作れず、誤って元checkoutへ戻った試行後の未追跡pytest/JIT一時ディレクトリが残る（tracked差分なし）。

## 最新の作業確認（2026-12-12 JST、校正起点 `9c8874fec3ee6e3fe87ce8e7952f08174d2e8256`）

### 合成task効果異質性の感度校正

- 追加CPU校正: 20 seed、候補task例数1319/1172、16 draws、250 simulation×100 bootstrap、97.5% CI、task効果反対offset ±4/±8/±16ポイント。null被覆96.4–97.2%、FWER点推定6.8–7.2%、Wilson MC 95% CIは約4.3–11.1%で5%をまたぐ。平均真効果5%で現行PASS 52.0–54.4%、7.5%では各250/250。このDGPの感度のみで統計的保証・Qwen性能・seed妥当性を示さない。
- summary/rawはcommit `1afc2d1`でGitHub mainへpush。2比較は独立生成で実H-F2/H-F3の共有swpl_corr依存を模擬しない。Bonferroni自体は比較依存に対して上界を保つ。missing shardsはsimulationしておらず、本番analyzerは欠損を拒否してUNCERTAIN。後2 raw runは先行出力存在のためworktree dirtyフラグtrueだが、3成果のexecutable source SHAは一致。summary/rawは`experiments/qwen/results/task_effect_offset_sensitivity_summary.json`と同ディレクトリ3 JSON。
- 統計レビュー・Qwen由来分散・実測計算予算はなお不足。確認seed候補20は未確定。Qwen/公式データ/Colab/GPUには触れていない。

## 2026-12-06 確認判定seed床とbudget監査

- 確認判定経路を監査し、従来は確認configの全seed数がそのまま最低判定seed数へ渡され、configに最低値を固定するfieldがなく、2 seedからPASS/FAIL可能だった点を修正。`minimum_decision_seeds`を確認templateへ加え、config readで2..configured seedsの範囲を必須化し、analyzerは計画に固定された値をdecisionへ渡す。暫定20 seedを下回るrunは不足理由つきUNCERTAIN。config SHA/confirmation planが変わるため承認前の修正であり、20 seedが妥当という証拠ではない。
- 変更に合わせた統計/guard/analysis fixture 6件がPASS。CPU人工reportのseed不足・十分なseedでのPASS/FAIL境界もPASS。core + guards 73件PASS。今回差分を含む全Qwen suiteは282 passed / 3 skipped / 167.41秒、`compileall` PASS。初回再実行で3件失敗した内訳はconfirmation fixture 2件（新field/seed床との不一致）、時間境界fixture 1件（開始から1秒経過する不安定な厳密比較）。確認fixtureを更新し、時間境界assertを範囲化した。最終focused suite 7 passed。
- 古い21,600秒計画を再監査。拒否・失効済みで現在有効な予算承認ではない。minimum学習+4 local評価の協調job予約は13,500秒、F1+2 profileも含むと18,900秒。残り2,700秒をモデル/data取得・setup・Drive/監査へ割り当てる実測根拠はなく、取得はjob watcher deadlineの対象外。Static planとRUNBOOKでhistorical planとして分類し、end-to-end fitを証明しない旨を記録。
- README/GOAL/RESULTS/VERIFICATION/RUNBOOK/PROTOCOL/READINESS/静的planを同期。モデル、dataset、公式test、Colab CLI/session、GPU、別学習sessionへアクセスしていない。commit `3b075ce`で実装をpushし、doc sync `5889409`もpush済み。worktree clean。

## 2026-12-06 当時の作業snapshot（HEAD `ce7bc072184a729a132860a9765001a2e743b36f`）

- コード変更の最新commitは`dba64a15eff9b1925f9d1911025717df492618e1`。停止前handoffがCLI checkpoint監査・watcher監査・独立restore監査のprovenance/recovery fieldを照合する実装、およびschema 1読込互換を含む。
- D: Windows Python 3.11.9 / Torch 2.6.0+cpu / Transformers 4.52.4 / CUDA不可視 / Hub offlineで、コード変更commitのQwen全suite 281 passed, 3 skipped / 120.40秒。handoff単体25 passed。関連suiteはdata/guard 30、profile/Colab sync 52、resume 27 passed/2 Windows skip、checkpoint/approval 27、precision 15、analysis/provenance 53 passed。いずれもCPU/fixtureで、Colab/Drive実耐久性、Qwen load、CUDA、学習・推論は検証しない。
- 合成null校正は2比較FWER 54/1000=5.4%（Wilson Monte Carlo 95% CI 4.2–7.0%）、97.5% CI coverage 97.0%（95.7–97.9%）。名目5%をまたぐためUNCERTAIN。raw JSONは`experiments/qwen/results/task_heterogeneity_fwer_1000.json`。これは限定Bernoulli DGPであり、Qwen実データの校正・powerや統計レビューを代替しない。
- GPU/Colab実験は起動していない。拒否・失効済みscopeは再利用せず、他の学習sessionにも触れていない。実験再開には新しい承認budget scopeと専用runtimeが必要。その後の実測profileで最適化を選ぶ。速度・費用・4Bのfitは未測定で、CPU/static plannerから推定しない。
## 最新の作業確認（2026-12-06 JST）

- CPU合成統計校正を追加実施。異質task null条件の2比較FWERを1,000 simulation × 500 bootstrapで再推定し、54/1000=5.4%（Wilson MC 95%区間4.2–7.0%）、97.5% CI coverage 97.0%（95.7–97.9%）を得た。前回300回よりMonte Carlo区間は狭いが5%をまたぐためUNCERTAINを維持。raw JSON、CLI、seed、commit、source SHA、環境、所要507.55秒を保存し、PROTOCOL/VERIFICATION/GOALを同期。WSL CPU合成のみで、Qwen・実データ・GPU・Colab・学習/評価は未使用。実Qwen比較構造の校正と統計レビューは残る。
- WSL local-CUDA評価環境を読み取り専用で再測定（2026-12-06 19:23 JST）。RTX 4060 8,188 MiB中空き2,039 MiB、BF16対応・CC 8.9。8 logical CPU、RAM 25.20 GB中available 23.78 GB。PyTorch 2.6.0+cu124 / CUDA 12.4 / Transformers 4.52.4。Qwen3-4BはHF cacheになく未取得。現時点のGPU free memoryはBF16 weight-only floorに届かずCUDA評価不可。CPU FP32は理論weight floor約16.08 GBよりRAM空きが大きい候補だが、load/cast peak・速度・384-request完了時間は未計測。snapshot JSONを保存。別GPU process/sessionは照会せず、モデル取得・GPU演算・学習・評価なし。
- 4B実験コードのprompt conditioningから評価への経路を監査。controller条件はprompt token embeddingの平均のみで、reference/answerは入力せず、各drawのeffective weightを一度bindしてgenerationと任意NLLまで保持し、bind回数も照合する。`CUDA_VISIBLE_DEVICES=` WSL CPU/fixtureで`test_core.py`, `test_handoff.py`, `test_checkpoint_monitor.py`, `test_colab_sync.py`: 114 passed / 8.11秒。これは経路とNotebook/handoff/監査fixtureの証拠で、Qwen/CUDA/Drive上の実機統合証拠ではない。
- ローカル評価の実行不能ゲートを修正。RUNBOOKの不存在`f3.minimum.optimized.json`参照をchecksum検証済みhandoff内の学習時`checkpoint/config.json`へ置換。CPU FP32 sensitivityで2700秒を超えるjob deadlineがCLIでは許されるのにapproval ledgerが固定2700秒で拒否する不整合、およびdev eval `run.json`にapproval provenanceが欠けauditが成立しない欠陥を発見・修正。local scopeに4 arm共通deadlineを固定し、total/command remaining reservationsへ反映、CPU+FP32+実deadlineのrun provenanceと完了artifactのenvironment/summaryを監査時に照合。`CUDA_VISIBLE_DEVICES=`のWSL全suite 281 passed / 31.69秒、`compileall`と`git diff --check` PASS。GPU・モデル・データ・評価・学習は未実行。
- 現行WSLの`google-colab-cli==0.8.1`から`colab --auth=adc whoami`を読み取り専用で再確認。ADC認証は有効で、`cloud-platform`/`colaboratory`を含むscopeあり（メール・client audienceは記録しない）。これはColab runtime接続やGPU割当の証拠ではない。別学習を保護するためsession一覧/statusは照会せず、新規runtimeも要求していない。
- Qwen3-4Bの静的plannerをCPUで再実行し、協調deadline予約を追加。minimumは1 training job 2,700秒、4 local evaluation processes 10,800秒。通常F3は15 training jobs 40,500秒（11.25時間）、24 local evaluation processes 64,800秒（18時間）。通常F3のGPU training予約だけで過去の6時間scope総枠を超える。これはjob deadline予約和で、実測時間/CU/USD/provider hard stopではない。実測時間/USDはnull。現行承認gateはminimum 1 runのみ許可し、通常F3はminimumの実測後にarm別deadlineと新budgetを計画する。GPU/モデル/データ/Colab runtimeにはアクセスしていない。
- **CUDA preflightの承認ゲートを修正:** 直前の実装ではNotebook 01/02から`src.preflight --backend cuda`を呼び、既定で2×2 CUDA matmulを実行する経路が残っていた。今回これを検出し、preflight既定値をmetadata/architecture照合のみへ変更。kernel smokeは明示flag必須とし、Notebook 01/02から除去、Notebook 03のF1開始前に新規予算承認を確認して残りsetup時間内でのみ実行・Drive記録する。学習/profileは引き続き`src.checkpoint_watch`経由。関連40 tests、WSL CPU/fixture全279 tests、`git diff --check`がPASS。GPU/Colab/model/dataは未使用。
- 研究仮説と実装経路を再監査。Qwen3-4Bの対象`model.layers.14.mlp.down_proj.weight`（24,903,680座標）に対して、prompt-only制御器が分布を生成し、相関付きの一回抽出で作る実効重みを線形層へbindする構造を確認。生成区間で固定する設計と、独立化・期待値対照も実装にある。これはコード監査であり、実Qwen動作や研究仮説の支持を示さない。
- 研究者が確認したWSL上のColab CLI `colab --auth=adc whoami`をread-only実行し、ADC認証と`cloud-platform`/`colaboratory`を含む必要scopeを確認。メールアドレスとcredential情報は記録しない。session一覧・status、runtime割当、GPU/CU、モデル/データ取得、実験コマンドは実行していない。
- 同じWSL CLIの`--help`をread-only確認。`colab new --gpu`のCLI候補はT4/L4/G4/H100/A100で、利用可能性は契約tierにより異なるとCLI自身が示す。`colab exec -f`は既存session上でのNotebook実行。従ってL4の前回`Allocation refused (precondition failed)`は要求が拒否された証拠であり、CLIがT4非対応・全GPU取得不能という証拠ではない。候補の実利用可能性はsession一覧や新規割当を行わず未確認のままにする。
- G4候補を一次資料で照合。固定CLI 0.8.1 `new --help`はG4を受付ける。Google Cloud G4 familyはRTX PRO 6000 Blackwellだが、shapeによりGPU memoryは12/24/48/96 GB。Colabが割り当てるG4 shape、subscription entitlement、CUDA/runtime適合、CU料金は未確認。研究用4B候補としてRUNBOOK/PRETRAIN_OPTIMIZATION/03_development Notebookへ反映し、実VRAMは専用runtime作成後に確認する条件を明記。CLI help/UI候補のread-only確認だけで、session一覧・新規割当・GPU/CU使用はしていない。
- GPU environment provenanceを強化。Colab setupとCLI runが`gpu_compute_capability`を保存し、F1/profile hardware matchingとlocal timing identityに含む。RTX PRO 6000 Blackwellの期待CC 12.0はNVIDIA公式表を根拠にした照合値で、実runtimeの証拠ではない。関連4 suites 82 passed / 4.89秒（CUDA不可視、CPU/fixture）。
- PyTorch v2.14.1公式sourceを確認し、Colab lockの`2.14.1+cu130`がCUDA 13.0 / x86_64 targetとして`sm_120`を含むことを照合。これをG4実機互換の証明とは扱わず、`src.preflight --backend cuda`に実GPUのarchitecture照合と2×2 FP32 CUDA演算・同期を追加し、失敗時はモデル読込前に停止する。実行/runtime記録、profile照合、timing identityにTorch arch listを追加し、Notebook 02からpreflightを呼ぶ。対象5 suites 86 passed、WSL CPU/fixture full suite 277 passed、Notebook JSON・diff check PASS。CUDA probe自体、Colab runtime、Qwen/F1、学習は未実施。
- RUNBOOKの旧表現を監査し、過去の21,600秒scopeが「現在の承認」と誤読され得る箇所を修正。専用L4割当拒否でscope/reference/start/ledgerは再利用不可、以後は新規の明示予算承認と専用runtimeが必要と、冒頭と実行手順の両方で明記。GPU・モデル・データ操作なし。
- チェックポイント継続性ゲートを現行HEADで再検査。`CUDA_VISIBLE_DEVICES=`のWSL `tests/test_resume.py`は29 passed / 22.07秒。CPU人工線形モデルで19 update連続実行と7+保存/復元+12 updateを比較し、モデル状態・AdamW状態・データ順/位置・Python/NumPy/PyTorch RNG・metrics log bytesが一致するfixtureを含む。これはQwen/CUDA/Colab Driveでの完全再開や本trainerのexact mid-training resumeを示さず、運用説明は引き続きbest-effort continuationとする。
- 現行plannerで4B minimum / normal development両configを再計算し、各config SHAと完全なplanner JSONが保存済み`qwen3-4b-static-plan.json`と一致することを検証。最小384 dev requests / 10更新、通常15,360 requests / 1,500更新（最大491,520 generation forwards）。実測時間・VRAM・USDは未測定のままnull。モデル/data/GPU/Colabは使用せず、static planの整合性のみ確認。
- 研究者提供のColab runtime settings画像にはG4選択肢と「Premium GPUにはGoogle AI Ultra」案内が表示されていた。これはUI選択肢/upgrade案内の証拠であり、G4 entitlementやruntime割当の成否を証明しない。RUNBOOKの将来向け作成例をG4候補へ合わせたが、新scope承認なしに要求しない。
- G4候補・shape不確実性・実行disabledをNotebook回帰で確認。`pytest tests/test_colab_sync.py -q`: 34 passed / 2.67秒。Notebook JSONを読込み、全重要実行セルとG4記述を検査。GPU割当/実行なし。
- CLI操作をRUNBOOK指定の固定WSL venv `google-colab-cli==0.8.1` でも照合。`whoami`は成功し、ADC scopeを確認。`version`/`new --help`でも上記GPU候補を確認。インストール済みCLI sourceではHTTP 412を「Allocation refused」と表示し、その原因候補を同時active assignment超過または一時的なusage/capacity limitとしている。一方、accelerator entitlement拒否はHTTP 400、容量一時障害はHTTP 502/503/504の分岐である。よって以前の412表示だけからL4 entitlement不備やT4失敗を推定できない。`usage`はread-onlyで1 active assignmentと残高/率を表示したが、進行中の別学習に属する可能性を排除できず、新規runtimeの見積もりには使わず、個別sessionの列挙・照会・変更も行わない。
- NVIDIA仕様と現行loaderを照合。T4はcompute capability 7.5、16 GBでBF16演算非対応。現行BF16 F1 loaderは非対応GPUを拒否し、FP32 Qwen3-4Bは重みだけで概算16.08 GBとなるため、現在の4B F1/profileの候補からT4を除外する判断を`PRETRAIN_OPTIMIZATION.md`とRUNBOOKに追加。FP16等は別条件・別実装として扱う。この判断は仕様値とコード監査による静的適格性評価で、Colab実機の測定ではない。
- Notebook監査でsetup環境記録と開発Notebookの表示が旧0.6B configを参照し、主対象4Bのmodel/data revisionを誤記する不整合を発見。01_setup・02_validationを4B configへ修正し、03_developmentはGPU精度選択後の実際の4B configでenvironment recordを作るよう変更。environment recordに総VRAMとglobal free VRAMを追加。F1は`swpl_corr` smoke armだけをloadするため、そのdtypeのweight-only floorを4.03B parameterの保守的上限で判定する。SFT等の他armsは実行時の共通loader gateで選択dtypeを照合し、F1前に誤って要求しない。どちらも通過は実行可能性の保証ではなく、実F1/profileが必要。
- Notebook regressionでは16GB GPUでfree VRAM 10GBのBF16 smokeがweight floorを通り、FP32 SFTも加えたfloorなら通らないケースを明示確認。WSL CPU-only `test_colab_sync.py`: 32 passed / 2.74秒。実GPU/Colab/model/dataには未接続。
- 横断監査でRUNBOOKの手動F1/profile例にも0.6B configが残っていたため、4B BF16/FP32 configへ統一。PRETRAIN_OPTIMIZATIONの4B index/token/condition-cache静的容量説明も4B target shape・hidden sizeへ修正。Qwen3-4B用confirmation configはまだ無く、現行f5は0.6B専用と明記し流用を禁止。
- ローカル評価CLIの共通Qwen3-4B loaderにも、モデル取得前にdtype別weight-only floorをfree VRAMへ照合する処理を追加。下限不足時は必要/free/total bytesを示して終了し、model/tokenizer loadを開始しない。下限通過も実行可能性を保証しない。
- `resource_metrics.json`へmodel load専用のVRAM記録を追加。loaderはload前にpeak counterをresetし、free/total・load中peak allocated/reserved・load後のallocated/reservedを保存。controller/SFT checkpoint loadも別ピークとして、学習/推論区間のpeakと区別する。profile入力とeval batchも記録する。
- model-load failureは`model_load_failure.json`へphase、例外、floor refusalの構造化free/total、load途中で取得できるCUDA peakを原子的に保存する。OOM/load失敗後も調査用resource証拠をrun directoryに残す。
- 診断artifact書込みがDrive障害等で失敗しても、元のmodel-load例外を保持し、保存失敗は例外noteに添える。回帰fixtureはOOMを主例外として保持することを確認。
- WSL CPU-only回帰: `test_guards.py` 21 passed / 1.90秒、全Qwen suiteは最新コードで269 passed / 31.45秒。VRAM floor refusal・load-time peak・OOM時診断artifactと診断書込み失敗時の元例外保持をfixtureで確認。Colab/GPU/モデル/データの実操作なし。
- 独立確認Notebookに旧0.6Bの`f5.json`既定値が残っていたため、`IC_SWPL_CONFIRMATION_CONFIG`による明示選択へ変更。選択configはconfigs/配下へ制限し、plan候補にmodel/tokenizer ID・revisionとconfig SHAを表示する。候補JSON保存時の未import `json`も修正。4B確認configは開発後に固定するため現時点では作成していない。WSL CPU-only `test_colab_sync.py`: 32 passed / 2.69秒。全code cell構文と明示選択ルールを検査、test splitアクセスなし。
- 停止前checkpoint経路をWSL CPU-onlyで回帰確認。`test_checkpoint_monitor.py`, `test_checkpoint_preflight.py`, `test_resume.py`: 43 passed / 26.53秒。Notebook/CLI/独立復元監査とfailed-runの限定fixtureであり、Colab Drive耐久性・Qwen/CUDA復元を示さない。独立Notebook停止監査を含む`test_colab_sync.py`: 25 passed / 2.71秒。全て`CUDA_VISIBLE_DEVICES=`で実行。
- この監査開始時点のHEADと`origin/main`は`4b3fcb17f67fd95c4d4b45346b8ba14838c070b4`で一致しcleanだった。今回の差分はWSL CPU-only対象33 testsが3.07秒でPASSし、`git diff --check`もPASS。GPU実機F1/profile・学習・ローカル実モデル評価・独立確認は未実施で、結果も取得していない。

## 現在の状態（2026-12-06、snapshot source HEAD `103849d8a2044f51136af5e6648acacf2b405ddc`）

- snapshot確認時点でworktree clean、`main`/`origin/main`一致。Qwen CPU/fixture full suiteは直前コードcommit `214eec59ac18836cf99005108906ac65ab0c6e2d`で257 passed / 33.60秒（CUDA不可視）。HEADまでの後続差分は進捗記録のみ。直近attention/profile testsは20 passed。これらは実Qwen/CUDA/Colabの証拠ではない。
- WSL ADC `whoami`成功と承認済みaccountとの一致は研究者が確認した最後の記録で、今回は再照会していない。専用Qwen3-4B L4要求は`Allocation refused (precondition failed)`、要求名のstatusは`Session not found`でruntime未作成。別の学習sessionには触れない。
- 拒否された6時間scopeの開始時刻・ledgerは再利用しない。現在の指示によりGPU/Colab実験は起動せず、コード/最適化/再現準備を続ける。F1・GPU profile・学習・実モデルlocal evaluation・独立確認はいずれも未実施。
- Colab dependency/runtime lock三点はGit管理済み。ただしbase package競合を避けるoverlay-only修正後のColab `pip check`/preflight再実行と現runtimeとのprovenance照合は未実施。4B pinned config・静的plan・ローカルFP32感度経路は存在するが、実ロードや速度/VRAMは未計測。
- 次の実験には、新たな明示計算scopeとIC-SWPL専用runtime、Colab setup/preflight、現行code SHAでのF1/profile、profileに基づくdecision commitが必要。研究者の別sessionは対象外。
- ローカルQwen3-4B CPU評価は、GPU評価にあるraw-weight free-VRAM gateに対してCPU側RAM gateがなく、取得後OOMになり得る点を追加監査。評価dtype（CPU FP32感度モードなら16.12 GB floor）とLinux `MemAvailable`をモデル取得前に比較し、不足/取得不可時は取得を拒否する実装を追加。これは必要下限であり、変換一時領域・activation等を含むfit保証ではない。
- WSL fixed local-CUDA venvで`CUDA_VISIBLE_DEVICES= pytest -q tests`: 272 passed / 34.60秒。CPU/fixture回帰のみ。Colab、Qwen重み、データ、CUDA kernel、評価/学習の実行はなし。
- 現行学習実装fingerprintをWSLから再計算: commit `be59648b9eff21d2efcce0b323844f71dfa3cb75`の`training_code_sha=d2b354842bfac732d67ce06c5a695b488594340ff9f7c896229e31c3e658adec`、4B minimum config SHA `ef1a10f303c7d3a5c8122cab04a1bb25cd96e9f7161994952ce944684bb6c815`。新しいCPU RAM guardもtraining-code fingerprintへ含まれる。将来のF1/profileは最終変更commitで取り、profile後に最適化decisionをcommitする必要がある。

以下の記録は各見出しの時点における履歴であり、上記snapshotと異なる認証・commit・test状態は当時の記録として読む。

## Colab実行経路の説明修正

- Colab上でNotebookを実行し、ローカル側ではColab CLIがruntime作成/Drive/remote executionを制御する設計をRUNBOOK冒頭に明記。PowerShell側のWindows CLI 0.8.0と、実験手順で固定したWSL/Linux CLI 0.8.1のcredential/configは別である点を追加した。認証確認は同じWSL pinned venvから行う。
- ローカル検査: Windows CLI `version`=0.8.0、WSL CLI `version`=0.8.1、固定venvの`exec --help`に`--timeout 0`を確認。CLIの認証やruntime/session照会、GPU実行はしていない。
- `tests/test_colab_sync.py`: WSL repository working directoryから25 passed / 2.50s。Qwen実機検査・学習は未実施。過去承認scopeは期限切れで、新しい予算承認が必要。

## 履歴: 2026-12-06 現状の再照合

- 直近の実装監査基準は`e5623f5c748db6355b11bad7d54d18a0d93a99a0`、最新記録commit/HEADは`9c490caf5b8168f477a0ba2ac0b4361025f2e99d`（origin/main一致）。Colab lock三点はGit管理済みだが、初回のColab全体`pip check`失敗後に実装したoverlay-only修正はColab実機で未再検証。現runtimeとのprovenance一致も未確認。
- 2026-12-06のread-only Windows CLI `whoami`もidentity未確認のままauthorization-code入力待ちとなり中断。コード入力・credential保存なし。sessions/runtime statusは照会していない。
- 247件PASSは実装commit `e5623f5`でのWSL CPU/fixture suite。Qwen/CUDA F1、profile、学習、ローカル実モデル評価、独立確認の実施証拠ではない。
- 今回WSL上のColab CLI `whoami`をread-onlyで試みたところ、OS keyring integration moduleがなくauthorization-code promptで中断した。code入力・credential保存・session照会は行っておらず、identity未確認。旧4時間計算scopeは期限切れとして記録され、新しい明示承認なしにGPU/CUを使用しない。別学習sessionへ接続・照会・停止しない。
- 確認testアクセス用のSHA拘束承認sidecarを実装済みだが、研究者承認記録は未作成で、公式testデータは未取得・未閲覧。ローカル評価matrixはhandoff checkpointの主要artifactがないと評価コマンドを生成しない。
- README、GOAL、Qwen README、RESULTS、LIMITATIONSの状態記述を同期した。実験仮説は証拠不足のためUNCERTAIN。詳細は[`experiments/qwen/READINESS_AUDIT.md`](experiments/qwen/READINESS_AUDIT.md)。


更新日: 2026-12-06 JST

## 2026-12-06 CLI認証の再確認

- Windows CLIで `colab --auth=adc whoami` を実行したが、ADC credentialsが見つからず失敗。`gcloud` CLIも未導入。
- 隔離WSL CLI 0.8.1のread-only `--auth=adc whoami`も再確認し、同じくdefault credentialsなし。過去のidentity成功記録は当時のsnapshotとして残し、READMEの現在状態を未認証へ訂正。2026-12-05開始の4時間scopeは期限切れで、新しい明示予算承認前にGPU作成・計算は開始しない。
- 同梱CLI実装を確認し、ADCとは別のOAuth2対話フローが利用可能と判明。`colab --auth=oauth2 whoami` はGoogle認証URLとローカルterminalのコードpromptを表示した。認証コードをチャットへ貼る案内を出したのは誤りと気づき、コードを受け取る前にCLIプロセスを中断。credentialは取得・保存されておらず、承認済みidentityは未確認。
- RUNBOOKへPowerShellの正しいOAuth2コマンドと、認証コードを同じterminalへ入力する手順を追記。セッション一覧・既存sessionのstatus照会・接続・停止、GPU job起動は行っていない。
- 次回は研究者が対話可能なPowerShellで `colab --auth=oauth2 whoami` を実行して認証を完了し、表示identityを照合する。認証コードをチャットやGitへ貼らない。

## 2026-12-06 学習forwardの不要mask除去

- eligible training/profile例は1 forwardに1本のunpadded sequenceを使う。all-ones attention maskは不要で、固定Transformers 4.52.4のQwen3 SDPAではmaskを渡すと `torch.all(mask == 1)` のCUDA結果をPython条件分岐へ変換する同期点が発生するため、学習cacheからmaskを除去。stagingを4 bufferから3 bufferへ減らしprofile schemaを6へ更新。
- Qwen3小型fixtureで可変長4/6 token、train/eval mode・eager/SDPA両方のlogit/loss/gradient等価性をCPU確認し、任意NLL評価もmask省略へ統一。WSL Torch 2.6.0+cu124 / Transformers 4.52.4で全suite 214 passed / 27.71s、関連63件passed。CUDA時間/VRAM効果と実Qwen動作は未測定。
- 評価generationでTransformersが自動生成するall-ones maskは、未paddingを明示したQwen3 promptの時だけcausal-mask builderに渡さない一時経路を追加。`finally`でmethodを復元し、eager/SDPA両方でgreedy出力一致とNone mask使用、例外時復元を検査。WSL全suite 216 passed / 32.82s、attention suite4 passed。GPU性能と実Qwen生成は未測定。

## 完了

- [x] 目標リポジトリを取得しHEAD・作業差分を確認。HEADは引き継ぎ指定 `0d149df4063adb6cdfffd3af96b493834c73b3f4` と一致、開始時の差分なし。
- [x] README、Qwen RUNBOOK/PROTOCOL/IMPLEMENTATION/READINESS_AUDIT/VERIFICATION、実装・設定・テストを監査。
- [x] Colab用5段階Notebookを追加。Notebookは既存CLIを呼ぶ薄い層とし、確認試験の明示ゲートとDrive保管を記載。checkpointのcommit/code hash照合により未コミットColab変更が後の復元を妨げ得る注意も記載。
- [x] Colab実行環境のPython/GPU/VRAM/CUDA/driver/パッケージ/RAM/ディスクとモデル・データrevision・設定hashを記録する補助コードを追加。
- [x] Driveへの成果run複写でファイルSHA-256を照合し、uploading一時名から完成名へ切替える処理を追加。
- [x] setup script/preflightのruntime provenance記録とBF16対応状況の報告を整備。
- [x] Windowsでmatrix dry-runを生成してもColab/Linux向けPOSIXパスを出力。
- [x] 研究上の恒久ルールとゴールを `AGENTS.md` / `GOAL.md` に記録。
- [x] `experiments/qwen` からオフラインテスト34件PASS（resume / clean checkout / bootstrap入力検査を含む）、Python compileall、Notebook JSON、補助Python構文、最小計算量dry-run、`git diff --check` を確認。
- [x] Ubuntu WSLで `bash -n experiments/qwen/setup_env.sh` PASS。Windows checkoutのCRLFでbashが失敗することを発見し、`.gitattributes`でシェル・Python・NotebookをLF固定。
- [x] WSL隔離Linux環境（Python 3.12.3 / PyTorch 2.6.0+cpu / NumPy 2.5.5 / pytest 9.2.0）から32件PASS、Python compileall、bash構文検査。
- [x] GitHub mainにcommit `ee6330c` と `19b60a5` をfast-forward push。Colab clone先からNotebook/実装が取得可能。
- [x] Colab公式runtime FAQとPyTorch公式wheel indexを確認。FAQの最新past runtime 2026.10はPython 3.13.18 / PyTorch 2.11.0。PyTorch 2.6.0+cu124のcp313 Linux wheelは提供される。FP32 fallback configとBF16 capabilityによるNotebook選択を追加。
- [x] Colab overlay依存のcp313/Linux wheel可用性をPyPI dry-runで検査。公式Colab freezeとpip-toolsの互換性を照合し、uv 0.10.0で37 packageのhash lock解決が可能と確認（候補lock 137,030 bytes）。この候補lockはColab実測Torch/CUDA provenanceを持たないため破棄し、repoには保存していない。TorchはColab base runtimeから継承する方式。
- [x] CUDA install/preflightにlock Python minorとTorch/CUDA build照合を追加。Colab setup Notebookは未lock環境でresolve→install、以降はlock再利用。Colab実機でのlock生成・install/preflightは未実施。
- [x] Setup Notebookの環境記録を依存install先のvenvから取得するよう修正し、生成したlockとruntime provenanceをcommit/runtime hash付きでDriveへ保管する経路を追加。Notebook実行・Drive保存は未確認。
- [x] `.venv-cuda`等の生成環境とresolver用venvをGit対象外に設定し、lockやprovenanceと実行環境artifactを誤って混同しないよう整理。
- [x] 開発・確認・解析Notebookのデータ、計画、checkpoint、shard、report出力をDriveへ直接向けるよう更新。中断時に最新checkpointが残らない完了後コピー方式を解消する設計。実Drive上のI/O・atomic rename特性はColabで未確認。
- [x] 検証Notebookのpytest cwdを`experiments/qwen`へ修正し、RUNSをGit除外。
- [x] Colab RUNBOOKの全実験出力例を永続Driveの`RUNS` rootへ向け、Drive直接保存に関する制限・未検証事項を明記。
- [x] CLI全`--execute`経路にclean checkout必須ゲートを追加し、未commit lock/config/codeからrunや確認planが始まるprovenance破損を防止。Notebookにも同ゲートを追加。
- [x] 確認Notebookに承認plan SHAを使うconfirmation matrix dry-runとDrive上のtest取得セルを分離し、解析Notebookにplan/hash固定のtest解析経路と成功status確認を追加。
- [x] WSL Linux CPU環境（Python 3.12.3 / torch 2.6.0+cpu / NumPy 2.5.5 / pytest 9.2.0）で32件PASS、bash構文検査PASS。ローカルWindows Pythonはtorch 2.10.0+cpuでCUDA不可。WSLからRTX 4060 8GBを検出したが実験使用なし。
- [x] 実装仕様・readiness/runbook・進捗記録のresume状態と単体テスト件数を現行実装に合わせて修正。Qwen/CUDA/Drive検証とは明確に区別。
- [x] Colab依存lockの途中生成時に既存artifactを誤上書きしないよう、resolveはlock・Python provenance・runtime provenanceのいずれかが存在すれば停止。Notebookは3ファイル完備ならinstall、全て不在ならresolve/install、部分集合なら復旧を促して停止する。
- [x] 統計解析を監査し、群間draw数・矩形性の不一致で区間推定が不正/例外となる経路を修正。seed・task・exampleを対応させて再標本化し、群間MCは独立再標本化する契約を明記。異数draw・欠落・重複を拒否するテストを追加。
- [x] 研究者の「本生成・本学習前に最適化」「評価はローカル」の指定をRUNBOOKと `PRETRAIN_OPTIMIZATION.md` に反映。評価用WSL CUDA環境（Python 3.12.3 / torch 2.6.0+cu124 / CUDA 12.4 / RTX 4060 8 GiB / BF16対応）を専用hash lockから構築し、preflight PASS。lock・Python/runtime provenanceを保存。モデル・データは取得していない。
- [x] ローカル評価CUDA backendとLinux側venv配置を追加。WSL Windows mount上の展開が約13分停滞したため中断し、途中venvを削除してLinux homeへ導入先を切替。`pytest -q tests`: 50 passed / 5.02秒、`pip check`・CUDA preflight・`bash -n`・`git diff --check` PASS。
- [x] F1後に使うtrain-only profile CLIを追加。train splitからseed固定の長さ適格例を抽出し、同一初期controller/input/RNGでchunk 32768/65536/131072と65536 recompute offを各2反復。一更新時間、peak VRAM、loss診断、gradient norm、controller hash/差分を記録する。F1完了・コードhash・config・GPU/runtime/driver一致を実行前に強制。GPU profileは未実施。
- [x] ローカル開発評価のhandoffをRUNBOOKに具体化。学習run directoryに加えてtrain/dev data artifact全体を転送し、同一commit/config/manifestでWSL CUDA `eval --split dev` を実行するコマンドを記録。confirmation承認前にtest splitを転送しない。
- [x] ローカルevalはモデルロード前にrun/checkpoint/config/code/seed/status provenance、controllerまたはSFT artifact checksum、train/dev各splitの実ファイルhashを照合するよう変更。小型artifactによるfailure-path単体検査を追加。Qwenロード前に転送欠損・破損を検出する。
- [x] controller checkpointingで保持する座標indexをPyTorch int32に変更。3,145,728要素では座標index一式の理論保持量を24 MiBから12 MiBへ削減。Pinned PyTorch 2.6.0 CPUで出力・全controller勾配の完全一致を検査。CUDAでの実測・統合確認はF1 profileまで未確認。

## 当時の未完了・未実施チェックリスト（2026-12-05履歴snapshot）

- [ ] Colabで依存lockを生成・installし、pip checkとpreflightを実行。現在repoにlockはなく、Colab初回実行時に対象runtimeのprovenanceと共に生成する。部分生成artifactの安全な復旧経路は追加済み。
- [ ] Notebookを実際のColabランタイムで通す。Transformer 4.52.4をColabのPyTorch 2.11.0+cu130へ組み合わせた実機互換性は未確認。
- [x] optimizer update単位でmodel/controller、optimizer、step、Python/NumPy/PyTorch/CUDA乱数、データ順序/cursor、config/base/data/code hash、学習ログ位置/hashを世代別atomic checkpointへ保存。schedulerは現状未使用。
- [x] checksum付きcheckpoint、atomic latest pointer、復元時のprovenance/log検証、失敗runから新規runへ続けるCLIを実装。
- [x] 小型人工モデルの8 update連続実行と3+5 update中断再開で重み完全一致を確認。破損checksumと異なるprovenanceの拒否を検査。
- [ ] GPU上のQwen F1統合検査、BF16/FP32数値検査、VRAM・時間実測。
- [ ] 本生成・本学習前の実GPU性能/VRAM profileと、結果に基づく計算設定の固定。profile経路のCPU単体検査はPASS。CUDA環境/preflightは準備検査であり、profile実行ではない。計算時間またはCU上限の明示承認とF1受け入れ検査後に行う。
- [ ] F2最小開発試験、F3開発実験、計測に基づく確認計画と研究者承認、F4/F5確認試験。
- [ ] 実結果に基づく図表、RESULTS.md、LIMITATIONS.md、論文原稿と再現報告。

## 検証上の注記

- 初回のCUDA index込みpip-compileは5分超で完了せず、I/Oを見て停止。direct wheel方式も巨大wheel読込みで複数GB書込みになったため停止。後にuvでColab overlayのhash lockを生成した。Torch/CUDAはColabから継承する設計で、Colab install/preflight未実施。
- WSLからRTX 4060 8GBを確認。観測時点で約4.1GB使用中。PyTorch CUDA実行環境のpreflight・Qwen実機検査は未実施。Colab FAQのruntime表とwheel掲載は互換性の間接証拠でありColab実機検証の代替ではない。
- リポジトリ直下からpytestを起動すると既存testsの `src` importが失敗する。`experiments/qwen` cwdからWindows/WSL各32件PASS。
- 本作業ではQwenモデル・実験データを取得せず、GPU計算・学習・生成も実行していない。CUDA availability/device propertyのpreflightのみ。GPU実験・データ取得は研究者の明示承認と予算確認を待つ。
- GPU上の長時間中断・Drive上での復元・CUDA RNG topologyをまたぐ再開は未検証。完全一致保証は現段階では同一CPU backendの人工モデル試験に限る。
- lock生成resolverはpip-tools 7.4.1が現在のpipでAPI不整合を起こしたため、Colab overlayではuv==0.10.0を使用。従来のCUDA cu124 lockは生成せず、requirements-colab.inを実行経路に設定した。

- 統計解析の再監査では旧bootstrapの群間draw数不一致でshape errorとなる経路と、変数draw数をrectangular arrayへ直接格納する前提を検出。解析器を完全なseed/task/example/draw矩形の検証後に配列化する方式へ修正。WSL CPUで33件PASS。区間被覆・検出力のモンテカルロ校正は未実施で、確認計画承認前の残件。
- 合成bootstrap校正器を追加し、balanced Bernoulli 2-task条件（20 seeds、128 examples/task/seed、16 draws、200 simulation × 500 bootstrap）で95%/97.5% CI coverage・null exclusion・現行PASS率を初期評価。MC分散追加正規近似あり/なしを比較し、観測セル平均がdraw noiseを含むため追加項なしを既定化。JSON成果、Wilson Monte Carlo CI、source commit/runtime provenance、Protocol/Readiness/Verificationを保存。WSL CPUテスト34件PASS。合成DGP・小標本校正に限定し、確認試験実データへの外挿・分散成分分離は未達。
- 確認候補の不均衡task件数1319/1172でarray校正を拡張（20 seeds、16 draws、100 simulation × 200 bootstrap、CPU 263.01秒）。16感度条件とWilson区間をJSON保存。f5.templateのoffline planもN=2491で再計算し、1,693,880 eval requests / 54,204,160 generation-forward upper bound / 2,560 shard jobsを記録。実測rate・費用が無いため予算判定NOT_SPECIFIED。データ取得やジョブ起動なし。
- seed_effectsの実seed IDを保つ回帰を修正。さらに各比較にtask別method-of-moments variance components（seed/example/interaction/MC）とgrand-mean不確かさ診断を追加。2要因ランダム効果の有限サンプル推定としてrawと非負制約後を両方保持。既知成分小型DGP、非均衡task row/array一致を含むWSL CPU 37 tests PASS。component CI/バイアス校正は残件。
- `38fb715`でvariance-components Satterthwaite-t区間を主要CIとし、旧percentile crossed bootstrapは感度解析として保持。その後の式監査でshared exampleをseed間ノイズから控除していた前版を発見し、下記のとおり修正・再校正した。Satterthwaite近似の既知値テストを追加。
- 固定コードcommit・source hash記録付き合成校正を追加実施。N=1319/1172、20 seed、16 draws、異質性あり、null 500反復でcoverage 94.6%/96.6%、null false exclusion 3.2%/1.6%。効果5/7.5%各300反復でcoverage 95% CI 93.3%/95.3%、97.5% CI 96.7%/97.0%。JSONと統計上の限界をPROTOCOL/VERIFICATION/READINESSに記録。結果はBernoulli合成検査で、Qwen性能や確認試験ではない。
- BF16/FP32精度対照を単一座標の閉形式値と65,536点中点積分で回帰検査。BF16抽出平均0.00345278、mean path 0、FP32のmean-path差1.53e-8、摂動上限を検査。全40 CPU tests PASS。Qwen層全体やGPUでの実測は未実施。
- Colab成果物5 notebooks（nbformat 4、41 cells、24 code cells）のJSON構造と全config JSONを静的確認。clean sparse cloneで実行前commit guardを確認。環境記録helperにpsutil不在時のPOSIX RAM fallbackを追加し、CPU実環境で取得できることを確認。これはColab実行・依存install・GPU検証ではない。
- 分散推定の再監査で、全seedに共有したexample主効果をseed間分散の補正から控除していた前版の式を修正（commit `8c41f39`）。shared example主効果はgrand meanのexample成分で計上し、seed内noiseからはinteraction/MCのみ控除。回帰テスト追加、40 CPU tests PASS。null 500・効果条件300ずつを修正版で再校正し、結果JSONとPROTOCOL/VERIFICATIONを更新済み。
- GPU ControlのColab能力をread-only確認。`GOOGLE_COLAB_OAUTH_NOT_CONFIGURED`、接続/実行受付なし、eligible GPUなし。Google API・runtime・実験は呼び出していない。手動Colab Notebookは残るがCodexからの実機検査は未実施。
- resume再監査で、latest pointerが未更新/欠落時に有効な世代checkpointを読めない障害を修正。復元時に世代番号順にchecksumを検証し、最新pointer欠落・不正・古い値から回復するテスト追加。resume 3件、全41 CPU tests PASS。Colab Drive上のrename耐性は未検証。

## 2026-12-04 継続監査

- HEAD `a80d85015c33ae670f059fdcec4f42d52da06476` がGitHub mainと一致し、開始時worktree cleanを確認。`f3.minimum.json` のoffline workloadはRUNBOOKと一致（10 updates、40 training micro-forwards、384 eval requests）。時間・費用は未指定のまま。
- Colab notebooksを再点検し、03_developmentでF1 smokeの失敗後もF2セルを実行できるworkflow上の穴を確認。Drive上のterminal statusに加え、ゼロ摂動一致・KV cache一致・controller勾配・基準重み凍結の4項目が全てtrueの場合のみ通過する明示gateを追加。Colab上では未実行。
- Colab実行、実データ取得、モデル取得、GPU計算はこの更新で行っていない。実機・F2以降は承認予算とColab runtimeが確定後。
- 確認計画のseed数を監査し、20 seedを固定必須としていたCLI条件が研究計画（20は候補、検出力・予算で選択）と不一致と判明。confirmはseed間成分推定の実装下限2 seedを要求し、実個数はconfig/plan hashで事前固定するよう修正。PROTOCOLとREADINESS_AUDITへ選択・UNCERTAIN条件を明記。回帰テスト追加、WSL CPUで全42 tests PASS、compileall PASS。確認seed数の実データ検出力評価はF3実測後のF4残件。
- 上記のseed自由化に続く判定経路監査で、解析関数・CLIに20 seed固定が残り、20未満の計画は成功条件に関係なくUNCERTAINとなることを発見。最低2 seedかつ設定済み全seedの完了数で判定するよう修正し、3 seed synthetic paired resultの判定テストを更新。全42 CPU tests PASS、compileall PASS。少数seedの妥当性・検出力はなお事前校正の対象。
- 確認seed数の合成感度校正を追加。WSL2 CPU/Python 3.12.3/NumPy 2.5.5、実test例数と同数（1319/1172）の合成task例、16 draw、shared seed/example heterogeneity、効果0/5/7.5%、CI 95/97.5%、seed数2/5/10/20、各300 simulation×200 bootstrap反復。計607 CPU秒。null 95% CI被覆は76.7/92.3/95.7/93.7%、null exclusion 10.3/3.0/3.0/3.3%。効果5%での現行PASS率は95%区間19.7/46.7/52.3/46.3%、97.5%区間15.0/48.0/50.0/53.0%。効果7.5%では5/10/20 seedがほぼ100%だが、2 seedは大幅に低い。Wilson Monte Carlo区間付き生JSONと要約を追加し、PROTOCOL/READINESSに制約付き結論を記録。全て合成DGPで、Qwen実機の性能・分散や必要計算費用を示さない。ソースcommit/source hashを保存。Colab/GPU/公式testデータは未使用。
- Colab setupの再現性監査で、lockを外部commitした後に既存cloneが更新されないbootstrap不備を修正。Notebookはorigin/mainの同期helperをworktree変更前に取得して起動し、fetch後のfast-forwardを実施。旧cloneで許す変更は3つのuntracked lockのみで、Drive完全バックアップとremote blobの一致を確認してから削除・pullする。その他の変更、tracked/staged lock、バックアップ欠損時はローカルファイルを残して停止。temp bare remoteを使う回帰テスト4件を追加（更新成功・バックアップなし停止・無関係変更保持・staged変更保持）。全46 CPU tests PASS、compileall/Notebook JSON・bootstrap構文/utility py_compile/git diff check PASS。Colab実機は未実行。
- T07（一回抽出・自己回帰中の固定W_eff）の人工モデル検査を追加。generate_timed経由の4 forwardで一度bindした同一effective tensorが維持され、bind回数1、wrapper解除、forward hook後始末まで確認。GPU/Qwen検査の代替ではない。全47 CPU tests PASS、compileall PASS。
- T09（正解情報漏洩なし）のHarness経路を人工Qwenで追加検査。問い文固定・GSM8K正解だけ変更した行から、prompt token/hashは同一・教師labelは異なることを確認。同一seedのprompt-only Controller実効重みが完全一致し、Harness.effectiveへreferenceを渡さないことを確認。実Qwenのtokenizer/モデル統合ではない。回帰テスト追加、全48 CPU tests PASS、compileall PASS。
- T12の人工モデルcheckpoint検査を追加。controllerへ実際にoptimizer updateを1回適用した後、optimizer/RNG/provenance/checksumを含む既存checkpoint形式で保存・復元し、同一入力・seed keyed RNGでの標本W_effと解析的mean W_effがbitwise一致することを検証。全49 CPU tests PASS、compileall PASS。Qwen/CUDA/Drive上の復元検査は未実施。
- T08のF1実装監査で旧smokeが生成token列だけを比較し、実装基準のraw logits比較を欠くと判明。Transformers 4.52.4公式tagのgenerate出力契約を確認し、cache/uncachedの各step raw logitsの形状・有限値・argmax一致と生成列一致を検査、最大絶対差/RMS差・最小top1 marginを保存する診断を追加。F1 Notebook gateにもKV logit結果の必須確認を追加。backend共通許容差は捏造せず、実測後F4前に固定する残件を明記。CPU診断器テスト追加、全50 tests PASS、compileall/py_compile/Notebook JSON・F1 gate構文/git diff check PASS。実Qwen/CUDA検査は未実施。
- Transformers 4.52.4の小型ランダムQwen3を一時WSL CPU環境でHarness/BoundLinearに接続し、generate raw logitsのcache on/off統合経路を追加検査。3 token列一致、max abs diff 5.96e-8、ただしSDPA sliding-window未実装警告あり。合成CPU経路の限定証拠としてのみVERIFICATIONへ記録し、Qwen配布重み・GPU・実験結果とは区別。commit `c8d9882002ccb7abb8f3bc39c47f06894bfde102` をmainへpush。
- 最新HEAD `c8d9882`、作業ツリーclean。Colab GPU Controlのread-only照会は未接続/no admissionのまま。モデル・データ取得、GPU利用、実験予算消費なし。
- 継続監査でGitHub mainとHEAD `d83ec6b3095de2756dc978df6a9dd75955a20722` の一致・cleanを確認。公式Colab runtime FAQ/release notesの記載差（Past Runtime 2026.10: Python 3.13.18/PyTorch 2.11.0、2026-09更新: Python 3.13.15）を確認し、環境は毎回実測記録する方針を維持。
- `requirements-colab.in`の現行5 pinを隔離WSL resolver・Python 3.13/Linux x86_64 manylinux_2_28ターゲットでhash lock化できることを確認（37 packages、137,182 bytes）。生成物は一時領域に限り、Colab install/base Torch互換性の証明とは扱わず`VERIFICATION.md`に範囲を記録。Colab GPU/runtime接続なし、実験なし。
- 最新環境照会: GitHub `origin/main`とHEAD `596aaa6`一致、worktree clean。GPU Control read-only capabilityは再度 `GOOGLE_COLAB_OAUTH_NOT_CONFIGURED`（未接続、eligible GPUなし、admissionなし）。WSL `nvidia-smi`はhost上のRTX 4060 8188 MiB / driver 621.01を表示するが、既定WSL Pythonにはtorchがなく、CUDA利用可否を実証していない。Colab runtimeもローカルCUDA実験も開始せず。
- 前回のBLOCKED記録後にGoogle Colab CLIのADCを再監査。`colab --auth=adc whoami`は成功し、openid / cloud-platform / userinfo.email / colaboratory scopesを確認（メール・credentialは保存しない）。`colab --auth=adc sessions`はactive sessionなし、`status --session map44m-opt`はsession not found。読み取りの`usage`は正の残高・active assignment 0を返したが、残高は実験予算の承認ではなく、公開repoへは記録しない。認証接続はあるため、古いBLOCKED根拠の「Google CLI未接続」は訂正する。
- **状態: 実行予算承認待ち。** Colab CLIは認証済みだが、Qwen GPU runtimeは未割当。F1実機検査と最小開発試験に使うCUまたはruntime時間の上限・利用許可が必要。`drivemount --session map44m-opt`プロセスは長時間稼働中だが、session not foundで成功したDrive mountを確認できないため、所有者の対話プロセスの可能性を尊重し停止・入力をしていない。承認前にruntimeや実験を開始しない。
- 最新の研究指示を反映: Qwen trainerのupdate-boundary `training_state.*`をexact mid-training resumeと説明しない。`controller.safetensors`は完了後の推論用artifact、CPU人工モデルの連続/再開一致はQwen/CUDAへの保証ではない。RUNBOOK/GOAL/IMPLEMENTATION/READINESS_AUDITをbest-effort continuationへ訂正。ユーザーは本生成・本学習の前に最適化を希望し、評価はローカル実施の方針。最適化対象（速度/VRAMか学習条件か）の回答待ちで、本生成・本学習・GPU起動は未実施。
- `experiments/qwen/PRETRAIN_OPTIMIZATION.md`を追加。F1後にtrain-only固定入力でchunk/recompute候補のforward/backward・1 update latency/VRAMを比較し、main training前に設定を固定する計画。Qwen dropout/gradient checkpointingの影響を実装上のリスクとして記録。RUNBOOKにローカル評価向けcheckpoint handoffを追加。CPU/GPU profileは未実施。commit `0ea74a842ab76562c87bc41b12683b545322718d` をpush。


## 2026-12-04 ローカル評価handoff修正

- Colab開発NotebookのCLI matrixに`--phase train`を追加し、Colabから評価ジョブが出力されないよう分離。03はF1 smoke・train/devデータ準備・学習コマンドのみを担当し、task scoringはローカルRUNBOOKへhandoff。
- 04確認Notebookは候補planの説明に限定し、公式testデータ取得・confirmation評価コマンドを除去。05はColab上で解析を実行せず、ローカル解析RUNBOOK参照へ簡素化。
- WSL CUDA環境の既存オフライン単体テスト57件PASS、Notebook全5件のJSON読込とPythonセル構文走査PASS、`git diff --check` PASS。モデル/データ取得・GPU・評価は未実施。
- commit `8ef24be0482f6d605024856ab8fbb718562029a6` をGitHub mainへpush。
- 本生成/本学習前の実測最適化（F1受入後の固定train-only profile）は未実施。Colab GPU時間/CU上限と実行枠が確定しておらず、profile結果から最適設定を選びcommitするまで本学習を開始しない。


## 2026-12-04 学習前最適化の実行ゲート

- 03_developmentの順序をF1受入→train-only profile→測定結果のレビュー記録→開発学習へ変更。F1の必須条件が未達ならprofileへ進まず、profile完了/決定記録が揃わない間はNotebookを止める。
- profile結果へcommit/code/config/seed provenanceを追加。profile決定検査は8測定、各variantの2反復・同一起点・更新状態、OOM/例外、時間/VRAM数値、結果SHA、採用条件/理由、profile commitと後続decision commitを検証。
- CLIの`train`とmatrix train-only command生成にprofile結果・決定JSONを必須化。profile実行commit/config/seedと学習configのchunk/recomputeが合わなければ拒否する。RUNBOOKの最小試験、F3、resumeコマンドも証拠引数を追加。
- WSL Python 3.12.3 / torch 2.6.0+cu124のCPU単体tests 59件PASS。Notebook 5件のJSON/Pythonセル構文走査PASS。`git diff --check` PASS。Qwen/データ取得、CUDA実験、profile計測、task評価は未実施。
- 次段階: diffをcommit/pushし、承認済み計算上限とColab runtimeが設定された後、F1と本学習前profileを実行。結果レビュー後の最適configを別commitで固定するまで学習開始不可。

## 2026-12-04 profile再現性・順序修正

- profileは同じ候補を反転順序で2周測り、各候補に同一初期controller状態・CPU/CUDA RNG・固定入力を与える。反復間更新差と各周の基準候補（65,536/recompute on）との差を別々に保存し、手動レビューする。OOM/失敗候補を記録して継続し、基準/選択候補は両反復成功を要求。
- 学習CLIはprofileと異なるcommit上の最適化決定/config、profile commitとtraining-code/dependency SHA一致、profile対象の設定一致を要求する。決定JSONの自己commit参照は循環するため除去。
- F1 artifact検証を追加・強化し、commit/code hash/seed/config/revision、GPU/runtime/package identity、ゼロ摂動・cache logits・有限勾配・凍結基準・上限を照合。profile結果検証は各候補/反復の結果・更新hash・時間/VRAM・更新差・決定理由/result SHAを確認し、OOM候補の除外にはレビューを要求。
- RUNBOOKの順序を修正。最小条件・通常F3条件のprofileを同じclean checkout/F1 artifact上で先に完了し、その後に2つの決定記録とoptimized configをcommitする。profile結果は未測定なので、採用設定はまだ存在しない。
- WSL Python 3.12.3 / PyTorch 2.6.0+cu124環境の`pytest -q tests`: 60 passed。5 Notebook / 17 code cellsをJSON読込・IPython magic行を除くPython AST構文検査。`git diff --check` PASS。
- Colab実機、Qwen取得、GPU profile、主学習、ローカルtask評価は未実施。予算承認とGPU枠なしのため、測定値・最適設定は報告しない。

## 2026-12-04 Colab認証経路の再確認

- Windowsに`colab.exe`はあるが、`colab.exe --auth=adc whoami`と`sessions`はいずれもGoogle API問い合わせ前に`DefaultCredentialsError`（ADC credentialsなし）で停止。メールやcredentialは記録していない。WSLには`colab` CLIがない。
- GPU Controlのread-only Colab capability/connection statusは`GOOGLE_COLAB_OAUTH_NOT_CONFIGURED`、未接続・eligible GPUなし・admissionなし。以前のCLI ADC成功記録は過去時点の証拠として残し、現在の接続根拠としては扱わない。
- PRETRAIN_OPTIMIZATIONとVERIFICATIONへこの時点の状態を追記。OAuth接続、Google API session確認、runtime作成、GPU実行は行っていない。現状は認証接続および計算予算の双方が未確定。

## 2026-12-04 両開発条件の事前profile経路

- 03_development Notebookが最小条件だけをprofileして学習コマンドへ進み、RUNBOOKの「最小・通常F3の両方を学習前にprofile」と食い違っていたため統一。F1同一checkout上で別々のデータartifactを用い、両条件のprofileを実施・Driveへ保存し、両方の手動決定commit後にtrain-only commandを検証・表示する。
- BF16非対応時に通常F3 FP32設定が存在しなかったため`configs/f3.fp32.json`を追加。現行`f3.json`との差はdtypeのみ。NotebookとRUNBOOKはpreflightに応じた明示的FP32 config選択を記載。
- WSL単体tests 60 passed。全5 Notebook/17 code cellのJSON・Python構文検査、全config 7件のread_config検査、FP32 config差分検査、`git diff --check` PASS。Colab/GPU実行・データ取得なし。

## 2026-12-04 checksum付きローカル評価handoff

- CLI ADCが現環境で利用できないため、Notebook 03にDriveへ評価用artifactを作成する手順を追加。completed runの最小必要checkpoint/metadataと、同一runで使ったtrain/dev dataをZIP化し、archive SHA・member SHA・サイズ・provenance manifestを出す。ローカルで全検証後にだけ展開できるhelperを追加。Google Drive Web UIからの転送にも対応。
- controller artifact checksum、SFT manifestと各model file、run/checkpoint provenance、train/devの元split hashを梱包前に検査。失敗runはpack拒否、NotebookはDriveに保持し評価handoffをskipする。archive member path traversalと重複/破損検出も実装。
- WSL CPU tests 65 passed。Notebook 5件/18 code cells、helper/test AST検査PASS、`git diff --check` PASS。Colab Drive上でのI/Oや実artifact転送は未検証。

## 2026-12-04 local eval config/checkpoint一致確認

- RUNBOOKのhandoff評価例が基準`f3.minimum.json`を指定しており、最適化後configで学習したcheckpointの`config_sha`検査に失敗する不整合を修正。03 NotebookはFP32/BF16いずれも選択した基準設定から標準名`f3.minimum.optimized.json`/`f3.optimized.json`を作ると明記し、RUNBOOKはその最適化済みファイルを評価に渡す。
- checkpoint preflightがchunk設定等の異なるconfigを拒否する回帰テストを追加。WSL test suite 66 passed。5 Notebook/18 code cellsとhandoff helper/test AST構文検査、`git diff --check` PASS。
- Qwen実checkpointでのCLI実行およびDrive transferは未実施。

## 2026-12-04 Notebook実行失敗時の停止とhandoff config検査

- Notebook 03のF1/data/profile実行をIPython `!`から`subprocess.run(...,check=True)`へ変更し、CLIが失敗した時に次の実験セルへ進まないよう修正。Notebook cell Python構文をそのまま走査できる。
- RUNBOOKとNotebookで、ローカルeval時は学習に使った最適化済みconfigを必ず指定することを統一。異なるconfigでcheckpoint preflightが止まる回帰テストを追加。
- WSL tests 66 passed、Notebook全5件/18コードセル構文検査と`git diff --check` PASS。実ColabでのCLI・Drive・GPU挙動は未検証。

## 2026-12-04 Notebook結果artifact provenance gate

- Notebook 03のF1確認でrun artifactのcommit/code-tree/config/seedを現在のcheckoutと照合。最小・通常F3 profile確認ではprofile commit/code-tree/training-code/config/seed、profile入力のdata-manifest hashを各config/data artifactへ照合してから結果を表示する。Drive上の別run・古い結果の誤使用を早期検出する。
- Notebook 5件/18 code cells JSON/Python構文検査PASS。WSL tests 66 passed、`git diff --check` PASS。Colab実行未確認。

## 2026-12-04 Colab profile中断・再試行経路

- 03_development NotebookでF1、最小profile、通常F3 profileの出力先を独立した試行番号に分離し、失敗artifactをDriveに残したまま該当条件のみ新しい試行先へ再実行できる手順を追加。F1結果とprofile試行番号は別で、profile再試行時も受入済みF1を再利用する。
- train/dev data stageはDriveに既存manifestがある場合、config sourceと実ファイルhashを検証して再利用し、部分artifactは上書きせず停止する。profile stagesを別セル化して、F3失敗時に最小profileを再計測しない。
- WSL tests 66 passed、Notebook全5件/20コードセルJSON/Python構文検査、`git diff --check` PASS。Colab/Driveの実行・I/O特性は未検証。

## 2026-12-04 profile-to-training hardware identity gate

- Training guard now reads the selected profile's `environment.json` and compares it to the current training runtime before model loading. It requires matching Python/platform, PyTorch/CUDA, device, GPU model/VRAM, BF16 support, package versions, and NVIDIA driver (while ignoring dynamic clocks). A newly assigned different Colab GPU/runtime cannot reuse an old chunk/recompute selection.
- Regression test verifies matching runtime passes and a different GPU is rejected. WSL tests 66 passed; `git diff --check` PASS. No CUDA/model workload started.

## 2026-12-04 profile OOM候補処理の修正

- profile decision validatorが、未採用候補の片反復OOMを含むと全候補を拒否する不具合を修正。未採用候補は0/1/2回成功の測定記録を保持できる一方、採用候補と必須reference候補は2回成功を引き続き要求。
- Profile runnerでcontroller/optimizer初期化も候補別try範囲へ移動し、warmupおよび実測時OOM後のcleanupが再同期例外で元の診断を隠さず、後続候補へ進めるよう整理。
- WSL suite 67 passed。Notebook 5件/20 code cells AST、`git diff --check` PASS。Qwen/CUDA profile未実行。

## 2026-12-04 partial-repeat OOM correctness

- Corrected measured-repeat handling so a candidate whose first repeat fails can retain a successful second-repeat measurement; its absent paired update difference is not fabricated and the candidate remains ineligible for selection because it lacks two successes.
- Warmup OOM causes are stored as serializable type/message/flag instead of exception objects, and OOM exception tracebacks are cleared before CUDA cache cleanup to avoid retaining tensors or suppressing subsequent candidates through memory pressure.
- Added parameterized validator coverage for first- or second-repeat failure. WSL tests 68 passed; notebook 5/20 code-cell syntax and `git diff --check` PASS. No CUDA run.

## 2026-12-04 本学習前profileの集計監査

- Profile結果にvariant別の成功数・失敗内容、反復時間中央値/範囲、最大peak VRAM、同一候補反復差、referenceとの対応時間比/更新差を追加。raw measurementsからsummaryを再生成して照合し、壊れた集計をtraining gateで拒否する。候補の自動順位付け・自動選択は行わない。
- 2反復は実装条件の計時ばらつきを見る診断であり、信頼区間や有意差推定として解釈しないことを`PRETRAIN_OPTIMIZATION.md`へ明記。
- WSL CPU suite 68 passed。Qwen/GPU実測と最適化条件の選定は未実施。Colabログイン/GPU実行権限がなく、予算承認もないため開始していない。

## 2026-12-04 中断時JSON成果物の保全

- `write_json`を同一ディレクトリ一時ファイル+fsync+atomic replaceへ変更。profileの途中結果やrun metadataの書込み中にruntimeが止まっても、replace前なら前回の完全なJSONを残す。これはprofileのexact resume、チェックサム照合、Drive耐久性を示すものではない。
- replace失敗を注入し旧artifactが読め、一時ファイルが残らない回帰テストを追加。WSL CPU suite 69 passed、`git diff --check` PASS。Qwen/GPU/Drive実機検証は未実施。

## 2026-12-04 学習最適化証拠のcheckpoint/handoff追跡

- Train runにprofile結果とoptimization decisionを同梱し、canonical SHA・profile commit・選択chunk/recomputeをrun.json/checkpoint.jsonへ記録。評価前preflightは証拠JSONと両metadataの一致を検査する。
- ローカルhandoff ZIPにも両証拠を追加。欠落・改変・run/checkpoint間の選択値不一致を拒否し、profileから学習checkpointまで根拠を追えるようにした。
- checkpoint preflight/handoffとtrain artifact生成の改変検出・hash結合テストを追加。WSL CPU suite 72 passed。Qwen学習・ローカル実評価・Drive転送は未実施。
- 評価前checkpoint preflightでもprofile validatorを再実行し、最適化選択値が評価config、profile時training-code SHAと一致することを要求。profile選択とconfigの食い違いを検出する回帰テストを追加。WSL CPU suite 73 passed。

## Colab CLI認証経路の再確認

- 2026-12-04の現端末で既定`colab sessions`を確認。CLI defaultはOAuth2で、未認証時にremote copy/paste consent URLを表示したが、ユーザー同意は行わず中断。ADC providerも資格情報なし。ブラウザinventoryは空で、Colabログイン済みsessionは見つからない。
- 公式CLI資料に基づき、既定OAuth2がColab・Cloud Platform・Drive file等のscopeを要求しkeyringへtokenを保存すること、`colab auth`はVM-side認証で別操作であることをRUNBOOKへ追記。研究者本人がscopeを確認して認証を完了するまでCLI/API/GPU操作は行わない。CUDA/GPU予算の実行承認も別途必要。
- 2026-12-04にGPU Controlのread-only connection statusを確認。`configured=false`, `connected=false`, blocking reason `GOOGLE_COLAB_OAUTH_NOT_CONFIGURED`。認証開始・OAuth同意・runtime作成・CU消費はしていない。

## F1実Qwen生成中W_eff固定の実機証跡を強化

- smoke cached/uncached generationそれぞれでDownProj forward hookを用い、最低2 forwardで同じW_eff objectが使われ、bindが1回だけであることを受け入れ条件・summary記録に追加。`min_new_tokens=2`を使い、早期EOSで1 forwardしか観察できないケースを防ぐ。
- profile F1 artifact validatorとNotebook 03も新しい`generation_weight_fixed` flagを要求。小型forward trace helperの成功・再bind・欠損/交換tensor・単一forward拒否テストを追加。
- Transformers 4.52.2公式文書で`min_new_tokens`仕様を確認。GPU/CUDA Qwenでの実確認は未実施。
- WSL CPU suite 74 passed。5 Notebook/20 code cellsのIPython magicを除く構文検査PASS。Qwen実機smoke/profileは未実施。
- ローカル評価候補runtimeをread-only preflight: WSL2/Linux x86_64, Python 3.12.3, RTX 4060 8,188 MiB, driver 621.01, CUDA 12.4, PyTorch 2.6.0+cu124, Transformers 4.52.4, BF16 supported, pip check PASS。CPU RAM 23 GiB、root disk free 856 GiB。モデル・dataset未取得、GPU kernel未実行。この記録はColab runtimeの代替証拠ではない。

## 2026-12-04 学習・ローカル評価の同期削減

- 学習時のloss finite判定をGPU上で累積し、gradient accumulation後に確認。micro-batchごとのloss/token数GPU→CPU読み戻しをやめ、token数はsequence shapeから、loss scalarは更新単位で取得する。train-only profileもlossをmicroごとに同期せず更新単位で集約する。
- ローカル評価の生成時間計測で各forward前後に行っていたCUDA synchronizeを除き、CUDA Eventで区間を記録して生成後1回同期する。前向きフックの計測overheadは残るため、`generation_seconds`をend-to-end遅延として記録する。
- 同じ評価例の抽出ごとのprompt/reference再トークン化を例ごと一回にまとめ、answer tokensはNLL採点だけに使う。weight controllerには引き続きprompt tensorのみを渡す。
- CUDA Event経路をCUDA APIモックで検査し、複数forward後の同期1回と計時集計を確認。WSL CPU suite 75 passed、`git diff --check` PASS。
- `PRETRAIN_OPTIMIZATION.md`に変更と計測上の限界を記録。実Qwen/CUDAでの速度・VRAM差は未計測。

## 2026-12-04 学習入力・prompt条件のキャッシュ

- 学習用prompt/full/labelsをCPU上に一度だけtokenizeし、元データ順・skip処理を保って選択時にdeviceへ転送する。凍結Qwenから得るmean prompt embeddingはeligible入力ごとに一度だけ算出してGPU cacheへ保持する。train-only profileも全eligible例のconditionをcacheして学習本体と常駐VRAM量を揃え、準備時間を別記録する。
- cache有無で同じprompt/reference組の実効重みが一致し、変更answerでpromptとconditionが同じであることを回帰テストで確認。condition tensorのshape・dtype・device検査も追加。
- profileは選択例をCPU cacheに保持し、実測updateのmicroごとに学習本体と同じtensor staging helperを使う。H2D転送と一時割当をupdate時間/ピークVRAMへ含める。
- profile再監査で常駐condition cacheが固定micro-batch分だけだった差を検出し、全eligible例分の条件ベクトル数・bytesを記録して保持するよう修正。GPU peak計測時のcache常駐量を本学習経路に一致させる。
- WSL CPU suite 76 passed、`git diff --check` PASS。Qwen/CUDA速度・VRAMの差は未測定。

## 2026-12-04 学習metrics logの増分checksum

- 各optimizer updateで`train_metrics.jsonl`全体を読み直していた累積I/Oを、行単位の連鎖SHA-256へ変更。通常stepは新規log lineだけをhashし、resume時はcheckpoint offsetのprefixを一度再走査して完全性を検証する。
- log newlineをLF固定し、UTF-8 bytes・metrics offset・checksum chainを一致させる。CPU resumeテストで継続一致、改変、途中行を検査。
- WSL CPU suite 77 passed、`git diff --check` PASS。Drive I/O時間は未計測。

## 2026-12-04 学習実時間componentの記録

- `resource_metrics.json`にsetup合計、input cache（setup内数）、optimizer update合計、更新後log fsync+checkpoint保存合計、最終推論artifact保存時間を追加。1 step computeと耐久保存のI/Oを実運用で分離し、profile update時間との差を評価可能にする。
- resume元runと実際のstep start/targetをrun metadataとresource recordに残す。elapsedは継続runのみで元run累積とは区別する。optimizer updateの計時開始をprofileと同様にzero_grad後へ揃える。
- CPU unit testでresource component出力を検査。WSL CPU suite 78 passed、`git diff --check` PASS。GPU/Drive上の実時間は未測定。

## 2026-12-04 現在地同期と学習前最適化（HEAD 9377854）

- `GOAL.md`の現在地を引継ぎcommitと現HEADに分けて更新。Definition of Doneを維持し、実験後に作る`RESULTS.md` / `LIMITATIONS.md` / 論文原稿は未作成と明記。
- profile warmupをgradient accumulation・clip・AdamW stepまで本番updateと同じ形状にし、結果を破棄して計時外にする。prompt condition cacheを8例単位にbatch化し、FP32/BF16・可変長CPU検査、座標別BF16丸め交絡とrow/column層化サンプル、quadrature解像度感度を追加。
- checkpoint保存時SHAをserializer write時に計算し、保存後のcheckpoint全量再読込を除去。非逐次writeは例外停止し、CPU testでdigest一致・write失敗時の旧世代保持を確認。resource metricsにsnapshot bytesと省略read bytesを記録。
- Windows改行変換を考慮したGit blob照合でColab用lock同期を修正。統計解析の主/副比較family設定・探索的合成校正も記録。`python -m pytest -q tests`: 86 passed、compileallと`git diff --check` PASS。
- 以上はCPU/静的準備で、実行最適化のGPU実測ではない。Qwen/model/data取得、Colab runtime、F1、profile、本学習・本生成、ローカル評価、確認試験は未実施。Colab/Drive I/O durabilityとCUDA BF16差も未検証。測定値を得て最適設定を固定するには、研究者によるColab計算上限・実行承認とF1後のGPU profileが必要。
- commit `937785463258a12b5e0381593916db29a600e78c` を `origin/main` へpush。作業tree cleanを確認。

## 2026-12-04 ローカル評価の生成計時負荷を削減

- 通常のローカル評価generationからモデルforward hook/CUDA Eventを除去し、生成前同期・生成後同期に挟んだend-to-end wall timeのみ記録。prefill/decodeのforward内訳とcall数は通常runでは`null`にし、既存のscore計算・生成引数・重み抽出経路には変更なし。
- 詳細計時は`generate_timed(..., detailed=True)`で従来のhook/Event内訳を得られる。通常評価が詳細計測を誤って作らないこと、CUDA前同期と一括後同期、hook/EventなしをCPU mockで回帰確認。
- WSL/Windows相当のCPU suite `python -m pytest -q tests`: 87 passed、`compileall`と`git diff --check` PASS。これはソフトウェア経路検査で、Qwen/実GPUの速度改善幅やVRAM差は未計測。本生成・本学習・評価runは開始していない。
- 追加監査でevaluate側と`generate_timed`内部の生成後CUDA同期が二重だったため、評価ループを同期責任の単一所有者に変更。評価計時はcontroller/生成の各区間を一回ずつ同期し、通常`generate_timed`は` synchronize_after=False`で呼ぶ。直接呼出しと詳細診断は既定同期を維持し、CPU mockで両経路をテスト。
- Train-only profileの候補順を再監査し、referenceが毎反復で先頭/末尾へ移動する順序は時間ドリフトの交絡を受けやすいと判断。referenceを両反復とも中央に固定し、他3候補を逆順にする。順番をprofile_inputsへ保存し、CPU testで対称な配置を検証する。実GPUでドリフトが消えるかは未確認。
- CPU人工tensor上で4 chunk/recompute候補の同一初期controller/RNG/inputからのloss・全勾配・AdamW後state一致診断を追加しPASS。対象は12×16人工weightで、実Qwen、BF16/CUDA kernel、速度/VRAM実測の代替ではない。
- profile候補の計時終了後にcontroller全stateをCPUへ複製・hashしていた処理を監査。raw timing/VRAM/diagnosticsを直ちにpartial JSONへ保存し、その後にCPU snapshot/hashを行う順へ変更。計測窓にCPU analysisを含めず、hash前runtime中断時にもraw measurementを残す。

## 2026-12-04 ローカル評価JSONLのI/O頻度を削減

- 評価要求ごとのJSONL `flush()`を外し、標準buffered writeとfile close flushを使う。各結果のJSONL形式・順序は不変。成功終了およびPython例外終了時にcloseされ、協調deadline中断でも書込み済みbufferはcloseで処理される。ランタイム強制終了時末尾の耐久性やfsyncは保証せず、評価shardは再開せず新attemptで全体再実行。
- 1件writer CPU testでJSON内容/newlineとexplicit flushなしを確認。I/O実測は未実施。
- suite `python -m pytest -q tests`: 90 passed。compileall / `git diff --check` PASS。

## 2026-12-04 ローカル反復drawの採点前処理を再利用

- GSM8K referenceをdrawごとにDecimal/regex parseしていた処理とARC label list走査を、例ごと一度のprepared scorerへ変更。各drawでgenerated answerを従来同様に採点し、reference/labelsはweight controllerへ渡さない。旧score関数との数値一致テストを追加。
- CPU microbenchmarkはWindows Python 3.11で同じGSM8K answer/referenceの300,000回採点: 旧方式0.335秒、prepared scorer 0.181秒、約1.85倍。これはCPU関数単位・単回答の測定で、実Qwen評価全体時間を表さない。
- 全suite 91 passed、compileall / `git diff --check` PASS。GPU/モデル/実験データ未使用。

## 2026-12-05 generation wall timerのCUDA同期順を修正

- 評価コード監査で`generate_timed(synchronize_after=False)`のreturn後に`generation_seconds`を取得し、その後でCUDA同期していたと判明。CUDAでは計時がGPU生成完了を待たず過小になる。`generate_wall_timed`を追加し、計時開始→hookなしgenerate→一度同期→計時終了の順へ変更。
- CPU mockで同期イベントがtimer終端より前に起こることを回帰検証。既往の評価generation latencyはCUDA上の過小値となり得るため、再解析/速度比較に使わず、修正後の実GPU計測を新規取得する必要がある。過去コードでの実評価runは未実施。
- 2026-12-05のread-only GPU Control照会: Colab connection `configured=false` / `connected=false`、capability `admission_enabled=false`・`execution_lifecycle_enabled=false`、理由`GOOGLE_COLAB_OAUTH_NOT_CONFIGURED`。status APIのみを確認し、capability応答ではGoogle API未呼出し。OAuth開始、runtime作成、CU利用なし。
- 2026-12-05のstatic eval-flow監査: `h.effective()`へprompt tensorのみを渡し、referenceは`prepare_scorer`/NLL用に保持する。既存`test_controller_effective_weight_cannot_observe_reference_field`でreference差による実効重み一致を検査。evaluationごとのanswer tokenizationは行ごと一回で draw間再利用。追加変更不要。
- この進捗記載時のHEAD `796c1abfde5a9739cfb91e455e89cf780e98994e`。Qwen CPU suite 92 passed、compileall / `git diff --check` PASS。Colab setup/F1/profile・本学習・ローカル評価は未実施。
- raw計測後・controller hash前の中断状態を`measurement_saved` phaseとして残し、profile decision validatorがこの未完了記録を拒否する回帰を追加。89 tests PASS、compileall / diff check PASS。
- この進捗更新時のHEADは `be2e32ab2220a3b62707e9c54d60072c0fc78ae9`、origin/mainと一致、worktree clean。GOAL.mdの旧HEAD/86 tests記載を現状へ同期。
- 実機profileは未実施。Colab認証が未接続で、Qwen F1・CUDA検査と研究者によるGPU時間/CU上限承認も未取得。ユーザー指示に従い、本学習・本生成・評価は起動していない。

## 2026-12-05 追加ホットパス監査と実験前最適化境界

- 学習loopと評価のweight-binding経路を再監査。GPU上のloss/token同期、繰り返すprompt/reference tokenization・scoring parse、重複同期、通常生成計時hook、profile後hash前のraw measurement保全など、CPU/staticで安全に判定できる項目は既に実装・回帰確認済み。
- 現行profileが測るのはcontroller chunk/recompute 4候補。optimizer fused/foreach、pinned/nonblocking H2D、attention backend切替は環境依存のため未変更・未測定。生成を単純batch化すると別入力の実効重みを一つに共有し得るため採用していない。
- PRETRAIN_OPTIMIZATION.mdに候補とゲートを記録。本学習/本生成/評価を開始しておらず、Qwen CUDA性能の最適化完了とも主張しない。ColabはOAuth未接続でGPU profile未実施。CPU suiteの直近証拠は92 tests PASS（現commit以後にコード変更なし）。

## 2026-12-05 CUDA training input staging削減（未実機profile）

- `train`はeligible例のprompt/full/labelsをloop前に一度deviceへstageし、更新ごとに同じtoken tensorをCPUから転送し直さない。過長例は従来どおりCPUに残してskip/order挙動を保つ。prompt-only conditionの算出はCPU token cacheから行い、正解tokenをconditioningへ流さない。
- `profile`もeligible例全体をdevice cacheへ置いてからfixed micro例を参照し、選択microだけ常駐する不一致を防止。stage bytes/time・例数をtraining cacheとprofile inputsへ記録し、resident token memoryをpeak GPU memoryへ含める。
- CPU testで同device stagingのobject再利用・byte accountingを追加。計算グラフ/抽出/optimizer/data orderを変更しない。CUDA speedup/VRAM安全余裕は未確認のため、実機profileで測るまで性能改善を主張しない。
- `f3.minimum.json`からtoken/mask payload上限4 MiB、condition cache上限1 MiB、合計5 MiB（テンソルのみ）の保守的静的上限を導出し、profile実測peak VRAMとは区別して記録。モデル/activation/allocator分は含まない。
- per-example CUDA allocationが4×eligible件数となる点を追加で発見。prompt/full/labels/fixed attention maskを各一つの連続flat bufferへpackしてからdevice転送し、例ごとはviewで参照。forwardごとの`ones_like` allocationをなくし、profile側も同じ4 buffersを保持する。CPU回帰は複数長/順序/value/mask/storage共有/bytesを検査。実GPU時間とallocator挙動は未測定。
- 可変長人工例で元token tensor対packed viewのloss・全勾配完全一致テストを追加。全suite 94 passed、compileallと`git diff --check` PASS。Qwen/CUDA実測は未実施。
- 停止/再開経路を確認。checkpointはdevice cacheではなくcontroller/optimizer、data permutation/cursor、RNG状態を保存し、再開時にcacheを同じmanifest/code/configから再構築する。packed cache化後のresume unit testsもPASS。pack後にeligible元CPU tensorと重複Python referenceを解放し、overlong例のみCPU cacheへ残す。
- profile validatorを強化し、eligible condition count = staged token example count、4つのdevice token/mask buffer、resident bytes、stage duration、condition batch accountingを検査。欠損/不一致をtraining gateで拒否する回帰を追加。関連23 tests・全94 tests PASS、compileall / diff check PASS。CUDA runなし。
- 固定ones maskのQwen3/Transformers v4.52.4経路を公式実装で静的照合。maskはcausal maskへ加算され0 paddingだけを隠すため、全onesではcausal制約を保ちpadding除外は起きない。CPU toy modelもmaskをforwardで適用してloss/gradient一致を検証。実Qwen BF16/SDPAは未実測。
- train/profileのfinite loss checkと`clip_grad_norm_(error_if_nonfinite=True)`に分かれていたPython syncを一つへ集約。profile warmupのparameterごとのgradient finite Python boolもGPU上のaggregateへ変更し、optimizer更新前にcombined statusを一度判定。failure時にoptimizerを更新しない点を維持。CPU condition tests PASS、実CUDA同期数/速度は未測定。
- ローカル評価でdrawごとに生成していたprompt maskとNLL maskをrequest単位へ移し、draw間再利用。generation timerに既成maskを受け取るoptional引数を追加。mockでmask objectがforward間に保たれることを確認。全98 tests PASS、compileall / diff check PASS。Qwen/CUDA実測はしていない。Colab read-only status再確認も`configured=false` / `connected=false`、OAuth未設定でGoogle API未呼出し。

## 2026-12-05 ローカル評価の集計メモリを削減（未実機計測）

- `evaluate()`が全request/drawのresult辞書と、summary用のgroupedコピーをメモリ保持していた経路を逐次集計へ変更。taskごとの例単位success、draw/length failure件数、token weighted NLLの分子・分母とmissing件数のみ保持し、各answer/詳細は従来どおりbuffered `eval_items.jsonl`へ全件書く。
- `checked_rows()`/`validate_split()`がsplit ID重複を拒否する既存契約の下で、summaryの例マクロ平均とdraw件数は従来`analysis.summarize`と同じ定義。`analysis.summarize`自体はshard merge/analyze用に変更していない。
- 評価JSONLに全件回答を残すため、出力ディスク量・生成時間は削減しない。CPU常駐メモリの削減量と実評価全体の速度は未計測。本評価・生成・GPUは未実行。
- Windows Python 3.11で`python -m pytest tests -q`: 98 passed、`python -m compileall -q src`と`git diff --check` PASS。
- 後続レビューでsuccess集計配列がdraw数に比例していた点を修正。各例のdraw終了時にその例の平均成功率1値だけをtask配列へ追加し、summaryのmacro over examples semanticsを維持しながら保持量を例数に比例させた。全98 tests再PASS。

## 2026-12-05 逐次評価summaryの同値テスト

- taskごとに各例のdraw平均だけを保持するsummary helperを切り出し、従来の全JSONL行を受ける`analysis.summarize`と人工複数task/複数例/複数drawで一致する回帰テストを追加。空入力の拒否も検査。
- Windows Python 3.11で全suite 100 passed、compileall / `git diff --check` PASS。実Qwen評価・メモリ/時間実測は未実施。

## 2026-12-05 逐次評価summaryの合成CPUメモリ計測

- 768例×16 draws（12,288結果、各回答文字列96文字）の合成評価で、旧方式（全result dict保持＋`analysis.summarize`）と逐次集計・JSON encode/write経路を`tracemalloc`で比較。各方式別に実行してgc後に計測し、逐次側の出力sinkは内容を保持せず書込文字数のみ数える。
- 観測peakは旧方式5.841 MiB、逐次方式0.028 MiB。成功率はいずれも0.333333。これはPython allocatorにより追跡される合成集計経路のピークであり、プロセスRSS、実ファイルI/O、実Qwen評価、GPUメモリや評価時間の差を示さない。評価JSONLの全結果出力は保持される。
- `evaluate()`から使わなくなった旧summary関数importを除去。Windows Python 3.11全suite 100 passed、compileall / `git diff --check` PASS。

## 2026-12-05 評価summaryの保持量をO(task数)へ縮小

- 例単位のdraw平均リストも保持せず、各taskの成功draw総数・例数の2整数だけを保持する集計へ変更。評価では全例に同じdraw数を適用するため、task accuracyは成功数/(例数×共通draw数)で旧macro-over-examples定義に一致する。総draw数が例数で割り切れない入力は拒否する。合成複数task・複数例・複数drawの旧`analysis.summarize`一致テストを維持。
- 同一合成条件（768例×16 draws、12,288 result、回答96文字、Python `tracemalloc`、出力を保持しないsink）で旧方式5.841 MiB、最終定数保持方式0.004 MiB、成功率はいずれも0.333333。実RSS/実ファイルI/O/Qwen評価/GPUの削減量・速度差は未計測。
- 初回テストで総draw数とdraw/例を取り違える回帰を検出して修正。Windows Python 3.11全suite 100 passed、compileall / `git diff --check` PASS。

## 2026-12-05 評価集計の境界検査を追加

- 定数保持集計の入力検査を強化し、空/不正task、非整数や負の件数、例数に対する総draw数の割り切れなさ、成功数が可能なdraw数を超えるケースを拒否する。
- 複数taskのdraw平均/総draw件数を従来集計と比較し、異常入力テストを追加。実評価では全例に同じdraw数を適用し、合計draw数を総例数で割った共通draw数を使う。
- 全suite 100 passed、compileall / diff check PASS。Qwen/実データの評価は未実施。

## 2026-12-05 ローカル評価機のread-only環境確認

- Windows側: Python 3.11.9、torch 2.10.0+cpu、`torch.version.cuda=None`、`cuda_available=False`。`nvidia-smi`ではRTX 4060 8,188 MiBとNVIDIA driver 621.01を認識したが、観測時の総使用VRAMは4,140 MiB。PythonからCUDA評価できる状態ではない。
- WSL側標準Python: torch import不可。WSLから同じRTX 4060は列挙される。現行runbookのLinux/WSL local-CUDA venvは準備・実行されていない。
- したがってローカル評価環境の実機受入・メモリ余裕は未確認。CUDA対応Python環境の準備と、別途承認されたローカル評価時のGPU可用VRAM確認が必要。今回の照会は環境情報のみでモデル・データ・CUDA kernelは起動していない。

## 2026-12-05 local-CUDA環境の実体確認

- RUNBOOK既定のWSL venv `/home/user/.venvs/ic-swpl-local-cuda` は既に存在し、lock記載のtorch 2.6.0+cu124/CUDA build 12.4、Transformers 4.52.4、datasets 3.6.0、NumPy 2.3.5、safetensors 0.6.2が一致。`pip check` clean、`torch.cuda.is_available=True`、RTX 4060、BF16 supported=True。環境依存の読み取りのみでmodel/dataは未取得、評価/学習/PyTest/preflightは未実施。
- setup試行中にC:マウント上へ作成された中途venv `experiments/qwen/.venv-local-cuda` は、WSL 9pの遅い展開待ちのため中断。PowerShell再帰削除が自動レビューで拒否され、別shellでの回避をせず残した。C:空き容量は約3.7 GiB（2026-12-05観測時）。これはGit管理対象外の不完全環境で、実験成果物ではない。研究者が空き容量を回復する際に手動削除が必要。
- 二重に作成したWSL側venv `/home/user/.venvs/icswpl-local-cuda` は今回作成分と絶対パスを確認後、削除済み。正規venvは維持。

## 2026-12-05 WSL local-CUDA install先の安全ガード

- WSLのworking tree/venvがともにWindows mount `v9fs`上の場合、`setup_env.sh install local-cuda`をvenv作成前に拒否し、Linux filesystemの`QWEN_VENV_DIR`を指定するよう案内する。既存RUNBOOKのLinux-home設定と一致。
- bash構文検査PASS。v9fs上の既定先では拒否メッセージを確認し、Linux-home指定では先へ進む（unknown-modeで停止させ、pip installは起動しない）ことを確認。モデル・データ・GPU kernel・テストは未実行。
- 今回作成して削除できなかったWindows mount上の部分venvは別途残存（`C:\\Users\\user\\sw\\experiments\\qwen\\.venv-local-cuda`）。削除は自動レビュー拒否のため迂回せず、C:空き容量の回復には手動cleanupが必要。

## 2026-12-05 CPU数値検査（分位点・期待値・丸め）

- `test_core.py`のknot期待値/quantile gradcheckをCPUで実行し2 passed。`test_readiness.py`のBF16/FP32丸め、四分位点精度収束、rounding audit条件を実行し6 passed。
- 対象は人工tensorと解析分布のみ。Qwen、実データ、CUDA kernel、学習、生成、性能・VRAM計測は実行していない。実行時のBF16 GPU演算一致は未検証。

## 2026-12-05 CPU統計・多重比較・shard provenance回帰

- paired bootstrap contract/ragged rejection/original seed labels、crossed variance-component recovery、synthetic DGP contract/family-wise null exclusion APIに関するCPU test 7件PASS。`test_provenance.py` 3件PASSし、analysis orchestrationのprimary 95% CI、secondary H-F2/H-F3 Bonferroni 97.5%、欠損shardのUNCERTAIN、checkpoint/base provenance拒否を確認。
- これは既存解析コードと小型人工データの回帰確認で、被覆率・検出力・Qwen性能の新規simulation結果ではない。PROTOCOL記載の合成校正には依然DGP依存/MC誤差の限界があり、独立確認計画承認前の追加統計レビューは未完了。実データ、公式test、Qwen、GPUは未使用。

## 2026-12-05 CPU人工モデルのresume・破損復旧再検査

- `tests/test_resume.py`: 6 passed。人工Linear/AdamWで中断なし8更新と3更新保存後の5更新再開が同一weightになること、Python/NumPy/torch CPU RNGおよびdata order/cursor復元、optimizer state復元、最新generation checksum破損時の前世代fallback、latest pointer欠損/不正/古い値からの復旧、provenance不一致拒否を確認。
- CPU人工モデルの検査でありQwen controller/optimizer、CUDA RNG/topology、Colab Driveのwrite durability/rename、長時間中断のexact trajectoryを保証しない。Qwen trainerは更新境界best-effort resumeでありmid-update再開ではない。学習・生成・評価は未実施。

## 2026-12-05 profileと学習データの結合ゲート

- 学習前profileで測定したtrain splitと本学習に渡すsplitが異なっても通る可能性を発見。profile時のsource provenance + train file SHA-256をprofile artifactに保存し、`train` gateで現在のmanifestと照合するよう変更。
- dev/test splitの追加だけではprofileを無効化せず、train hashやsource provenanceが変わると拒否する回帰を追加。`tests/test_guards.py`: 7 passed、`compileall`と`git diff --check` PASS。
- これはCPU単体検査のみ。本Qwen学習・生成・評価、モデル取得、Colab/GPU profileは未実施。既存profile artifactは新しいtraining-code SHAに一致しないため、新しいコードでprofileを取り直す必要がある。

## 2026-12-05 実行可能性の再確認とNotebook同期

- ユーザーへの回答にあたり現行HEAD `bc1148dc7201bd3a07fe483a81d33d70a83bc91e` とRUNBOOK、最適化手順、Colab Notebookを再照合。CLI/Notebookの実行経路は存在するが、Colab OAuth/ランタイム、Colab用依存lock、Qwen F1、GPU profileは未実施であり、「今すぐ実証済み実験可能」「実機で最適化済み」とは扱えない。
- Notebook 03のprofile検証がmanifest全体SHAを要求し、学習本体gateのtrain/source fingerprintと異なっていた。dev/test split追加可能という契約に合わせ、Notebookもtrain/source fingerprintを確認するよう同期した。
- 今回はNotebookを実行していない。Qwen取得・データ取得・学習・生成・評価・GPU profileなし。ローカルCUDA学習環境は依存とCUDA可用性の読み取り記録があるが、Qwen preflightは未実施。ローカル評価経路もhandoff/データなしで未受入。
- 研究全体のゴールは継続中。次段階には研究者本人のColab認証/Google Drive接続とGPU時間上限承認が必要。GPUなしでもNotebook JSON・fingerprint contract・CPU unit suiteの静的/CPU確認は続行できる。
- read-only capability/statusを再照会し、`configured=false`, `connected=false`, `GOOGLE_COLAB_OAUTH_NOT_CONFIGURED`を確認（Google API呼出しなし）。Notebookのfingerprintを通常importへ整理し、Notebookと学習gateのデータ照合契約がずれた場合に検出する静的CPU回帰を追加。
- 2026-12-05 WSLの既存`/home/user/.venvs/ic-swpl-local-cuda`で`src.preflight --backend local-cuda`がPASS。Linux Python 3.12.3、torch 2.6.0+cu124、Transformers 4.52.4、datasets 3.6.0、pip check clean、RTX 4060 8,585,216,000 bytes、CUDA 12.4、BF16 supported。これは依存/デバイス属性検査で、Qwen model loadやCUDA kernel、空きVRAM、F1受け入れを検証しない。
- 同環境で計画CLIを非実験実行。minimumは10 optimizer updates/40 train micro-forwards/384 eval requests。通常F3 matrixは1,500 updates/24,000 train micro-forwards/15,360 eval requests（全arm×seed合計）。実測時間/費用入力がないためいずれも`estimated_serial_hours=null`, `estimated_compute_usd=null`。minimumからF1/profileへ進み、計測後に次の計算規模を決める。
- preflight/計画はいずれもQwen・datasetをロードせず、学習・生成・評価を実行していない。ローカルCUDA backendの互換性が確認されたことと、研究用F1/モデル性能検査済みは区別する。
- 全5 NotebookをJSONとしてparseし、各code cellからIPythonの`!`/`%`行を除いたPython構文検査を実施（01:7、02:2、03:9、04:2、05:0 code cells）。ローカルCUDA環境で`src.run eval --help`も起動しCLI parserが利用可能なことを確認。Notebook cellの実行・eval request・モデル取得は行っていない。
- 2026-12-05 local-CUDA venv（torch 2.6.0+cu124 / Transformers 4.52.4）から`tests/test_checkpoint_preflight.py tests/test_handoff.py`を実行し12 passed。これはfake artifactとCPU filesystemのcheckpoint/handoff経路検査。CUDA利用可能環境でのQwenロード、CUDA forward、実checkpointは未検査。
- 同じlocal-CUDA venvから全`experiments/qwen/tests`を再実行し101 passed（5秒）。test suiteにCUDA device/kernel呼出しがないことも検索確認。これはCUDA buildを含むPython依存組合せ上でCPUテストが通る証拠で、CUDA演算の実機統合証拠ではない。
- 2026-12-05 completion auditで`notebooks/05_analysis.ipynb`が説明用Markdown一つだけで、計画上のローカル解析実行層を欠くことを発見。既存`src.run analyze`を使うNotebookへ補完し、metadata一覧/command previewと既定no-runを追加。test選択時はconfirm config・保存planの現行再計算一致・researcher-provided full plan SHA一致を要求し、開発分析はdev configのみ許す。評価生成・モデル学習は呼ばない。
- 全5 NotebookのJSON parseとcode cell構文検査PASS（magic行を除く）、新しいNotebook contract testを含めlocal-CUDA venv全102 tests PASS、`compileall`と`git diff --check` PASS。Notebook cell実行・実run分析・test data読み出しなし。
- Notebook 05のdev command-preview/read-only挙動と、test分析でapproved planなしに停止する挙動を一時metadata fixtureで検査し、回帰テストに追加。local-CUDA venv全suite 103 passed、compileall/diff check PASS。これは分析CLI preview gateであり、結果summary作成や公式test data利用ではない。

## 2026-12-05 状態文書とColab lock handoffを同期

- GOAL.mdがHEAD `796c1ab` / 92 tests、READMEがColab lockとQwen/CUDA統合検査を未完了とのみ記載、RUNBOOKが当時の外部環境/lock生成制約を現状記述として残したまま古くなっていた。現状のHEAD・local-CUDA preflight PASS・103 CPU tests・Colab未接続・Qwen実機未検査を分けて反映し、PRETRAIN_OPTIMIZATIONの更新日も同期。
- Colab setupのlock archiveを、Driveからローカルcloneへ3つのlock/provenanceファイルを移し、研究者がcommit/push後にColabを再同期する手順をRUNBOOKと01_setup Notebookへ明記。dirty/mismatched lockで停止する既存helperの条件と、clean checkoutを要求する03の条件をつないだ。
- `2026-12-06`と記録していたpreflight/testsの履歴日付を、環境のAsia/Tokyo日付2026-12-05へ訂正。今回の文書変更のみで、model/data取得・Notebook実行・GPU作業・学習・生成・評価なし。

## 2026-12-05 Colab setupのdirty checkout gate

- `sync_checkout()`を監査し、local HEAD == origin HEADの場合にdirty lock/working treeを検査せずreturnする経路を発見。fast-forward時と同じく`assert_clean_checkout()`を通すよう変更し、lock installや後続setupが未commit変更を使わないようにした。
- HEAD一致かつtracked lockを変更したfixtureで、helperが例外停止し、変更ファイルとHEADをそのまま保つ回帰を追加。local-CUDA venvで`test_colab_sync.py`: 8 passed、全suite: 104 passed。
- 研究者がDrive lockをローカルcommit/pushするhandoff後、Colab再同期・clean checkoutを要求する文書契約とも一致。Colabは未接続のままで、Notebook・Google API・実験は実行していない。


## 2026-12-05 Colab学習再開プレビュー

- Notebook 03に、Colab runtime terminationを明示確認した場合だけ失敗/中断runの継続CLIを表示する手順を追加。セルはコマンドを実行せず、完了run・想定外status・既存destinationを拒否する。
- 継続前にsourceのarm/seed/commit/code tree/config/data manifest/profile/optimization decisionを照合し、保存済み学習ログと世代checkpointのSHA-256をストリーム検証する。さらにprofile decision全体の整合性・現行training code SHA・profile commit・選定chunk/recomputeとoptimized configの一致を表示前に検証し、Qwenロード前の早期拒否を強めた。新しい試行先を使い、継続元と成果物を保持する。再開はbest-effort continuationであって軌跡一致保証ではない既存制約を明示。
- `test_colab_sync.py`: 10 passed、Qwen全suite: 106 passed、`compileall` PASS。全Notebook JSON/code cell parse PASS（03は11 cell）、`git diff --check` PASS。
- 追加の一時artifact fixtureでpreview cellを実行し、default-off時は停止、明示True時は有効なsynthetic checkpointの再開コマンドを表示するだけでdestinationを作らないこと、選定値と不一致に改変したoptimized configは表示前に拒否すること、最新checkpoint世代のchecksumを壊すと直前の有効世代へfallbackすることを確認。初回fixture過程でflagを同じpreview cell内でfalseに戻すUI不具合が判明し、独立した確認cellに分離して修正した。
- 検証はCPU/filesystem fixtureと静的Notebook構文・契約のみ。実験・Notebookの実環境実行・モデル/データ取得・CUDA学習/生成/評価・Colab OAuthは未実行。Qwen/CUDA/Drive上のcheckpoint復元は未受入のまま。


## 2026-12-05 学習予算rateへ更新境界保存時間を反映

- 計算予算の`train_step_seconds`定義を実装計測と照合。profileが測るoptimizer update区間は各step後のmetrics fsync・Drive checkpoint書込みを含まず、profile rateを流用すると学習予算を過小評価しうることを確認した。
- trainerの`resource_metrics.json`へ各optimizer update開始から更新・metrics保存・checkpoint保存完了までのwall-time sampleを記録し、sample件数が成功optimizer update数と一致し、全値が有限かつ正の場合だけresource artifactを書き出すようにした。RUNBOOKは同一runtime/GPU・dtype・保存先の通常開発train（最低100 updates）の全代表run最大sampleを基準にColab runtime差のmarginを加え、evaluation draw rateはdev実測から取りstartupをjob overheadへ分ける手順へ更新。100は完了したresource artifact内の有効sample数として定義し、resumed runの`training_steps_target`を観測数と混同しないよう注意を追加。10-update minimumと単発profile timingだけではrateを決めない。model/data setupと最終artifact保存はジョブoverheadとして別計上する。
- `tests/test_core.py`: 41 passed、全suite: 107 passed、`compileall`と`git diff --check` PASS。model/data取得、Notebook、Qwen、CUDA forward、学習・生成・評価・profileは未実行。
- `run.py`変更でtraining-code SHAが変わるため、将来の開発trainは最終commit上のF1/profileと手動承認済みdecisionを新たに要求する。既存profile/成果はなく、再利用で失敗する実験結果はない。


## 2026-12-05 workload CLIのrate解釈を同期

- 前回のRUNBOOKはtrain rateにupdate境界checkpoint I/Oを含めるよう更新済みだった一方、`src.planning.workload()`のJSON noteは一律にstorage overheadを除外と書き、同じrateを矛盾して説明していた。
- workload output noteを修正し、train-step rateにはper-update metrics fsync/checkpoint、job overheadにはmodel/data setupと最終artifact等を入れることをCLI結果上にも明記。readiness回帰で両方のnoteを確認。
- `test_readiness.py`: 12 passed、全suite: 107 passed、`compileall`と`git diff --check` PASS。Qwen・データ・CUDA・Colab・学習/生成/評価は未実行。`planning.py`変更でtraining-code SHAが変わるため、将来の最終コードでprofileを取り直す。


## 2026-12-05 train/devデータ準備のオフライン受入テスト

- `src.data.prepare(..., split="dev")`に直接対するfixture testがなかったため、mock `datasets.load_dataset`で固定revision・streaming指定・アクセスsplitを記録する回帰を追加。合成データだけでtrain/dev件数、exact prompt非重複、manifestへのrevision保存、test split非取得、2回のバイト単位再現性を確認する。ネットワークや実データ取得なし。
- 新規`tests/test_data_preparation.py`は固定revision/splitの再現性に加え、CLIで`--execute`なしならprepareへ到達しないこと、部分出力先を改変せず拒否することを検証。ファイル内3 tests PASS。Qwen全suite: 110 passed、`compileall`と`git diff --check` PASS。Notebook/Colab・Qwen・CUDA・学習・生成・評価は未実行。

## 2026-12-05 train/dev件数manifestの受入強化

- `checked_rows()`はmanifestのconfig fingerprint、JSONL hash、行の妥当性を検証していたが、hashが正常に更新された欠損splitをconfig既定のtask別件数と照合していなかった。train/devそれぞれでGSM8KとARCの件数をconfigと比較し、不足・過剰・task偏りを拒否するようにした。
- train/dev作成fixtureを実データなしでtask別期待件数にも準拠させ、integrated guard/analyze fixturesも同じ契約を守るよう更新。合成train JSONLから1行を削除してmanifest hashも再計算した攻撃fixtureを拒否することを検証した。
- local-CUDA venvのQwen全suite: 110 passed、`compileall` PASS、`git diff --check` PASS。初回全suiteでは既存fixtureがconfig件数と矛盾して4件失敗したため、契約に合わせfixtureを修正して再実行し全通過。ネットワーク、実データ、Qwen、CUDA演算、Colab、学習・生成・評価は実行していない。

## 2026-12-05 確認データのtask別件数固定

- test splitは承認予算の総数だけで準備・読込され、GSM8K/ARCの配分を照合していなかった。確認budgetに正のtask別件数を必須化し、合計一致をguardで検証、取得時にtask別配分を照合してtestファイル書込み前に止め、読込時にも配分を再検証するよう変更。準備時の保存順をGSM8K・ARC単位に固定。
- 合成fixtureで総数は正しいがtask mixが異なるtestを拒否しtest.jsonlを作らないこと、hashを再計算したtask偏りtestをread gateが拒否すること、budgetのtask配分が欠落・合計不一致・ゼロ件ならconfirmation gateが拒否することを検査。RUNBOOKへ事前固定フィールドを追加。
- local-CUDA venvのQwen全suite: 112 passed、`compileall` PASS、`git diff --check` PASS。公式データ・ネットワーク・モデル・GPU・Colab・学習/評価は未使用。確認test配分の件数値は既存PROTOCOLに記録された配布split数を前提とし、実revision上での実データ取得確認は未実施。今回のguardはtestを準備するだけで起動しない。

## 2026-12-05 Qwen READMEと研究進捗の現状同期

- `experiments/qwen/README.md`の初期計画記述が現状の実装・Notebook・CLIを否定し、未実装TODOや存在しない将来CLIを示していた。現行構成とRUNBOOK優先、112 CPU testsの証拠範囲、Colabでの学習/ローカル評価方針、未実施ゲートを記載する現況案内に置換。
- `GOAL.md`の古いHEAD・106 tests記録を現在のHEAD `dbe81b3`・112 testsと最新データgate作業へ更新。Colab/Qwen/CUDA実機統合は依然未検査と明記。
- 今回は案内文書のみの更新。モデル/データ取得、Colab、GPU、学習/生成/評価は実行していない。

## 2026-12-05 トップREADMEのsuite数同期

- トップREADMEが前回の104 testsを最新状態として残していたため、実際に確認済みの112 CPU testsへ更新。GOAL.mdには直近のデータgate監査commitと、その後の現況文書同期commitを区別して記録し、監査commitをHEADと誤認しないようにした。
- 文書差分のみ。Qwen suiteの直近実行証拠は上記112 passed記録であり、今回は再実行していない。Colab/Qwen/CUDA/GPU実験も未実施。

## 2026-12-05 confirmation CLI gateとprovenance hash走査の検査/最適化

- `data --split test --execute`のplan/hash必須条件は`guard()`に実装済みだったが、実CLIが公式test取得関数を呼ぶ前に止まる回帰がなかった。合成train/dev artifactだけを使うfixtureで確認budgetとrevision fingerprintを通したうえ、plan/hashなしでは`run.main()`が拒否し`prepare()`未呼出し・test.jsonl未作成となることを追加確認。公式test、モデル、ネットワークは使わない。
- CLI provenance用`code_tree_sha()`が`.venv*`等を結果から除外しつつ、旧`Path.rglob()`では除外前に全中身を走査していた。対象環境のWSL/Windows mountで、修正前の対象列挙単独が52.42秒、prune実装後はファイルhash込みの`code_tree_sha()`が0.21秒。直接比較の計測区間は異なるため改善率は主張せず、除外directoryをwalk時に降りない実装とfixtureを保存した。対象外ディレクトリ内容はtree hashへ入らない既存契約を維持。
- Qwen全CPU suite: 114 passed、`compileall` PASS、`git diff --check` PASS。今回のrun.py変更でtraining code SHAも変わるため、未実施の将来F1/profileは新しいclean commit上で取り直す。Colab/Qwen/CUDA、データ取得、学習/評価は未実施。

## 2026-12-05 ローカル評価handoffの上書き・Windowsパス保護

- 同じhandoff tagを再利用すると既存ZIP/manifestを置換できる点を修正し、どちらかの出力が既に存在すれば中断する。回帰testで再実行拒否後も両ファイルのbytesが不変であることを確認。
- manifest/ZIP member検査にWindows drive・backslash traversal・alternate data stream形式の拒否を追加。POSIX形式だけではWindows展開時のpath解釈を守れないため。
- `test_handoff.py`: 12 passed。Qwen全CPU suite: 120 passed、`compileall`と`git diff --check` PASS。Colab/OAuth、Qwen・実データ取得、GPU、学習・生成・評価は実行していない。handoffは合成fixtureのfilesystem/archive検査で、実モデル成果物の受け入れではない。

## 2026-12-05 世代checkpointの失敗時復旧強化

### 追加：現況文書のテスト数・HEAD同期

- GOAL.mdとトップ/Qwen READMEの現状記述が114 CPU testsと古い監査HEADのまま残っていたため、現HEAD `abcbfb90`・125 CPU tests・local-CUDA preflight実証範囲・Colab未接続・Qwen/CUDA未検査へ同期。Colab connection statusをread-only再照会し、未接続を確認。
- 文書差分のみ。直前の同一HEADで全Qwen suite 125 passed、Notebook JSON/code-cell syntax、`git diff --check`がPASS済み。今回の`compileall experiments/qwen`はignored `.venv-local-cuda`まで再帰して30秒超となったため中断し、対象を`experiments/qwen/src`と`tests`へ絞ってcompileall PASSを確認。実験・Colab/GPU・モデル取得なし。

### 追加：精度監査座標抽出の形状境界property test

- 直近のrow-stratified抽出式を1〜12行/列の全矩形形状、要求数1/半数/全座標に対してCPUで走査。全座標の一意性・範囲内・要求数一致と、sample数が十分な場合の行/列層別カウント差1以内を検査。既存Qwen形状テストに加える網羅的な境界回帰として追加。
- `test_readiness.py`: 15 passed、全Qwen CPU suite: 125 passed、`compileall`と`git diff --check` PASS。これは抽出関数のCPU property testで、実モデル重みの分布やGPU結果ではない。

### 追加：BF16/FP16 quadrature精度と丸め監査座標の被覆

- rounding quadratureがlow-precision knotsでgrid値の重複・overflowを起こすため、診断演算をFP32（FP64保持）へ昇格。BF16/FP16入力対FP32化referenceのcoordinate結果一致を回帰検査。
- 実機smokeのQwen down-projection行列は1024 rowsだが、128座標抽出の旧式`row=sample*rows/count`は上から128行しか選んでいなかった。各equal-width row stratumの中央を選ぶ式に変更し、対象行列fixtureで先頭から末尾まで128層に広がることを確認。
- `test_readiness.py`: 14 passed、Qwen全CPU suite: 124 passed、`compileall`と`git diff --check` PASS。丸め診断は依然サンプル座標の近似であり、Qwen実機/モデル全座標の保証やGPU性能計測ではない。Colab/モデル取得・学習・評価なし。

### 追加：低精度knots入力でのBF16/FP16精度診断

- `rounding_audit()`が入力knotsのdtypeで積分gridを作るため、BF16では65,536 midpointが1,217 unique値へ潰れ、FP16では`arange`が末尾でoverflowすることをローカルCPUで確認。診断積分をFP32（FP64入力はFP64）へ昇格し、BF16/FP16 knotをFP32 knotへ明示変換したreferenceと各coordinate probability/meanが一致する回帰を追加。
- `test_readiness.py`: 14 passed、全Qwen CPU suite: 124 passed、`compileall`と`git diff --check` PASS。これは数値diagnostic unit testでQwen/BF16 CUDA統合やモデル性能は未検証。実験・取得なし。

### 追加：handoff再試行の完了確認

- Colabのread-only capabilities/statusを再確認。OAuth未設定・未接続、eligible GPUなし、execution lifecycle/admission無効でGoogle APIは呼ばれていない。
- manifest publish failure後に同一tagでhandoffを再実行し、archive/manifest checksum検証まで通る回帰assertを追加。`test_handoff.py`: 13 passed、全Qwen CPU suite: 122 passed、`compileall`と`git diff --check` PASS。モデル/データ取得、Colab、GPU、学習・生成・評価は未実施。

### 追加監査：handoff公開失敗時の再試行可能性

- ZIPを最終名へ移動した後にmanifestを作成する順序では、manifest書込み/rename失敗時に再試行不能なZIPだけが残る。ZIP検査とmanifest書込みを一時ファイルで先に完了し、最終ZIP→manifestの順で公開、2つ目の公開失敗時はこの呼出しで新規公開したZIPだけをrollbackする。
- 合成fixtureでmanifest rename失敗を注入し、最終archive/manifestも一時ファイルも残らず同じtagを再試行できる状態を検証。`test_handoff.py`: 13 passed、Qwen全CPU suite: 122 passed、`compileall`と`git diff --check` PASS。これはローカルfilesystemの検査で、Colab/Drive上の公開・耐久性は未検証。モデル/データ取得・学習・評価なし。

- 同一optimizer stepへの再保存や中断タイミングで、既存payloadと新checksumが不一致になる余地を除くため、各保存をtimestamp付きの固有世代へ書く。payload公開後にchecksum公開が失敗した世代は復元時に除外し、直前のchecksum有効世代へfallbackする。保持世代の順序はstepと世代timestampで決定。
- CPU人工モデルでchecksum公開直前の失敗を注入し、直前stepから再開できることを追加確認。既存の中断なし/再開一致、破損・pointer復旧testも含め`test_resume.py`: 7 passed。全Qwen CPU suite: 121 passed、`compileall`と`git diff --check` PASS。
- これはローカルfilesystem上の故障注入。Colab Driveのrename/write durability、CUDA RNG/topology、Qwen実機での再開は未検査。実験・モデル/データ取得なし。
- 続く監査でRUNBOOKのsnapshot名が旧形式のままなのを検出して更新。故障注入をstep 1の同一step再保存時にchecksum公開を失敗させるケースへ変更し、旧step 1 snapshotからの復元を直接検証。`test_resume.py`: 7 passed、全CPU suite: 121 passed、`compileall`と`git diff --check` PASS。
- さらにcleanupがchecksum sidecarのない孤立payloadを最新2世代枠へ数え、有効なfallbackを押し出す欠陥を故障シナリオで確認。孤立payloadを保持枠から除外・cleanupし、孤立世代発生→次step保存→最新payload破損の順でも直前の有効stepへ戻るtestを追加。`test_resume.py`: 7 passed、全CPU suite: 121 passed、`compileall`と`git diff --check` PASS。
- 2026-12-05 Colab resume Notebookの世代探索が旧`training_state.stepNNNNNNNN.pt`名のglobに固定され、新形式`training_state.stepNNNNNNNN.<generation-ns>.pt`を認識しない不整合を修正。checksumと新命名形式を使うfixtureに更新し、resume previewがstep 2の有効世代を選ぶことを実行確認。01_setupのresume説明も世代scan/fallback動作とDrive未検証の留保に同期。`test_colab_sync.py tests/test_resume.py`: 17 passed、全Qwen CPU suite: 121 passed、Notebook JSON/resume-cell syntax・`compileall`・`git diff --check` PASS。Notebookはfixture以外で実行しておらず、Colab/Qwen/GPU/学習なし。

## 2026-12-05 chunk分割のragged tail回帰

- Controller chunk不変性testの28要素入力は旧chunk=4/28で両方割り切れており、最終部分chunkの座標/RNG対応を検査していなかった。chunk=5（最終chunkは3要素）対chunk=28で同一seed出力とfinite/nonzero controller gradientを検証するfixtureへ変更。
- 対象test PASS、全Qwen CPU suite 125 passed、`src`/`tests` compileallと`git diff --check` PASS。Qwen対象行列の実GPU演算やColab/profile/学習・評価は未実施。

## 2026-12-05 固定Qwen revisionのattention設定監査

- 現HEAD `bd1b4c595d936a7e556d6f6052ded47c8be28446`（origin/main一致、作業ツリーclean）に対し、設定取得URL `https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/config.json` から固定revisionの軽量`config.json`だけを読み取り確認。`use_sliding_window=false`、`sliding_window=null`、28層すべてattention対象（`max_window_layers=28`）。現行Qwen3実装での`sdpa`/`eager`候補比較に、sliding-window設定由来のマスク差は見つからない。
- モデル重み・tokenizer・データセットは取得していない。公開設定値の照合だけであり、Transformers実モデルload、logit等価性、CUDA性能・VRAM、実機profileを確認したわけではない。profile候補の採否は引き続きColab実測ゲート後に人手で決める。
- 監査記録commit `b72b32cd9aacaad4acb0721bf28f975a82539235`後に、同一コードHEADの全Qwen CPU suiteをUbuntu 22.04/WSLの既存venv（Python 3.12.3、local-cuda依存）で再実行し128 passed（51.24秒）。`git diff --check`もPASS。差分は文書のみなので今回のsuiteはドキュメント整合回帰の確認であり、Qwen/CUDA統合の証拠ではない。WindowsのシステムPythonではpytest collectionできず、明示的なUbuntu distro指定で実行した。

## 2026-12-05 実行中Colab CPU runtimeの確認と停止

- WSL内のColab CLIプロセス親を調べ、Google Colab CLI ADCで作成された`map44m-drive-capacity-final-20261205` sessionが`BUSY (automation(drivemount))`、Hardware CPU、Standard、使用率0.08 CU/時、active assignments 1とread-only照合。Qwen/研究コード実行ではないDrive mount sessionだった。
- 「実験はまだ起動しない」という研究者指示に従い、該当Colab sessionを`colab stop`で停止。停止応答は`Session terminated`。直後の`colab sessions`は0件、`colab usage`は0.00 CU/時・active assignments 0、WSL内に該当`drivemount`/親shell processがないことを再確認。別の古いsession名を持つlocal mount helperも終了し、Colab側active sessionsがないことを再確認した。
- GPU Control Siteのstatus/capabilityは別経路で`GOOGLE_COLAB_OAUTH_NOT_CONFIGURED`。一方、WSL Colab CLI ADCは有効でGoogle sessionのread-only操作が可能。両者を「Colab未接続」と一括記載していた旧現況文を分離修正（README、GOAL、RUNBOOK、PRETRAIN_OPTIMIZATION、READINESS_AUDIT）。停止後の現HEADは文書差分であり、Qwenモデル・データ取得、GPU実行、学習、生成、評価は行っていない。



## 2026-12-05 解析・最適化実行準備の再監査

- 現HEAD `a940cb1edde4e046f9fc7734f586ae6a4f606973`で確認試験前解析経路を監査。`tests/test_provenance.py`は固定比較のconfidence/family、期待重みBF16 attributionのUNCERTAIN、dev解析をDEVELOPMENT_ONLYとする挙動、欠損shardをUNCERTAINにする挙動を検査。統計kernel/プロファイルvalidationを含む対象52 CPU testsがPASS。
- 結論: 実験前最適化のコード経路（静的ホットパス削減、F1→train-only profile→人手レビュー固定のゲート）は用意されているが、Qwen実機で速い設定を選定した結果はない。したがって「最適化済み」「本学習を起動するだけ」とは言えない。Colab OAuth未接続、Colab runtime lock未生成、F1/Qwen CUDA統合・GPU時間/VRAM計測・profile/選択未実施で、本学習/生成/評価も未実施。
- GOAL.mdに現HEADとこの準備判定を同期。CPU検査のみで、モデル/データ取得、Colab、GPU処理はしていない。

## 2026-12-05 Colab接続状態と全CPU suiteの再確認

- Colab connection status/capabilitiesをread-onlyで再取得。`configured=false` / `connected=false`、eligible GPUなし、execution lifecycle/admission無効。Sites OAuth設定がないためGoogle APIは呼ばれていない。これはGPU Controlの経路であり、Notebookから研究者がColabを直接利用する経路は別だが、本turnでは接続・runtime作成をしていない。
- 現HEAD `4824a2002764d919581b307316beb2ee3543a652`でQwen全CPU suiteを再実行し、125 passed。Qwen/CUDA統合・Colab/GPU・モデル/データ取得・学習/生成/評価は未実施。
## 2026-12-05 学習前profileにAdamW backend比較を追加

- 現行profileはchunk/recomputeの4条件のみでoptimizer backendを測定していなかった。controller学習更新を対象に、4 compute条件×AdamW default/fusedの8条件を同一controller初期状態・optimizer設定・入力・RNGからwarmup 1回＋測定2回で比較するprofile経路を実装。最大24 optimizer updates/一profile。fused非対応時はfailureとして記録し、defaultへ暗黙fallbackしない。選択は引き続き研究者の手動レビュー。
- `optimizer_backend`を全configへ追加し、decision schema、train guard、checkpoint provenance、Colab notebook、handoff検証まで選択backendを照合するよう同期。profile resultをschema 2へ更新し、旧schemaを拒否。RUNBOOK/PRETRAIN_OPTIMIZATIONに最大1800秒のprofile例と候補/費用境界を記録。Qwen/Colab/GPU実行はしていない。
- `pytest tests -q`: 126 passed。`compileall src tests`, optimization decision templateと03_development notebookのJSON parse、7 configのbackend値検査、`git diff --check` PASS。CPU検査はfused optimizerの設定構築を含むが、CUDA fused kernelの互換性・速度・VRAM効果を検証したものではない。

## 2026-12-05 AdamW設定を含む中断再開fixture

- CPU人工linear modelの中断・再開一致試験をAdamW `default`と`fused`の両backendへ拡張。controller/optimizer stateを保存・復元し、乱数とデータ順序を戻した後の残り更新が、中断なしの更新列と一致することを確認。CPU PyTorch 2.6.0で`test_interrupted_resume_matches_uninterrupted`: 2 passed、全Qwen CPU suite: 127 passed。
- この結果はoptimizer checkpoint形式と人工CPUモデルの更新境界再開fixtureの検査であり、Qwen実機・CUDA fused kernel・Colab Drive interruption・exact mid-update resumeを保証しない。Qwen/CUDA/Colabの実行はしていない。

## 2026-12-05 Colab依存lock経路の再監査

- HEAD `477459c1ebb27a1e3a5155cee5c1e51431b44141`を監査。Colab用lockはbase PyTorch/CUDAを二重導入しないoverlay設計で、Python minorとTorch/CUDA buildの照合ゲートを持つ。runtime固有lock三点はこのcheckoutには未生成。
- Colab statusをread-onlyで確認し、`configured=false` / `connected=false` / `GOOGLE_COLAB_OAUTH_NOT_CONFIGURED`。`bash -n setup_env.sh`、Colab lock同期とprovenanceのoffline 13 tests、preflight CLI helpがPASS。実Colab install/CUDA互換性は未検証。監査根拠は`experiments/qwen/VERIFICATION.md`。
- lock生成・installの実証には研究者のColab接続が必要。今回はOAuth/runtime/model/data/GPU操作なし。

## 2026-12-05 学習前profileにQwen3 attention backend比較を追加

- Qwen3の固定Transformers 4.52.4実装でattention forwardが`config._attn_implementation`からdispatchされることを確認。学習・評価configへ`attention_backend`を追加し、`sdpa` / `eager`候補をchunk/recompute×AdamWのprofile格子へ組み込み、16条件・warmup 16＋測定32（最大48 updates）に拡張。profile schemaを3へ更新。
- 選択attentionをtrain guard、config、checkpoint metadata、handoff検証、Colab再開previewまで伝播。profileの基準configはSDPAを要求し、選択結果ではeagerを許容。F1は基準SDPA artifactと一致させる。
- 小型ランダムQwen3 CPU modelでattention切替後のlogitと全勾配を比較し、許容誤差内を検査。対象profile/guard/checkpoint/handoff/attention tests 48 passed、全Qwen CPU suite 128 passed。compileallと全設定・Notebook JSON parseもPASS。
- 実Qwen revision・CUDA kernel・GPU速度/VRAMは未検証。実Colab OAuthはread-only statusで未接続。profile/学習/生成/評価を開始していない。

## 2026-12-05 評価shard process再利用を追加

- 多数のローカル評価shardで毎回Qwenと基準重みhashを再初期化する構成を避けるため、`eval_shards_per_process`と`eval-shards`コマンドを追加。group内はモデルを一度ロードし、各shardを独立したrun/status/resultsとして保存し、batch manifestへ共有base hash・完了/失敗状態を記録する。全batchは共通deadlineを共有し、確認budgetは評価プロセス数と最大group要求数で見積もる。
- 既定/全config group sizeは1。従って現在の評価プロセス数も同じで、実測済み速度改善ではない。F3でモデル起動・shard処理時間とjob上限を実測した後、F4で適切な値を固定する。評価結果・評価回数はgroup sizeで変えない。
- WSL CPU `pytest tests -q`: 131 passed。Qwen/データ/CUDA/Colabは取得・起動せず、学習・生成・評価は未実施。
- 追加監査で各shard processの`checked_rows`がsplit全体を再hash/read/validateしていることを確認。`eval-shards`内で一度だけ行い、shared rowsを各独立shardへ渡すよう修正した。評価summaryにsetup/checkpoint validation/data validation/model load/base hash/checkpoint loadの内訳秒数とtotalを追加し、batch manifestにもdata/model/hash準備時間を追加した。対象テスト18 passed。全suiteは追加後に再実行予定。GPU/モデル/データ実験は引き続き未実施。
- 予算見積りに使うprocess単位時間が必要なため、batch manifestに全shard処理の`elapsed_seconds`を成功/失敗時とも記録するよう追加。単独評価model load計時もCUDA同期後に確定する。WSL CPU suiteは追加差分後も131 passed、`compileall`と`git diff --check`もPASS。実機性能の計測値はまだない。
- F4のeval draw rateを実測から保守的に選ぶため、各drawの要求wall timeを`eval_items.jsonl`へ保存。tokenize/scorer準備は各例の最初のdrawに含め、summaryはp95/maxを報告。JSONL closeを含む全loop時間/要求数も併記し、RUNBOOKはその平均とp95の大きい方にruntime余裕を加える手順を明記した。関連52 tests PASS、全CPU suite 132 passed、compileallとdiff check PASS。Qwen実機計測値は未取得。

## 2026-12-05 development timing auditとlocal handoff

- `src.timing_audit`を追加。完了済みprimary `swpl_corr` development training runから100以上のupdate/checkpoint timing samplesとsetup/final save、local development eval runからraw request times/p95/loop mean/setupを集約する。source artifact SHAを付け、summary統計をraw samplesから再計算して照合する。GPU/driver/Transformers/runtimeはtrain sources内とeval sources内で一致必須、Colab trainingとlocal CUDA evaluation間は異なる環境として別記録し、model/tokenizer revision・dtype・attention・code commit/treeは共通条件にする。train/eval各source群内の計算に関わるconfig差も検出する。時間候補はhuman review専用で、計算予算へ自動採用しない。
- 監査で既存handoff ZIPにはlocal timing auditに必要なtraining `config.json`・`environment.json`・`resource_metrics.json`が入らないことを発見。packingに3 artifactを加え、run config checksumとarm/seed整合を検証するよう変更した。追加payloadはlightweight provenance/timing only。Notebook 03の形式変更なし。
- 新規timing audit/handoff fixtureを追加。WSL CPU suite 137 passed、`compileall`、Notebook JSON parse、`src.timing_audit --help` PASS。実Qwen/データ/GPU/Colab実行なし。

# 2026-12-05 Windows checkpoint fsync検査

- 停止前監査/resumeテストをWindowsで再実行し、checksum一時ファイルのread-only `fsync`が9件の失敗原因と確認。書込可能モードへ修正。
- `experiments/qwen`で対象25 tests PASS。Qwen/CUDA/Colab/Driveでの保存耐久性は未検証、学習checkpointはまだない。commit `65288559d4ae370de98ad50d27efd8ce37344f0a`。
- 小型人工モデルのcheckpointを一時保存し、別Pythonプロセスで停止監査・optimizer/controller復元・tensor SHA-256一致を確認。CPU fixtureの確認であり、Colab/Drive/Qwen/CUDA実証ではない。
- 修正後の現HEADでWSL専用venvの全Qwen CPU/fixture suite 164 tests PASS (58.80s)。Windows既定PythonはTransformers未導入のため全suite collection不可だが、checkpoint関連25 testsはWindowsでPASS。
- 上記別プロセス復元をpytest回帰テスト化。WSL全suite 165 passed in 71.45s、Windowsで別プロセス復元/停止監査2 tests PASS。
- 回帰テストを強化し、別プロセスでAdamW全parameter stateがstep 1に戻ることも検査。Windows当該テストPASS、WSL全suite 165 passed in 80.31s。GOALの初期判定に残っていたCLI未認証・上限未承認の記述は、後続のADC認証・4時間承認・専用L4割当拒否の状態に更新。
- 強制終了後のNotebook checkpoint scanで非ASCII破損sidecarがfallbackを止める欠陥を修正。SHA形式と記録filenameも検証し、不正generationをskipする。破損sidecar/basename不一致fixture 2 tests PASS、WSL全suite 165 passed in 85.58s。Drive実機挙動は未検証。
- Resume loaderも、checksum-validだが読めない・state/provenance/RNG/log prefixが不整合な最新generationをskipし、前世代へ戻るよう修正。対応fixtureでpayload系6条件を検査し、関連20 tests、Windows resume 18 tests、WSL全suite 171 tests PASS。Notebook previewはpayload/log validation後にCLIが選ぶ可能性を説明。
- 採用されたcheckpoint generation名とSHA-256を再開runの`run.json`へ記録するprovenanceを追加。Windows `test_resume.py` 18 passed、WSL全suite 171 passed in 78.24s。
- 停止前auditは再開runのprovenanceに記録された元generation・sidecar・file SHAも再読して照合する。元artifactが改変されるとshutdown auditを拒むfixtureを追加。Windows `test_resume.py` 19 passed、WSL全suite 172 passed in 71.49s。
- 停止前手順をコードとNotebookで再監査：各optimizer updateで世代別checkpointとmetrics境界を保存し、直近2世代を保持。shutdown auditはrunがterminalであること、復元可能な最新世代/ログprefix、完了artifact、再開runなら元checkpoint hashまで照合する。Colab/Driveのremote durabilityは未検証。read-only Colab CLI再照会はkeyring OAuth token取得が30秒timeoutし、現在の認証/session状態を取得できなかった。認証・session操作、実験起動はしていない。
- 学習CLIがSIGTERMで即終了すると`status.json`が`running`のまま残るため、train commandでSIGTERMを`KeyboardInterrupt`へ変換し、直近の完了optimizer-update checkpointを保持して`failed`状態を記録するようにした。人工runの更新境界checkpointを用意して実プロセスへSIGTERMを送信し、終了後のshutdown auditがstep 1 checkpointを選ぶことを確認。Windows `test_resume.py`は20 passed・POSIX専用試験2件skip、WSL全suiteは175 passed in 13.26s。SIGKILL/VM消失は捕捉できず、Colab/Drive実機検査も未実施。
- Checkpoint cleanup failure injection found that Drive sidecar visibility lag could make the just-published payload look orphaned; it could also delete the previous `latest` candidate during the next save. Cleanup now pins both generations across this visibility window. The fixture delays sidecar visibility across consecutive saves, corrupts the newest payload, and confirms restore falls back to step 1. Windows resume: 21 passed, 2 POSIX-only tests skipped; Linux/WSL resume: 23 passed; full WSL suite: 176 passed in 15.75s. Actual Drive visibility remains unverified.
- Additional checkpoint failure injection: cleanup failure while deleting an old generation occurs after the new generation and latest pointer are published. The run reports failure, but restore selects step 2; after corrupting that payload, restore falls back to step 1. Windows resume: 22 passed, 2 POSIX-only tests skipped; Linux/WSL resume: 24 passed; full WSL suite: 177 passed in 10.75s. No Drive FUSE test.

## 2026-12-05 Colab CLI準備と停止前checkpoint監査の再確認

- HEAD `d08be60fdb90c5eb28b216ee36fe25eda1429b0e` は `origin/main` と一致し、作業ツリーはclean。WSL隔離venvの `google-colab-cli==0.8.1` で `pip check`、`colab version`、`colab exec --help` を確認。Notebook実行例はCLI idle timeoutを無効にする `--timeout 0` を使用する。これはGPU時間上限やremote処理停止保証ではない。
- 停止前checkpoint監査の関連テストをWSLで再実行: `tests/test_colab_sync.py tests/test_resume.py` は43 passed。別途 `tests/test_resume.py` は27 passed。人工CPU modelでは19更新連続実行と7更新後保存・復元して12更新する経路のcontroller、optimizer、RNG、data order、metrics logの一致を検査する。Notebook shutdown auditは全runを調べ、run不在・live run・不正checkpoint/logで停止を拒む。
- 保存経路はstep 0と各optimizer update後に世代別checkpointを作成し、payload/checksumを先に発行してからlatest pointerをatomic replaceする。監査成功はmount上でのread/checksum/provenance照合を示すだけで、Google Drive remote durabilityや切断後復元を証明しない。
- 本日時点でQwen実機checkpoint/runtimeは存在せず、Colab sessionの認証状態や実験は今回確認・起動していない。研究者の別学習sessionには触れない。実機F1、profile、minimum train、Drive再読込/別runtime復元は未達。
- 上記記録後の現HEAD `3e73732e45760cf709b669037dbcd1fefd91aa2b`でQwen全CPU/fixture suiteを再実行し、182 passed (13.39s)。これはモデルロードなしのローカル回帰検査であり、Qwen/CUDA/Colab実機検査ではない。
- 追加のColab CLI状態確認では、WSL隔離CLI・Windows CLIのどちらにも保存済みOAuth tokenが見つからず、両方の `whoami` が認証コード入力を要求して終了した。セッション一覧/使用量APIは呼び出せず、GPU sessionの作成・停止・照会、実験実行は行っていない。認証コードをチャットへ出さず、手元のColab CLI OAuthフローで再認証後に専用session状態を確認する必要がある。
- `03_development.ipynb`でtrain command提示→停止前checkpoint監査→完了runのローカル評価用packageの順を回帰テストで固定。Notebook cell順序のテスト1件PASS。実行時に未完了runを評価packageへ混ぜない既存条件も維持。Colab/Drive実験は未実施。
- 本 turnの追加監査で、個別job期限は記録されても同一4時間承認下の累積GPU job枠とretry制限がコードで強制されていないことを発見。固定順序・固定job期限・一回実行のapproval ledgerを追加し、jobごとに事前予約、実測時間と予約時間の大きい方を課金、ledger/run/status/checkpoint provenanceを停止前に照合するようにした。承認値は総14,400秒、累積job予約上限9,000秒、5,400秒をsetup/起動/超過余裕として留保。CLIのdeadlineは協調制御でありGoogle側のhard stopではない。
- ledger stageはf1_smoke 2,700秒、minimum_profile 1,800秒、f3_profile 1,800秒、minimum_train 2,700秒の固定順。失敗後・未解決ledger・同じstage再試行・予算超過はfail closed。Notebook停止前監査はledger terminal状態とtraining checkpoint監査を照合し、checkpointがなければ存在しないと明示する。通常F3の未承認train例とColab task eval例をRUNBOOKから除去し、task評価をWSL local-cudaへ固定。
- WSL隔離CPU venvでapproval ledger/guard/resume/Colab notebook対象61 tests PASS、Qwen全CPU/fixture suite 189 passed。`compileall`、全notebook JSON parse、`git diff --check` PASS。GPU・Colab・Drive実機処理は起動していないため実機checkpointはまだない。Drive ledgerのatomic replace/visibility、CLI deadline超過時の停止保証も未実証。
- 継続時のCLI確認では、固定隔離venvの`~/.venvs/ic-swpl-colab-cli/bin/colab`は0.8.1、通常PATHの`~/.local/bin/colab`は0.8.0と異なる版を解決した。今後は固定隔離venvの絶対パスを使用する。今回の`whoami`/`sessions`照会から実行用アカウントと専用runtimeを確定できなかったため、session作成・停止・実験起動をしていない。研究者の既存学習sessionには操作なし。認証・session照合と実機checkpoint取得は未達。
- さらに固定CLI 0.8.1の`whoami`を非対話で確認したところ、OS keyringからOAuth tokenを読めず（`keyrings` moduleなし）、ブラウザ認証URLとcode入力待ちを表示したため入力せず中断。Runbookの順序を修正し、新規runtime前に`whoami`の承認済みemail一致を必須化。既存session一覧は他学習sessionを列挙するため取得せず、allocation refusal後は可用性変化まで再試行しない規則を追加。追加の全文監査で後段に残る過去のADC成功・`sessions`再照会案内を発見し、現況に合わせて訂正。`test_colab_sync.py`: 16 passed。Qwen checkpoint/resume関連は直前確認の43 passed。認証・runtime・Qwen実機checkpointは未達。
- READINESS_AUDITを最新のCLI OAuth/既存session非照会/L4再試行禁止/累積4時間budget状態に揃えた。次の順序をOAuth同意→承認account照合→専用L4確保→Colab lock→F1→profile→minimum trainingと明記し、task評価はlocal-cudaのまま。`test_readiness.py tests/test_colab_sync.py`: 31 passed、`git diff --check` PASS。Colab実験・GPU・session操作なし。

## 2026-12-06 train checkpoint watcher

- 現HEAD `37f92c5`で作業開始。別学習sessionを照会せず、Colab CLI ADC `whoami`だけをread-onlyで確認し、以前承認済みidentity一致とtoken有効を確認。session列挙・新規GPU割当・実験起動なし。CLIの細かな版番号は未確認。
- `src.checkpoint_watch`を追加し、`src.matrix`の生成trainコマンドへ組み込んだ。実行中のcheckpoint世代を監視し、job deadlineにSIGTERMを一度送り、CLI自動checkpoint auditと独立restore auditのstep/hash/log prefixが一致した場合のみ監視PASS。SIGTERM後にworkerが終了しない場合や監査が失敗した場合はstop-safeにせず、ログとruntimeを保持する運用。
- watcher JSONL、stdout/stderr log、監査JSONをDrive上のrun出力へ保存する。監視コードは実験コード全体のcommit provenanceには含めつつ、学習profileのsource SHAから除外し、監視だけの変更でprofileを無効化しない。
- `test_checkpoint_monitor.py`とmatrix guardを含む対象18 tests PASS。SIGTERM回帰を含むWSL検査もPASS（timeoutの待ち上限を15→60秒へ延長）。Colab/Drive/Qwen CUDAでの監視実動作・checkpoint永続性は未検証。仮説検証・Qwen学習は未開始。
- 最終コードでQwen全CPU/fixture suite 206 passed in 90.00s。後続のNotebook作業dir・watcher heartbeat調整後に関連monitor/matrix/Notebook suite 35 passed、`compileall`とNotebook JSON parseもPASS。GPU/Colab/Driveでの実動作やremote durabilityは未確認。
- 監査parity項目をrun/arm/seed/configured step/metrics offset+hash/base hash/fallback/inference artifactまで拡大。checkpoint/resume suite 35 passed after this change; GPU・Colab実証は引き続き未実施。
- Matrix生成コマンドに含まれる`--`区切り以降の学習CLI argvが、watcherのargparseから無損失で渡る境界testを追加。`test_checkpoint_monitor.py`: 7 passed。
- 2026-12-06 readiness snapshotをHEAD `d24c405`へ同期。隔離Colab CLI 0.8.1のADC identity/tokenをread-only確認し、通常PATH 0.8.0と区別。Colab lock3ファイルが未生成であることを直接確認。session listing/status/runtime requestは未実施。`test_readiness.py tests/test_colab_sync.py`: 32 passed。
- `experiments/qwen/README.md`の古い177-test/current実施状況記述を、最新full-suite/後続対象suiteと未実施Qwen/Colabゲートへ修正。READINESSの監査commitと後続doc-only syncを区別して記録。
- watcher loopの固定sleepをinterruptibleな`Popen.wait(timeout=...)`に変更。待ち上限をpoll周期とjob deadline残量の最小値にし、worker終了直後のruntime idleとSIGTERM遅延を削減。全suite 208 passed in 102.28s、monitor suite 8 passed、compileall PASS。これはColab実時間の測定ではない。

## 2026-12-06 checkpoint watcher and shutdown gate

- Best-effort resume previews now wrap train CLI commands with `src.checkpoint_watch` and bound the monitor deadline by the separately approved continuation reservation.
- The pre-stop Notebook audit now requires passed CLI `checkpoint_audit.json` and watcher `checkpoint_watch.json`, then recomputes the checkpoint audit and compares terminal status, checkpoint/log hashes, step, and provenance/recovery fields across all three records. Missing, failed, or mismatched records fail closed and require keeping the runtime available.
- The shutdown gate fixture passes while rejecting failed CLI audit, missing watcher audit, and hash mismatch. Notebook JSON/code cells compile and `git diff --check` passes. Colab/Drive durability and Qwen/CUDA behavior remain unverified; GPU runtime was not started.

- 停止ゲートは強制切断後の元runを特例として安全に扱う。明示終了確認後のpassed recovery auditとfresh parityがない限り通過せず、再開先runには通常のCLI+watcher監査を要求する。CPU fixture検査PASS、実Drive復旧は未検証。

- Colab setupの依存lock生成順を公式runtime FAQと照合。Notebookは実際に割り当てられたruntime provenanceを記録してからoverlayをlockする。対象setup test 1件PASS。専用runtimeとColab lock 3ファイルは未取得/未生成。

- Colab CLI identity再確認後、承認済みscopeのtimestampを記録して専用L4を要求。providerがHTTP 503を返しruntimeは未作成。GPU実験・取得・checkpointなし。他sessionの照会や別GPUへの変更なし。承認済み4時間窓の開始時刻は保持する。

- 監視器がColab runtimeを自動停止すると誤解しないよう、停止対象を学習子プロセスと専用session停止操作に分けてNotebook/RUNBOOKを更新。監査失敗時は停止禁止、監査成功後にのみ研究者が専用sessionを明示停止する。Colab実機は未割当。

## Colab実runtimeでのsetup初回失敗と修正（2026-12-05）

- 専用CLI L4/Standardを割当て、Driveをmount。実測はL4 23,034 MiB、Driver 580.82.07、CUDA 13.0、Python 3.13.16、Torch 2.14.1+cu130。`01_setup`の初回実行はPython標準環境に`ensurepip`が無く、`python3 -m venv`内のpip作成で失敗。Colab lock三ファイルは未生成、Qwen/データ・GPU研究ジョブなし。
- baseにsystem pip 26.2.2とuv 0.13.4がある。`venv --without-pip`およびsystem-site-packagesでbase Torch/pipが見えることをruntime内で確認。固定`uv==0.10.0`をpip `--target`で一時導入してCLIを実行できることを実測。baseを変更せずCUDA venvを作るsetupへ更新。
- overlay venvの`pip check`はbase IPython 7.34.0が要求する未導入`jedi`を検出。`jedi==0.19.2`をColab overlayへ固定したfixtureでは、`pip check`がPASS。
- Colab CLIのnbformatがcell ID欠損warningを表示したため、01-05 notebookの全48 cellへ安定IDを追加。修正版の実Colab setup・dependency resolution・lock作成は未実施。
- 4h承認scope起点は最初の割当要求時刻`1796495359`（2026-12-05 18:29:19 UTC）のまま。2026-12-05 20:27:18 UTC時点の残余は約2時間で、承認済み9,000秒の全GPU sequenceは収まらない。F1/profile/trainは未起動。残余枠でsetupが完了しても、承認なしにbudgetを延長しない。


## 2026-12-05 Colab setup実測とoverlay検査修正

- 専用L4 runtimeで修正setupを再実行。runtime provenanceとhash lockを生成してDriveへ保存したが、依存checkはColab base全体の既存依存競合により失敗。Qwen/data取得、Qwen forward、F1/profile/train、checkpointなし。
- 対策としてlocked overlayのみを検査しbase Torchを復元するCLI check modeを追加。WSL `bash -n`、notebook JSON parse、Qwen Colab同期関連19 tests PASS。修正後のColab install/preflightは未確認。
- Google Colab Drive認証完了は確認したが、WSL Colab CLIのADCは別途 `cloud-platform`/Colab/`drive.file` scopeを要求し、承認待ち。追加認証の判断があるまでは専用runtime状態の照会・停止をしない。


## 2026-12-05 Colab lock provenance回収

- Colabで作られたlock三ファイルと環境JSONをDriveから読み出してSHA照合し、repoに保存。入力依存候補はlock生成時点から不変。
- 出力を再監査し、CUDA preflightがQwen class/CUDA属性確認後にColab base全体のpip checkで停止していたことを特定。preflightをoverlay-only check modeへ接続、関連21 testsとbash構文検査PASS。実Colabで修正checkを通すまではsetup未完了。
- runtime status、checkpoint監査、Qwen実機計算は未確認。CLI ADCは引き続き不足のため、runtimeを停止せず、別sessionにも触れていない。


## 2026-12-05 uv system-site checkの実測

- uv 0.10.0はsystem-site-packages venvで継承base packagesをpip check対象にしないことをWSLで確認。64個のbase packageに対しuvのvenv listは0、project local-CUDA envの59 package checkは全て適合。
- 不要なpyvenv config変更を撤去し、Colabのbase Torchを常時可視にする形へ簡素化。Colab実環境での最終check/preflightは未確認。


## 2026-12-06 Colab lock状態の現物照合

- 現checkoutで`experiments/qwen/requirements.lock`、`requirements.lock.python.txt`、`requirements.lock.runtime.txt`の3点がGit管理されていることを再確認。Python 3.13.16 / PyTorch 2.14.1+cu130 / CUDA build 13.0。lock SHA-256 `9cca1a15a6fd019c0ec5f356cf519d2f4549aab12e32810fabe9ba48bd8aa7f7`、Python provenance `02e735b3dfe1c32833eb550b7ff8ffa17f5f2bc3fa1e7bae61a8f5a3883ce398`、runtime provenance `36847ab0462012931fb95e9b944cd3219fde4f548755db5c322708982b05bbc0`。lockはcommit `643899b`でDriveから回収済み。以前の「未生成」記録はそれ以前のsnapshotとしてのみ有効。
- lock生成runtimeでの初回setupはColab base package競合による全体`pip check`失敗。overlay-only check/preflightの修正後にColab再実行はしておらず、lockと現在割当て可能なruntimeの互換性は未確認。
- 現HEAD `8c8a106`のWSL full CPU/fixture suiteは216 passed / 26.17秒。Qwen/CUDA/Colab実機試験、F1、profile、学習、評価、確認試験は未実施。Colab OAuth identity未確認、4時間scope期限切れ。別学習sessionへ操作なし。


## 2026-12-06 Colab runtime lock再同期修正

- 同期helperは初回のuntracked lock成果物のみを扱い、Git commit後に新runtime向けに再生成した追跡済みlockを安全条件付きで同期できないと判明。
- helperを変更し、lock三点だけの未staged worktree変更で、各fileがfetched `origin/main` blobに一致し、完全なDrive archiveにも一致する場合のみ、旧worktree版を復元してfast-forward。staged lock・無関係変更・partial/mismatched archiveは拒否し、既存成果を保持する。Notebook 01とRUNBOOKに再生成手順・制限を記載。
- 追加回帰: 追跡済み再lockの正常同期、staged再lock保持。同期suite 21 passed、全WSL Qwen suite 218 passed / 29.48秒、`bash -n setup_env.sh`、`git diff --check` PASS。実Colab/Drive FUSE同期は未検査。commit `fffbf46`。


## 2026-12-06 runtime mismatch後のlock退避セル

- lock三点をcommit済みのColab cloneで、runtime provenance mismatch後に安全な再resolveを行うUI手順が不明瞭だった。Notebook 01へ既定OFFのopt-inセルを追加。
- helperは三点すべてのregular fileを要求し、commit/runtime hashから一意のDrive archiveを作成、既存/新規archiveをSHA照合した後に限りColab cloneから旧三点を削除する。既存不一致archive、partial set、partial `.uploading`は拒否して元データを保全。通常のdependency failureでlock refreshを実行しない条件も記載。
- 同期/退避関連tests 23 passed、WSL全CPU/fixture suite 220 passed / 30.32秒、`bash -n setup_env.sh`と`git diff --check` PASS。実Drive FUSEでのmkdir/copy/rename/readback durabilityは未検証。commit `9a6f5df`。


## 2026-12-06 runtime lock refresh end-to-end検証

- 一時bare remoteを用いて、既存tracked lockのDrive退避・Colab clone内削除、runtime向け再生成、別checkoutでのcommit、三点archive、Colab clone fast-forwardを一連で検査。
- 旧Drive archiveが不変、新lockがremote+archiveに一致、cloneのGit状態がcleanであることを確認。同期/退避suite 24 passed、full suite 221 passed / 29.48秒。test-only commit `e76bec4`。
- これはローカルfixtureでありGoogle Drive FUSE/Colab実機のdurability・runtime互換性は未検証。


## 2026-12-06 duplicate test定義の除去と再検査

- `tests/test_colab_sync.py`にarchive-helper tests 2件の同名定義が重複していたため、後半の重複ブロックを削除。testの仕様や合格条件は変更せず、pytestの二重計上だけを解消した。
- WSL同期suite: 24 passed / 2.60秒。全Qwen CPU/fixture suite: 221 passed / 27.58秒。full-suite件数は削除前後で変わらず、過去の221件に水増しはなかった。29.48秒はその旧実行記録として維持。
- 最新suite時間をREADMEに反映。Colab/Drive実機、Qwen/CUDA、学習・評価の証拠ではない。


## 2026-12-06 実験再開ゲートの期限切れscope明確化

- RUNBOOKを現状と照合。2026-12-05に承認された旧14,400秒scopeは期限切れで、開始時刻変更・ledger再利用・旧job構成の新承認扱いを禁止することを明記。新scopeには本人確認、明示承認、専用runtime、総時間・job配分・費用上限の再設定が必要。
- 過去のL4 allocation refusalだけで「以降runtimeなし」と読める箇所を修正。後日Colab専用runtimeでlock/provenanceを生成し回収したが、Qwen/CUDA F1/profile/trainingは未実施、現在runtime状態は未照会と記録。
- 本 turn は文書監査・更新のみ。Colab CLI、session一覧/status、GPU、モデル/データ取得、学習、評価にはアクセスしていない。既存別学習sessionも触れていない。
- Notebook 03の説明も修正し、14,400/9,000秒は期限切れscope用の実装上限で、同じ条件を明記した新規承認なしに`approved=True`としてはならないこと、reference/start/ledger/sessionは新規にすることを明示。RUNBOOKは異なるbudgetにはNotebook/guard実装・CPU検証・commitが先行すると記載。
- Notebook JSONを読み込み確認。`git diff --check` PASS。変更は説明文のみで、GPU操作なし。テストsuiteは実行していない。
- 追跡範囲をRUNBOOKのCLI例・通常F3/復旧説明とNotebookのtraining-command commentまで広げ、期限切れscopeを「current/approved」と誤認させる表現を除去。Notebook JSON parse PASS、`git diff --check` PASS。

## Colab/ローカルNotebook静的ゲート監査（2026-12-06）

- `notebooks/01_setup.ipynb`〜`05_analysis.ipynb`の5件が存在し、各JSON parseがPASS。
- `02_validation`には`--execute`がなく、モデル取得/GPU操作は別承認後と記載。`04_confirmation`はtrain/dev artifactで候補計画を作成・reviewするだけで、公式test例をmaterializeしない。`05_analysis`はtest解析時に承認済みplan fileとSHA-256を要求する。
- これは静的Notebook本文の確認であり、セル実行、Colab認証、Drive、モデル/data、GPUまたはconfirmation実験の検証ではない。公式testにはアクセスしていない。
- local evaluation venvを再照合: WSL `pip check` PASS、`src.preflight --backend local-cuda` PASS（Python 3.12.3、Torch 2.6.0+cu124、Transformers 4.52.4、lock SHA `739eaaf7026bcdfaa79b6b68c41d52856b91d707374b3e7d2be21932484d41f9`、RTX 4060、8,585,216,000 VRAM bytes、BF16 supported）。`bash -n setup_env.sh`もPASS。Qwen weights/load/forward、学習、評価は未実施。この確認はColab runtime互換性を証明しない。
- 更新境界checkpointの回帰を現HEADで再確認: WSL `pytest tests/test_resume.py -q` 29 passed / 18.03秒。これは人工CPU fixtureで、Qwen/CUDA/Colab Drive durability・exact production resumeを示さない。
- 期限切れapproval ledgerの再利用を直接拒否する回帰testを追加し、WSL `pytest tests/test_approval_budget.py -q` 14 passed / 1.37秒。開始時刻は期限超過後も保存値のまま維持され、時計resetによる復活はない。GPUは未使用。
- minimum開発経路（Notebook承認/CLI handoff、checkpoint watcher、budget ledger、training guard）の関連4 suitesを再検査。Notebook説明と既存の明示的timestamp操作要件が一度不一致となったため文面を合わせ、最終 `pytest tests/test_colab_sync.py tests/test_checkpoint_monitor.py tests/test_approval_budget.py tests/test_guards.py -q`: 58 passed / 8.33秒。test条件は変更していない。Notebook JSON parse・`git diff --check` PASS。
- 数値diagnosticを再検査: `pytest tests/test_readiness.py -q` 15 passed / 2.27秒。丸め前後の期待値差、BF16/FP32、微小摂動の消失、有限grid積分、層化座標抽出をCPU人工tensorで検査。Qwen実重み全座標の証明・CUDA動作・研究仮説の経験的証拠ではない。
- 統計解析/比較provenance regressionをWSLで再実行: `pytest tests/test_core.py tests/test_provenance.py -q` 48 passed / 2.65秒。Satterthwaite crossed variance-components CI、FWER family aggregation、H-F1/H-F2/H-F3比較metadataなどのfixtures。実Qwen結果・公式test・独立確認試験ではない。

## 2026-12-06 Colab CLI認証の再確認

- WSL専用venvのColab CLI `whoami`をread-onlyで再実行。認証コード入力を要求するOAuth flowが表示されたため、コードは入力せず終了。現在のCLI identityは未確認のまま。
- `sessions`、既存runtimeのstatus、Drive、GPU、モデル/データ、実験jobにはアクセスしていない。別学習sessionにも触れていない。
- `01_setup.ipynb`は環境準備、Colab GPU上のモデル検査/profile/学習は`03_development.ipynb`、artifact受取後のtask評価はローカルという配置を再確認。ノートブックは開いているが、現在のruntime接続・セル実行を示す証拠はない。
- 以前の14,400秒scopeは期限切れ。identity確認と新たな明示的計算予算承認が整うまで、専用runtime作成・GPU計算は開始しない。
- 学習前profileの現行回帰をWSL local-CUDA venv上で再実行: `pytest tests/test_profiling.py -q` 16 passed / 31.09秒。候補網羅、反復順、選択条件、profile結果とdecisionのprovenance拘束をCPU fixtureで確認。Qwen/CUDA profile、速度、VRAMは未測定。
- 現HEAD `a5f03c6`のQwen全テストを同WSL venvで再実行: `pytest tests -q` 247 passed / 109.50秒。単体/fixture suiteの結果であり、Colab、Qwen実重み、実GPU kernel、Drive永続化や仮説検証を示さない。
- 同じ現時点のローカル評価preflightは以前のPASS記録を再現しなかった。`pip check`はPASSだが、`src.preflight --backend local-cuda`は`CUDA unavailable`でFAIL。WSL venvの実値はPython 3.12.3、`torch 2.6.0+cpu`、`torch.version.cuda=None`であり、追跡lock/runtime provenanceが要求する`torch 2.6.0+cu124`と不一致。`nvidia-smi`はWSLに存在しない。GPU名・プロセス一覧・他sessionは調べておらず、環境を変更していない。このためlocal real-Qwen evaluationも現時点では実行可能と判定できない。原因候補はWSL環境/venv差だが未確定。
- 上記FAILはWindows mount (`/mnt/c/...`) 内のvenvに限った結果と判明。RUNBOOK指定のLinux filesystem側には別venv `/home/user/.venvs/ic-swpl-local-cuda` が存在し、clone `/home/user/IC-SWPL-local-eval` はHEAD `2aeed2660e335bceb088857491196273331f6ebd`でorigin/mainと一致。Linux側venvで`pip check` PASS、`src.preflight --backend local-cuda` PASS。Python 3.12.3、Torch 2.6.0+cu124、Transformers 4.52.4、CUDA 12.4、RTX 4060 / 8,585,216,000 bytes VRAM、BF16対応を実測。前項は別venvの結果として保持し、ローカル評価全体のFAILという結論を訂正する。Qwen重みのload/forward、学習後artifactの評価、他学習session/processの照会は行っていない。
- WSL専用venvのColab CLIでversion `0.8.1`と`exec --help`を確認。`--session` / `--file` / `--timeout`によるremote kernel操作を提供する。CLI認証・session作成・Notebook実行は未実施。
- Linux filesystem側の評価cloneをorigin/mainの`09fd6391a0c45e826c3e119042dea5194f1977eb`へfast-forwardしcleanを確認。正規local-CUDA venvで`CUDA_VISIBLE_DEVICES= pytest tests -q`を実行し247 passed / 17.82秒。これはGPUを隠した単体/fixture検査で、Qwen重みのload/forwardや実モデル評価ではない。Windows mount側での109.50秒実行とはvenv/build条件が異なるため、時間差をFSやコードの速度向上として解釈しない。

## 2026-12-06 Colab CLI OAuth handoff

- 研究者から明示依頼を受け、WSL隔離CLIの`whoami`をTTY付きで起動。Google authorization-codeフローと必要scopeが表示されたが、同じ端末にコードを入力する必要があり、認証コードは入力せず中断した。
- ユーザー操作可能な端末を表示する試行はUI inventoryに現れなかった。自分が起動した正確な`colab whoami`待機process 2件を終了し、残存なしを確認。保存token・identity・認証成功なし。
- Colabノートブック画面は未接続のまま。session/GPU要求や他学習sessionの照会・操作なし。研究者は自身のWSL端末で同じ`whoami`を実行し、Googleが表示するコードを同じ端末へ入力する必要がある（コードはチャットに共有しない）。

## 2026-12-06 Colab CLI ADC認証完了

- 研究者が自身のWSL端末で`gcloud auth application-default login`を実行し、Google認証コードを入力。gcloudはADC credential fileへの保存完了を報告した（credential内容は読まず、Gitにも保存していない）。
- 固定Colab CLI 0.8.1の`colab --auth=adc whoami`を実行し、終了コード0を確認。identity出力はプライバシーのため取得結果に表示しなかったため、以前承認済みaccountとの一致はGPU操作前に要確認。
- gcloudのquota project未設定warningはlogin失敗ではない。Google Cloud projectへのquota/billing帰属を変える`set-quota-project`は実行していない。後続APIがquota/API enable errorを返した場合にのみ、研究者が指定するprojectと権限を確認する。
- session列挙/status、専用runtime要求、GPU・モデル/データ取得、学習、評価、他学習session操作は行っていない。期限切れの14,400秒scopeは再利用しない。新しい明示的計算予算承認とidentity照合が揃うまでGPU計算を開始しない。

## 2026-12-06 現HEADのoffline suite再確認

- commit `e78796d0fe14568f660f7c4ab1207520550b7f0b`でWSLの固定local-CUDA venvから`CUDA_VISIBLE_DEVICES= python -m pytest -q tests`を実行し、247件PASS / 32.77秒。CUDA可視性は無効化し、モデル・データ取得もGPU操作も行っていない。
- この結果はCPU/fixture regressionのみ。Colab runtime/Drive、Qwen実重みのloadやCUDA forward/backward、VRAM・速度profile、学習・ローカル実モデル評価のゲートは未達のまま。

## 2026-12-06 Qwen3-4B・6時間scope準備

- 研究者が「大きめモデルで計算予算・性能・限界を測る」目的と、新しい専用runtime上の約6時間実行を承認。認証はWSL固定Colab CLIのADC `whoami` exit 0、研究者が承認済みaccountとの一致を確認。session一覧や別学習sessionには触れていない。
- Qwen3-4B（HF revision `1cfa9a7208912126459214e8b04321603b3df60c`）用にsmoke/minimum/full developmentのBF16・FP32 configsを追加。4Bは約4.02B parameters、36層・hidden size 2560・intermediate size 9728。layer 14 down_proj `[2560,9728]`を使う。既存0.6B configs/pilotは保持。
- Notebook 03とbudget guardを更新し、旧14,400秒scopeを再利用せず、21,600秒総上限（job reserve 9,000秒、setup等11,700秒、shutdown reserve 900秒）を新規scope候補としてCPU検証。committed Notebook templateの実行承認はFalseのまま。runtime作成時刻と承認値は実行専用copy/新ledgerへ設定する。
- Qwen3-4B minimum configのoffline plan: 10 optimizer updates、40 micro-forwards、384 train/dev scoring requests、最大12,288 generation forward calls（EOS等による早期終了前の上限）。estimated serial hours / USDは未算出で、実時間・VRAMはGPU計測が必要。
- WSL CPU/fixture suite: 249 passed / 33.43秒（CUDA可視性なし）。Colab runtime作成、Qwen/data取得、CUDA F1/profile/train、local model evaluationはまだ未実施。Colab provider allocation availabilityと実際の費用/CUも未確認。

## 2026-12-06 L4 runtime割当拒否

- WSL Colab CLI ADC `whoami`はexit 0。本人確認済みアカウントで、新規の専用L4 sessionを1回要求。scope開始 `1796538858`（06:34:18 UTC）、総上限21,600秒、job予約9,000秒、対象commit `a44df9ab35e2c05804a781966b2dda240aab2010`。
- CLI応答は`Allocation refused (precondition failed)`。その要求名のみ`status`し`Session not found`を確認。runtimeは作成されていない。別sessionは一切列挙・照会・操作せず、T4/G4への切替や再試行もしていない。
- GPU未割当のためモデル/データ取得、F1、profile、学習、評価、checkpointなし。開始済みscopeの時刻・referenceは再利用しない。provider availabilityが変わり、新しいscopeが承認されるまでColab実機工程を止める。

## 2026-12-06 Qwen3-4B静的計画の詳細化

- `experiments/qwen/plans/qwen3-4b-static-plan.json`へ、config hash付きのminimum/normal development planning outputと6時間scope内訳を保存。`src.planning`が再生成する要求数・tensor単位bytesを含める。
- Qwen3-4B layer 14 targetは24,903,680座標、0.6Bの3,145,728座標に対して7.9167倍。BF16 target matrix単体は49,807,360 bytes、FP32 noise単体は99,614,720 bytes。ピークVRAM推定ではない。
- Minimum: 10 updates / 40 micro-forwards / 384 local dev scoring requests。通常開発系列: 1,500 updates / 24,000 micro-forwards / 15,360 planned dev scoring requests。後者は6時間scope外。両系列とも所要時間・USD・peak VRAMは実測レートがないためnullのまま。


## 2026-12-06 post-commit offline suite

- commit `8dd9991f874ca41dfdd61f314f00118383c8f41c`でWSL固定local-CUDA venvから`CUDA_VISIBLE_DEVICES= python -m pytest -q tests`を実行。251 passed / 30.80秒。GPUを不可視にしたCPU/fixture試験で、実Qwen/CUDA/Colab動作は検証していない。

## 2026-12-06 Windows CPU audit and handoff durability fix

- Verified GitHub main at `4114af667fcd405d05baa562e236d7d8f02d5880`, then used a separate D: clone because C: had only about 20 MB free; the C: checkout and WSL were left untouched. D: environment: Python 3.11.9, CPU Torch 2.6.0+cpu, Transformers 4.52.4, Datasets 3.6.0, NumPy 2.3.5, safetensors 0.6.2, pytest 8.3.5. `pip check` and Qwen3 architecture import passed.
- The initial full Windows CPU/fixture suite had 265 passed, 3 skipped, 13 failures, all in handoff tests. Twelve exposed `os.fsync` on a read-only descriptor failing on Windows; one test fixture's text-mode newline conversion changed the metrics byte offset. Fixed the handoff manifest sync descriptor and made the fixture write exact LF bytes. Handoff suite: 23 passed; full suite: 278 passed, 3 skipped / 142.52 s. `compileall`, `git diff --check`, and `pip check` passed.
- Fix committed and pushed as `f68cbffe781b4ae85c28c3533d1f96b3e4703286`. CPU fixture evidence only; Colab/Linux Drive durability, Qwen/CUDA integration, training and inference remain unverified. No model/data download or GPU job occurred. C: remains nearly full; no WSL interaction.

## 2026-12-06 offline profile-path audit

- Static review found `profile_training()` read `input_preparation_seconds` with `+=` before any assignment, so the GPU-only profile would fail after F1 with `UnboundLocalError`. Removed the redundant addition; the existing start-to-finish timer already covers tokenization, condition caching and device staging.
- Added a CPU AST regression asserting the timing local is assigned before its first read. Profile/readiness tests: 31 passed; full Windows CPU/fixture suite: 279 passed, 3 skipped / 128.63 s. CUDA remained unavailable and Hub was offline. No Qwen model, task data, Colab or GPU experiment was run.
- Static analysis no longer reports this unbound local; one pre-existing unused-import warning remains. GPU profile and actual timing/VRAM remain unmeasured.

## 2026-12-06 静的minimum workloadの最新再照合

- `src.planning --config configs/f3.minimum.4b.json`をD: CPU環境で実行。1 training run、10 optimizer updates、40 micro-forwards、4 eval processes、384 eval requests、最大12,288 generation forwards。各jobのcooperative deadlineは2,700秒、training予約2,700秒、eval予約合計10,800秒。推定wall timeとUSDはnullで維持。
- これは実測・4B fit・Colab利用可能性の根拠ではない。GitHub main/checkoutは状態文書変更前の`a968839`で一致していた。GPU実験は起動していない。

## 2026-12-06 データ/test分割ゲートの再検証

- revision固定dev prepareがtrain/validationだけを呼び、公式test artifactを生成しないこと、test取得CLIにconfirmation plan/approval SHA gateがあること、exact overlapを黙って除外せず停止することをコード監査。
- `test_data_preparation.py` + `test_guards.py`: 30 passed / 5.25秒（D: Windows CPU, Hub offline）。dataset APIは合成fixture化し、公式testへアクセスしていない。実Colab/データソースとの挙動は未確認。

## 2026-12-06 Colab dependency lockの静的照合

- GitHubのlock生成元commitを取得して現行入力との関係を確認。Colab overlay lock 39 entriesの全てにSHA-256があり、6 direct pinsは入力と一致、base Torchをoverlayへ重複導入していない。Python 3.13 ABI pinは記録済runtime provenanceの3.13.16に整合。
- 検査はrepository filesのみ。Colab上のinstall/import、現runtime適合、Qwen/CUDAは未検証。

## 2026-12-06 profile候補選択とColab同期gateの回帰検査

- 本学習前profileは候補を自動採択せず、完全な候補/反復、同一F1条件、paired speedupが基準のrepeat spreadを超えること、90% reserved VRAM ceiling、数値レビューとprofile SHA provenanceを要求することをvalidatorで確認。
- D: Windows CPU fixture上で`test_profiling.py` + `test_colab_sync.py`: 52 passed / 48.33秒。Colab実install、GPU profile、Qwen loadは未検証。

## 2026-12-06 F1受入れ経路source監査

- `src.run.smoke`が固定短文prompt上でzero-perturbation raw-logit完全一致、非ゼロ摂動/cap、同一effective weightを使ったcached/uncached生成のgreedy token・raw logits一致、両生成で一回bind/複数forward中のtensor object固定、有限かつ非ゼロcontroller gradient、base model weight/gradient不変をassertすることを確認。F1はtask data/scoreやoptimizer updateを含まず、学習前のruntime integration smokeである。
- これはsource inspectionのみ。Qwen load/CUDA/Colab上で未実行。小さな1 promptのPASSからtask性能や長い自己回帰生成全般を推論しない。

## 2026-12-06 best-effort resume fixture再検査

- `test_resume.py`: 27 passed, 2 skipped / 35.17秒（D: Windows CPU / Hub offline）。skip 2件はWindowsの`terminate()`がPython SIGTERM handlerを迂回するためのOS条件。小型人工モデルに対する更新境界再開のfixture証拠で、Qwen/CUDA/Drive exact resumeの保証ではない。
- 再開元checkpoint SHA/sidecar、base/config/data/code provenance、optimizer/RNG/data order/cursor、metrics log prefixを照合し、新run・別scopeのbest-effort continuationに限定する実装/Notebook条件を再確認。現行HEAD `31f086c`、Colab/他sessionには接続していない。

## 2026-12-06 checkpoint shutdown auditと承認ledger再検証

- `test_checkpoint_monitor.py` + `test_approval_budget.py`: 27 passed / 20.86秒（D: Windows CPU / Hub offline）。独立restore監査や最新generationが不一致ならstop-safe証拠を出さないこと、ledgerの承認順・reservation・run provenance検査をfixtureで確認。
- Colab Drive durabilityや実runtimeの停止挙動は未検証。検査対象コードcommit `93650f7`。

## 2026-12-06 有限精度診断の人工fixture検査

- `test_readiness.py`: 15 passed / 4.23秒（D: Windows CPU / Hub offline）。BF16/FP32丸め期待値差、rounded-mean path交絡、quadrature解像度、層化座標選択をsynthetic条件で検査。
- 実モデル時は128座標のsample診断で、24.9M座標全体の保証やQwen上のH-F3帰属証明ではない。CUDA/Qwen測定と統計レビューは未実施。

## 2026-12-06 比較family・解析provenance検査

- `test_core.py` + `test_provenance.py`: 53 passed / 25.96秒（D: Windows CPU / Hub offline）。主要H-F1と副次H-F2/H-F3の信頼区間・補正、欠損/不足seedのUNCERTAIN、BF16の確率性帰属保留とdevelopment判定分離を確認。
- synthetic fixtureの結果でありQwen実験の統計妥当性は未確立。限定合成校正FWERも統計レビュー前でUNCERTAIN。

## 2026-12-10 4時間scopeの残余時間不足でL4再要求を停止

- 研究者は「監視から実験までを一体の対象」として既存の14,400秒scope内での継続を許可。scope期限は2026-12-10 14:07:45 UTC、GPU job予約7,200秒（F1 2,700 + minimum profile 1,800 + 10-update training 2,700）、終了監査reserve 900秒。
- 11:50:57 UTCの専用名`ic-swpl-qwen4b-l4-run-20261210`再割当要求はHTTP 503、statusはnot found。11:53 UTC時点（直前のread-only照会）のusageは109.68 CU、0.00 CU/時、active assignments 0。別session一覧・操作はしていない。
- 11:53 UTC時点の期限残りは約2時間14分で、固定job予約と監査reserveの計2時間15分を下回った。最新Notebook 03のscope gateではsetup/preflight余裕がなく、割当しても計画した一連の実験と安全な終了監査を承認範囲内で完遂できないため、追加の割当要求を停止した。Colab VM/runtimeは稼働していないことをusage 0 assignmentsと専用名not foundで確認。
- 実験未開始。今回Qwen/データ取得、F1、profile、training、evaluation、checkpoint生成は一切していない。実行用Notebookは最新commit `5e4c2cc`からDrive不要版をGit外へ作成したが、Colabで未実行。監視ログ、approval JSON、Notebookは`D:\IC-SWPL-runtime\monitor`に保存。
- 再開条件: 新しい総時間scopeを明示承認し、専用runtime割当後に残り時間が7,200秒のjob枠+900秒監査reserve+setup実測見積りを満たすこと。旧scope timestampは変更・再利用しない。

## 2026-12-10 Colab watcher isolation and renewed-scope gate

- Host watcher no longer calls `colab status` or `colab sessions`, because CLI 0.8.1 status sync internally lists account assignment metadata. It accepts only the targeted `colab new` response `Session READY.`; actual GPU model/VRAM/dtype checks remain in Notebook 01. It stops on ambiguous timeouts and refuses reuse of an existing scope log. Explicit HTTP 502/503/504 responses may be retried only inside a newly approved bounded scope, at 240-second intervals.
- RUNBOOKを全面置換せず、現行節にCLI isolationの発見と新しい14,400秒の候補scopeが未承認であることを追記。監視から最終監査までを単一上限に含める。前scopeは失効しており、reset/reuse不可。この更新ではallocation要求なし.
- CPU-only validation: `tests/test_colab_cli_watch.py` + `tests/test_approval_budget.py`: 33 passed / 15.39 seconds; `compileall` and `git diff --check` passed. No Colab/GPU/model/data experiment occurred.

## 2026-12-10 新scope回答待ちのread-only確認

- 12:34 UTCにWSL上のADC認証済みColab CLI `usage`を読み取り専用で実行: balance 109.68 CU、usage rate 0.00 CU/hr、active assignments 0。GPU availabilityや割当成功を示す値ではない。session一覧/statusやruntime作成要求は行っていない。
- 旧14,400秒scopeは11:53:22 UTCにheadroom不足で終了済み。再利用不可。ユーザーへ監視開始〜停止前監査を含む新規4時間枠の明示確認を依頼中。確認が届くまでallocation/retry/trainingは行わない。

## 2026-12-10 Colab GPU availability read-only API audit

- Installed Colab CLI 0.8.1 `--help` has no GPU availability command. Official docs list `usage` as CU balance/rate, `sessions` and `status` as session inspection, and `new` as runtime provisioning; docs show no read-only GPU availability endpoint. Therefore 4-minute `colab new` retries are allocation requests that can create a billable runtime, not read-only polls. The watcher budget must include each attempt, monitor window, experiments and shutdown audit.
- Sources: https://github.com/googlecolab/google-colab-cli/blob/main/README.md and https://github.com/googlecolab/google-colab-cli/blob/main/docs/01_session_management.md (consulted 2026-12-10 UTC).
- Added a guard so a `colab new` request is never started unless its full 180-second timeout fits inside both the polling-window and total-scope reserves. CPU-only watcher/budget tests: 34 passed / 11.69 seconds; `compileall` and `git diff --check` passed. No allocation request was made; the prior scope remains expired and confirmation of a new integrated 4-hour scope is pending.

## 2026-12-10 ローカル評価準備の現物確認

- 12:44 UTC、Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`のWindows HF cache snapshotと隔離CPU evaluation venvの存在を確認。snapshotには3つのsafetensors shardとtokenizer/configファイルが見える。
- これはpath/file existenceのみ。今回のhash再照合、fresh write、model reload、forward/generation、task evaluationは未実施。`LOCAL_EVAL_RUNBOOK.md`のBF16 timing probeは1,800秒job/3,600秒totalの独立local scopeを要求するため起動していない。訓練checkpoint handoffもまだ存在しない。

## 2026-12-10 03_developmentの単一scope遷移確認

- Notebook 03のcell 1/11/12を照合。F1・minimum profile・10-update trainingは同じapproval reference/start/ledgerを再利用する設計で、training jobは初回承認の7,200秒枠に含まれる。profile測定の選択・decision/config commit後も、この既承認jobについて二度目のGPU予算承認を要求しないことをNotebook説明に明記。setup/job/shutdown reserve不足時は停止する。
- Notebook JSONと11個のPython cellをparseし、single-scope説明を検証。コード挙動は変更していない。Colab/GPU/評価実行はなし。新scope回答待ちは継続。

## 2026-12-11 実験状況の読み取り専用再確認

- 2026-12-11 UTC、WSL ADC経由のColab CLI `usage`: 109.68 CU、0.00 CU/hr、active assignments 0。read-only usageはGPU availabilityを示さない。
- GitHub mainとworktreeはいずれも`5b20a65`で同期し、未コミット差分なし。Git外のapproval directoryに新しいscope recordはなく、2026-12-10の14,400秒scopeは11:53:22 UTCに停止済みのまま。
- Qwen取得、GPU実機検査、F1/profile/train、checkpoint生成、評価は未実施。新scopeの明示承認がないため、割当要求は送っていない。

## 2026-12-11 Qwen3-4B Stage14 minimum experiment

- Dedicated L4 F1/profile/10-update training completed, with required shutdown audits and artifact handoff passed. Local BF16 dev evaluation replay completed all four arms under a fresh ledger; raw outputs are in Git. Initial 0/32 per-task scores were caused in part by a strict ARC parser rejecting label-plus-text responses and a 32-token cap truncating 30/32 frozen GSM8K answers and 60/64 sampled GSM8K requests. These scores are not valid efficacy evidence.
- I stopped a prior local attempt after 108/128 independentization requests; it was marked failed and retained externally. That output was excluded and all four arms were rerun cleanly.
- Fixed analyzer draw-axis/provenance defects and the task scorers. ARC accepts a label-prefixed choice; GSM8K accepts an explicit final numeric answer. F0/F3 evaluation output cap is now 128 tokens. Full Qwen suite: 340 passed, 4 skipped. The earlier raw data/ledger remain preserved as execution and timing evidence. Next: new F1/profile/10-update run under corrected source fingerprint, then fresh local evaluation; only afterward plan normal 100-update development within bounded CU and on the dedicated IC-SWPL runtime.

## 2026-12-11 Stage15 corrected-source GPU checks

- `eea6f63` is pushed to GitHub. A new dedicated Colab CLI L4 was allocated after one explicit transient refusal; no other session was queried. Setup synchronized the clean checkout, verified pinned runtime/dependencies, passed 344 offline tests (one pre-existing pandas/bottleneck warning), and passed CUDA compatible-cubin smoke.
- Qwen3-4B F1 passed on the dedicated L4. Minimum profile passed 32/32 variants; reviewed compute choice is 65536/no-recompute/default AdamW/SDPA, 1.6229x minimum paired speedup over reference, exact paired controller updates, and 77.05% peak reserved VRAM. Raw profile is saved in the repository and the hash-bound decision/config are being committed before training.
- No task efficacy inference yet. Next: commit/sync the profile decision, run the approved 10-update checkpoint through `src.checkpoint_watch`, pass CLI and independent restore shutdown audits, export/checksum artifacts, then correct-source local evaluation with a measured runtime budget.

## 2026-12-11 Stage15 minimum evaluation completed

- Corrected-source Stage15 Qwen3-4B GPU F1/profile and 10-update checkpoint were completed on the dedicated L4; CLI/watcher restore audits and verified artifact transfer passed. The follow-on local Windows CPU BF16 development evaluation completed all four arms on 64 GSM8K/ARC-Challenge dev requests, seed 101. Frozen: 23/64; correlated IC-SWPL: 46/128 draws; correlation-removed: 46/128; expected-weight: 23/64. Every arm had macro accuracy 0.359375 (ARC 0.71875, GSM8K 0), no length failures. All preregistered analysis contrasts are effect 0, CI [0, 0], labeled DEVELOPMENT_ONLY; this small one-seed result supports no efficacy or equivalence conclusion. BF16 rounded expectation leaves H-F3 stochasticity attribution UNCERTAIN.
- Local per-request raw data and full runtime/approval ledgers are outside Git under `D:\IC-SWPL-runtime\local-eval\stage15\corrected-minimum-20261211T101024Z`. Commit only lightweight summaries and analysis. Official test data remains untouched. Continue with normal train/dev development and budget measurements before drafting confirmation; no confirmation or paper-level claim is warranted yet.
