# IC-SWPL Qwen移植研究ゴール

## 現在状態（2027-01-01）

Qwen3-4BのR59開発試験では、専用Colab T4で5条件を各100更新し、最終チェックポイントをローカルCPUで独立に復元した。32問を8条件で評価した計640件のログを公開し、3つの主要比較の正答率差は全採点規則で0ポイントだった。H-F1〜H-F3はUNCERTAIN、H-F4は未検証。元のColabランタイムでの独立終了監査ファイルは未回収で、実Qwenを中断・再開した場合の連続実行との同等性も未確認である。[開発結果と再現手順](experiments/qwen/RESULTS.md)

当初のQwen3-0.6B系列には、学習と評価を完了した検証記録がない。独立確認は計画と計算上限の審査前で、公式テストは未使用。[独立確認案](experiments/qwen/plans/R59_CONFIRMATION_CANDIDATE.ja.md)と[予算試算](experiments/qwen/results/normal_repeat_01/CONFIRMATION_COST.md)に残件を記録する。

## 開発系列の履歴（2026年12月26日）

専用のColab T4で[Qwen3-4Bの実機検査・通常開発用の速度計測](experiments/qwen/results/normal_t4_emulated_r15/README.md)を終え、seed 101で5方式を各100更新する系列を開始した。生成と採点はローカルCPUで行う。[固定モデルの32問](experiments/qwen/results/normal_t4_emulated_r15/panel32/README.md)と[追加指示の診断](experiments/qwen/results/normal_t4_emulated_r15/FORMAT_PROBE.md)を区別する。現行の開発試験、条件付きの[追加seed](experiments/qwen/plans/PRIMARY_SEEDS.md)、事前固定と研究者承認を要する独立確認を別々に記録する。既存CUの範囲で進め、別セッションには介入しない。

## 目的と初期経過

既存のIC-SWPLパイロットを維持し、入力依存の確率的な実重み制御を事後学習済みQwenへ移植する。Google Colab上で環境・データ・コードrevisionを追跡可能にし、実機検査、開発試験、独立確認試験、解析、報告を承認済み計算予算内で行う。成功結果を前提とせず、研究仮説を妥当な方法で検証して証拠と結論を残す。

研究者は大きめのモデルで実用上の計算予算・速度・VRAM・限界を実測することを明示した。既存Qwen3-0.6B系列を保持し、別の開発系列としてQwen3-4B（pinned HF revision `1cfa9a7208912126459214e8b04321603b3df60c`）を追加する。4B初期対象はlayer 14 `mlp.down_proj.weight`、shape `[2560, 9728]`。2026-12-11にStage15の専用L4 F1/profile/10-update学習・checkpoint監査・artifact回収、および64件のローカルBF16 dev評価が完了した。結果は効果差0、区間[0,0]だが1 seedの最小試験であり、仮説支持・同等性・否定を示さない。Stage16の通常F3 profileはQwen3-4B専用L4で32件の計測（16候補×2反復）、1931.7秒で完了し、watcher exit 0を保存。選定条件は65,536 chunk / recompute off / default AdamW / SDPA、paired speedup 1.632x/1.615x、ピーク予約VRAM77.60%。profile結果・watcher・F1 summaryは回収し、選択config/decisionをcommitした。最終ledger・完全artifact・停止前監査前にColab CLIが専用sessionを`Session not found`と返し、現在のusageは86.14 CU、0.00 CU/時、active assignments 0。元runtime停止の研究者確認を待つ。通常100-update学習・ローカル評価・確認試験は未実施。実行はWSLからColab CLIで行い、他sessionには触れない。探索の実測は独立確認試験や研究仮説PASSとは区別する。

## 中核条件

- 主方式では実際のモデル重みを入力依存分布から一度だけ抽出し、生成終了まで同じ実効重みを使う。
- 正解を用いた重み選択、best-of-N、投票、完成済みモデル選択を主方式にしない。
- 固定Qwen、学習済み同一分布の相関除去、期待重み等の対照を分け、有限精度の影響を記録する。
- H-F1（固定基準との比較）、H-F2（依存構造）、H-F3（確率性固有の寄与）を個別にPASS / FAIL / UNCERTAIN判定する。H-F4は拡張検証。
- 公式testは開発条件の選択に使わず、確認試験計画の固定・承認後にのみ開く。
- 不利な結果、失敗、欠損、計算資源不足も保存する。

## 完了条件

Colab環境再現、実装・実機の妥当性検査、中断後の再開可能性、公正な対照比較、事前固定した独立確認、適切な不確かさ解析、証拠に基づく結論と第三者向け再現手順を揃える。仮説否定でも研究工程は完了し得る。GPU・予算・権限が不足した場合は完了とせず、BLOCKEDまたはUNCERTAINと理由・再開条件を記録する。

## 当時の状態（2026-12-11）

Stage15の詳細集計は[`experiments/qwen/RESULTS.md`](experiments/qwen/RESULTS.md)、制約は[`experiments/qwen/LIMITATIONS.md`](experiments/qwen/LIMITATIONS.md)、進捗は[`PROGRESS.md`](PROGRESS.md)と[`experiments/qwen/PROGRESS.md`](experiments/qwen/PROGRESS.md)。公式testは未使用。H-F1〜H-F3の独立確認は未実施で、現時点の開発評価だけではPASS/FAILを出さない。Colab通常F3 profile・100-update比較、予算測定、十分なローカルdev評価、確認計画固定・承認、独立確認、最終報告が残っている。

### 2026-12-09以前の統計校正・readiness記録

### 確認試験の合成統計校正（2026-12-09）

20 seed、確認候補例数1,319/1,172、16 draw、task効果offset ±8ポイントのBernoulli合成DGPを1000 simulation × 200 bootstrapで校正した。null時のprimary CI coverageは95% CIで93.9%（Wilson MC区間92.2–95.2%）、97.5% CIで97.5%（96.3–98.3%）。97.5% CI family FWERは独立family 4.8%（3.6–6.3%）、共有target family 2.8%（1.9–4.0%）。5%真効果で現行PASS率は48.5%/50.9%。この限定DGPだけでは確認seed数やQwen上の検出力を決められず、統計的結論はUNCERTAIN。詳細は[`experiments/qwen/PROTOCOL.md`](experiments/qwen/PROTOCOL.md)、raw provenanceは[`confirmation_statistical_calibration_2026-12-09.json`](experiments/qwen/results/confirmation_statistical_calibration_2026-12-09.json)。

### Colab外GPU準備（2026-12-09）

Colab CU残高がGPU割当を保証しないため、Linux GPU VM用の準備手順[`experiments/qwen/CLOUD_GPU_RUNBOOK.md`](experiments/qwen/CLOUD_GPU_RUNBOOK.md)を追加し、F1/profileを監視する`src.job_watch run|verify` CLIを実装した。Colab NotebookはDrive/session依存のため別providerでは使わない。A100価格は公開表示の参考のみで、GPU instance、課金、Qwen実験は未実施。新しいprovider/計算上限の承認が必要。

### CPU FP32評価メモリゲートの再判定

2026-12-08T21:36:20Z（2026-12-09 JST）のWindows CPU-only preflightはavailable RAM 25,556,209,664 bytes、per-process commit 15,962,230,784 bytesを記録した。FP32 raw-weight floorは16,120,000,000 bytes。raw floorに10%（最低1 GB）の事前headroomを追加するguardを実装し、required 17,732,000,000 bytesを満たさずmodel/tokenizer/data load前に停止した。focused 4 testsとguard suite 32 tests PASS。これはmemory preflightで、実推論・評価は未実施。JSON: `experiments/qwen/results/local_qwen3_4b_cpu_fp32_preflight_2026-12-09.json`。以前の「約507 MB floor不足」は古いmemory snapshotとして扱い、最新状態には使わない。

### 2026-12-08 ローカル4Bスナップショット準備（更新）

- pinned Qwen3-4B snapshotを外部D: cacheへ取得。10/10ファイルのサイズ・SHA-256を照合し、オフラインconfig/tokenizer読込と3 shardのSafetensors header検査がPASS。HF CLIはWindows symlink権限で終了コード1となったため、小さなindexを完了済みblobからコピーしてハッシュ照合した。モデル重みのロード・生成・採点・学習は未実施。詳細は[`experiments/qwen/PROGRESS.md`](experiments/qwen/PROGRESS.md)およびmanifest参照。
- これでローカル4B評価のファイル準備はできたが、RAM fit・ピーク使用量・速度・精度は未知。実評価には明示的な評価scopeが必要で、公式testは未アクセス。

### 2026-12-09 ローカルGPU選択と実行可能性ゲート

- 研究者の選択「2」に従い、既存RTX 4060を読み取り検査。8,188 MiB中5,765 MiB使用、2,192 MiB空き。WSL CUDA環境の2x2演算はPASS、CC 8.9/BF16対応を確認。
- コード上の4B BF16重み下限は8,060,000,000 bytes（約7,687 MiB）で、8,188 MiBのRTX 4060全体との差は約501 MiB。RTX 4060は他プロセスを止めて空けても現行4B BF16学習の候補にならないと判断し、Qwenロードも学習も開始していない。別プロセスを停止せず、追加GPUも要求していない。記録は[`experiments/qwen/PROGRESS.md`](experiments/qwen/PROGRESS.md)。
- 取得済み4B snapshotをWindows CPUへBF16でロードするだけのオフライン診断は74.67秒で完了（4,022,468,096 parameters / 8,044,936,192 bytes）。forward/生成なし。ローカルFP32評価の現状commit空きは16.12GBの保守的weight floorを約507MB下回るため、実行しなかった。Windows preflightへcommit headroom検査を追加し、関連32 tests PASS。GPU F1・学習・評価は依然未実施。

- 中心仮説は、入力文脈から実際のモデル重みに対する確率分布を生成し、入力ごとに一度だけ実効重みを抽出して自己回帰生成中は固定すること。固定モデル、周辺分布を保った相関除去、同一生成器の期待重みを分けて比較する。正解依存選択・best-of-N・投票は禁止。F1（移植上の有用性）、F2（重み間依存）、F3（確率性固有の寄与）は実機結果がなくUNCERTAIN。
- 大きめのモデルで予算・速度・VRAMを測る開発対象はQwen3-4B、revision `1cfa9a7208912126459214e8b04321603b3df60c`。2026-12-07、研究者承認済み6時間上限内で専用G4 profile runtimeを一度要求したが、backendはHTTP 503を返し、固有sessionのstatusは`Session not found`。runtime未作成・GPU実行なし。今回のscopeは失敗として保存し、空き状況の変化前に同じG4要求を再試行しない。別学習sessionには触れない。
- 2026-12-07の診断ではC:空き0.13 GiB、D:空き1,894.48 GiBでWindows volume healthはHealthy。WSL Linux領域は838 GiB空きと報告するがread-onlyで、`/tmp`への書込みは`EROFS`。これらは当時の測定であり最新空き容量を示さない。WSL停止・移動・圧縮・既存cache削除は行っていない。
- 固定Qwen revisionは2026-12-08にWindows外部D: cacheへ10/10ファイルを取得し、manifest SHA-256照合、offline config/tokenizer、全shard header検査がPASS。Qwen重みのRAM/VRAMロード・生成は未実施。WSL cache内の以前のshard欠落は当時の観測として保持し、現在のWindows snapshotから見える/読めるとは仮定しない。
- Colab CLI 0.8.1とADC認証は有効。WSL HOMEはread-only、D:上のCLI HOMEではsettings SQLite lockがEIOになるが、`/dev/shm`上の一時HOMEで`new --help`とG4作成要求がbackendまで到達した。個別statusでsessionなしを確認し、他session一覧は参照していない。要求と承認予算はGit外の`D:\IC-SWPL-runtime\approvals\profile-20261206T202416Z.json`に保存。
- `notebooks/06_normal_development.ipynb`は通常F3のprofileとseed別trainingを既定OFFで備える。通常devのCPU FP32 local evaluation scopeと安全なhandoff抽出も追加済み。全CPU/fixture suite（Transformers依存1ファイルと既存のアクセス不能pytest一時パスを除外）は290 passed / 3 skipped。Qwen/Colab実機統合は未確認。
- 2026-12-07にはWindows CPU hash-lock環境とnative argv matrix runnerを追加し、setup/preflightとplan-only matrix JSONを確認。現HEADの凍結重みFP32 conversion/RMS/bounded-cast cacheと単一host diagnostic transferには人工モデルの同値性テストを追加した。追加cache量は4B targetで約99.6 MB、速度・VRAM効果は未計測。
- 2026-12-07のWindows CPU resume recheckではsynthetic interrupted/uninterrupted comparisonのdefault/fused AdamW両backend、controller artifact restore、独立process restoreが計4 tests PASS。これはCPU fixtureの証拠で、Qwen/CUDA/Colab Drive durabilityやexact production resumeを示さない。
- 完了条件は未達。実機F1、GPU profile、10-update development run、通常開発、ローカル実モデル評価、事前固定された独立確認、解析・報告が必要。今回の6時間G4 scopeはHTTP 503によるallocation refusalとして保存し、再利用しない。Colab側のTerms/capacity変化を確認してから、新しい承認scopeで再開する。状態の根拠と再開条件は[`experiments/qwen/PROGRESS.md`](experiments/qwen/PROGRESS.md)、[`experiments/qwen/READINESS_AUDIT.md`](experiments/qwen/READINESS_AUDIT.md)、[`experiments/qwen/RUNBOOK.md`](experiments/qwen/RUNBOOK.md)を参照。

## 現在の状態（2026-12-06）

- 現行GitHub mainは`1afc2d10e039e544cf958e3ce1c14fb1b2e30bf9`。コード変更`3b075ce1a9086f4b03f0caa46bfdcf4480689297`で確認判定の最低seed floorと計算予算記録の不整合を修正し、Windows CPU / Hub offline / CUDA不可視の全Qwen suiteは282 passed / 3 skipped / 167.41秒、compileall PASS。CPU/fixture検査で、Colab/Linux/実Qwenの動作証拠ではない。
- `checkpoint_watch.py`と承認ledgerをfixtureで再検査（27 passed / 20.86秒）。watcherは子プロセス終了後にCLI監査と独立full-restore監査の一致、latest generation一致を要求し、PASS後のみ`checkpoint_watch.json`を発行する。失敗時はstop-safeとせずruntime保持。これはWindows CPU fixture検査で、Colab/Drive実耐久性を示さない。
- 学習前profile経路のソース監査で、GPU専用profileが準備時間変数の未初期化参照により必ず失敗する欠陥を検出・修正し、CPU AST regressionを追加した。修正commit `4c6747aa3a6a696fd6c4e1ec9f4897dd18089c0a`に含まれ、以後のhandoff変更を含む`dba64a1`でもsuite通過を再確認。profile自体のGPU実行、F1、chunk/recompute/optimizer/attention選択は未実施。新しいcommit上でF1/profileを採り直す必要がある。
- F1 smokeの現行sourceは固定の短い算術promptでzero-delta logit一致、非ゼロ/上限、cached対uncached生成logitとgreedy token、各forwardでのeffective-weight object固定、有限かつ非ゼロcontroller gradient、基準重みhash/grad不変をassertする。task dataset score・optimizer trainingは行わない。これはsource inspectionで、実Qwen/CUDAでPASSした証拠はない。
- handoff manifestのWindows `fsync`互換性を修正済み。さらにNotebookが要求するCLI checkpoint auditとwatcher独立restore auditの一致をhandoff schema 2に含め、旧schema 1読込互換を保持。`test_handoff.py` 25 passed。これはローカルCPU fixture証拠であり、Colab Drive FUSE永続性を確認したものではない。
- Windows側C:空きは直近照会で約20 MBのまま。容量異常のあるWSL/Ubuntuは触っておらず、Colab session一覧/status/接続/停止も行っていない。専用GPU allocation拒否済みの旧scopeは期限切れで、新しい実験起動許可ではない。
- 以前のWSL固定環境では、ローカル評価deadline/provenance修正後のCPU/fixture suiteが281 passed / 31.69秒、`compileall`と`git diff --check`もPASSだった（CUDA不可視）。これは当時のコードとWSL環境に対する履歴であり、上記の最新HEAD/Windows結果を置き換えない。いずれもQwen実機統合の証拠ではない。
- WSL Colab CLI `google-colab-cli==0.8.1`の`colab --auth=adc whoami`を読み取り専用で再確認し、ADCが有効で`cloud-platform`/`colaboratory`scopeを持つことを確認。emailは記録しない。この確認はCLI認証のみで、runtime接続やGPU割当を示さない。別学習sessionの保護のためsession一覧/statusは照会しない。
- 専用Qwen3-4B L4要求は`Allocation refused (precondition failed)`でruntime未作成。結び付いた約6時間scope・開始時刻・ledgerは再利用しない。次のColab GPU実行には新規scopeの明示承認と専用runtimeが必要。ADC確認後もruntime作成要求は行っていない。
- `src.preflight --backend cuda`の既定動作はmetadata/architecture照合のみでCUDA演算なし。kernel smokeは明示flagでのみ実行し、Notebook 03のF1が新規承認scopeを確認して残りsetup時間内に実行する。Notebook 01/02はGPU計算をしない。関連40 testsおよび全279 CPU/fixture testsはPASS。実機Colab/GPU証拠はない。
- Colab dependency/runtime lockはGit管理済みだが、overlay-only修正後のColab install/preflightとruntime provenance一致は未確認。4B CPU FP32感度評価経路もあるが、実Qwenロード、RAM peak、推論時間は未測定。
- 2026-12-06 19:23 JSTのWSL local-CUDA snapshotではRTX 4060の空きVRAMは2,039/8,188 MiBで、BF16 4B weight-only floorに届かず、この観測時点のGPU評価は不可。RAM availableは23.78 GBで、CPU FP32感度評価の重み下限約16.08 GBは上回るが、model load/cast peak、推論速度、最低384要求の完了時間は未測定。Qwen3-4BはHF cacheに存在せず、実学習checkpointも未着。詳細は[`experiments/qwen/results/local_eval_readiness_2026-12-06.json`](experiments/qwen/results/local_eval_readiness_2026-12-06.json)。
- 4B static planner再計算: minimumは10更新・40 train micro-forwards・384評価要求・最大12,288 generation forwards。normal F3は15 train runs・1,500更新・24,000 micro-forwards・15,360要求・最大491,520 forwards。deadline予約はminimum train 2,700秒/4 local eval process 10,800秒、normal train 40,500秒/24 local evaluation process 64,800秒。実測時間/USDは未測定でnull。次の新規GPU scopeに対する計画候補はF1、2 profile、seed-101の10-update `swpl_corr` runまでであり、scopeと専用runtimeは未承認/未確保。normal F3にはminimum実測後のarm別deadline、別job sequenceと新規予算審査が必要。
- CI被覆・検出力・seed数・比較ファミリーのCPU合成校正とraw JSONは`experiments/qwen/PROTOCOL.md`/`results/`へ保存済み。候補形状の異質task null条件を1,000 simulation × 500 bootstrapへ拡大し、2比較FWERは5.4%（95% Wilson区間4.2–7.0%）、97.5% CI coverageは97.0%（95.7–97.9%）。FWER区間が名目5%をまたぐため妥当性UNCERTAIN。合成DGPのみでQwenの実効果・分散・検出力を示さない。実データ依存構造を反映した確認試験前の校正と統計レビューが残る。
- 実験完了には、承認scopeと専用runtime、Colab現環境でのlock/preflight、Qwen F1と実機profile、選択条件に基づく開発実験、ローカルhandoff評価、独立確認試験、統計解析・報告が未達。別sessionに触れず、測定値や研究結論を推測しない。

- 現行の計算承認状況: 2026-12-06に承認された21,600秒scopeは専用L4割当拒否でruntime未作成となり失効。現在有効なGPU scopeやIC-SWPL専用runtimeは確認されていない。モデル/data取得・F1/profile/train等の未実施工程は継続。

後続の dated status は当時の履歴として保持し、現在状態はこのsectionと`PROGRESS.md`の最新snapshotを参照する。

## 2026-12-06 認証状態更新

研究者がWSL上でgcloud ADC loginを完了し、固定Colab CLIの`colab --auth=adc whoami`が終了コード0を返した。identityの値はログへ出しておらず、以前承認されたaccountとの一致はGPU割当前に確認が必要。gcloudが「quota projectを見つけられない」と警告したが、これはloginの失敗ではない。quota projectの設定はGoogle Cloud projectへのquota/billing帰属を変えるため、研究者がprojectを指定・承認しない限り設定しない。session一覧/status、runtime作成、GPU、Qwen/data取得、学習は未実施。2026-12-05の4時間scopeは期限切れで、新しい明示承認なしに計算を開始しない。

## 2026-12-06 大きめモデルscope

研究者の追加目的は、Qwen3-0.6Bの動作確認だけでなく、より大きいモデルで計算予算・速度・VRAM・限界を実測すること。0.6B系列を保持したまま、別の開発系列としてQwen3-4Bを追加した。固定HF revisionは`1cfa9a7208912126459214e8b04321603b3df60c`、対象layer 14 `mlp.down_proj.weight` shape `[2560, 9728]`。研究者が新しい専用runtime用の約6時間（21,600秒）scopeを承認したが、専用L4 allocationは拒否されruntimeは作成されなかった。失敗scopeは再利用せず、別sessionには触れない。実験結果・model fit・費用はまだ測定していない。

## 履歴snapshot（2026-12-06、文書同期前）

引き継ぎ時点 `0d149df4063adb6cdfffd3af96b493834c73b3f4` 以降、5つのColab/local Notebook、実験ガード、train-only profile、checksum付きhandoff、ローカル解析Notebookを整備した。local-CUDA venv（Python 3.12.3、torch 2.6.0+cu124、Transformers 4.52.4）で`pip check`と`src.preflight --backend local-cuda`がPASSし、RTX 4060 8 GiB / CUDA 12.4 / BF16対応を確認。ここで確認したのは依存とデバイス属性であり、Qwen load、CUDA forward、利用可能VRAM余裕ではない。Qwen CPU/fixture suiteは2026-12-06時点の現HEADで247 tests PASS。checkpoint checksumのWindows `fsync`互換性、checksum-validだがpayload/状態/logが破損した最新世代からのfallback、再開runの停止前に元checkpointを再読照合する監査を追加し、小型人工モデルの別プロセス復元を回帰テストへ加えた。cleanupはsidecar可視性が遅れた際に直近世代を誤削除しないよう、新世代と旧latestを保持する。学習CLIのSIGTERMを捕捉してfailed状態を書き、最後の完了済み更新checkpointを監査可能にする回帰も追加した。Linux実プロセスへSIGTERMを送達した後、実checkpointを停止前監査で復元可能と判定するところまでfixtureで検査済み（VM強制終了には適用されない）。評価configにNLL追加forwardの明示的な任意フラグを加え、既定では主要生成採点に不要なforwardを省き、offline planningのforward数も同設定に整合させた。profile artifactにはF1照合用のbaseline chunk/recomputeを保存する。train-only eligible例は全系列長のrank strataからseed固定で抽出する。profile schemaは6。これらはCPU/fixture・環境プレフライトの証拠で、Colab/Drive/Qwen/CUDA実機の証明ではない。

当時のsnapshot（2026-12-05、lock回収前）: Colab用完全lock（`requirements.lock`とPython/runtime provenance）は対象runtime上で未生成/未commit。WSL Google Colab CLI ADCの認証成功記録はあるが、その後のread-only再照会ではOS keyringのOAuth token取得がtimeoutし、その時点では認証状態は未確認。2026-12-05の専用L4 session作成要求は`Allocation refused (precondition failed)`で拒否され、要求した新規session名は`Session not found`だった。研究者は別のL4 sessionで学習中と明示しており、そのsessionには接続・照会・停止を行わない。IC-SWPLのruntimeはなく、Qwen・GSM8K/ARCデータ取得、F1実機受け入れ、CUDA kernel統合、train-only GPU profile、学習、local real-run評価、独立確認はすべて未実施。承認された4時間上限はGoogle側の割当やhard-stopを保証しない。別GPUへの切替や追加割当試行はせず、専用runtimeが確保できるまでCPU単体準備を続ける。モデル評価は学習後artifactをhandoffしてローカルで行う。

実装・CPU fixture検査基準commit `e5623f5c748db6355b11bad7d54d18a0d93a99a0`、最新の記録commit/HEAD `9c490caf5b8168f477a0ba2ac0b4361025f2e99d`はいずれもGitHub mainへpush済み。Colab lock三点はGit管理されているが、base package競合を避けるoverlay-only preflight修正はColab上で再検証していない。2026-12-06のWindows/WSL Colab CLI `whoami`はOAuth認証コード入力待ちで中断し、identity未確認。Qwen実機処理は未実施、旧4時間GPU計算scopeは期限切れ。確認試験用の明示承認sidecarは実装済みだが承認記録は作っていない。ローカル評価matrixはhandoff checkpointの主要artifactが存在しない場合にコマンド生成を拒否する。

学習前のCPU/static最適化（入力の一括stage、反復同期・tokenization・scorer・保存処理の削減など）と、未測定の環境依存候補（optimizer backend、pinned/nonblocking転送、attention backend）は`experiments/qwen/PRETRAIN_OPTIMIZATION.md`に区別して記録した。候補設定の採用には実機profileが必要。trainerはoptimizer/RNG/data cursorを含む更新境界snapshotによるbest-effort continuationであり、exact mid-training resumeを提供しない。`LIMITATIONS.md`には実験前時点の既知限界を記録し、`RESULTS.md`は未実施状態と仮説別UNCERTAINを明示する結果台帳として作成した。実測値・図表・結論および論文原稿は実験後の未完了成果物である。

前回の再認証前snapshot（2026-12-05）: 固定Colab CLI 0.8.1で`whoami`を確認したが、OS keyringにOAuth tokenがなく、正規ブラウザcode flow入力待ちとなったため未認証のまま中断した。新runtimeの前に承認済みaccountとの一致を確認する手順へ更新し、他学習session一覧や状態を照会しない。専用L4作成は同日にallocation refusalとなったため、可用性が変わるまで再試行しない。runtime・Qwen実機checkpoint・F1・GPU profile・学習・実モデル評価は存在せず未実施。checkpoint/resumeとNotebook同期回帰43件PASS。`RESULTS.md`、`LIMITATIONS.md`、論文原稿を含む研究成果は未完了。


## 実行準備の判定（2026-12-05）

解析CLIの事前指定比較・信頼水準・development-only判定は `experiments/qwen/tests/test_provenance.py` で検査済み。統計kernel/プロファイル検証を含む対象CPU tests 52件がPASS。ただしこれは合成fixture/CPU検査である。最適化手順とゲートは実装済みだが、ColabでのF1実機受け入れ、train-only GPU profile、chunk/recompute選択は未実施のため、Qwen学習・生成に対して「最適化済み」または「実験を回すだけ」とは判定しない。この記述は初期記録時点の状態。後続確認ではColab CLI ADC認証済み、4時間上限承認済みだが、専用L4 runtime作成が拒否され、Colab lockとGPU実行は未達。

## 学習前profile候補の追加（2026-12-05）

現行profileのchunk/recompute比較に、AdamW defaultとfused backendを交差した8条件を追加した。学習設定・決定ファイル・checkpoint/handoff provenanceまで接続し、旧profile結果を拒否するschema 2へ変更。現HEADのQwen CPU suiteは126件PASSで、Qwen実機profile・速度/VRAM測定・backend選択は未実施。Colab OAuth未設定であり、GPU実験は開始していない。

## attention backend比較の追加（2026-12-05）

学習前profileにQwen3 attention `sdpa` / `eager`比較を追加し、chunk/recompute×AdamW×attentionの16条件（最大48 optimizer updates）へ拡張した。設定選択・checkpoint/handoff照合も更新し、profile schema 3へ移行。Transformers 4.52.4の小型ランダムQwen3 CPU forward/backwardは両attentionで許容誤差内。全Qwen CPU suiteは128件PASS。事前学習済Qwen/CUDA性能・VRAM・Colab lock・本学習・ローカル実モデル評価は未検証/未実施。Colab OAuthもread-only statusでは未接続。

## 固定revision attention設定の照合（2026-12-05）

固定revision `c1899de289a04d12100db370d81485cdf75e47ca`の公開`config.json`を取得して確認し、`use_sliding_window=false`、`sliding_window=null`、`max_window_layers=28`を記録した。attention backend候補間でsliding-window設定の不一致はない。設定JSONだけの照合であり、実モデルload/CUDA forwardや性能測定を意味しない。Colab/GPU実験、最適backendの選択、学習/評価は未実施のまま。

## 現在地の再確認（2026-12-05、HEAD `5346030d40fb7a1d4e0714d4135dc610d5b96b44`）

過去snapshot（2026-12-05、当時のHEAD `5346030d40fb7a1d4e0714d4135dc610d5b96b44`）: Ubuntu/WSL上の既存Qwen venvからCPU suite 128件PASS（51.24秒）。設定監査対象revisionのattention値はPROGRESSとREADINESS_AUDITへ記録済み。当時WSL Google Colab CLIのADC認証は有効で、`sessions`/`status`の読み取りに成功した。確認されたCPU-only Drive mount (`automation(drivemount)`)は当時の処理後に停止した。これは現在のsession状態を示さない。GPU Control Site OAuthは別経路で未接続。Qwen/GPU F1、profile、モデル/データ取得、学習、生成、評価は未実施。実機profileによる最適設定選定とColab用lock作成は未達で、研究者のGPU/CU上限承認後に進める。

## 評価shardのプロセス再利用準備（2026-12-05）

評価shardを一定数ずつ1プロセスで順次実行し、Qwenロード、基準hash、split検証と読み込みを共有する`eval-shards`経路を実装した。各shardは別々のrun/status/results artifactとして残り、process deadlineは全batchとモデルロードを含む。評価setupの内訳時間、全batch wall timeをartifactに保存する。`eval_shards_per_process`は全configで1のため、現時点では評価計画上のプロセス数は従来同等。F3の同一環境実測を見てF4に固定するまでbatch sizeを増やさない。WSL CPU suite 131件PASS。速度効果・GPUメモリ・Qwen実機互換性は未検証。本生成・本学習・実データ評価は未開始。

評価要求単位のhost wall timeを`eval_items.jsonl`へ記録し、summaryにp95/max、loop全体（JSONL close込み）の平均要求時間を追加した。確認用`eval_draw_seconds`は両指標の大きい方を基礎に余裕を足して選ぶ手順をRUNBOOKへ明記。WSL全CPU suite 132 tests PASS、compileall PASS。これは計測経路の追加で、Qwen/GPUの実測値はまだない。

development artifactだけから確認予算候補とsource SHAを出す`src.timing_audit`を追加。train sources同士・local eval sources同士はGPU/runtimeと用途別timing configの一致を要求し、Colab trainとlocal evalの環境差は分けて記録する。100以上のtrain updates、eval raw sampleとsummary統計、code/model provenanceを検証する。local auditを可能にするためchecksum handoffへconfig/environment/resource_metricsも含める。全137 CPU tests PASS、compileall・Notebook JSON parse PASS。Qwen/GPU実測値は未取得。

## 履歴: Colab lock成立時点の実行ゲート（監査対象HEAD `8c8a106`、2026-12-06）

- Colab lock三点は専用L4 runtimeで生成され、Driveから回収してcommit `643899b`に保存済み。lock SHA-256は`9cca1a15a6fd019c0ec5f356cf519d2f4549aab12e32810fabe9ba48bd8aa7f7`、Python 3.13.16、PyTorch 2.14.1+cu130。以前の「未生成」は生成前のsnapshotであり、現在状態ではない。
- その実runtimeではoverlay install後の全体`pip check`がColab base package競合で停止した。overlay-only check/preflight修正は実装済みだが、Colabでの再実行は未確認。新runtimeとのPython/Torch/CUDA provenance一致も未確認なので、lockだけで環境再現済みとは扱わない。
- HEAD `8c8a106`でWSL PyTorch 2.6.0+cu124 / Transformers 4.52.4 の全Qwen CPU/fixture suiteを再実行し、216 passed / 26.17秒。これは実Qwen重み・CUDA・Colabの検証ではない。後続のColab lock同期変更と再検証はPROGRESSの最新記録を参照。
- Colab認証済みidentityは未確認。2026-12-05 18:29:19 UTC開始の4時間予算scopeは期限切れ。新しい明示的予算承認前にGPU runtime作成・モデル/データ取得・GPU計算を開始しない。別学習sessionは照会・接続・停止しない。
- Qwen実機load/F1/profile/学習、local real-model評価、独立確認は未実施。仮説はデータ不足のためUNCERTAIN。

## Colab lock再同期修正後の状態（コードHEAD `fffbf46`）

- 再lockをruntime変化後にcommitした場合、Colab cloneの三点lockが追跡済みworktree変更となり、既存helperが拒否する不具合を修正。fetched origin blobとDriveの三点archiveに全ファイル一致した未staged lockのみ旧worktree内容を復元してfast-forwardする。staged/無関係/欠損/不一致は拒否し、Drive backupなしでローカルlockを置換しない。
- Colab sync suite 21 passed、全Qwen CPU/fixture suite 218 passed / 29.48秒、`setup_env.sh` bash構文PASS、`git diff --check` PASS。全てfixture/静的検査で、Colab Drive実機同期・durabilityは未確認。
- Colab認証未確認、旧4時間scope期限切れ、Qwen/CUDA実機ゲート未達は継続。GPU実験は未起動。

## lock refreshの退避セル（コードHEAD `9a6f5df`）

- runtime provenance mismatch後の再lock準備に、Notebook 01の明示opt-inセルを追加。通常のdependency-check失敗では動かず、既存三点をDriveへコピーしてSHA再読照合してからColab cloneの三点のみ除去する。不一致・部分lock・既存`.uploading`では停止し、元lockは削除しない。
- 同期/退避テスト23 passed、全Qwen CPU/fixture suite 220 passed / 30.32秒、`bash -n setup_env.sh`・`git diff --check` PASS。WSL fixture検査であり、Colab/Drive実機 durabilityやQwen実機動作は未確認。
- 認証と新しい計算予算承認は未完了。GPU作成・モデル取得・研究計算は開始していない。

## runtime lock refresh end-to-end fixture（code HEAD `e76bec4`）

- 一時bare Git remoteで、旧lock archive → Colab clone内の三点除去 → runtime-specific三点再生成 → 別checkoutでcommit → 新Drive archive → Colab clone fast-forwardまで連結した回帰testを追加。
- refresh/sync suite 24 passed、全Qwen CPU/fixture suite 221 passed / 29.48秒。旧archiveが不変で、cloneが新lockを取り込みcleanになることを検査。Colab/Drive実機耐久性は証明しない。
- 認証・新しい予算承認およびQwen実機ゲートは未達のまま。

## 重複test定義の除去と再実行（2026-12-06）

- `tests/test_colab_sync.py`でarchive helper用test定義が同名で二重になっていたため、重複ブロックを削除。
- 同期suiteを再実行して24 passed / 2.60秒、全Qwen CPU/fixture suiteを再実行して221 passed / 27.58秒。以前の総数221はこの二重定義削除後も再現し、suite数の水増しはなかった。前回の29.48秒は旧実行の所要時間として扱う。
- ローカルfixtureの結果で、Colab/Drive durability、Qwen/CUDA、学習・評価を示さない。


## 現在地更新（2026-12-05、実装HEAD `8bd09e2`のread-only再監査）

- 固定Colab CLI 0.8.1の`--auth=adc whoami`をread-onlyで再確認し、研究者が承認済みのidentityと一致、token有効を確認した。個人メールアドレスは記録しない。
- 別学習sessionを特定する一覧・個別status・接続・停止は行っていない。前回の専用L4割当拒否以降に可用性の変化は確認できず、新しいL4を要求していない。
- Qwenモデル/実験データの実取得、Colab CUDA統合検査、F1、train-only profile、本学習、実Qwen checkpoint、ローカル実生成/評価、独立確認は未実施。CPU/fixture suiteはWSL環境で200 passedだが、Colab/Driveの耐久性・実機動作を示さない。
- `5e91002`で中断runのterminal status/予算ledger復旧と別の一回限りresume scopeを追加し、`8bd09e2`で現行認証と手順を同期。通常停止はCLI checkpoint auditとNotebook独立監査の両方がPASSするまで行わない。強制終了後の再開は停止確認・新しい独立承認が必要で、exact resumeとは呼ばない。
- 当該snapshot時点では、次のGPUゲートは承認済みidentityのままユーザー別sessionに触れず、専用GPU割当が利用可能になった後のF1 smokeだった。過去のallocation refusalの可用性変化は未確認で、同snapshot時点ではruntime・Qwen checkpointは存在しなかった。

## 2026-12-06 継続監査

- 2026-12-06監査snapshotはHEAD `d24c405` (origin/main一致・clean)で取得し、直後の文書同期commitは`75166e3`。コードはその後変更なし。Colab CLI ADC `whoami`は隔離CLI 0.8.1でread-only確認し、以前承認されたidentityとtoken有効を確認。通常PATHの0.8.0は使わない。runtime割当の可用性は確認・再試行していない。別学習session一覧、個別status、接続、停止にも触れていない。
- `src.matrix`が生成するtrainコマンドを監視スクリプト経由に変更。監視は公開済み世代・step・sidecar checksum/サイズを記録し、job deadlineで一度SIGTERMを送り、終了後にCLI監査と独立復元監査が同じstep/hash/log prefixを示すまで停止安全を報告しない。監視ログと学習出力はDrive上のrun親へ保存し、成功監査はrun内に保存する。
- CPU fixtureで監視ログ・終了直前checkpoint・両監査一致/不一致を検査。Qwen/GPU/Colab/Drive実機、性能、学習は未実施。2026-12-05に記録したGPU未実施状態と仮説別UNCERTAINは継続中。
- 追加レビューで監視器の監査照合を厳密化。run/arm/seed/設定step/metrics境界/base hash/fallbackと完了時inference artifact hashまでCLI監査との一致を要求する。
- このsnapshot時点ではColab runtime依存lock 3ファイルは未生成。Notebook setupが対象runtime内で解決し、環境記録とともにcommitするまで再現環境ゲートは未達。runtime割当拒否後にsessionを照会していないため、availability changeも未確認。
- watcherは固定sleepを子process waitへ置き換え、poll待ちを協調deadline残量で上限化。worker終了後にpoll周期を丸ごと待つ遅延を避け、deadline超過時のSIGTERM遅れも減らした。WSL全CPU/fixture suite 208 passed、compileall PASS。Drive/GPU実動作は未検証。
