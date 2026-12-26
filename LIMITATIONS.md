# IC-SWPL Qwen移植研究の限界

## 2026年12月26日の通常開発

固定モデルでは、回答の指示を補足しただけで厳格な正答数が0件から13件に増え、太字の数値回答を許容した正答数は18件から13件に減った。[同じ32問での診断](experiments/qwen/results/normal_t4_emulated_r15/FORMAT_PROBE.md)には、指示による推論内容の変化も含まれ得る。採点規則ごとの感度と書式への適合を分けて示す。重み制御の寄与は同じ指示文を用いた対照比較で調べる。実測値は[専用T4のBF16エミュレーション](experiments/qwen/results/normal_t4_emulated_r15/README.md)とローカルCPUのそれぞれに限定する。

## 以前の実験の制約

状態: 2026-12-11時点。前回のQwen3-4B L4 F1 smoke、短時間minimum profile、10-update学習、ローカルCPU synthetic runtime probeに加え、stage09でColab実機setupと339 offline testsを実行した。今回のstage09ではF1/kernel smoke・profile・学習・task scoreは未実施。dependency/runtime lock SHAはcommit `5ed91ff`のGit blobと一致した。一方、Colab CLI state fileが一時領域掃除で失われ、専用runtimeの現在状態を確認できていない。後続の古い日付付き項目は当時のsnapshotとして保持し、現在状態はこの冒頭を参照する。

- 2026-12-11 stage09: Notebook 01でColab L4/23.66GB/BF16対応を確認。39 packages compatible、339 tests passed。dependency/runtime lockはGit blobと一致。state file消失後の専用runtime状態はUNCERTAIN。評価・結論なし。
- 2026-12-11 prior-checkpoint audit: runのcode-tree SHAとtraining commitのGit blob treeは一致し、115 source artifactの内容を照合済み。初回Windows監査のfalse mismatchはpath separatorとCRLF newlineの非正規化が原因。修正と回帰testを追加し、現Windows checkoutの全116 tracked filesでGit blob hash一致を確認。ローカルCPU auditは保存されたCUDA RNGのGPU復元を行えず未完了。元runtime上の独立Notebook shutdown auditは別途必要。

## 現時点の証拠範囲

- 2026-12-11: Colab CLI上でQwen3-4B L4 F1 smoke PASS、minimum profile 32/32 updates成功、attempt03 10/10 controller updates完了。GPUでtask scoreを計算しておらず、H-F1〜H-F3はUNCERTAIN。10 updateは訓練動作確認に過ぎない。L4 profile speed/VRAM values are short-run and single hardware evidence.
- 学習時のCLI auditとwatcher restore auditはPASSで、checkpoint SHAは手元のsidecarと一致する。初回Windows handoff監査は`str(Path)`の区切り文字によりfalse code-tree mismatchとなったが、training commit `b96dadf`のGit blob SHAおよび115ファイルのLF checkout内容はrunの`code_tree_sha`と一致し、platform-independent hashをcommit `03bf123`で実装した。CPU fresh auditは保存されたCUDA RNG generatorをCPUで復元できず未完了。Colab Linux runtimeでのNotebook再監査・shutdown auditは未実施であり、run artifactは保全している。
- 2026-12-11のread-only Colab CLI usageは101.53 CU、2.73 CU/hour、active assignments 1を報告した。承認scopeに記録されたsession nameは現在のCLIローカル状態から見つからず、account listing上のL4 assignmentを当該実験または研究者の別runtimeのどちらとも識別できない。接続・変更・停止はしていない。ownerが識別できるまで、そのassignmentを操作しない。
- Windows CPU BF16 runtime probeは137-token synthetic prompt / 32-token greedy decodeで完了。1/4/8/16 threadの測定中央値は0.477/1.477/1.649/2.055 tokens/s、16 threadでrequest中央値15.574秒、process peak RSS約9.20 GB。model weight hashは実行前後で一致した。これはtask評価ではなく、16 threadの短時間・合成入力測定であり、controller overheadや長時間連続評価の速度・安定性を示さない。
- Stage05予算ledgerは7,200秒予約全額を計上、記録されたoverrunは0。実GPU compute billingの総CU消費と次の利用可能性はColab側usageに依存するため、観測時点残高101.75 CUとrate 2.73 CU/hour以上に一般化しない。

## Historical snapshots

以下の日付付き記録は各時点の事実であり、後続の2026-12-11実機検査、学習、CPU probeを未実施扱いするものではない。

- 2026-12-09 follow-up: latest Windows CPU-only FP32 memory preflight observed 25,556,209,664 bytes available RAM and 15,962,230,784 bytes per-process commit allowance. The FP32 raw-weight floor is 16,120,000,000 bytes; the new heuristic guard requires 17,732,000,000 bytes (10% additional headroom), so it refused before model/tokenizer/data load. This headroom is an engineering gate, not empirical peak measurement or proof that evaluation will fit when passed. Guard suite: 32 passed. Raw evidence: `experiments/qwen/results/local_qwen3_4b_cpu_fp32_preflight_2026-12-09.json`.
- Colab refusal interpretation correction: Google’s official Colab API documents `FAILED_PRECONDITION` examples including accelerator capacity, usage quota, and active-runtime limits. The prior CLI 503 does not identify a single cause. Current read-only CLI returned 111.73 CU and no active sessions, but does not disclose backend quota/future capacity. A `colab sessions` listing was inadvertently run on 2026-12-09; it returned no sessions and no session was connected to, changed, or stopped. Future unrelated-session inventory/status queries are prohibited.

- 2026-12-08/09 historical snapshot: pinned Qwen3-4Bの10ファイルをWindows外部cacheへ取得し、各SHA-256とconfig/tokenizer/shard headersを確認した。Windows CPU / Torch 2.6.0+cpu / Transformers 4.52.4でBF16 weightsのみをロードし、74.67秒で完了（4,022,468,096 parameters / 8,044,936,192 bytes）。forward・generation・scoring・trainingは未実施、process peak RSSも未取得。当時のFP32 commit allowanceはweight floorに約507MB不足した。最新のmemory snapshotと強化guardは上記2026-12-09 follow-upに記録。
- 2026-12-07: pinned Qwen3-4B snapshotの3 shard中、2 shardだけが存在し、2.55 GBの不完全blobが残る。Colab CLI 0.8.1/ADCで研究者承認済みの専用G4 requestを一度送ったがbackendはHTTP 503、固有session statusは`Session not found`。Colab runtime・GPU実験は開始されていない。原因はcapacityまたは初回Terms of Service acceptanceの可能性があり、まだ切り分けられていない。GPU性能・費用・model fitの観測値ではない。
- ColabのCUDA runtimeでQwenをloadした実機検査、F1 smoke、train-only profile、controller学習、Qwen生成評価はまだ実行していない。Colab L4で生成したdependency/runtime lock三点はGit管理されているが、初回の全環境`pip check`はbase package競合で失敗し、overlay-only修正後のColab再検査と現在runtimeとのprovenance一致は未確認。実験用Qwen checkpoint、Qwen実機計測の速度/VRAM値は存在しない。
- WSL CPU/人工fixtureのfull suiteは257件PASS（source相当commit `214eec5`、33.60秒、CUDA不可視）、最新のattention/profile targeted testsは20件PASS。これらはColab、Google Drive永続性、CUDA kernel、BF16 Qwen forward/backward、Qwen生成挙動の実証ではない。
- したがって、移植可能性、性能向上、重み間協調、確率性固有の寄与についてPASS/FAILの結論を出せない。Qwen3-4Bは0.6B pilotとは別の未実施開発系列であり、現時点の経験的判定はすべて未実施またはUNCERTAINである。

2026-12-06の後続ソフトウェア監査では、profile関数の入力準備時間に未初期化参照があり、実機profile開始時に必ず失敗するコード欠陥を発見して修正した。回帰テストを含む最新Windows CPU/fixture suiteは279 passed / 3 skipped（GitHub main `4c6747aa3a6a696fd6c4e1ec9f4897dd18089c0a`）。この修正によりGPU実行成功を推定しない。Qwen、CUDA、Colab profileは依然未実施で、profile候補選択、時間、ピークVRAMも未測定である。

## 適用範囲

- 研究計画の初期系列はQwen3-0.6Bだが、研究者の計算予算/速度/VRAM上限測定の追加目的に合わせ、Qwen3-4Bを別の未実施開発系列として追加している。以下の0.6B行列サイズ等は初期系列に限り、4B実測の代用ではない。
- 主系列は固定revision `Qwen/Qwen3-0.6B`、`model.layers.14.mlp.down_proj.weight`の1行列（1024×3072、3,145,728係数）だけを対象とする。結果が得られても、他層、他行列、他規模・系列のモデルへ一般化できない。
- 初期実装はprompt-only条件付け、8区間の有界分位点関数、潜在次元4のGaussian copulaを使う。これは研究構想全体ではなく、他の分布族・相関構造を代表しない。
- 計画したベンチマークは英語のGSM8KとARC-Challengeである。既存能力への入力依存制御を測る範囲であり、事前学習汚染を排除できず、新規機能の獲得や一般的な推論能力を示さない。公式testは独立確認計画が固定・承認されるまで未使用とする。
- greedy decoding、最大32 new tokens、長さフィルタ等の実験設定は公式ベンチマーク条件と異なる。公開leaderboard値との直接比較はしない。
- 初期minimum configは1 seed・10 optimizer updatesであり、実装経路の成立確認向けである。これだけで仮説や性能を判定しない。H-F4の機能容量検証は別の拡張研究である。

## 数値と対照群

- BF16 castと摂動上限処理は非線形写像であり、丸め前期待摂動を使う期待重み対照は、丸め後実効重みの期待値と一般に一致しない。選択128座標・有限分位点積分の診断は、3,145,728係数全体の誤差上限ではない。H-F3ではBF16の数値差だけから確率性固有の寄与を断定しない。FP32対照とその適用範囲も別途報告する。
- 独立化対照、期待重み対照、決定論的補正、LoRA、通常SFTは、それぞれ異なる介入または容量・学習経路を持つ。係数数だけでは完全に同条件ではない。通常SFTで得た能力はIC-SWPL効果として扱わない。
- train-only profileは16個のcompute/backend候補に対しwarmup 1回と計測2回を行う実装選択用の小規模profileであり、正式な性能ベンチマークではない。二反復は信頼区間にならず、Colabの将来のGPU・clock・負荷を保証しない。GPU実測がない現時点では最適設定を選定できない。
- 事前の統計校正は合成データ生成過程に対する診断であり、実Qwenの分散構造、欠損、GPU失敗、全ての効果異質性に対する被覆保証や検出力保証ではない。確認seed数、draw数、最小効果、CI判定規則は開発終了後、test閲覧前に実測予算と追加校正を踏まえて固定する必要がある。

## チェックポイントと計算環境

- 通常停止はrunのterminal status、CLIの`checkpoint_audit.json`、Notebook独立停止前監査のすべてがPASSした後に限る。SIGTERMは協調的停止の経路であり、SIGKILL、VM消失、Colab強制終了では保存処理を実行できない。
- checkpointのchecksum・atomic replace・fsyncは、Google Drive FUSEからremoteへ永続化されたことを証明しない。切断後のreadback、別runtimeでのrestore、CUDA RNG/device topologyを含むQwen実機復元は未検証である。
- trainerの更新境界stateはbest-effort continuation用で、exact mid-training resumeやbitwise/trajectory一致を保証しない。強制終了後の台帳復旧は、元runtime停止確認と別の明示承認が必要で、再開は新しい計算jobとして課金する。
- 保存済みColab lockは過去のL4 runtimeのPython 3.13.16 / PyTorch 2.14.1+cu130を記録する。現在割り当てられるruntimeのPython、CUDA、PyTorch, Transformers, driver, GPU/VRAM, diskとの一致、およびoverlay-only dependency check/preflightを再確認するまで、そのlockだけで現在の環境再現性を主張できない。現行のlocal-CUDA環境情報をColabの証拠として代用しない。
- ユーザーの別Colab sessionは今後も一覧・個別照会・接続・停止の対象にしない。2026-12-09には誤って`colab sessions`を読み取り照会し、0件との結果を得た。session-specific query、接続、変更、停止はしていない。この結果は当時の一覧snapshotに限り、IC-SWPL runtimeやGPU割当を示さない。別セッションのメール/作業内容は記録していない。

## 結論の更新

実機・開発・独立確認の後、この文書を実測された失敗、仮説ごとのPASS/FAIL/UNCERTAIN、条件依存性、計算資源と再現性の限界で更新する。結果が得られなかった項目は成功・失敗に読み替えず、未実施またはUNCERTAINとして残す。研究進捗と現在の実行状態は [`GOAL.md`](GOAL.md) と [`experiments/qwen/PROGRESS.md`](experiments/qwen/PROGRESS.md)、実験手順は [`experiments/qwen/RUNBOOK.md`](experiments/qwen/RUNBOOK.md) を参照。

## 2026-12-11 Qwen3-4B minimum evaluation limits

- The completed local evaluation used one seed, ten controller updates, and 32 examples/task. All arms scored zero on both tasks. This floor effect cannot resolve H-F1, H-F2, or H-F3 and must not be described as evidence of equality or no benefit. Current status for H-F1–H-F3 is UNCERTAIN; H-F4 was not tested.
- The evaluation ran on Windows CPU BF16 (AVX2, 16 Torch threads), not a GPU. Per-arm elapsed time ranged from 617 to 1,547 seconds; local CPU timing cannot estimate Colab GPU inference cost. BF16 may alter sampled and expected effective weights differently, so the expectation comparison does not isolate stochasticity by itself.
- An earlier preliminary independentization attempt has 108/128 rows and no valid summary. It is retained externally as a failed attempt and excluded from the full four-arm results. A fresh scope completed all four arms and passed its ledger audit.
- Deterministic-arm replication in paired analysis is only an indexing device; it adds no baseline observations. Inference remains limited by one seed and a small example sample.
- No official test data, multi-seed confirmation, normal 100-update development training, LoRA/SFT controls, broad layer sweep, or functional-capacity (H-F4) experiment has been run in this stage.
- A later metric audit invalidated these Stage14 minimum scores for efficacy: the ARC parser rejected correct label-prefixed outputs, and a 32-token GSM8K cap truncated 30/32 frozen requests and 60/64 requests in each sampled arm. Stored raw strings permit a diagnostic ARC re-score (23/32 unique frozen examples; 46/64 stochastic responses correct), but the complete evaluation must be rerun with corrected scoring and a larger output cap. New source provenance requires fresh F1/profile/training before that rerun.
