# Phase F 実行・停止手順（Stage15 minimum実機検査済み／本確認試験未実施）

## 2026-12-26 通常開発の実行条件と途中保存

### 中断後に独立した通常開発を新しく行う場合

`normal_repeat_01` は、元の台帳と学習状態を引き継がず、初期状態から5条件すべてを再測定するための系列。元の記録はそのまま保存する。実機測定前にこの名前の設定や結果を作らない。

1. Notebook 06 で新たにF1とプロファイルを測定し、転送と監査が済んだ結果を `results/normal_repeat_01/` に保存する。元の分割と基準モデルの照合にR15を使う。新規の設定は `configs/f3.optimized.repeat.json`、選択根拠は `configs/optimization_decision.repeat.json` に保存する。
2. 測定後のクリーンなコミットで `python -c "from tools.repeat_release import reviewed; reviewed()"` を実行する。Notebook 06 の学習用コピーでもプロファイル、設定、決定の3パスをこの系列にそろえる。R15のプロファイルを再利用しない。
3. 学習後に `tools.report_training` へ `--repeat` を渡す。全体のエクスポート、5件の学習、各条件のCLI・監視・Notebook監査と外部コピーの検査に成功した後、同じコミットで `tools.normal_panel --repeat` を使う。既存の32問と抽出回数を維持し、凍結基準も同じコミットで再測定する。以前の出力を新系列のスコアに混ぜない。

### ホスト側での定期回収

[R15 の中断](results/normal_t4_emulated_r15/seed_101/interruption/README.md)では、モデルの更新を51回観測したが、復元できる最新の学習状態は50回目だった。通常開発の5条件を学習する際は、専用セッションに対して、学習コマンドとは別のWSL端末で次の回収処理を起動する。実行場所は `experiments/qwen`。ホストがスリープしたりプロセスが終了したりすると、その間の回収は行えない。下記の例はCPU版PyTorch入りの環境で実行する。`--recent` は初期状態を取得できた場合のみ、定期ZIPより新しい世代の本体・チェックサム・ログの回収とCPU復元を試みる。これは追加の保全用で、定期ZIPや終了監査の代用には使わない。

```sh
python3 -m tools.collect_milestones --recent --scope "$TRAINING_SCOPE" --out "$HOST_RECEIPTS" \
  --config "$PRIVATE_SESSION_DIR/sessions.json" --cli "$HOME/.local/bin/colab"
```

`TRAINING_SCOPE` は実行時にGit外へ保存した承認記録。専用セッション名と同名のディレクトリにあるCLI設定を使う。対象はL4のネイティブBF16と、T4の明示的なBF16エミュレーション。4分ごとに監視ログを取得し、公開されたZIPとマニフェストを照合する。承認枠の終了時刻を超えて新しい取得を始めない。途中の取得に失敗したファイルは `pending-*` に残す。同じ承認記録と保存先で再起動できる。取得に失敗しただけではセッション終了と判定しない。

`collection.jsonl` には観測した更新数と回収済みの更新番号を分けて記録する。各条件について `events/` 内の受理済みログと `transfers/` を使い、別途 `tools.report_checkpoints` でCPU復元検査を行う。回収処理にはランタイムの割当、学習、停止、台帳変更の機能はない。停止前にはCLI、監視処理、Notebookの各検査と全体のエクスポート検証を完了する。

### GPU 別の時間上限

1 seed ごとに専用の承認台帳を作る。いずれも学習順は `swpl_corr`、`swpl_ind`、`swpl_static`、`det`、`lora` で、各 100 更新、勾配累積 16 とする。動作確認と通常プロファイルの枠は従来通り合計 14,400 秒、ジョブ予約 6,300 秒。下表の時間は協調停止用の上限であり、所要時間の実測値や Colab の稼働保証を意味しない。

| 対象 | 学習台帳の種別 | 1 条件 | 5 条件合計 | 準備・停止込み |
|---|---|---:|---:|---:|
| ネイティブ BF16 | `normal_f3_seed_101` 等 | 7,200 秒 | 36,000 秒 | 45,000 秒 |
| T4 の BF16 エミュレーション | `normal_f3_seed_t4_101` 等 | 9,900 秒 | 49,500 秒 | 58,500 秒 |

過去の [R6 の T4 実測](results/normal_t4_emulated_r6/profile_results.json) は採択条件の 1 更新が 78.596 秒と 78.610 秒だった。中央値を 100 倍した目安は約 7,860 秒で、以前の 7,200 秒では保存や初期化を除いても不足する。T4 枠はこの目安に約 26% の余裕を持たせた候補であり、各対照の所要時間は未確定。使用時は現行コードで再計測し、残存 CU と実測消費率、監査・退避時間を確認する。追加購入はしない。

2026-12-26 訂正。R6 の選択理由の文章とそれを引用した `b677cca` の `src/approval_budget.py` のコメントには、個々の測定時間の転記誤りがある。R6 の中央値は 78.603 秒、最大予約メモリは 9,653,190,656 / 15,637,086,208 バイト（61.73%）。再計算には元の `variants` と `selection_evidence` を使う。選択した計算設定と予算上限は変わらない。

T4 では Notebook 06 の実行用コピーで明示的に BF16 エミュレーションを選ぶ。再計測後に承認する最適化設定に限り `max_job_seconds=9900` とし、実測に基づく 4 つの計算設定以外の学習条件は固定する。以前の 7,200 秒の T4 設定と台帳は保存し、流用しない。新しい台帳・ジョブ名は学習前の環境照合と停止監査の双方で区別する。精度条件が異なる系列は一括して推定しない。

### 実行と転送

専用ランタイムを割り当てたら、Notebook 01 と 06 を同じ固定コミットで実行する。06 の重み取得セルは、3 個の重みファイル、索引、トークナイザ等を含む 10 ファイルを既存の Qwen3-4B 受領記録と照合する。ローカルのキャッシュ確認だけでは Colab の照合を満たさない。現行ソースで F1 と通常形状のプロファイルを完了し、測定と選択理由を保存してから学習用コミットを作る。学習開始時はプロファイルと同じディレクトリの `environment.json` を照合する。GPU、VRAM、計算能力、ドライバ、実行環境、精度、訓練コードが変わった場合は再測定する。過去の L4 や T4 の決定だけでは現行の学習を開始できない。

Notebook 06 の通常学習は更新ごとの世代保存に加え、監視時に初めて 1、25、50、75 更新に到達または通過した時点で、対象世代と一致する範囲のログ、設定、来歴、チェックサムを別の ZIP に保存する。実際の step は `milestone.json` に記録する。複数の境界を一度に通過した場合は直近の境界を使う。実行中の世代交代でコピーが失敗した場合はイベントを記録し、次に観測した世代で再試行する。残り 30 秒未満では新たな転送準備を始めない。

初回の更新前に step 0 が観測できた場合、初期生成器も `after-000` に退避する。これは入力による分布の変化を同じ学習試行の初期値と比較するための記録である。監視開始時にすでに更新済みなら、以降の重みで代用しない。

監視ログの `interim_copy_available` または `terminal_copy_available` を確認して、専用セッションから下記のように取得する。後者は条件ごとの訓練プロセスが終了し、CLI と監視プロセスの復元記録が一致した時点で作る。正常終了と失敗を `status` で区別する。変数には割当時の専用設定・名前、06 に表示されたキー、イベントのタグを使う。転送先は世代ごとに新規作成する。検証結果の `archive_sha256` と監視イベントの値も照合する。

```sh
set -eu
remote="/content/IC-SWPL/artifacts/milestones/$TRAIN_KEY/$TAG"
mkdir "$LOCAL/$TAG"
for suffix in zip manifest.json; do
  colab --auth=adc --config "$PRIVATE_CONFIG" download -s "$SESSION" "$remote/$TAG.$suffix" "$LOCAL/$TAG/$TAG.$suffix"
done
python -m src.artifact_transfer extract --archive "$LOCAL/$TAG/$TAG.zip" \
  --manifest "$LOCAL/$TAG/$TAG.manifest.json" --destination "$LOCAL/$TAG/restored"
```

途中コピーは生成器・optimizer・乱数・データ位置を含むが、取得した時点の `running` 状態を保持する。これだけで停止や再開は認めない。計画停止前には全ジョブの終端状態、CLI、監視プロセス、Notebook の独立した復元監査と、最終成果物のローカル検証を完了する。突然の喪失時は元ランタイムの停止を研究者が確認するまで元の記録や台帳を変更しない。継続時は別途承認された範囲で新規出力先を使用する。

### PC での途中保存・終端コピーの検査

取得した自分の学習 ZIP とマニフェストに対し、監視イベントから別途得た ZIP の SHA-256 と学習コミットを指定する。検査は GPU を使わず、ソースのランタイムや台帳を変更しない。

```sh
CUDA_VISIBLE_DEVICES='' python -m tools.verify_training_copy \
  --archive "$LOCAL/$TAG/$TAG.zip" --manifest "$LOCAL/$TAG/$TAG.manifest.json" \
  --watcher-sha256 "$ARCHIVE_SHA" --commit "$TRAIN_COMMIT" > "$LOCAL/$TAG/cpu_restore.json"
```

ファイル全体・世代別のハッシュ照合後に、CPU 上で生成器・AdamW・Python/NumPy/PyTorch CPU 乱数の状態を読み戻す。データ順序を seed から再構成して位置を照合し、ログの境界と連鎖ハッシュを検査する。完了したコピーでは推論用 safetensors の全テンソルも照合する。CUDA 乱数は単一 GPU 用のバイト列の存在・型・形状のみを確認する。実機での乱数復元は元の GPU 監査に委ねる。出力の `shutdown_authorized` は常に `false` である。

## 2026-12-12 時点の記録

Stage17 R1はsetupのみ完了し、その後の正確なsession名statusが`not found`となった。R2は割当要求の成功終了と専用status/URL `not found`が食い違い、割当成立を確認できなかった。R3の専用名は `ic-swpl-qwen3-4b-normal-train-seed101-l4-20261211T160157Z-r3`。7回目の割当要求はCLI成功と監視helperの検証を記録したが、後続の専用status/URLは`not found`で、監視ログには応答本文も永続session stateも残っていない。usageの観測値83.41 CU、2.73 CU/時、active assignment 1では所有者を特定できない。R3でNotebook01、モデル/データ取得、CUDA kernel smoke、学習、評価は未実施。Colab CLI 0.8.1の`status -s NAME`も内部で全assignmentを同期することをソース確認したため、以後`status`/`sessions`を呼ばず、ユーザーの別sessionを一覧・参照・操作しない。R3所有が研究者UIで確認されるまで新規割当・接続・停止をしない。詳細は[`PROGRESS.md`](PROGRESS.md)。

Stage15ではQwen3-4B専用L4 F1、minimum profile、seed101の10-update相関IC-SWPL学習、CLI/watcher checkpoint auditと独立Notebook restore audit、checksum artifact転送を完了した。ローカルCPU BF16 dev評価4条件とpaired解析も完了。全条件のmacro accuracyは0.359375でcontrastは0、CI [0,0]だが、1 seed・64件のminimum開発試験であり、効能・同等性の証拠ではない。詳細は[`RESULTS.md`](RESULTS.md)および[`LIMITATIONS.md`](LIMITATIONS.md)。

Stage16の割当監視は13:04:54 UTCに終了した。新しい専用L4 sessionへの7回の要求はすべて`Allocation refused (precondition failed)`となり、runtimeは作成されていない。usageは88.06 CU、0.00 CU/時、active assignments 0だったが、GPU空きの読み取り確認にはならない。monitor/approvalはGit外に保存。次は改訂・検証済みコードで新scopeを作ってから最大30分監視する。他sessionは一覧・参照・操作しない。

Stage16-r2は13:24:30 UTCに専用L4を割当し、Notebook 01でL4 23.66 GB/BF16、環境lock、344 tests PASSを確認した。通常F3のCUDA preflightで、preflightコマンドはexit 0かつ`pass_compatible_cubin`を出力したが、setup_envのuv stdoutログをNotebookがJSONとして丸ごと解析しようとしてscopeを停止した。F1/data/profile/trainは未実行。失敗Notebook artifactは`D:\IC-SWPL-runtime\monitor\stage16-normal-profile-r2_output.ipynb`、preflight artifactは専用runtime内に保存。ランタイムを保持し、Notebook 06のログJSON parserと実行venv environment provenance記録を修正中。既存scopeは失敗試行として再利用せず、新commit・新scopeで復帰する。

Stage16-r3は13:32:54 UTCからの新scopeで、同一専用runtimeを継続利用した。Notebook 01はcommit `fc546184a291b4fc7d18533795f58b356015f9be`へ同期し、L4/BF16実環境を固定venvから記録。preflightとQwen F1はPASS。正常F3 profileは全候補完了、watcher exit 0、1,931.7秒。選択decision/configをローカルで再検証・保存し、profile JSON、F1 summary、run status、watcher JSONをGit外へdownload後Gitへ記録した。Colab CLI実行streamは途中で接続を失い、最後に対象専用session status/downloadが`Session not found`。usageは86.14 CU、0.00 CU/時、active assignments 0。approval ledger、完全watch log、全F1/data/environment/archive未回収のため、最終ledger監査・独立Notebook shutdown auditは未達であり、これらをPASS扱いしない。元runtime停止の研究者確認後にだけ、新しい承認scopeでbest-effortに再開する（exact resumeではない）。通常学習は未開始。

## 2026-12-10 Colab CLI実行・ローカル成果物回収

この手順はGPU Controlを使わず、ユーザー専用sessionに限りGoogle Colab CLIを使う。`01_setup.ipynb`と通常F3 `06_normal_development.ipynb`はGoogle Drive権限を要求せず、データ、承認ledger、各update checkpoint、学習ログ、監査、handoffをruntime-local `/content/IC-SWPL/artifacts/runs/`へ保存する。Notebookは`colab exec`でremote kernelへ送り、CLIが作る`*_output.ipynb`は`D:\IC-SWPL-runtime\monitor`などGit外に保存する。06は学習前にruntime-local実checkpoint serializerを使ったatomic save・SHA/size readback・restore probeを通し、失敗時は学習を始めない。計画停止前にNotebook CLI/watcher/independent auditを通し、Notebook 07でartifact treeをatomic bundle化する。bundle/manifestをColab CLIでlocal D:へdownloadし、`src.artifact_transfer`でarchive全体・全memberを照合して新規directoryへextractする。転送検証に失敗したらruntimeを停止しない。予期しないruntime loss前にlocalへ転送されていない最新checkpointの保全は保証しない。

CLI 0.8.1のcold runtimeではkernel WebSocket handshakeが10秒を超え、`colab exec`が開始時に固まる既知問題がある。WSLから実行する全CLI commandの前に`REQUEST_TIMEOUT=60`をexportする。これはkernel接続のtimeoutであり、Colab計算時間やCUの上限ではない。CLIの`--timeout 0`は無出力待ちを無制限にするだけで、学習・課金のhard limitではない。[CLI公式README](https://github.com/googlecolab/google-colab-cli)と[issue #285](https://github.com/googlecolab/google-colab-cli/issues/285)を参照。

### 新しい承認scopeでの割当監視ゲート

scope時計は最初のColab割当要求より前に開始し、監視時間も14,400秒の総上限へ算入する。既定の最小開発scopeではF1/profile/10-update学習に7,200秒、停止監査に900秒、割当後setupに最低4,200秒を予約し、割当要求を含む監視窓は最大1,800秒とする。合計14,100秒で、300秒は余裕となる。各割当要求timeoutはこの監視窓内に収める。新scopeのtimestampを過去の承認から引き継がない。

**Colab CLI 0.8.1にGPU空きを返す読み取り専用コマンドはありません:** `colab usage`はCU残高/使用率、`colab new`はruntime割当です。active assignments 0やCU残高からGPU availabilityを推定できません。`colab status -s NAME`も内部で全assignmentを取得・同期するため、他sessionを見ずに済む指定statusではありません。`sessions`も使わないこと。専用runtime作成後は、保持された当該runtimeのローカルstateを使う`colab ls -s NAME /content`で対象runtimeだけを検査します。4分おきの`colab new`はread-only pollingではなく成功時に課金される割当要求です。割当試行・監視時間・実験・監査を同じ承認scopeへ算入します。詳細は[CLI README](https://github.com/googlecolab/google-colab-cli/blob/main/README.md)と[session management docs](https://github.com/googlecolab/google-colab-cli/blob/main/docs/01_session_management.md)。

`tools/colab_cli_watch.py`は、Git外のscope JSONで承認、固有参照、session名、GPU、開始時刻、総時間、job/setup/audit予約を検証し、同一scopeのログ再利用を拒否する。freshな`--config`指定を必須とし、既存state fileの流用を拒否する。CLIが`Session READY.`を返した後、state file内に対象session一件だけがあり、session name/token/URL/endpointが揃っていることを表示・記録せず検査する。不一致・欠損なら割当結果を未解決として停止し、Notebookを実行しない。CLIが非zeroを返した場合も、対象session stateが既に保存されていれば再割当せず未解決で停止する。ログに残すのは安全なエラー分類だけで、raw CLI出力・session credentialsは保存しない。`status`/`sessions`は呼ばない。後続CLI操作でも同じconfigを使用し、成功後は`colab ls -s NAME /content`でその専用runtimeだけにread-only接続できることを確認する。失敗時はruntimeを保持して調査する。実GPUはNotebook 01で検査する。HTTP 502/503/504等の明示拒否のみscope内でbounded retryし、timeoutや曖昧応答では停止して重複割当を避ける。

実行例（JSONはscopeごとに新規作成し、秘密情報を入れず、GPU操作前に研究者承認を記録する）：

~~~json
{
  "schema": 1,
  "approved": false,
  "approval_reference": "",
  "scope_started_unix_seconds": null,
  "approved_total_runtime_seconds": 14400,
  "reserved_gpu_job_seconds": 7200,
  "shutdown_audit_reserve_seconds": 900,
  "minimum_post_allocation_setup_seconds": 4200,
  "max_monitor_seconds": 1800,
  "poll_interval_seconds": 240,
  "request_timeout_seconds": 180,
  "gpu": "L4",
  "session_name": "ic-swpl-qwen3-4b-l4-<fresh-scope>"
}
~~~

実行時はNotebookのapproval reference/開始timestamp/total秒数とJSONを一致させ、`approved: true`と新しいtimestampは研究者が承認したscopeに限って設定する。placeholderのままのJSONはvalidatorに拒否される。

~~~bash
python tools/colab_cli_watch.py \
  --approval /mnt/d/IC-SWPL-runtime/approvals/<new-scope>.json \
  --cli /home/user/.local/bin/colab \
  --config /mnt/c/Users/user/AppData/Local/IC-SWPL/colab-cli-state/<new-scope>/sessions.json \
  --log /mnt/d/IC-SWPL-runtime/monitor/<new-scope>.jsonl
~~~

Before starting the watcher, create the scope-specific parent directory outside Git (for example `mkdir -p /mnt/c/Users/user/AppData/Local/IC-SWPL/colab-cli-state/<new-scope>`). The current Windows ACL on `C:\Users\user\AppData\Local` grants access to this user, SYSTEM and Administrators; verify the ACL with `icacls` before storing session state. Do not store CLI state under `D:\IC-SWPL-runtime`, whose inherited ACL currently grants Authenticated Users modify access. Pass the same explicit `--config` to allocation, `ls`, `exec`, transfer, and stop commands. Do not use `status` or `sessions`; `status -s` synchronizes the global assignment list. Never reuse a config containing another session's credentials. A transient `HOME` may be used only for CLI logs/settings; it must not contain the sole copy of the session state.

exit code 0は指定した割当要求が`Session READY.`を返した状態（実GPU実機情報は未確認）、2は非一時的拒否またはCLI不在、3/4は応答不確定、5は監視窓終了、6は総scopeの残時間不足を示す。timeout/曖昧応答は同じscopeで再要求しない。同一monitor logを使ったwatcher再実行も拒否する。この監視helperはVM停止やjob監視をしない。

WSL terminalで専用sessionに対し、repoのNotebookをGit外の作業copyへ置いてから実行する。作業環境とcredentialsはGit管理外に置く。

~~~bash
export HOME=/dev/shm/ic-swpl-colab-home
export GOOGLE_APPLICATION_CREDENTIALS=/home/user/.config/gcloud/application_default_credentials.json
export REQUEST_TIMEOUT=60
COLAB=/home/user/.local/bin/colab
SESSION=ic-swpl-qwen3-4b-l4-run-20261210T220133Z
CONFIG=/mnt/c/Users/user/AppData/Local/IC-SWPL/colab-cli-state/<scope>/sessions.json
# HOME is transient only for CLI logs; CONFIG is the persistent session-state file.
# After allocation, verify only this target before sending a notebook:
$COLAB --config "$CONFIG" --auth=adc ls -s "$SESSION" /content
$COLAB --config "$CONFIG" --auth=adc exec -s "$SESSION" --timeout 0 -f /mnt/d/IC-SWPL-runtime/monitor/01_setup.ipynb
# F1/profile用Notebook copyとshutdown auditも同じSESSIONへcolab execする。
# 各output notebookはinput notebookの隣に保存される。input/outputともGit外に置く。
~~~

Notebookのcellが表示するarchive pathを使い、実験前のlockや最終run bundleを個別fileとして回収する。

~~~bash
$COLAB --auth=adc ls -s "$SESSION" /content/IC-SWPL/artifacts/exports
TAG=ic-swpl-qwen3-4b-minimum-<commit-short-sha>
LOCAL=/mnt/d/IC-SWPL-runtime/results/$TAG
mkdir -p "$LOCAL"
$COLAB --auth=adc download -s "$SESSION" \
  /content/IC-SWPL/artifacts/exports/$TAG/$TAG.zip "$LOCAL/$TAG.zip"
$COLAB --auth=adc download -s "$SESSION" \
  /content/IC-SWPL/artifacts/exports/$TAG/$TAG.manifest.json "$LOCAL/$TAG.manifest.json"
cd /mnt/d/IC-SWPL/experiments/qwen
python -m src.artifact_transfer verify --archive "$LOCAL/$TAG.zip" --manifest "$LOCAL/$TAG.manifest.json"
python -m src.artifact_transfer extract --archive "$LOCAL/$TAG.zip" \
  --manifest "$LOCAL/$TAG.manifest.json" --destination "$LOCAL/extracted"
~~~

最終停止はCLI training audit、Notebookの独立shutdown audit、local archive/manifest/member検証、approval ledger時間照合、成果物のlocal availabilityをすべて確認してから、当該sessionだけを`colab stop -s "$SESSION"`で明示停止する。どれか一つでも失敗したらruntimeを保持する。F1/profile後に学習前レビューが必要な場合は、その時点で同じexport notebookでartifact bundleを作りlocalへ保存し、profile判断をcommit後にremote checkoutを同期してから本学習へ進む。

**2026-12-10 CLI実測:** 専用L4上で`colab ls /content`が成功し、39-byte binaryを`colab exec`で作成後に`colab download`し、remote/local SHA-256一致を確認。さらに2-file/93-byte synthetic ZIP+manifestを`colab upload`→`colab download`し、ローカル`verify`と安全な`extract`がPASS。manifestに記録した元archive basenameと異なる名前で保存すると意図どおりidentity検査が拒否する。Markdown `README.md`はCLIがNotebook形式に変換するためSHA試験には適さない。Qwen、実dataset、実checkpoint、GPU trainingへのCLI転送・runtime実行は未実施。

## 最小試験と通常開発の段階分け（2026-12-07）

Notebook 03の最初の実行段階は`minimum_development` ledgerで、順にF1 smoke、minimum profile、minimum 10-update trainingのみを許可する。deadline予約は2,700 + 1,800 + 2,700 = 7,200秒。通常F3 profileはminimum runとローカルdev評価の成果をレビューした後に計画し、別の明示承認・専用runtime/scopeを使う。これは旧6時間L4 scopeの再利用ではない。

最小profileの手動決定では、選択結果に含まれる4項目（`chunk`, `recompute`, `optimizer_backend`, `attention_backend`）すべてを最適化configへ反映する。baseline値を一部残すとtrain CLIのprofile decision照合で拒否される。

通常F3用の独立Notebookは[`../../notebooks/06_normal_development.ipynb`](../../notebooks/06_normal_development.ipynb)。profileとseed別学習scopeを分け、既定OFF、CUDA preflight、`src.matrix`/`src.checkpoint_watch`、停止前監査を備える。静的検査のみでColabでは未実行。通常devローカル評価scopeは実装済みだが未実行、SFT scopeは未完成で、通常F3全体を実行可能とは扱わない。候補順序と予算算術は[`NORMAL_DEVELOPMENT_PLAN.md`](NORMAL_DEVELOPMENT_PLAN.md)。

通常学習済みcheckpointをローカル採点する手順は[`LOCAL_EVAL_RUNBOOK.md`](LOCAL_EVAL_RUNBOOK.md)。CPU FP32のrun timeとメモリを測る前に評価期限を決め打ちしない。

## 現行実行ゲート（2026-12-09更新）

### Colab allocation failureの取り扱い（2026-12-09追記）

最新のread-only CLI観測は111.73 CU、0.00 CU/時、active assignments 0、sessionなし。CU残高はGPU作成可否を保証しない。Google公式APIは`FAILED_PRECONDITION`の例としてGPU capacity不足、利用quota消費、active runtime数超過を挙げるため、過去のHTTP 503 / `Allocation refused (precondition failed)`の原因は未特定として扱う。規約未承認と断定しない。

GPU作成要求は無料のavailability probeではなく、成功すればCU利用が始まり得る資源要求のため、新しい承認scopeより前に実行しない。次回はユーザーの新しい明示scope内で一意のsession名を使った要求を最大1回だけ行う。拒否が明示されたら記録してscope内の後続処理を停止する。timeoutなど結果が曖昧なら重複要求せず、そのsession名に対する個別statusだけを照会する。別sessionの一覧/個別照会、無承認GPU fallback、連続retryはしない。実行可否の事前確認には、ユーザーがColab Settings/Subscriptionで同じGoogle account、tier、CU、初回規約案内を確認する。GPU optionの表示は割当可能性を保証しない。公式APIの失敗原因分類と運用判断は[`PRETRAIN_OPTIMIZATION.md`](PRETRAIN_OPTIMIZATION.md#2026-12-09-colab割当拒否の解釈と再開手順)を参照。

**CLI 0.8.1の一回要求設定:** `colab new`は`Client.assign()`内部でHTTP 502/503/504とread timeoutを既定最大3回再試行する。手順上の「一度だけ」を実効化するため、新scope承認・ledger永続化・専用session名確定後の要求直前に、WSL terminalで`export COLAB_CLI_ASSIGN_RETRIES=0`を設定する。そのterminalから対象CLIを一回だけ起動する。コマンド例（承認なしでは実行禁止）:

~~~bash
CLI_HOME=/dev/shm/ic-swpl-colab-cli
mkdir -p "$CLI_HOME"
export HOME="$CLI_HOME"
export GOOGLE_APPLICATION_CREDENTIALS=/home/user/.config/gcloud/application_default_credentials.json
export COLAB_CLI_ASSIGN_RETRIES=0
DEDICATED_SESSION="ic-swpl-qwen4b-$(date -u +%Y%m%dT%H%M%SZ)"
colab --auth=adc new --session "$DEDICATED_SESSION" --gpu G4
~~~

この環境変数はColabの請求上限ではなく、CLI側のassignment retryだけを無効化する。CLI 0.8.1の応答本文はprivate `~/.config/colab-cli/colab.log`へ記録されるため、`HOME`が揮発領域なら要求直後にそのログをGit外の保護された保存先へ移し、内容をsanitizationしてから拒否分類へ使う。生ログやaccount情報をGitへ置かない。HTTP 503はCLI上で規約受諾または一時容量という一般案内になる。曖昧なtimeoutでは同じsession名を再要求せず、そのIDだけを照会する。

### 2026-12-09 ローカルRTX 4060確認

研究者がローカルGPU経路を選択した。既存WSL CUDA環境の小規模kernel smokeは通過したが、実験時点のRTX 4060は8,188 MiB中2,192 MiB空きで、コード上の保守的Qwen3-4B BF16重み下限8,060,000,000 bytes（約7,687 MiB）を満たさない。仮にGPUの他用途をすべて空けても、重み床を差し引くと約501 MiBしか残らず、forward/backward用activationや一時tensorの余地がない。よってこの8GBカードは現行4B BF16学習経路の候補から除外し、他プロセスを止めたりQwenをロードしたりしない。小型kernel smokeはQwen実機受入れPASSではない。次の候補は24GB以上の専用GPUを優先するが、容量のみで実行可能と断定せず、利用前に正確なVRAM・dtype・free memoryを測定しF1で確認する。追加課金GPUは新たな明示予算scopeの承認後にのみ手配する。

同日までに固定HF revisionの10ファイル（8,060,896,856 bytes）をWindows側の外部`D:\IC-SWPL-runtime\hf-cache`へ取得し、全ファイルのSHA-256照合とオフラインconfig/tokenizer/Safetensors-header検査を終えた。これはQwenモデルをRAM/VRAMへロードした証拠ではない。WSL cache側については同一ファイルの可視性・readabilityを改めて確認するまで、利用可能と仮定しない。過去にWSL cacheでshard欠落を観測した記録はその時点の履歴として保持する。

現在は準備段階で、GPU/Colab実験を起動しない。2026-12-06のQwen3-4B用21,600秒scopeは専用L4 allocationが`Allocation refused (precondition failed)`となり、runtimeは作成されず、scope/開始時刻/ledgerは失効・再利用禁止。既存の別学習sessionにはアクセスしない。2026-12-07のC:/D:空き容量・WSL read-only・EROFSの観測は当時の診断結果であり、最新状態として流用しない。Qwenの実験モデルload/F1/profile/trainは未実施。WSL/VHDXの停止・移動・圧縮や別GPUの要求は行っていない。

Colab CLI認証は有効。通常のWSL HOMEはread-onlyのため、CLIは`~/.config/colab-cli/colab.log`の作成で失敗する。D:上HOMEでは`version`と`whoami`は通るが、CLI state storeのSQLite lockで`new --help`がEIOになった。`/dev/shm`上の一時HOMEなら`new --help`が通り、後続の一度のG4作成要求はColab backendまで到達した。ADC credentialは元の`/home/user/.config/gcloud/application_default_credentials.json`から読み取る。2026-12-07のG4要求はHTTP 503で拒否され、要求した固有sessionの個別statusは`Session not found`。新runtimeは作成されていない。scope記録はGit外の`D:\IC-SWPL-runtime\approvals\profile-20261206T202416Z.json`に保持し、再利用しない。Colabの他session一覧・個別statusは照会していない。G4再試行やGPU fallbackは、Colab側の利用可能性変化が確認でき、研究者が新scopeを承認するまで行わない。以下の日付付きscope設定は履歴または計画であり、現在有効な承認ではない。

再開時のGPU候補はL4だけに固定しない。固定CLI 0.8.1のread-only helpはT4/L4/G4/H100/A100を受け付けると示す。今回の4B向けにはG4が有力候補で、Google CloudのG4 full-GPU shapeはRTX PRO 6000 Blackwell 96 GB、fractional shapesは12/24/48 GBを提供する。Colab上で実際にどのshapeが割り当たるか、利用権・費用は未確認である。Colab UIのG4選択表示は実行可能性の証拠ではない。新scope承認時に候補GPU・CU/費用上限を明記し、専用runtime作成後に`nvidia-smi`とTorchで実機名・VRAM・dtype supportを検査してからF1へ進む。拒否済みscopeを使ったG4要求、利用可否調査目的のsession一覧照会、無承認GPU fallbackは行わない。仕様根拠は[PRETRAIN_OPTIMIZATION.md](PRETRAIN_OPTIMIZATION.md#gpu候補の実装適格性)。

CLIのGPU候補表示はQwen3-4B実験の適格性を保証しない。T4はCUDA compute capability 7.5でBF16非対応、現行BF16 F1はロード時に拒否される。FP32条件も重みだけで概算16.08 GBを要し、公称16 GB VRAMを超えるため、現行4B実験にT4をfallback指定しない。根拠と例外条件は[PRETRAIN_OPTIMIZATION.md](PRETRAIN_OPTIMIZATION.md#gpu候補の実装適格性)を参照。T4で別精度（例: FP16）を実験する場合は、そのdtypeの実装、独立config、数値検証、予算承認を先に整える。

03_development setupはF1開始前に選択した4B configとGPU名・compute capability・BF16対応・総/free VRAMを記録し、smokeの実行arm `swpl_corr` dtypeの推定重み下限をfree VRAMが下回れば停止する。各runのenvironment artifactにもcompute capabilityを記録し、F1/profileおよびtiming evidenceのhardware identityと照合する。G4 runtimeなら実機名・VRAM・CC 12.0かを記録で確認し、CLIの要求名だけでBlackwell実機と見なさない。通過しても実行可能性は証明しないため、F1の実load/forwardとprofileを完了するまで学習に進まない。

**計算はGoogle Colab上で行います。** ローカル側のColab CLIは専用runtimeの作成、Drive mount、Notebook転送・実行を制御します。`colab exec -f notebooks/03_development.ipynb`はNotebookをColabのリモートkernelへ送り、ローカルPCでQwen学習を実行するコマンドではありません。GPU Controlは使いません。学習後artifactを使うtask評価はローカルで実行します。

ColabのGPU割当が得られない場合に備えたLinux GPU VMの準備手順は[`CLOUD_GPU_RUNBOOK.md`](CLOUD_GPU_RUNBOOK.md)。ColabのCU残高はGPU確保を保証せず、第三者VM経路もまだ未検証。既存NotebookはColab Drive/session前提のため別providerでそのまま実行しない。インスタンス作成とGPU処理は別途明示承認が必要。

## 履歴: 2026-12-06 Qwen3-4B大きめモデル開発scope

【履歴・予算の再監査】研究者はWSL ADC経由でColab CLIへ認証し（当時`colab --auth=adc whoami` exit 0、identity一致を画面確認）、専用runtime上の約6時間開発scopeを承認したが、専用L4割当は拒否されruntime未作成、scopeは失効した。Notebook 03に残る21,600秒のColab runtime枠は、GPU job deadline合計9,000秒（F1 2,700秒、minimum/F3 profile各1,800秒、minimum training 2,700秒）、setup/download/overrun allowance 11,700秒、停止監査900秒の候補内訳だった。これは現在の承認でも実測budgetでもなく、11,700秒の取得・setup所要を裏付ける実測はない。

minimum開発のplannerはローカル評価4 processに各2,700秒、計10,800秒を別途予約する。GPU jobとlocal評価をすべて逐次実行する場合のjob予約合計は9,000+10,800=19,800秒（5.5時間）で、旧記録の18,900秒は加算誤りだった。ローカル評価はhandoff後にColab runtimeを止めて研究者PCで実行する設計なので、これをColab runtimeまたはColab CU予算に足してはならない。ローカル評価には別の承認と実測速度・資源記録が必要。総作業を一つの6時間経過枠に収める解釈なら、job予約19,800秒と停止監査900秒の後に残るのは900秒だけで、setup/download/overrunを含むend-to-end fitは根拠不足である。予約は所要時間・課金hard capを示さず、モデル/data取得はjob watcher deadlineの対象でもない。次のscopeを設計する前に取得・setup・各arm評価を計測し、Colab runtime/CUとlocal wall-clock/resourceを分けて上限を審査する。別sessionの列挙・照会・接続・停止は禁止。

対象はQwen3-4B、HF revision `1cfa9a7208912126459214e8b04321603b3df60c`（約4.02B parameters、Apache-2.0）。公式configのhidden size 2560、intermediate size 9728、36 layersに合わせてlayer 14 `mlp.down_proj.weight`を実際に変動させる。model/tokenizerとも同一revisionを固定する。既存0.6B configsとpilotは変更しない。失敗した過去の6時間計画はF1実機受入れ、両profile、minimum 10-update開発経路までを想定し、通常長学習・Qwen開発split評価・独立確認を含めていなかった。生成採点と統計評価はchecksum handoff後にWSL local-CUDAで行う。GPU requestはWSL CLIから専用L4を一度だけ行い、allocation refusal後に別GPU/sessionを試さない。2026-12-06 06:34:18 UTCの要求は`Allocation refused (precondition failed)`、その要求名のstatusは`Session not found`だった。runtimeは作成されていない。このscopeのstart time/referenceは再利用せず、次回はavailability変化後に新しい明示承認を得る。

認証確認にはWSLの`colab --auth=adc whoami`を使う。2026-12-06にexit 0と承認済みidentityを研究者が確認した。gcloud ADCのquota project警告はログイン失敗ではないが、quota/API-enable errorが出た場合のproject指定は別途研究者判断とする。認証コードはチャットやGitに保存しない。旧14,400秒scope・ledger・開始時刻は再利用しない。

2026-12-05。IC-SWPLを事後学習済みの単一Qwen3-0.6Bへ移植するための初期実装。パイロット結果は既存のまま。F-A主系列では通常SFTなしで基準を凍結し、IC-SWPL・決定論的補正・LoRAを学習する。F-Bの通常SFTは任意の独立系列。本書のコマンドを実行するには別途研究者の承認が必要。今回の準備では公開済みモデルの重み、実験用データセット、学習、推論、GPUジョブを取得・実行しない。

## 1. 環境（実行開始時）

Windows CPU evaluation is available as a local sensitivity-analysis environment, separate from Colab training and the Linux CPU reference. Use `setup_env_windows.ps1` with an external NTFS runtime root; it verifies `requirements-cpu-windows.lock` and runs `src.preflight --backend cpu-windows`. This setup does not download model/data or execute evaluation. Once a separate local evaluation scope is approved and ledgered, invoke its exact reviewed matrix options using `python -m src.matrix_runner --execute -- <matrix options>`; the runner executes JSON argv commands sequentially without shell quoting. The runner has fixture coverage only, and no Qwen workload has been executed on Windows.

リポジトリをcloneし、commitを記録する。Linux x86_64 / Python 3.11 / CUDA 12.4互換ドライバ / BF16対応GPUは従来の候補環境。ColabではランタイムPython・PyTorch CUDA buildが変わり得るため、実際の環境を先に記録し、その環境でlockを解決する。候補pinが互換でない場合は、ColabのPythonに合うPyTorch/Transformers組合せを検討して別lock・別commitとして固定し、Qwen統合を再検査する。24 GiBは候補であって保証値ではない。ディスク空き容量も確認する（フルSFTモデル保存は別予算）。下記は将来の明示的な実行手順。

2026-12-05時点の公式runtime FAQにはpast version 2026.10（Ubuntu 24.04.5、Python 3.13.18、PyTorch 2.11.0）が掲載されている一方、Colab release notesでは2026年9月にPython 3.12 runtimeへの更新が案内されている。CLIの公開 `colab new` optionsにはpast runtime version選択がないため、CLIが割り当てた実際のruntimeを記録し、そのruntime内でlockを生成する。GPU backend freezeの参照値は `torch==2.11.0+cu130` だが、対象runtimeで実測するまでは使えると仮定しない。Colab用 `requirements.lock` は `requirements-colab.in` overlayをhash固定し、venvはsystem-site-packagesからColab runtimeのCUDA PyTorchを継承する。`requirements.lock.python.txt` はABI minor、`requirements.lock.runtime.txt` はlock作成時のPython/OS/Torch/CUDA buildを記録する。installとpreflightはPython minorおよびTorch/CUDA buildを照合する。Colab実機で依存install・pip check・preflightが通るまでは互換性未確認とする。CUDA非対応の別環境向け候補は `requirements.in`。CPU referenceは別lock。

公式参照: [Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html)、[Colab CLI README](https://github.com/googlecolab/google-colab-cli)。

Colabでは `RUNS=/content/IC-SWPL/artifacts/runs` をruntime-local run rootとして使う。Notebookはdataset、plan、optimizer checkpoint、evaluation shard、analysis outputをこのrootへ書き出す。checkpointはfile内容とchecksumをfsyncし、同じruntime filesystem上でatomic replaceする。runtimeが存続する間は更新境界ごとのcheckpointが利用できるが、Colab VMの予期しない消失後は未転送世代を復旧できない。計画停止前にNotebook 07でartifact bundleを作り、CLI download後に全体checksumとmemberを照合してからローカル永続領域へ展開する。中断時はruntimeを止める前にこの転送を完了し、元runのterminal/checkpoint/restore auditもPASSさせる。

### 学習runtimeを止める前の必須確認

通常学習は最初のoptimizer update前にstep-0状態を保存し、その後はupdateごとに世代別training-state checkpointとmetrics log prefixを保存する。`src.matrix`が出力する学習コマンドは`src.checkpoint_watch`で包まれ、run初期化後は公開済みcheckpoint世代・step・checksum sidecar・サイズを記録する。学習CLI自身も終了時（正常終了・学習失敗・協調SIGTERMを含む）に`src.run.audit_training_checkpoint`を呼び、各runへ`checkpoint_audit.json`を原子的に保存する。監視ラッパーは協調job deadlineでSIGTERMを一度送り、CLI終了後にCLI監査と独立の完全復元監査を照合する。両監査が同じterminal state、step、checkpoint hash、metrics prefixを確認しない限りstop-safeを報告しない。さらにruntimeを止める前に`03_development.ipynb`の「Verify training checkpoints before stopping the runtime」セルを実行し、全runと承認ledgerを別途再監査する。通常runではNotebookセルが`checkpoint_audit.json`と`checkpoint_watch.json`のPASS、および両保存監査と新しいNotebook監査の全主要provenance field一致を要求する。強制切断された元runだけは、runtime停止を明示確認した後に作成された`recovery_audit.json`のPASSと同じfield一致を要求する。再開先runは通常runと同じCLI/watcher監査が必須。最終監査は`status.json`の終端状態、`training_state.pt.latest`が指す最新世代（またはfallback scanで選ばれる世代）のpayload checksum、controller/optimizer/RNG/provenance、`train_metrics.jsonl`のcheckpoint記録offset/hashを検査する。runが`complete`なら加えて推論artifactのmanifest/checksumを検査する。SIGTERMを受けると学習CLIは`KeyboardInterrupt`として扱い、現在の処理を抜けた後にrunを`failed`記録して監査するため、既存の直近optimizer-update checkpointを確認・再開できる。いずれかの検証が失敗した場合はruntimeを止めず、保存先とログを保持して原因を調べる。この監視器が終了させるのは学習子プロセスだけで、Colab VM/sessionを自動停止しない。Notebookの全run・ledger監査セルが例外なく完了し、成果物を確認した後、研究者が専用sessionだけをCLIで明示停止する。監査失敗時は停止コマンドを実行しない。900秒は監査・停止のために確保した協調上の余裕であり、Google provider hard-stopではない。総14,400秒に達する前に専用sessionを停止し、経過時間をapproval ledgerと照合する。監視記録は`<run>.checkpoint-watch.jsonl`、学習stdout/stderrは`<run>.training.log`、一致した停止前監査はrun内の`checkpoint_watch.json`へ残る。SIGKILL、VM消失、Colab強制終了/時間切れはハンドラを実行できず、手順も保証しないため、協調deadlineより十分前に停止判定を行う。

これは安全手順であり、Drive FUSEのremote durabilityやQwen/CUDA上の復元を現時点で実証したという意味ではない。CPU人工モデルでは連続実行と更新境界resumeを比較済みだが、Colab/Drive実機確認は未実施。現行CLIのGPU割当拒否を受け、現時点でIC-SWPL用runtime・checkpointは存在しない。研究者の別学習に使われているL4 sessionには接続・照会・停止を行わない。

### F1/profileの子プロセス監視

Notebook 03のF1とminimum/F3 profileは`src.job_watch.run_watched`を通して起動する。監視器は15秒ごとに状態を表示し、stdout/stderrを結合したログと、開始・終端状態・終了コード・経過時間・ログSHA-256をDrive mount上の`runs/job_watch/<commit>/`へ保存する。JSON状態更新はatomic replaceを要求するが、Google Drive FUSEのremote durability・rename永続性は未検証である。監視記録またはログが既に存在するattemptは上書きせず、同じ試行の再実行を拒否する。協調deadline到達時は対象jobの子process groupだけへSIGTERMを送り、猶予後も残る場合に限りSIGKILLする。Colab VM/sessionは停止しない。

通常終了・非ゼロ終了・期限終了を区別する。timeout後もrun directory、partial `profile_results.json`、job log、watch record、approval ledgerを保存する。NotebookはF1/Profile後の次ゲートでもwatch recordの成功終端状態・終了コード・期待deadline・PID・経過時間・ログSHAを再検査し、ログ改変や欠損で停止する。CLIがSIGTERMを処理してterminal statusとledger finishを記録できたか確認する。強制終了でledger entryが`running`のままなら、watch recordをledger完了の代わりに扱わず、同じscopeでretryしない。終了・予算監査・再開には独立の確認と新しい承認scopeが必要。これはColab内の協調監視であり、VM消失、kernel停止、provider hard timeoutや課金上限を保証しない。GPU/Colab実機では未検証。

Colab用依存lockは、対象runtime上で`01_setup.ipynb`が生成し、Driveの`IC-SWPL/locks/<commit>-<lock-sha>-<runtime-sha>/`へ保存する。研究者は表示されたフォルダから`requirements.lock`、`requirements.lock.python.txt`、`requirements.lock.runtime.txt`をローカルcloneの`experiments/qwen/`へコピーし、内容を確認して通常のGit操作でcommit/pushする。認証tokenをNotebookやrepositoryへ保存しない。Colabへ戻りsetup cellを再実行すると、同期helperがlock三ファイルの内容とDrive archiveを照合してcommit済み`origin/main`へfast-forwardする。その後runtimeを再起動し、clean checkout・依存lock・preflightを確認してから03へ進む。ローカルとremoteのlockが一致しない、またはarchiveが欠ける場合はhelperがファイルを残したまま停止する。`03_development.ipynb`の開始cellはclean checkoutを要求するため、lock未commitのままF1/profileへ進めない。

2026-12-05の初回専用L4作成要求は`Allocation refused (precondition failed)`、指定名のstatusは`Session not found`だった。その後、別の専用runtimeでColab lock/provenanceを生成しDrive経由で回収した記録があるが、モデル/データ取得、Qwen load/forward、GPU F1/profile/trainingは実施していない。現時点のruntime状態は確認していない。研究者の別学習sessionにはアクセス・一覧照会・status照会・接続・停止を行わない。Colab CLI認証はGPU実行承認や利用可能性を意味しない。

### Colab CLI経路（WSL/Linuxのローカル端末）

CLIはWSL/Linux側で一貫して実行する。WindowsとWSLはColab CLIの認証情報・設定保存先を共有しないため、Windows `colab.exe`の`whoami`成功だけではWSL側CLIの認証にならない。現行確認ではWindows CLI 0.8.0、WSL/Linux CLI 0.8.1だったため、以下では固定したWSL/Linux側の公式PyPI版 `google-colab-cli==0.8.1` を専用venvへ隔離する。ColabのNotebook、モデル、GPU計算はリモートruntime上で動く。PowerShellからWSLコマンドを起動してもよいが、OAuth URLが出た後は同じ対話terminalで認証コードを入力し、WSL側`whoami`でアカウントを確認する。

2026-12-06 update: the researcher completed WSL gcloud ADC login; `colab --auth=adc whoami` returned exit code 0. The identity value is intentionally not stored in the repository. Before any GPU/session operation, verify it interactively against the previously approved account. gcloud warned that no quota project was found; this is distinct from authentication success. Do not set a quota project without the researcher's explicit project choice. No sessions/runtime/GPU were requested as part of this login update.

```bash
python3 -m venv "$HOME/.venvs/ic-swpl-colab-cli"
"$HOME/.venvs/ic-swpl-colab-cli/bin/python" -m pip install google-colab-cli==0.8.1
COLAB="$HOME/.venvs/ic-swpl-colab-cli/bin/colab"
CLI_CONFIG=/mnt/c/Users/user/AppData/Local/IC-SWPL/colab-cli-state/<fresh-scope>/sessions.json
mkdir -p "$(dirname "$CLI_CONFIG")"
chmod 700 "$(dirname "$CLI_CONFIG")"
"$COLAB" version
"$COLAB" exec --help
# Researcher: verify this identity matches the previously approved account before proceeding.
# If it differs or cannot be verified, stop here. Never paste an OAuth code into chat.
"$COLAB" --config "$CLI_CONFIG" whoami
# Capture this Unix timestamp immediately before requesting the dedicated runtime.
# Copy the integer into GPU_EXECUTION_APPROVAL["scope_started_unix_seconds"] in Notebook 03.
date +%s
# Do not run `colab sessions` or `colab status -s`: both can synchronize/list assignments.
# Verify the new target with `colab ls -s NAME /content` using its persistent private config.
# If creation was previously refused, do not retry until availability changes and the researcher authorizes it.
# Only after identity, fresh approval, and target resource availability are confirmed,
# choose a new unique name; replace the placeholder below (do not paste it literally).
# Qwen3-4B candidate; use only after new G4/CU budget approval and account eligibility confirmation.
"$COLAB" --config "$CLI_CONFIG" new -s NEW_UNIQUE_DEDICATED_SESSION --gpu G4
"$COLAB" --config "$CONFIG" ls -s NEW_UNIQUE_DEDICATED_SESSION /content
"$COLAB" --config "$CONFIG" exec -s NEW_UNIQUE_DEDICATED_SESSION --timeout 0 -f notebooks/01_setup.ipynb
```

現行の`01_setup.ipynb`はDrive OAuth/mountを使わず、lock/provenanceをruntime-local artifactへ保存する。Python ABIまたはbase Torch/CUDA provenanceが違う場合のlock refreshも、既存lock三点をruntime-local archiveへ保存・checksum検証してからColab clone内の三点だけを削除する。生成した三点はColab CLIでlocalへdownloadし、Git上の変更をreviewしてcommitする。Drive/FUSEによる保存や`status`による確認は現行手順に含めない。通常の依存check失敗ではlock refreshをせず、原因を調査する。

認証にはWSL/Linux側Colab CLIのOAuth2、または事前設定済みADCを使う。WSL homeがread-onlyの場合、CLIのログ/settings用`HOME`を一時領域に置けるが、session stateは必ずscope専用のpersistent `--config`へ書き、後続コマンドも同じconfigを指定する。`/dev/shm`は揮発領域であり、唯一のsession state保存先にしてはならない。個人メールアドレスやcredential内容は保存・表示・記録しない。承認・要求記録とprivate CLI stateはGit外へ保存する。

```bash
CLI_HOME=/dev/shm/ic-swpl-colab-cli
CLI_CONFIG=/mnt/d/IC-SWPL-runtime/colab-cli-state/<scope>/sessions.json
mkdir -p "$CLI_HOME"
HOME="$CLI_HOME" \
GOOGLE_APPLICATION_CREDENTIALS=/home/user/.config/gcloud/application_default_credentials.json \
/home/user/.venvs/ic-swpl-colab-cli/bin/colab --config "$CLI_CONFIG" --auth=adc version
HOME="$CLI_HOME" \
GOOGLE_APPLICATION_CREDENTIALS=/home/user/.config/gcloud/application_default_credentials.json \
/home/user/.venvs/ic-swpl-colab-cli/bin/colab --config "$CLI_CONFIG" --auth=adc whoami
```

この一時HOMEはCLIのlog/settings用で、ADCファイルやOAuth codeの複製先にしない。CLIが表示するGoogle URLをブラウザーで開き、認証コードはチャットやGitへ貼らず、同じterminalの入力promptへ直接入力する。`--auth=adc`はgcloud ADCが必要。`colab auth`は稼働中VMへのGCP認証注入であり、CLI自体のログインではない。研究者本人の同意後、WSL側`whoami`出力のaccountを確認する。確認済みの承認アカウントと一致しない場合やidentityを取得できない場合はsessionを作成しない。別の学習sessionを含む全session一覧の取得、既存sessionの状態照会・接続・停止は行わない。新規sessionの作成がallocation refusalになった場合、可用性が変わるまで再試行しない。認証はGPU session作成や計算予算承認とは別条件。

新たなscopeが明示承認された場合のみ、`date +%s`の開始値をNotebook 03承認dictへ入力し、**専用runtime作成要求の直前**から新規承認の総時間を数える。期限切れscopeの開始値・ledgerを再利用しない。scope開始値はDrive上のapproval ledgerへ最初のdata/model/GPU operationより先に永続化される。Notebook/CLI再実行でも開始時刻はリセットされず、残り時間から後続jobの全予約と900秒のcheckpoint監査/shutdown reserveを差し引く。setup/data prepには残った余裕だけを使い、時間が足りなければ次jobを拒否する。これは協調deadlineでありGoogle provider hard-stopではない。`src.checkpoint_watch`も学習プロセスを監視・協調終了するだけでColab sessionを停止しない。Notebook停止前監査と成果物確認が成功した後に限り、研究者が自分で作成した専用sessionを`colab stop -s <専用session名>`で明示停止する。監査エラー時は停止せず、承認scopeの総時間上限前に停止操作を完了する。`colab exec -f`はローカルNotebookをremote kernelへ送って実行する。CLIの既定idle timeoutは30秒で、Notebookから待機する長いsubprocessはその間に出力しない場合があるため、実行には `--timeout 0` を付けてCLI側の無出力timeoutを無効にする。Notebook/CLIを閉じても処理が続く可能性があるため、実行中に確認する場合も自分が作成した専用sessionの状態だけを照会し、所定のruntime予算と協調deadlineを別に守る。実際のCUDA Qwenロード・F1とprofile測定・学習はこの専用sessionで行う。Google Drive CLI mountの再接続後可視性/耐久性は、現地の実checkpoint保存・readback・別runtime復元で初めて検証済みとなる。

**失効した過去の承認記録（再利用禁止）:** 2026-12-05に総14,400秒の専用runtime scopeが承認され、F1 smoke 2,700秒、minimum/F3の2 profile各1,800秒、minimum `swpl_corr` 10-update train 2,700秒（GPU job協調deadline合計9,000秒）を計画した。このscopeは期限切れであり、開始時刻の変更・再解釈・ledger再利用をしてはならない。この記録時点ではGPU実行は未承認だった。これを再利用せず、後日承認された新scopeでは本人確認済みaccount、専用Colab runtime、新しい総時間とjob内訳を使う。旧14,400秒値やjob構成を新承認として転用しない。Colab CLIの`whoami`で承認済み本人を確認し、他sessionの一覧/status/接続/停止を避け、専用runtimeだけを対象とする。実行開始時にNotebook 03のapproval dict/ledgerへ新scopeを記録し、その値を既定値として暗黙に有効化しない。\n\n旧scopeにおけるNotebook ledger設計は当時計画された制御であって、Google provider請求hard capではない。過去のscopeでGPU作業が実際に行われたかはledger/runtime artifactで別途確認し、推測で実行済み扱いしない。Google Drive FUSE durabilityも未検証。

WSL/Linuxのローカル評価環境はColabのbase runtimeから分離し、専用 `requirements-local-cuda.lock` とリポジトリ外のvenvを使う。現行候補はPython 3.12 / PyTorch 2.6.0+cu124であり、ColabのTorch/CUDA buildとは別backendとして記録する。WSLではWindowsマウント上の大量wheel展開が非常に遅いため、venvはLinux filesystemに置く。`setup_env.sh install local-cuda`は、WSLの作業treeとvenvの両方がWindows mount (`v9fs`) 上の場合、展開遅延・Windows disk圧迫を避けるため拒否する。`QWEN_VENV_DIR`に`$HOME/.venvs/...`などLinux側パスを指定する。

~~~bash
cd IC-SWPL/experiments/qwen
bash setup_env.sh resolve local-cuda
# lockとprovenanceをレビューし、実験commit前にGitへ保存する。
QWEN_VENV_DIR="$HOME/.venvs/ic-swpl-local-cuda" bash setup_env.sh install local-cuda
QWEN_VENV_DIR="$HOME/.venvs/ic-swpl-local-cuda" "$HOME/.venvs/ic-swpl-local-cuda/bin/python" -m src.preflight --backend local-cuda
~~~

## 1.1 本学習前の最適化とローカル評価のhandoff

最新の研究者指示では、本生成/本学習に入る前に実行速度・VRAMを最適化し、モデルの評価はローカルで行う。まず [PRETRAIN_OPTIMIZATION.md](PRETRAIN_OPTIMIZATION.md) のF1受け入れとtrain-only profileを実施し、その結果で固定した設定を別commitにする。予備profileは公式testもtask scoreも参照しない。本学習と評価はprofile結果の確認後に進める。

Colabでcontrollerを学習した後、03_development Notebook末尾のhandoff cellでcompleted training runと対応するtrain/dev data artifactをchecksum付きZIPへまとめる。梱包にはPASSした`checkpoint_audit.json`が必須で、記録されたoptimizer世代payload/sidecar SHA、学習metricsのchain-hash prefix、target step、base weightと完成model artifactのhashをDrive上で再照合する。監査欠落・失敗・古い証跡・破損artifactは拒否する。archiveに両監査JSONを含め、ローカルverifierがrun/checkpoint provenanceと監査状態、config/profile/decisionの整合、40桁pin済みmodel/tokenizer revision、dataset revision/countとsplit hash、実controller/model artifact hashを独立に照合する。新規archive manifestはschema 2で、CLIの`checkpoint_audit.json`とwatcherの`checkpoint_watch.json`をchecksum対象にし、watcher独立restore auditの主要provenance/recovery fieldがCLI auditと一致しなければ梱包を拒否する。旧schema 1 archiveは既存handoffとの互換性のため読取可能だが、新規packには使わない。学習runは使用したprofile結果と最適化decisionのJSONを保存し、canonical SHA、profile commit、採用chunk/recompute/AdamW/attention backendをrun/checkpoint metadataで照合する。handoff ZIPには最適化証拠JSONに加え、config/environment/resource_metricsも含めてlocal timing auditへ渡す。通常SFT checkpointでは`controller.safetensors`の代わりに`model_manifest.json`とmanifest記載の`model/`ファイルを含める。`load_checkpoint`はtrain/dev split hashも照合するため、data rootは同一artifactをそのまま転送する。DriveのWeb UIから`.zip`と`.manifest.json`をローカルへダウンロードする（Colab CLI認証が利用できる場合はCLI転送も可）。WSL checkoutが`/mnt/c`にある場合、Windows側Downloadsを経由するとC:の空きを使い切る可能性がある。handoff先をWSL Linux filesystemに作り、Windows browserの保存先には`wslpath -w "$HANDOFF"`が返すWSL UNC pathを指定するか、研究者が承認した転送経路でLinux側へ直接配置する。モデルcacheもLinux側の`$HOME/.cache/huggingface`に置く。

評価では学習時のGit commitへ戻し、そのcommitに含まれる`verify_handoff`でarchiveと各memberのSHA-256を検査する。manifestのcommitは未検証入力なので40桁hexとして検査してcheckoutにのみ使い、handoff verifierでarchive/manifestを検証した後にmanifest記録commitと実際のHEADが同じことを確認する。検証前にarchiveを展開しない。`controller.safetensors`だけではCLIのprovenance検査を通らない。評価側は同一clean commit・config・model/tokenizer revision・data manifestを使い、ローカルCUDAがtrained dtypeを扱えるか先にpreflightする。CPU FP32などdtypeを変える場合は、config hashと評価比較条件を分けて事前に固定する。公式testは確認計画承認前にローカルでも取得・閲覧しない。

### Qwen3-4Bローカル評価のVRAM受け入れゲート

Qwen3-4Bの公称約4.02BパラメータをBF16で常駐させるだけでも、重みの理論下限は約8.05 GB（約7.50 GiB）である。既存のWSL検査記録にあるRTX 4060の総VRAMは8,585,216,000 bytes（約8.00 GiB）。したがって重みだけで総容量の大部分を占め、CUDA context、KV cache、activation、logits、controller、一時tensor用の余白は約0.5 GiB未満になる可能性がある。これは実測ピークでもロード可否の証明でもない。共通CLI loaderはQwen3-4Bの推定4.03B parameter上限を使い、モデル重み取得前にdtype別のraw-weight floorと現在free VRAMを比較する。不足時はmodel/tokenizer loadを始めず停止する。通過時はロード前のfree/total VRAM、`.to(cuda)`中のpeak allocated/reserved、ロード後のallocated/reservedを別々に`resource_metrics.json`へ記録し、controller/SFT checkpointロード時のピークと生成中のピーク値も別フィールドに保存する。モデル読込がOOM等で失敗した場合は、phase・例外・取得可能なCUDA memory snapshotをrun directoryの`model_load_failure.json`に原子的に保存する。floor通過はF1/eval fit保証ではないため、評価中に他processを止めず、記録値で実際のload・一要求の余裕を確認する。

CPU評価にも同じ取得前検査を適用する。Qwen3-4Bでは選択した評価dtypeの4.03B parameter raw-weight floorへ、`max(10%, 1 GB)`のheadroomを加えた値を要求する。Windowsではavailable physical RAMと報告可能なper-process commit allowanceの両方を満たし、Linuxでは`MemAvailable`を検査する。不足または取得不可ならモデル/tokenizerを取得せず停止する。CPU FP32感度評価はBF16 checkpointをFP32へ変換するため、raw FP32 weight floorは約16.12 GB、現行guard閾値は17.732 GBである。このheadroomは保守的なfail-fast heuristicで、変換時一時領域・Python/allocator overheadを含むRAM fit保証や実測peakではない。実際のavailable RAMとprocess peak RSSはrun artifactに記録し、閾値を満たしていても余裕がない場合は実行scopeを組まない。

BF16条件を保つCPU開発評価も別scopeとして実装した。最小4-arm系列は`local_minimum_dev_eval_bf16`、通常系列は`local_normal_dev_eval_bf16_baseline`またはseed別scopeを使い、CLI・approval ledger・完了summaryのCPU/BF16 provenanceを照合する。これはFP32感度分析と区別したdtype-preserving経路であり、CPU BF16のQwen実測速度・RAMピーク・演算対応を確認したものではない。モデル読込前のRAM guardと研究者による個別実行承認は引き続き必要であり、現時点でQwen評価・学習は起動していない。

`f0.4b.json`等のBF16条件でローカルGPUロードが通らない場合、4bit/8bit量子化、offload、またはCPU FP32へ黙って切り替えない。重み量子化は実効基準重みと摂動経路を変え、CPU FP32はdtypeと有限精度条件を変えるためである。実装した`--evaluation-dtype float32`は、BF16開発configのCPU評価に限る独立の感度分析である。元のBF16 pretrained modelをCPU上で先にhashし、checkpointの学習config/base hashを通常どおり検証した後、評価用modelをFP32へcastする。run/summaryには学習base fingerprintと評価base fingerprint、評価dtypeを別々に記録し、analysisは主要arm間で両方が揃うことを要求する。matrixは専用出力先、`--phase eval --device cpu --evaluation-dtype float32`に加えて、実測/承認に基づく`--evaluation-job-seconds`を必須とし、その値を4ジョブすべての協調deadlineとbudget予約へ渡す。現時点で4B CPU推論速度は未計測なので、これを使ったscopeやjob時間は未確定である。評価前の`host_memory_before_model_load`にはsystem available RAMとprocess RSS/HWM snapshotを保存し、`resource_metrics.json`には処理終了時のprocess lifetime peak RSS (`process_memory.peak_rss_bytes`)を保存する。Linux `/proc`が使えない環境では値はnullとなる。RSS high-waterは当該processの常駐集合であり、GPU VRAMや全system memory pressureの代替指標ではない。これはBF16主系列の代替ではなく別の数値感度分析であり、全主要armを同じCPU/FP32条件で評価する。4B FP32重みだけで理論上約16.1 GBのRAMを使う。実行前に空きRAMと所要時間枠を確認する。このoverrideは`dev`のみ許可し、公式testではconfig固定dtype以外を拒否する。Colab/ローカルの実モデル動作とRAM計測は未実施であり、別の評価scope承認が必要。

2026-12-06 19:23 JSTのWSL snapshotでは、RTX 4060のfree VRAMは2,039/8,188 MiBでBF16 4B weight-only floor未満、Qwen3-4BはHF cacheに未取得、system available RAMは23.78 GBだった。このため、この時点のlocal-CUDA評価は実行可能と判定しない。CPU FP32感度経路は重み下限をRAMが上回る候補だが、ロード時cast peakと速度は未測定であり、承認された短いpilot・実測deadlineなしに384要求の一括評価を開始しない。学習済みcheckpointもまだ存在しない。snapshotと環境revisionは[`results/local_eval_readiness_2026-12-06.json`](results/local_eval_readiness_2026-12-06.json)を参照。

この評価経路追加は`training_code_sha()`へ含まれる`src/run.py`を変更したため、変更前に作ったprofileは今後の学習設定を正当化しない。次の学習前に、この固定コード版でF1と必要なtrain-only profileを再実施し、選択decisionを別commitで固定する。

`eval`はQwenをロードする前にcontroller/SFT artifact checksum、完了状態、train-run/config/code/seed provenance、profile結果とdecisionのhash・完全性・training-code SHA・選択設定とeval configの一致、およびローカルtrain/devファイル本体のmanifest hashを検査する。基準Qwen全重みhashはモデルロード後に照合する。summaryではevaluation setup、split/checkpoint検査、model load、base hash、checkpoint load、評価全体の秒数を分けて記録する。`eval-shards`ではsplit検査と読み込みをbatchで一度だけ行い、batch manifestにその時間、model/base hash準備時間、全shard処理を含むbatch wall timeを残す。

開発評価はWSL/Linux上で次のように準備する。handoffの`.zip`と`.manifest.json`を`$HANDOFF`に配置した後、manifestが指すGit commitをcheckoutし、そのrevisionのverifierで完全性を確認する。repository clone、venv、handoff、model cache、評価成果物をWSL Linux filesystemに置く。既定の`compute_nll=false`は主指標の生成・採点だけを行い、各要求に対する追加のteacher-forced full-sequence forwardを省く。token NLLを副次指標として必要な計画では全arm共通に`compute_nll=true`を固定する。この設定は各drawで追加forwardを実行し、評価時間・VRAM/計算量に影響するため、条件間で混在させない。設定はconfigとrun provenanceに記録され、timing auditの評価条件照合にも含まれる。以下の検証・展開だけではQwenをロードせず、評価CLIを実行しない。

~~~bash
PY="$HOME/.venvs/ic-swpl-local-cuda/bin/python"
HANDOFF="$HOME/IC-SWPL-handoff"
REPO="$HOME/IC-SWPL-local-eval"
mkdir -p "$HANDOFF" "$HOME/.cache/huggingface"
export HF_HOME="$HOME/.cache/huggingface"
df -h "$HOME" "$HANDOFF"
# Windows browserを使う場合は、このUNC pathをDriveのSave As先に指定する。
wslpath -w "$HANDOFF"
ARCHIVE="$HANDOFF/minimum_bf16_swpl_corr_101.zip" # Driveから取得した実際の名前へ置換
HANDOFF_MANIFEST="$HANDOFF/minimum_bf16_swpl_corr_101.manifest.json"
# Manifestはuntrusted input。commit値をhex検査してcheckoutに使うだけで、展開はしない。
TRAIN_COMMIT=$(python3 -c 'import json,re,sys; value=json.load(open(sys.argv[1],encoding="utf-8"))["run"]["git_commit"]; assert re.fullmatch(r"[0-9a-f]{40}",value); print(value)' "$HANDOFF_MANIFEST")
git clone https://github.com/Unjuno/IC-SWPL.git "$REPO"
git -C "$REPO" fetch origin main
git -C "$REPO" cat-file -e "$TRAIN_COMMIT^{commit}"
git -C "$REPO" checkout --detach "$TRAIN_COMMIT"
cd "$REPO/experiments/qwen"
PYTHONPATH="$REPO/notebooks${PYTHONPATH:+:$PYTHONPATH}" "$PY" - "$ARCHIVE" "$HANDOFF_MANIFEST" <<'PY'
from _qwen_handoff import verify_handoff
import subprocess, sys
record = verify_handoff(sys.argv[1], sys.argv[2])
head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
if record["run"].get("git_commit") != head:
    raise SystemExit("handoff manifest commit differs from this verifier checkout")
print(record)
PY
mkdir -p "$HANDOFF/unpacked"
unzip -q "$ARCHIVE" -d "$HANDOFF/unpacked"
DATA="$HANDOFF/unpacked/data"
CHECKPOINT="$HANDOFF/unpacked/checkpoint"
RUNS="$HOME/IC-SWPL-runs"
# 学習時の最適化済みconfigをそのまま指定する。FP32 runでも同じ名前へ選択済みFP32内容をcommitする。
# checksum-verified handoff contains the exact config used to train this checkpoint.
CONFIG="$CHECKPOINT/config.json"
mkdir -p "$RUNS/local-eval"
"$PY" -m src.preflight --backend local-cuda
~~~

以上は受取・commit確認・checksum検証・展開・環境preflightだけで、Qwenをロードせず評価もしない。実際の評価は、学習artifactの確認と評価deviceに応じたlocal budget承認後、次の別コマンドで実行する。この開発評価は`dev`のみを対象にする。最低条件のdev評価は64例/arm・計384 generation requestsで、実際のQwen生成経路を使う最初のローカル生成・資源pilotでもある。`eval_items.jsonl`の`controller_seconds`, `generation_seconds`, `evaluation_request_seconds`、`summary.json`のrequest timing/setup、`resource_metrics.json`のpeak CUDA memoryまたはCPU process peak RSSを確認する。これは小標本の動作/性能診断であり、確定的な速度推定や確認試験の予算値ではない。結果をレビューし、必要なコード最適化をdev splitで再検証してから、大規模生成/評価や公式testへ進む。confirmation plan/code/config/seed/compute ceilingの固定と承認まではtest dataを含むdata rootを作らず、ローカルにも取得しない。

~~~bash
cd "$HOME/IC-SWPL-local-eval/experiments/qwen"
PY="$HOME/.venvs/ic-swpl-local-cuda/bin/python"
HANDOFF="$HOME/IC-SWPL-handoff"
DATA="$HANDOFF/unpacked/data"
CHECKPOINT="$HANDOFF/unpacked/checkpoint"
RUNS="$HOME/IC-SWPL-runs"
# Use the exact 4B training config packaged with the verified handoff.
CONFIG="$CHECKPOINT/config.json"
# これは別途承認を得た後にのみ設定する。期限切れColab scope/ledgerは再利用しない。
APPROVAL_REFERENCE='<新しい研究者承認の記録>'
APPROVED_TOTAL_RUNTIME_SECONDS=13500
APPROVED_COMMAND_BUDGET_SECONDS=10800
APPROVAL_SCOPE_STARTED_UNIX_SECONDS='<専用ローカル評価scope開始時刻>'
APPROVAL_LEDGER="$RUNS/local-eval/approval-ledger.json"
mkdir -p "$RUNS/local-eval"
# optimized minimum configを指定し、表示された4コマンドをレビューする。
"$PY" -m src.matrix --config "$CONFIG" --data "$DATA" --out "$RUNS/local-eval" \
  --phase eval --device cuda --controller-checkpoint "$CHECKPOINT" \
  --approval-reference "$APPROVAL_REFERENCE" \
  --approved-total-runtime-seconds "$APPROVED_TOTAL_RUNTIME_SECONDS" \
  --approved-command-budget-seconds "$APPROVED_COMMAND_BUDGET_SECONDS" \
  --approval-ledger "$APPROVAL_LEDGER" \
  --approval-scope-started-unix-seconds "$APPROVAL_SCOPE_STARTED_UNIX_SECONDS" \
  --approval-job dev_eval_frozen
~~~

ローカルdev評価CLIはseed 101の最低条件に限り、固定順序の4ジョブ（frozen、相関摂動、同一周辺分布の独立化、期待重み）を専用の永続approval ledgerへ予約する。BF16 local-CUDA主条件は各job最大2,700秒、累積job budget最低10,800秒。CPU FP32感度条件では、別途承認された`--evaluation-job-seconds`を4 job全てに同じ値で適用できる（最低2,700秒）。必要command budgetは4×job秒、total scopeは4×job秒+固定shutdown audit reserve 900秒+最低30分の準備余裕。たとえばjob=3,600秒なら最低command budget=14,400秒、total=17,100秒だが、これは計算例であって実測・推奨deadline・承認ではない。現在CPU速度は未計測なので、値を決めるには専用のdev pilot実測が必要。最初のjob開始時にdeadlineをledgerへ固定し、途中で変更した場合は拒否する。各run.jsonにCPU/FP32/device/deadlineを保存し、ledger auditで照合する。通常BF16条件は従来通り2,700秒固定。上の13500/10800秒は通常条件の最小時間例であって承認ではなく、承認referenceと開始時刻の実値に置き換えるまでCLIを起動しない。各コマンドのapproval stageはmatrixがarmに対応させて表示する。途中失敗時はledgerが停止し、同scopeのretryを許可しない。devのsharded evalは未対応でfail closed。公式test評価は別の事前登録plan/hashゲートを使う。4つの出力がそろった後、結果解析に進む前に同じledgerを監査し、4 jobのterminal provenanceが全てcompleteであることを確認する。


~~~bash
cd "$HOME/IC-SWPL-local-eval/experiments/qwen"
APPROVAL_REFERENCE="$APPROVAL_REFERENCE" APPROVED_TOTAL_RUNTIME_SECONDS="$APPROVED_TOTAL_RUNTIME_SECONDS" \
APPROVED_COMMAND_BUDGET_SECONDS="$APPROVED_COMMAND_BUDGET_SECONDS" APPROVAL_LEDGER="$APPROVAL_LEDGER" \
"$PY" - <<'PY'
import os
from src.approval_budget import audit
report=audit(os.environ["APPROVAL_LEDGER"],
    approval_reference=os.environ["APPROVAL_REFERENCE"],
    total_seconds=int(os.environ["APPROVED_TOTAL_RUNTIME_SECONDS"]),
    command_budget_seconds=int(os.environ["APPROVED_COMMAND_BUDGET_SECONDS"]))
expected=["dev_eval_frozen","dev_eval_swpl_corr",
          "dev_eval_swpl_corr_ind_eval","dev_eval_swpl_corr_mean_eval"]
assert report["scope_kind"]=="local_minimum_dev_eval"
assert [job["approval_job"] for job in report["jobs"]]==expected
assert [job["status"] for job in report["jobs"]]==["complete"]*4
assert report["remaining_job_reservations_seconds"]==0
print({"state":"PASS","jobs":report["jobs"],
       "charged_seconds":report["charged_seconds"],
       "scope_remaining_seconds":report["scope_remaining_seconds"]})
PY
~~~

~~~bash
cd IC-SWPL/experiments/qwen
git rev-parse HEAD
nvidia-smi
df -h .
export RUNS="${RUNS:-/content/drive/MyDrive/IC-SWPL/runs}"
mkdir -p "$RUNS"
# 初回はColab runtime上でresolve/installする。NotebookがlockとprovenanceをDriveへ保存する。
# 3ファイルをレビューしてrepoへcommit/pushし、runtimeを再起動してclean cloneから再開する。
# 実行CLIも全--execute要求でclean checkoutを強制し、未commit条件のrunを拒否する。
if [[ -s requirements.lock && -s requirements.lock.python.txt && -s requirements.lock.runtime.txt ]]; then
  bash setup_env.sh install cuda
else
  bash setup_env.sh resolve cuda && bash setup_env.sh install cuda
fi
source .venv-cuda/bin/activate
python -m src.preflight --backend cuda
python -m pytest -q tests
~~~

`src.preflight --backend cuda`の既定動作はruntime/device属性とTorch native architectureを照合し、CUDA演算は実行しない。小さな2×2 FP32 matmulとsynchronizeを行う`--cuda-kernel-smoke`は明示opt-inで、GPU計算として扱う。Notebook 01/02からは実行せず、新しいGPU予算scopeが開始した後にNotebook 03のF1セルが残りsetup budget内で一度だけ実行し、stdout/stderr・status・runtime reportをDriveへ保存する。architecture不足、失敗、timeout時はF1を開始せず、そのscopeを停止する。これは基本kernelのゲートで、Qwen3/BF16/SDPA/KV cacheの受入検査を代替しない。G4候補では固定Torch `2.14.1+cu130`の静的source targetに`sm_120`が含まれることを確認したが、Colab runtimeでの実インストールとGPU実行は未確認。

CPU参照はresolve/installの引数を`cpu`に置換する。GPU用とCPU用の依存lockは別。CPU lockのPyTorchはCPython 3.12/Linux x86_64の公式`2.6.0+cpu`wheel URLとSHA-256へ固定する。lock生成とinstallをWSL上で実行済みで、`pip check`、`src.preflight --backend cpu`、Qwen CPU suite 137 testsがPASSした（2026-12-05、Python 3.12.3）。このlockはCPU単体回帰用で、CUDAやQwen実機動作を証明しない。`requirements.in`はlocal-CUDA用の直接依存候補であり、生成済み完全hash lockではない。

WSL local-CUDA環境を作るとき、checkoutが`/mnt/c`上にある場合はvenvをLinux filesystemへ置く。setup scriptは`/mnt/c`上のlocal-CUDA venv installを拒否するため、`QWEN_VENV_DIR="$HOME/.venvs/ic-swpl-local-cuda" bash setup_env.sh install local-cuda`のように指定する。activate/preflightもそのLinux側venvから実行する。checkout内の`.venv-local-cuda`は使わない。2026-12-05の再検査では同ディレクトリのPyTorchが`2.6.0+cpu`だった一方、lockは`2.6.0+cu124`を要求していたため、lockの証拠と実際のvenvを別々に照合すること。

2026-12-05のWSL native-filesystem venv `/home/user/.venvs/ic-swpl-local-cuda` は、lock SHA-256 `739eaaf7026bcdfaa79b6b68c41d52856b91d707374b3e7d2be21932484d41f9`、PyTorch `2.6.0+cu124`、Transformers `4.52.4`、CUDA 12.4、RTX 4060 (8,188 MiB)、BF16対応を`pip check`と`src.preflight --backend local-cuda`で確認した。これは環境とdevice属性の確認であり、Qwen model load・Qwen CUDA kernel・F1・生成・学習を検査していない。Google Colab CLIを使い、GPU Controlは使わない。NotebookはGPU/dataセルに承認記録ゲートを置き、CLIのsmoke/profile/trainも承認参照と総runtime上限を要求・provenanceへ記録する。他学習sessionを列挙する`sessions`や他sessionの`status`は実行しない。GPU実行開始前にF1から進み、Qwen/CUDA統合前に本学習へ進まない。自動実行workflowや課金ジョブは作成しない。

**2026-12-05 20:55 UTC status:** 専用L4 runtimeでColab Python/Torch/CUDA provenanceとhash lockを生成し、Driveへ保存した。lock三ファイルと環境JSONはcommit `643899b`に回収済み。実環境でoverlay installとTorch/Transformers class import、CUDA available checkまでは確認したが、preflightがColab baseの任意パッケージ競合を理由に停止した。`setup_env.sh check cuda`とCUDA preflightのoverlay-only修正はcommit `643899b`に含むが、実Colabでの再確認は未実施。モデル重みload/forward・学習・checkpointはない。最新の`colab --auth=adc whoami`はNo valid default credentialsを返し、runtime statusは未確認。完了済みColab Drive authorizationとは別にADC authorizationが必要で、そのscope承認は保留中。承認済み14,400秒窓は2026-12-05 18:29:19 UTC開始で、20:55 UTC時点の残余は約94分、2.5時間のGPU sequenceを収容できない。窓の起点・計算予算をreset/extendしない。専用runtimeの状態を確認できない間は停止しない。

**2026-12-06 CLI再確認:** Windows CLIのOAuth2 code flowは入力前に中断され、identity未確認。WSL CLI 0.8.1の`whoami`はOS keyring用`keyrings` moduleがなくOAuth authorization-code入力を要求したため、コード入力前に中断した。WSL側もidentity未確認。`sessions`/runtime statusや他研究者sessionは照会・操作していない。以前の14,400秒scopeは期限切れであり、その開始時刻をreset/extendしない。新しい明示的GPU時間・費用承認と本人確認が完了するまで、runtime作成、モデル/データ取得、GPU計算を開始しない。

## 2. 初回GPU動作検査 F1（承認後のみ）

Qwen3-4BのF1 configは`configs/f0.4b.json`（BF16対応GPU）または`configs/f0.fp32.4b.json`（BF16非対応かつweight-only floorを満たすGPU）で、CLI deadlineは2,700秒。F1と二本のprofileはdeadline設定だけで最大6,300秒（105分）を見込む。これはhard capや費用見積ではない。Colab起動・data preparation・取得/読込・deadline overrunを含む総runtimeと費用上限を別途決める。

以下の`${APPROVAL_REFERENCE}`、`${APPROVED_TOTAL_RUNTIME_SECONDS}`、`${APPROVED_COMMAND_BUDGET_SECONDS}`、`${APPROVAL_LEDGER}`は、将来あらためて明示承認を得た後に作る新しいscopeとDrive上の新規ledgerへ対応させる。2026-12-05のscope（14,400秒総上限・9,000秒GPU job累積枠）は期限切れである。2026-12-06に承認された21,600秒scopeは専用L4割当拒否に結び付き、runtimeは作成されなかったため、開始時刻・reference・ledgerを含め失効しており再利用しない。Notebook 03のガードは過去のscopeも認識するが、予算算術のCPU検査は現在の承認を意味しない。次回の最低限の動作確認は`minimum_development` scope（`f1_smoke`→`minimum_profile`→`minimum_train`、予約7,200秒）で行う。通常F3のprofileは10-update経路とローカル評価をレビューした後、別途承認する次段階へ分離し、最低試験の前には実行しない。CLIはjob開始前に協調deadlineを予約し、完了/失敗後に予約時間と実測時間の大きい方を計上する。失敗job後はそのscopeを停止し、残りjobを開始しない。

~~~bash
SMOKE_CONFIG=configs/f0.4b.json
# BF16非対応の場合は、setupが示すfree VRAM floorを満たすことを確認してから次に切替。
# SMOKE_CONFIG=configs/f0.fp32.4b.json
python -m src.run smoke --config ${SMOKE_CONFIG} --seed 101 --device cuda --approval-reference ${APPROVAL_REFERENCE} --approved-total-runtime-seconds ${APPROVED_TOTAL_RUNTIME_SECONDS} --approved-command-budget-seconds ${APPROVED_COMMAND_BUDGET_SECONDS} --approval-ledger ${APPROVAL_LEDGER} --approval-job f1_smoke --out ${RUNS}/f0/smoke --execute
~~~

このコマンドは実際のQwenを取得し、ゼロ摂動一致・KV cache有無のgreedy列と各step raw logits・cached/uncached各forwardでの実効重みobject固定と一回bind・丸め後摂動上限・制御器勾配・基準凍結を調べる。smoke生成では最低2 tokenを強制し、対象linearの各forwardで同じW_eff objectが使われたことを確認してsummaryへ記録する。logitの最大絶対差/RMS差とtop1 marginも保存し、token/weight不一致・非有限値は停止する。backend共通のlogit許容差は置かず、実測を統計的にレビューしてF4計画を固定する。optimizer updateなし。異常はstatus.jsonに記録して停止。残りのT01-T15はIMPLEMENTATION.mdと照合し、必要な実機検査を補う。ここを通過するまではF3を実行しない。

## 3. 開発用データと固定モデル評価 F2

**現行の4B主系列では最小開発構成 f3.minimum.4b.json を使用する。** BF16非対応でもweight-only floorを通る場合は、明示FP32 config `f3.minimum.fp32.4b.json`を使う。旧`f3.minimum.json`/`f3.json`は0.6B系列であり、この4B手順へ流用しない。次の4B計数コマンドはモデル・データ・GPUにアクセスせず、現在実行してよい。

~~~bash
python -m src.planning --config configs/f3.minimum.4b.json
python -m src.planning --config configs/f3.4b.json
~~~

次のCLI例はすべて`experiments/qwen`をworking directoryとして実行する。ノートブック03の生成セルは`Q`へ移動し、matrix commandを出力する。実際の実行はF1成功後に別途承認する。最小構成は学習10更新、勾配累積4、1 seed、各課題train 128/dev 32、2抽出、主要4方式。合計40学習micro forward・384評価要求。小規模動作・時間・メモリ検査用であり研究上の有効性判定には使わない。

~~~bash
# 承認後のみ。最小データは通常F3と別ディレクトリ。
# 4B preflightのBF16結果に合わせ、FP32なら両方で明示的FP32 configを選ぶ。
MIN_CONFIG=configs/f3.minimum.4b.json
F3_CONFIG=configs/f3.4b.json
# FP32条件の場合は上記2行を次へ置き換える。
# MIN_CONFIG=configs/f3.minimum.fp32.4b.json
# F3_CONFIG=configs/f3.fp32.4b.json
python -m src.run data --config ${MIN_CONFIG} --data ${RUNS}/minimum_data --split dev --execute
# F1 PASS後に行うのは、minimum条件のprofileだけ。Notebook 03のminimum_development scopeは
# f1_smoke → minimum_profile → minimum_train（job deadline合計7,200秒）で、通常F3 profileを含まない。
# このprofileは16候補×(warmup 1 + 計測2)=最大48 optimizer updates、grad_accum=4で最大192 micro-forwards。
# profileの1,800秒は協調deadlineでありhard timeoutではない。model/data取得・runtime起動等は別途総上限に含める。
# task評価は行わない。通常F3 profileはminimum学習とローカルdev評価のレビュー後、Notebook 06の
# normal_f3_profile scopeで新たに明示承認を得て実施する。最適化decision/configは各profile結果のレビュー後に作る。
python -m src.run profile --config ${MIN_CONFIG} --data ${RUNS}/minimum_data --out ${RUNS}/pretrain-profile --seed 101 --device cuda --f1-run ${RUNS}/f1-smoke --max-seconds 1800 --approval-reference ${APPROVAL_REFERENCE} --approved-total-runtime-seconds ${APPROVED_TOTAL_RUNTIME_SECONDS} --approved-command-budget-seconds ${APPROVED_COMMAND_BUDGET_SECONDS} --approval-ledger ${APPROVAL_LEDGER} --approval-job minimum_profile --execute
~~~

通常F3のprofile・開発学習には、Notebook 03のminimum scopeを流用しないでください。別scope・別Notebookでの順序、承認job、checkpoint監視、Colab停止前監査は[`notebooks/06_normal_development.ipynb`](../../notebooks/06_normal_development.ipynb)と[`NORMAL_DEVELOPMENT_PLAN.md`](NORMAL_DEVELOPMENT_PLAN.md)に従います。通常F3のtask評価はColabで行わず、承認済みのWSL local-cuda評価scopeで実施します。

dev生成はtrain/devだけを要求する（公式testの採点・利用なし）。公式revisionはconfigに固定。ID・正規化hash・近重複監査・SHA-256で管理する。長すぎる入力は評価分母から黙って除外せず失敗として記録する。GSM8Kは最終数値、ARCは選択肢ラベルを厳格採点。独自の短答greedy評価であり、標準ベンチマークスコアとは区別する。

## 4. 開発試験 F3（追加承認後）

通常F3 trainingとそのdev evaluationは、期限切れのscopeにも現行ledger stageにも含まれない。offline plannerは通常F3を15 training runs・1,500 optimizer updates、現行`max_job_seconds=2700`を全runへ適用した協調deadline予約をtrainingだけで40,500秒（11.25時間）と算出する。dev評価は24 processes・15,360 requestsで、同じ設定値の予約総量は18時間だが、これはColabではなく別途承認するローカル評価のjob上限である。minimum評価の4 processesは3時間分の予約となる。F1+二本のprofile+minimum trainingのGPU job予約9,000秒を想定した過去の6時間scope候補に通常F3は収まらない。これらは計画上の協調上限であり実測時間・課金時間・provider hard stopではない。通常F3を始める際は、minimum実験の実測からarm別deadlineを再設計し、新しい明示予算とjob sequenceをレビューしてNotebook/guardへ実装・CPU検証・commitする。実測がない間にdeadlineを短縮して予算内に見せない。

まず1方式・1seedのみ。実際の時間/VRAMを見て次の計算予算を決める。

通常F3の学習CLI例とtask評価CLIは、追加承認・新しいledger stageが用意されるまで提示しない。評価はColabでなくWSL local-cuda環境で行い、上記handoff手順とローカル評価コマンドを使う。期限切れの2026-12-05 scopeはF1・2 profile・10-update minimumを計画していたが、現在の承認ではなく、実行済みとも限らない。

全方式のコマンド生成（表示のみ、自動実行なし）:

~~~bash
python -m src.matrix --config configs/f3.optimized.json --data ${RUNS}/data --out ${RUNS}/f3 --profile-results ${RUNS}/pretrain-profile-f3/profile_results.json --optimization-decision configs/optimization_decision.f3.json > ${RUNS}/f3_commands.sh
# 内容とGPU予算を確認し、承認済みのコマンドだけ個別に実行する。
python -m src.run analyze --config configs/f3.optimized.json --data ${RUNS}/data --input ${RUNS}/f3/eval --split dev --out ${RUNS}/f3/report --execute
~~~

### 学習状態の保存と継続

各optimizer update後に `training_state.stepNNNNNNNN.<generation-ns>.pt` とSHA-256 sidecarを保存し、`training_state.pt.latest` を更新する。世代名を固有にするため、同一stepの再保存中に中断しても既存payloadを置換しない。通常は最新の2 complete generationsを保持し、sidecar可視性が遅れている間は新世代と保存前latest候補も一時的に保持する。checksum不一致/欠損の世代を除外して最新の検査可能なsnapshotを選ぶ。保存対象はcontroller（SFTではmodel）、optimizer、step、Python/NumPy/PyTorch/CUDA RNG、データ順序/cursor、累積メトリクス、config/base/data/code hash。schedulerは現trainerで未使用。

学習metrics logのcheckpoint checksumは行単位の連鎖SHA-256。各updateでは新しい1行だけをhashへ加えるため、既存ログ全体の再読込を繰り返さない。再開時には保存offsetまでを一度走査して連鎖値を再計算し、prefixの完全性を検証する。

各train runの`run.json`は`resume_from`と実際の`training_step_start`/`training_steps_target`を記録する。`resource_metrics.json`のelapsedはそのrunのtraining loop開始から最終artifact保存までで、継続元runの時間を含まない。setup時間とinput cache準備時間を分ける際、input cacheはsetup時間の内数。

ただし、これはexact mid-training resumeを保証しない。CPU人工モデルの限定試験で一致した結果をQwen/CUDAへ一般化しない。Qwen実学習では同一commitだけでなく、同一runtime・PyTorch/CUDA・GPU kernel・Driveの永続化特性を含む再現性を検証していない。`controller.safetensors`は学習完了後の推論用controllerで、optimizer stateを含まず中断復帰に使えない。`training_state.*`からの`--resume-from`は、失敗runの最新有効なupdate境界から新runへ進めるbest-effort continuationとしてのみ扱い、再開前後のビット一致・学習軌跡一致を主張しない。

既存runがColab VM強制終了で`running`のまま残った場合、別runtimeを用意する前に元runtimeの終了を研究者が確認する。元の承認ledgerを再利用・resetしてはならない。Notebook 03のresume previewは、明示された停止確認と、新しい独立した明示承認scope（Notebook 03が受け付ける現行形は総14,400秒、`minimum_train_resume` 1件・2,700秒job reservation。これは失効scopeの承認を引き継がず、研究者がこの条件を改めて明示承認した場合に限る）を先に確認し、専用の新ledgerを初期化してから、元run/statusとledger reservationをterminal `failed`に確定する。その後、元training-state checkpoint・sidecar・学習log prefixを通常のterminal `audit_training_checkpoint`で照合し、証跡をDriveへ保存したうえで、再開CLIを表示する。CLIはpreview cellでは実行しない。元runtimeがまだ動く、approval/ledgerが不正、ledger lockが残る、またはcheckpoint監査が失敗する場合はrunを再開せず、そのまま成果物を保持して調査する。復旧後もexact resumeではなく新しいGPU jobとして予算計上し、best-effort continuationとして報告する。正常停止できる場合はSIGTERMを先に使い、CLIが`failed` status・ledger・`checkpoint_audit.json`を書き終わった後、Notebookの独立停止前監査がPASSしていることを確認してからruntimeを停止する。

完了runからの再開、チェックサム不一致、データ・設定・基盤重み・コード不一致、異なるCUDA RNG device数は拒否する。世代checkpointの保存量と書込み時間は実機計測が必要。CPUの小型人工モデルでは中断なしと再開後の重み一致を検査するが、Qwen/CUDA/Driveでのresumeは実機確認前。

matrixの既定は通常SFTを除外。既に完了したrunは上書き不可なので、一覧から除く。設定変更（alpha=0.01,0.10、FP32、更新数など）はコピーした別config/別run IDとして保存し、同一群に混ぜない。通常SFTは明示的に arm=sft で実行する（FP32学習候補、独立予算、評価は他群と同じcfg dtype）。保存済みSFTモデルを共通基準にする場合、新規configのmodel.local_checkpointにSFT run directory、model.local_manifest_shaにmodel_manifest.jsonのcanonical SHA（src.data.digest）を設定し、以後は別系列として全群を同一基準から開始する。Baseモデルを使うならmodel revisionをBase用に別途固定、tokenizer revisionを別途固定。F-C共同学習・多層摂動は未実装の拡張段階。

## 5. 独立確認 F4/F5

**Qwen3-4B用の独立確認設定は未作成です。** 現在の`f5.template.json`/`f5.json`と下記コマンドは旧0.6B系列用なので4Bへ流用しないでください。4B開発結果のレビュー後、モデル・データrevision、比較、seed、draw数、解析、予算を固定した新configと計画を作り、研究者承認を得るまで公式testを取得・閲覧しません。

`04_confirmation.ipynb`に既定configはなく、ローカル環境変数`IC_SWPL_CONFIRMATION_CONFIG`へ`experiments/qwen/configs/`内の明示config filenameを設定する。旧0.6Bの確認を行う場合のみ`f5.json`を指定し、4Bでは開発終了後にレビュー・commitした新configを指定する。Notebookはplan候補にmodel/tokenizer ID・revisionとconfig SHAを表示する。

開発終了後、f5.template.jsonをf5.jsonにコピーし、結果を見ずに選んだ20seed・主比較・摂動幅・学習量・評価draw数・予算を確定。**テンプレートのconfirmation_budget=nullは意図的な実行禁止状態**。計画生成前に、開発実測に基づく保守的な値を以下のフィールドへ記入する（仮値で確認試験を開始しない）。

| 設定 | 意味 |
|---|---|
| confirmation_budget.timing_source | `timing_audit` schema 3レポートの`{"path":"results/timing_audit_f4.json","report_sha256":"..."}`。相対pathはQwen experiment root基準。計画CLIがファイルとcanonical SHAを再検証し、モデル/実行条件がconfirmation configと一致すること、各train source 100 update以上・各eval source 100生成要求以上を確認する |
| confirmation_budget.test_examples | 版固定済み公式testの予定件数。取得後に件数が違えば停止 |
| confirmation_budget.test_examples_by_task | `{"gsm8k":1319,"arc":1172}`のように課題別件数も事前固定し、総数と各課題件数を取得・評価双方で照合 |
| confirmation_budget.train_step_seconds | 勾配累積、metrics fsync、Driveを含む更新境界checkpointの書込みまで含めた1 optimizer updateの保守的秒数。同じGPU/runtime・dtype・保存先で完了した通常開発trainの`resource_metrics.json`に100以上の有効sampleがあるrunを使う。sample数/`optimizer_updates`はそのrun区間だけの値で、resume runでは`training_steps_target`より少ない場合がある。10-update minimum runやtrain-only profileの単発値だけでは決めず、全代表runの`timing_components.optimizer_update_checkpoint_seconds_samples`最大値以上にruntime差の余裕を加える |
| confirmation_budget.eval_draw_seconds | 一回の重み抽出・回答生成・採点・診断を含む保守的秒数。`compute_nll=true`の場合は追加NLL forwardも含む。同じGPU/runtime・dtype・`compute_nll`の開発評価summaryから、実際に生成した要求だけの`generation_request_timing.p95_seconds`と、長さ失敗・JSONL書込を含むloop秒を生成要求数で割った`evaluation_loop_mean_seconds_per_generation_request`の大きい方を基礎に、runtime変動の余裕を足す。dev側の総draw数と総shard数は確認設定より少なくてもよい（1 draw・1 shardあたりに正規化する）。ただし1 process当たりshard group sizeと他の生成設定は一致させる。両方のartifact/commitを`timing_source`で指す。長さ失敗要求は生成速度のp95に混ぜず、失敗件数を別にレビューする。startup/setupはジョブoverheadへ分ける |
| confirmation_budget.job_overhead_seconds | trainではsetupと最終artifact保存の合計、evalではCLI起動から終了までのprocess wall timeから全shardの同期済み評価loop時間を引いた残差を候補にし、その最大値へruntime/Drive変動の余裕を加える。eval残差はdataset/checkpoint検査、model取得/ロード、fingerprint、batch/shard間処理、最終化を含む。setup/batch preparationは内訳として別途監査し、job overheadへ二重加算しない |
| confirmation_budget.runtime_margin_fraction, runtime_margin_rationale | 各測定候補に上乗せする正の比率と、Colab/Drive/runtime変動を見込んだ理由。計画CLIはtrain step、eval draw、job overheadが各候補×(1+margin)以上であることを検査する |
| confirmation_budget.max_hours | 承認された総GPU時間 |
| confirmation_budget.hourly_usd, max_usd | 有料経路では見積単価と承認上限を対で設定 |
| max_job_seconds | 協調的な1ジョブ時間上限。候補2700秒。外部のハードタイムアウトは別途設定 |
| eval_shards | 1 seed・1 arm当たりの評価分割数。候補32。F4で固定 |
| eval_shards_per_process | 1プロセス内で順に処理する分割数。既定1。実測したモデル起動時間・分割処理時間・max_job_secondsからF4で固定 |

完了済みF3 development runだけを使う時間候補レポートを作れる。Qwen/データ/testは開かずartifactだけ読み、100以上のtrain update sample、train sources同士・eval sources同士のGPU/runtimeと各用途のtiming config一致、共通code/model config、dev評価splitを検査する。Colab trainとlocal CUDA evalは異なるGPU/runtimeでよい。各有効run directoryを複数指定する。

~~~bash
python -m src.timing_audit \
  --train-run "$HANDOFF/unpacked/checkpoint" \
  --train-run ${HANDOFF}/unpacked/checkpoint-seed102 \
  --eval-run ${LOCAL_RUNS}/f3/swpl_corr_101 \
  --eval-run ${LOCAL_RUNS}/f3/swpl_corr_102 \
  --out ${RUNS}/f3/timing_audit.json
~~~

出力の`budget_candidates_without_safety_margin`は全source sampleの保守的候補であり自動採用値ではない。各dev eval sourceは実生成要求100件以上を要し、`evaluation_request_p95_max_seconds`は生成要求だけ、`evaluation_loop_mean_max_seconds`はlength failureやJSONL書込を含むloop秒を実生成要求数で割った値である。`resource_measurements.evaluation_sources`には各評価sourceのprocess peak RSS、ロード前のprocess RSS、ロード前のsystem available RAMを参考値として出す。これらはsourceごとの環境依存な資源測定であり、VRAMやsystem-wide peak RAMではない。時間候補・計算予算式には使わない。レポートの`report_sha256`、全source SHA、length failure数、選択理由、GPU runtime/Driveの余裕を人が確認し、`confirmation_budget.timing_source`にreport path+SHA objectを記録する。計画生成CLIはファイルSHA、モデル・実行条件との一致、各source sampleの最低数と候補値より大きな安全余裕があることを検査する。候補の最低条件を満たさない、環境/config/codeが混在、またはtest評価runが含まれる場合CLIは停止する。

予算ガードは合計時間・単一ジョブ時間・指定時の料金を照合して超過見積もりを拒否する。成功表示はPASS_ESTIMATE_ONLYであり、GPUプロバイダの実行許可や実測保証ではない。計測出典の真実性と単価・請求条件は研究者のレビューが必要。設定・lock・コードをcommitし、train/devの監査を終了してから確認計画を生成する。計画hashは実行時に照合される。これは操作ミス防止であり、悪意あるローカル書換えに対するセキュリティ境界ではない。

~~~bash
python -m src.run plan --config configs/f5.json --data ${RUNS}/data --out ${RUNS}/f5_plan.json --execute
# 計画を研究者が承認。以下の承認hashは上の出力値に置換する。
cp configs/confirmation_approval.template.json ${RUNS}/confirmation_approval.json
# 上記JSONを研究者が編集: status=approved、approval_reference、正確なplan_sha256、approved_at_utc (UTC)。承認記録はGit外へ保存する。
python -m src.run data --config configs/f5.json --data ${RUNS}/data --split test --plan ${RUNS}/f5_plan.json --confirm-plan-sha APPROVED_SHA --confirmation-approval ${RUNS}/confirmation_approval.json --execute
python -m src.matrix --config configs/f5.json --data ${RUNS}/data --out ${RUNS}/f5 --plan ${RUNS}/f5_plan.json --confirm-plan-sha APPROVED_SHA --confirmation-approval ${RUNS}/confirmation_approval.json > ${RUNS}/f5_commands.sh
# 承認された予算とジョブ上限内で必要なコマンドだけ個別実行。
python -m src.run analyze --config configs/f5.json --data ${RUNS}/data --input ${RUNS}/f5/eval --split test --out ${RUNS}/f5/report --plan ${RUNS}/f5_plan.json --confirm-plan-sha APPROVED_SHA --confirmation-approval ${RUNS}/confirmation_approval.json --execute
~~~

確認テンプレートは主要4方式に絞った。公式test予定2491例、16draw×20seedでは1,693,880評価要求、20,000 optimizer updates、320,000学習micro forward。32分割×4 arm×20 seedは独立した2,560 shard出力を作る。テンプレートの`eval_shards_per_process=1`では評価CLIも2,560プロセスである。F4で同一環境の実測をレビューした場合のみ、`eval-shards`で複数shardを1プロセスにまとめ、プロセス数を減らせる。総評価要求は変わらない。batchごとのモデルロードを含む時間が`max_job_seconds`内に収まることを実測から確認し、F4でshard数・group size・draw数・必要計算資源を固定する。分割は総要求数を減らさない。F3の実測時間から計算予算を算出し、承認前に必要な条件と抽出数を調整する。確認開始後は変更不可。欠損・OOM・タイムアウトはUNCERTAINまたは実装FAILとして保存し、有利なseedだけを採用しない。H-F1/F2/F3を独立判定。その他の群は探索比較。近重複の疑いはIDと類似度を監査記録に残す。公式testの完全一致重複を検出した場合は停止・計画見直しとし、黙って除外しない。

分割評価では通常 `--shard-index 0..eval_shards-1` を指定する。レビュー済みgroup sizeが2以上ならmatrixは`eval-shards --shard-indices ...`を出力し、1プロセス内で基準モデルを一度ロードして順次評価する。各shardは独立したrun/status/resultsを持ち、batch manifestは共有したモデルhashと完了shardを記録する。処理は1つの協調deadlineを共有し、モデルロードも`max_job_seconds`に含む。batchが失敗したら完了shard成果を保持し、失敗分だけ新しいattemptの出力先で再実行する。乱数は例ID・seed・arm・drawに結び付け、分割番号やbatch構成には依存しない。集計は全分割のデータID・draw・hash・基準重み・同一介入checkpointを照合し、欠損はUNCERTAINとして記録する。同じarm/seed/shardの完了結果を重複させない。

時間ガードはPythonのmicro step・draw境界等で協調停止する。単一CUDA呼び出し、モデル取得、プロセス強制終了を厳密に制限するものではない。外部のハードタイムアウトと課金上限が別途必要。optimizer/RNG/data cursorを含む更新境界state snapshotとbest-effort continuation pathは実装済み。小型CPU人工モデルでの限定一致試験はQwen/CUDAのexact mid-training resumeを保証しない。Qwen/CUDA/Drive上の復元、書込み時間、device topologyは未検証であり、trainerはexact resumeを提供しない。評価は分割単位で再実行可能。

## 6. 実装上の選択と計測限界

- 実際のdown_proj重みを入力ごとに有界摂動。FP32分布、BF16変換後に上限を越える座標は基準値に戻す保守的処理（分布が離散化されるためBF16での周辺・変化率を別検査）。
- initial_support_fraction=.25を初期候補に変更。ランダムな特徴項を除いた支持端点は±.25×摂動上限。これはBF16での過度な丸め消失リスクを減らすための設計変更であり、実機で最適性を検証していない。
- 期待重み対照は「丸め前の期待摂動を求めてから丸める」方式であり、丸め後の実効重みの期待値とは一般に異なる。F1と各評価分割・各課題の最初の有効例に選択128座標/1024点の数値積分診断を追加。BF16のH-F3比較は数値上の成績差と、確率性固有の因果帰属UNCERTAINを区別する。FP32対照も別系列で必要。選択座標の積分診断はモデル全体の誤差上限ではない。
- prompt-onlyの凍結embedding平均を利用。全座標に共有MLPを適用し、8区間非対称分位点、任意の支持範囲、4次元Gaussian copulaを生成する。
- LoRAは同一行列に対するrank 8の独自加算実装（32,768係数候補）。IC-SWPLは33,438係数の設計値。厳密一致ではない。detは不要な相関出力を削除。実測係数数/保存tensor bytesはparameter_counts.jsonへ。
- 学習・推論で同一の実効行列を使用し、生成終了まで再抽出なし。評価drawは別々に採点。gold answerを使うNLL forwardは生成後、同じ実効重みを用い、制御器を再呼出ししない。
- prefill/decodeの同期付きforward時間、制御器時間、CUDA peak memory、回答token NLL、摂動の最初の例/課題の診断を保存。計測フックにはオーバーヘッドがある。FLOPsは対象linearと制御器のdense積和だけの解析推定であり、モデル全体の計算量ではない。
- ベンチマーク性能、実用性、速度、VRAM、学習の収束、確率性固有の効果は未確認。CPU単体検査は実際のQwenの動作保証ではない。
- Colab runtimeでPython/Torch/CUDA provenanceとlockを生成しDrive退避した履歴がある。初回のColab base全体`pip check`は失敗し、overlay-only検査の修正版は同runtimeで未再実行。Qwen重みload、CUDA forward/backward、F1、学習、checkpoint、実験結果は未取得。最後に記録されたWSL CLI ADC `whoami`はexit 0で、研究者が承認accountとの一致を確認した（現時点での再照会はしていない）。専用L4要求は拒否され、IC-SWPL runtimeはない。次のGPU job前には同じ承認accountで認証を再確認し、新規scope・専用runtimeとsetup/preflightを照合する。

## 7. ファイル

準備段階の検査結果と残件は [VERIFICATION.md](VERIFICATION.md) を参照。

src/distribution.py: 実効重み制御。src/data.py: 分割、採点、監査。src/run.py: CLI。src/analysis.py: 対応統計。src/matrix.py: dry-run command generator。src/preflight.py: 依存とGPU検査。src/planning.py: オフライン計算量・予算見積もり。src/guardrails.py: 確認予算・協調時間上限。src/sharding.py: 分割・欠損検査。src/precision.py: 丸め期待値診断。configs/: 初期候補。tests/: offline単体検査。実験出力はruns/（Git除外）。手動操作に限り、--executeなしではモデル取得・推論・学習を開始しない。
