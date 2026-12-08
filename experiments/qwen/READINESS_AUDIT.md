# Phase F 再監査：数値精度・計算予算・分割評価

## 最新状態追記（2026-12-09）

- Local Qwen3-4B snapshotはWindows外部cacheでSHA検証済み。CPU BF16のload-only probeは74.67秒で成功したが、model forward/generationは未実施。
- Windows CPU FP32評価の現在preflightはavailable RAM 25,556,209,664 bytes、per-process commit 15,962,230,784 bytes。raw weight floor 16,120,000,000 bytesに対し、headroom付き要求値17,732,000,000 bytesを満たさず、model/tokenizer/data load前に停止。CPU guard suite 32 tests passed。headroomはfit保証ではない。詳細: `results/local_qwen3_4b_cpu_fp32_preflight_2026-12-09.json`。
- Qwen/Colab GPU F1、profile、学習、local inference/evaluationは未実施。Colabの過去allocation refusalは原因未特定、失敗scopeは失効。新しい明示的なGPUまたはlocal evaluation budgetなしに計算を始めない。
- Colab CLIのread-only usageは111.73 CU/0.00 CU per hourを報告した。`colab sessions`の全体一覧を誤って一度実行した結果は0件で、session固有の照会・接続・変更・停止はしていない。今後、別セッションの一覧や状態を照会しない。
- 2026-12-09にWSL隔離CLIの`colab --auth=adc whoami`を再確認し、exit 0。identity文字列は表示/保存しない。session一覧・既存session status・GPU要求は行っていない。これは認証状態だけの確認で、古い割当拒否や期限切れ計算scopeを更新しない。
- Commit `9f912a4`でWindows CPU lock環境から`tests/test_readiness.py`のBF16/FP32丸め期待値・数値積分関連を実行: 7 passed, 8 deselected, 4.38秒。HF offline、pytest tempはD:外部path、cacheprovider無効。合成座標だけの実装検査でありQwen重み・実データ・GPU・モデル推論の検証ではない。
- 2026-12-09 Windows local storage read-only再確認: C:の空きは0 bytes、D:はHealthyで1,955,997,585,408 bytes free。PowerShellの`TEMP`/`TMP`はD:を指す。既存のWindows CPU evaluation venvとD:上のpinned HF cache snapshot directoryを確認し、revision `1cfa9a7208912126459214e8b04321603b3df60c`内にmodel 3 shard（3,957,900,840 / 3,987,450,520 / 99,630,640 bytes）と付随7ファイルが存在する。これはdirectory/file presenceの確認であり、今回のchecksum/resolver/environment再検査や推論を示さない。評価approvalはなく、C:が満杯のためlocal jobは起動していない。
- 同日、`D:\IC-SWPL-runtime\qwen-win-local-eval-venv`から`src.preflight --backend cpu-windows`を、Python cache/temp/HF/Torch各pathをD:へ指定して呼び出した。呼出し結果からstdout/exit codeを保持できず、後続のprocess照会では対象Python processは見つからなかった。read-only preflightの結果はUNKNOWNとして扱い、PASS/FAILを主張しない。Qwen/Tokenizer/data load、GPU、task evaluationはしていない。
- その後、同じCPU-only preflightをyield 30秒で再実行して結果を取得: exit 0、`pip check`は`No broken requirements found`。Python 3.12.12、Torch 2.6.0（CUDAなし）、Transformers 4.52.4、datasets 3.6.0、NumPy 2.3.5、safetensors 0.6.2、HF Hub 0.36.2。Windows CPU lock SHA-256は`bef5c26d03dc2362ea51c7e31d0d5b78ecd923d036ec1b35d94061aa5183e5b1`。これは依存・lock確認であり、Qwen/Tokenizer/data load、GPU、task evaluation、timing測定ではない。C:は空き0のまま。BF16実モデル実行とlocal evaluationの予算承認は未了。

## 最新実行準備スナップショット（2026-12-07）

> CLI 0.8.1/ADC認証を確認し、研究者承認済みの6時間上限内でG4を一度要求。Colab backendはHTTP 503を返し、要求した固有sessionへのstatusは`Session not found`。runtime未作成、GPU実験なし。scopeと要求記録はGit外の`D:\IC-SWPL-runtime\approvals\profile-20261206T202416Z.json`に保持し、同じscopeを再利用しない。CLIの既定WSL HOMEはread-only。`/dev/shm` HOMEではCLIがbackendまで到達した。別sessionは列挙していない。

- 2026-12-07 storage/cache: C: 0.13 GiB free、D: 1,894.48 GiB free（Windows volume health Healthy）。WSL `/tmp`は`EROFS`。D: temporary write/read/deleteは成功。pinned Qwen3-4B snapshotのindexは3 shardを参照し、shard 1 (3,957,900,840 bytes)と3 (99,630,640 bytes)のみ存在。shard 2は欠落、2,546,528,822-byte `.incomplete` blobがある。cacheはloadableでない。download/loadは未実施。
- 次の実行条件: HTTP 503原因（Colab利用規約またはcapacity）の解消を研究者が確認し、新scope承認後、専用runtimeを一度要求する。同じGPUへの反復request、無承認fallback、session一覧照会は行わない。

## 2026-12-06実行準備スナップショット（履歴）

> 2026-12-07追記: 上記は当時のsnapshot。直近のWindows読み取り専用照会ではC:空き259,895,296 bytes、D:空き2,023,219,228,672 bytes。WSL homeの`EROFS`とHF cache走査の`EIO`は未解消と記録されており、4B cache内の不完全blobから完全snapshot/loadabilityを推定しない。GPU/Colab実験は未起動。詳細な継続条件は[`PROGRESS.md`](PROGRESS.md)の2026-12-07節。

> 実験前の計画更新: Notebook 03のminimum stageはF1→minimum profile→10-update trainingの7,200秒job予約。通常F3 profileはその完了とローカル評価レビュー後の別scopeへ延期し、後段の専用承認経路は未実装。guardrail・ledger・notebook同期のWindows CPU fixture検査は80 passed / 57.75秒。これはColab/GPU/Drive実行の証拠ではない。

> 2026-12-07後段CLI準備: 通常F3 profileとseedごとの5-arm train ledger/command generatorを追加。profile+3 seed scopesの候補総上限は24時間、job予約12.5 GPU時間。これは静的scope算術であり未承認・未実測。通常F3専用Notebook 06を追加したが静的検査のみで未実行。SFT/通常ローカル評価scopeは未完成。

- WSL/host storage gate (read-only, 2026-12-06): C: had 262,283,264 bytes free (~250 MiB), while D: had 2,023,225,503,744 bytes free. WSL `df` showed 899,325,333,504 bytes available on `/`, `/home/user`, and `/tmp`, but CLI log creation failed with `EROFS`, and a cache traversal returned `EIO`. Treat WSL home/tmp as unwritable despite guest free-space output. The HF cache directory for the pinned Qwen3-4B revision totals 6,620,005,624 bytes and contains a 2,546,528,822-byte `.incomplete` blob; no complete snapshot or loadable model is verified. Cache contents were preserved. Do not download/continue the model or stop/move/compact WSL until storage is healthy and the researcher's other workload can remain uninterrupted.
- 現行状態: 6時間Qwen3-4B scopeはL4割当拒否で失効し、現在の有効なGPU予算承認/IC-SWPL専用runtimeは確認されていない。scope値・開始値・ledgerは再利用しない。別学習sessionは照会しない。historical Colab枠21,600秒のGPU job予約は9,000秒、shutdown reserveは900秒、残るsetup/download/overrun allowanceは11,700秒（所要実測なし）。ローカル4評価の予約は別途10,800秒でColab runtime/CUには含まれない。GPU jobとローカル評価を逐次合算すると19,800秒で、shutdownを加えれば20,700秒。単一6時間end-to-end枠と解釈するとsetup等に残るのは900秒しかなく、成立根拠はない。旧scopeは失効し実行可能な時間見積もりではない。
- 確認判定を監査し、seed間統計成分を計算できる最低2とPASS/FAILを許可するseed下限が混同されていた。confirmation `read_config`はplanに入る`minimum_decision_seeds`（2..全seed数）を必須にし、test analyzerはその値を判定関数へ渡す。templateは暫定20。既存2/5/10/20 seed合成結果では10対20を識別できず、この値は確定済み統計設計ではない。焦点testはCPU fixtureで4 passed。Colab/test-dataなし。

- WSL local evaluation pathを再監査し、CPU FP32 extended-deadline reservationの固定2700秒不整合、dev eval approval provenance欠落、RUNBOOKの不存在training config参照を修正。ローカルCPU全suiteは281 passed / 31.69秒、compileallとdiff check PASS。
- `local_minimum_dev_eval` scopeでは全4 armへ同じjob deadlineを保存し、完了runの`run.json`/`environment.json`/`summary.json`でCPU・FP32・deadlineを照合する。deadlineの実測値はなく、scope自体の新規研究者承認が必要。
- WSL hardware snapshotは[`results/local_eval_readiness_2026-12-06.json`](results/local_eval_readiness_2026-12-06.json)を参照。Qwen3-4B未取得、checkpoint未着、GPU/Colab実機処理・学習・評価なし。これはCPU fixture検証で、local real-model CPU/GPU統合の合格を意味しない。

## 後続スナップショット追記（2026-12-06）

- 固定WSL CLI `google-colab-cli==0.8.1`のversion/new helpをread-only確認。GPU request choicesはT4/L4/G4/H100/A100、利用可能性はColab tierによる。Google Cloud G4 familyはNVIDIA RTX PRO 6000 Blackwellを採用し、Google Cloud machine shapesのGPU memoryは12/24/48/96 GB。Colab G4割当がどのshapeを使うか、アカウントの権利、料金、runtime CUDA/PyTorch適合は未確認。
- G4をQwen3-4Bの候補GPUに追加した。前回L4割当拒否はG4可否の証拠ではなく、期限切れ予算scopeは再利用しない。GPU要求、session一覧/status、他学習session操作、CU使用は行わず、次回は新しい明示budget scopeと専用runtimeで実GPU名/VRAMを照合する。
- setup/runtime provenanceにCUDA compute capabilityを追加し、F1/profile hardware identityとtiming sourcesで比較する。RTX PRO 6000 BlackwellはNVIDIA表でCC 12.0。Colab runtime未割当のためTorch/CUDA kernel compatibilityは依然として未検証。関連fixture suites 82 passed。
- 根拠は[Colab CLI official README](https://github.com/googlecolab/google-colab-cli#quickstart)と[Google Cloud G4 specifications](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines#nvidia-rtx-pro-6000-blackwell-gpu)。本記録はCLI機能とGCP機種仕様であり、Colab実機に関する実測ではない。

## 現行スナップショット（2026-12-06、文書同期前の基準HEAD `d8dad7cec96559434d340f78614f5cfaa40309d9`）

- 最新のQwen CPU/fixture suiteは255 passed / 28.76秒。`compileall`もPASS。Qwen重み・実験データ・CUDA/Colab runtimeにはアクセスしていない。
- ADC `whoami`成功とaccount一致は最後に記録された検証で、このsnapshotでは再確認していない。専用L4 allocationは拒否、要求名statusは`Session not found`。既存の別学習sessionには触れていない。拒否済みscopeは再利用しない。
- 学習開始前の準備継続中。現行`src/run.py`変更を含むため、training code SHAに紐づくF1、GPU profileと最適化判断は未実施。Colab overlay lockの実環境再検査も未完了。
- この監査文書の後続日付入り記録は当時の履歴であり、認証・割当・test件数の現在値は本節とルート`PROGRESS.md`を参照。

## 2026-12-06 現行状態（実装commit `e5623f5`、2026-12-06監査時点）

- 実装commit `e5623f5`はGitHub mainへpush済み。確認用testアクセスの研究者承認sidecarを実装済み。承認記録自体は未作成。testデータは読んでいない。
- Git管理されたColab dependency/runtime lock三点は存在する。ただし前回Colabの全環境`pip check`はbase package競合で失敗し、overlay-only checkへ変更後のColab再実行と新runtime provenance一致は未確認。よってColab環境再現ゲートは未達。
- WSL Python 3.12.3 / PyTorch 2.6.0+cu124 / Transformers 4.52.4で最終全suite 247 passed。これはCPU/fixture検査であり、Qwen重みのload、CUDA forward/backward、F1、profile、学習、ローカル実モデル生成・評価の証拠ではない。
- 今回WSLのColab CLI `whoami`を起動したが、OS keyring integration moduleがなくauthorization-code promptで中断した。code入力・credential保存なし。Colab identity/session一覧は未確認で、別runtimeには触れていない。ユーザーの別学習sessionや現runtimeには接続・照会・停止していない。
- 2026-12-05起点の4時間計算scopeは期限切れとして記録されている。GPU/CUを使う実行には新しい明示承認が必要。既存プロフィールは測定設計で、最適条件は未選択。実機検査と結果がないためQwen移植の仮説はUNCERTAIN。ローカル評価matrixはhandoff checkpointの主要artifactが存在しない場合にコマンド生成を拒否する。

## 2026-12-06 現行差分の追記

- 確認計画SHAだけではtest data準備・test評価・test解析を実行できないよう、完全一致SHAを含む研究者承認sidecarを追加。承認参照・SHA・UTC日時を各確認runの`run.json`へ保存する。これは操作ミス防止と追跡記録であり、手動アクセスや偽造ファイルを防ぐセキュリティ境界ではない。
- Notebook 04はtrain/devのみから候補計画を生成し、承認を作らない。Notebook 05、matrix、data/eval/analyze CLIは別途作成された承認sidecarを要求する。承認記録は作成しておらず、公式testにはアクセスしていない。
- handoff/guard関連suite 37件PASS、全suite 247件PASS / 26.09秒。handoff検証→展開→local eval matrix出力のsynthetic integration fixtureを含む。commit `1502f2a`。Qwen/Colab/GPU実機は未検査。
- GPU/Colab、Qwen重み、Drive、test rowsは未確認・未実行。F1、CUDA profile、最小学習、ローカル実モデル評価、独立確認の実行可能性は未証明。

2026-12-06 JST再確認。状態: 準備・オフライン単体検査のみ。本実験は未実施。既存パイロット成果は変更していない。履歴の認証・割当記録は当時のsnapshotとして保持し、現状は本書末尾「2026-12-06 現在状態の追記」を参照。

## 2026-12-06 現在状態の追記（repository HEAD `a9a4f64`）

- `main`と`origin/main`は`a9a4f64d775ca30ac8512aa422079c511bba31d5`で一致し、snapshot取得時の作業ツリーはclean。直近のQwen全fixture suiteはソースcommit `9888403`で229 passed / 26.01秒。`a9a4f64`は進捗記録だけの変更で、解析ソースは変わっていない。
- 最新履歴のColab認証記録（`f5fad80`）ではWSL/Windows ADC credentialsなし、OAuth2はコード入力前に中断。これ以降に認証状態を照会していないため、現時点のCLI認証・identityは未確認。session一覧/status/接続/停止も今回照会していない。別研究のruntime状態は未知として扱う。
- 2026-12-05開始の4時間scopeは期限切れ。Notebook 03の14,400秒総枠/9,000秒job枠は以前のscopeを実装した上限値であり、現在の承認ではない。再利用・起点リセットは禁止。新規実行前に研究者の新しい明示承認が必要。
- 事前profileは16条件×2測定と条件ごとのwarmupを行う設計（最大48 optimizer updates/profile）。GPUで実行・測定した実績はなく、最適chunk/backendは未選択。Colab runtime/Drive lock・preflightの現行環境一致、Qwen load・CUDA forward/backward、F1、profile、学習、Qwen生成、ローカル実モデル評価、独立確認は未確認または未実施。
- 今回はrepository文書のみを確認・追記した。Colab CLI、Google Drive、model/data download、GPU、test splitにはアクセスしていない。

## 監査対象HEAD `41499ba`時点の実行ゲート要約（2026-12-06）

- 作業ツリーは`main` / `origin/main`一致でclean。Qwen CPU/fixture suiteの直近記録は216 passed、checkpoint monitor専用suiteは8 passed。これらは実Qwen/CUDA/Colab実行の証拠ではない。
- Colab認証は未確認。Windows ADCと隔離WSL CLI ADCの`whoami`はcredentialsなし。OAuth2 browser-code flowは入力前に中断され、認証済みidentity/tokenは得ていない。認証コードをチャットへ送らず、対話PowerShellで完了後に`whoami`のidentityだけを照合する。
- 2026-12-05 18:29:19 UTC開始の4時間承認scopeは期限切れ。予算起点をリセットせず、GPU runtime要求、モデル/データ取得、GPU計算をしない。新しいscope/予算承認が必要。別学習sessionの一覧・status・接続・停止には触れない。
- 前回Colab setupはoverlay install後の全体`pip check`がColab base package競合で失敗し、修正版はoverlay-only checkへ変更済み。ただし修正版setup/preflightをColab上で再実行していない。旧runtime由来のColab lock三点はcommit `643899b`に回収済み（lock SHA-256 `9cca1a15a6fd019c0ec5f356cf519d2f4549aab12e32810fabe9ba48bd8aa7f7`、Python `3.13.16`、Torch `2.14.1+cu130`、runtime provenance SHA-256 `36847ab0462012931fb95e9b944cd3219fde4f548755db5c322708982b05bbc0`）。ただし現在割当てられるruntimeとの互換性とoverlay-only preflightは未確認のため、環境再現ゲート未達。
- Qwen重みのload、CUDA forward/backward、F1、train-only profile、10-update学習、Qwen実生成、local real-model評価、独立確認は未実施。実機checkpoint・仮説判定結果はない。
- 再開順は、承認済みidentityで`whoami`確認 → 新しい明示的scope/予算承認 → 専用GPU runtimeの可用性と割当を確認（他sessionには触れない） → setup/lock/preflight → F1 → minimum/F3別profile → profileレビューと選択設定commit → 承認範囲内のminimum学習。GPU実行前の実験最適化は準備済みだが、最適chunk/backendは実測前のため未選択。

## 1. 有限精度の注意

変数表（モデル内部の係数はSI単位1、スカラー、入力固定）:

| 記号 | 意味 | 定義域 |
|---|---|---|
| w0 | 基準重み | 実数 |
| a | 摂動絶対上限 | 非負実数 |
| D | 連続な摂動確率変数 | [-a,a] |
| T | dtype変換とcap処理を含む実装の写像 | 実数→表現可能な重み |
| mu | 摂動の期待値 E[D] | [-a,a] |
| U | 一様分位点乱数 | [0,1] |
| Q | 有界分位点関数 | [0,1]→[-a,a] |

実際に使う確率的重みはT(w0+D)。決定論的mean armはT(w0+mu)。Tは非線形であるため一般にE[T(w0+D)] != T(w0+E[D])。単位は両辺とも同じモデル重みの無次元量。

構成例: w0=1（BF16）、a=.01、Dは[0,.007]一様。mean armの丸め前重み1.0035はBF16で1へ丸められる。一方、確率抽出重みは約44.20%が1.0078125へ丸められ、実効期待摂動は0.00345278となる（理想平均0.0035）。65,536点中点積分と閉形式値の差をCPUテストで検査した。FP32同条件では変化確率0.999985、丸め後期待値と理想平均の差1.1e-10、mean pathとの差1.5e-8。いずれも単一座標の数値診断であり、Qwen実測や一般の誤差上限ではない。

src/precision.pyは選択座標の丸め後の期待値とmean armとの差、変化確率、最大変化、積分解像度差を記録。F1と評価時の各分割・各課題の最初の有効例に適用。サンプル選択に正解は利用しない。推論の一回抽出を置き換えない。H-F3のBF16比較で純粋な確率性固有の寄与はUNCERTAINとして区別する。CPUではBF16とFP32の合成精度対照を検査済みだが、Qwen実機の層全体に対する丸め・勾配・学習影響は未検証。

支持範囲初期化: 8区間の初期logitを0、両余白logitをlog(4*(1-f)/f)とする（fは初期支持割合、0<f<1）。特徴項を無視するとsoftmax分母は8+8*(1-f)/f=8/f、余白質量は各(1-f)/2なので節点の両端は±f*a。初期候補f=.25、旧実装相当は約.0263。分布形状・相関の学習自由度は維持する。これは丸め消失のリスクを減らすための暫定変更であり、学習効果は未検証。alpha=0の場合は元の重みを厳密に返す（FP64の参照も修正）。

## 2. オフラインの計算計画

変数表（SI単位1の整数カウント）: S=学習seed数、N=各arm/seedの評価例数、R=確率的armの抽出回数、C=確率的arm数、D0=決定論的arm数、P=学習arm数、K=optimizer updates/arm/seed、B=勾配累積。S,N,R,K,Bは正整数、C,D0,Pは非負整数。評価要求数=S*N*(C*R+D0)。学習micro forward数=S*P*K*B。回数は無次元。評価に加えて各要求で最大1回のNLL forward。早期EOS、長さ失敗で実際のforward回数は減る。

| 構成 | 学習micro forward | 評価要求 | 目的 |
|---|---:|---:|---|
| f3.minimum.json | 40 | 384 | 1 seed・10 updates・主要4群の開発検査 |
| f3.json (SFT除外) | 24,000 | 15,360 | 3 seeds・通常対照群 |
| f5.template.json (test予定2491例) | 320,000 | 1,693,880 | 20 seeds・主要比較の確認候補 |

全て設計上のカウントで実測速度ではない。32分割の確認テンプレートで確率的群の最大1 shardあたり1248要求、計2,560個の独立shard成果物。テンプレートはgroup size=1なのでdry-run時の評価CLIプロセス数も2,560。レビュー済みgroup sizeを2以上にすれば複数shardを1プロセスで処理できるが、総要求数は同じであり、モデルロードを含むプロセス時間は未測定。F4で実測に基づき設定固定。確認テンプレートは予算nullで起動不可。

対象行列3,145,728係数のFP32テンソル単体12 MiB、BF16単体6 MiB。chunk=65,536では25特徴のFP32テンソル単体6.25 MiB、16隠れ単体4 MiB、14logit単体3.5 MiB。モデル・optimizer・autograd・KV cache・その他workspaceを含まないため、加算してピークVRAMと主張しない。計算予算はsrc/planning.py、承認前の見積拒否はsrc/guardrails.py。

## 3. 研究上の整合性

評価の分割・結合は同一データ・同一設定・同一seed・同一arm・同一checkpointで検証する。H-F2/F3介入は同じ相関checkpointでなければ拒否。主要4群の基準重みhashも一致させる。確認時のbackend情報を照合。欠損・未完了の分割を成功として扱わない。実測時間を含む予算ゲートがなければ確認planを発行しない。協調タイムアウトはハード停止・課金上限を代替しない。optimizer/RNG/data cursorを含む更新境界snapshotとbest-effort continuation CLIは実装済み。CPU人工モデルの限定試験では一致したが、Qwen trainerはexact mid-training resumeを提供せず、bitwise/trajectory一致を保証しない。Qwen/CUDA/Drive上の復元・I/O・device topologyも未検証。

## 4. 残件

1. CLI経路は固定WSL venvのGoogle Colab CLI 0.8.1。最新`whoami`はOS keyringにOAuth tokenがなく、ブラウザcode flow待ちで中断したため現在identity未確認。研究者の承認accountと`whoami`が一致するまでsessionを作らない。他学習session一覧やその状態は照会しない。2026-12-05の専用L4作成要求は`Allocation refused (precondition failed)`で拒否され、要求名のstatusは`Session not found`。可用性変化まで再試行しない。したがってIC-SWPL runtimeは確保されず、Qwen/CUDA実験は未実施。前段階CPU-only Drive mount sessionの監査・停止は過去の履歴であり、L4割当拒否を覆すものではない。
2. 対象Colab runtimeのhash lock生成、Transformers/Qwen統合、F1数値/VRAM/時間検査。外部boxはディスク不足、ローカルCPU containerは外部package取得不可。
3. F3実測後のF4予算確定。20 seedsは候補であり統計的検出力の保証ではない。configは少なくとも2 seedを要求するが、個数は実測予算・追加校正・検出力評価から開発終了後、test閲覧前に固定する。確認例数・効果異質性を模した2/5/10/20 seed感度校正では2 seedの被覆が大きく不足し、5 seedも名目95%未満、10/20 seed間は300反復では判別不能だった。詳細値とMonte Carlo誤差はPROTOCOL/seed_count_power_sensitivity*.json参照。旧percentile CIにnull undercoverage傾向があり、主要CIをvariance-components Satterthwaite-tへ変更。共有example効果をseed間変動と混同していた項を修正し、確認候補例数・異質性の合成校正を再計算した。null 500反復で95%/97.5% CI coverageが94.6%/96.6%、null exclusionが3.2%/1.6%。効果5%/7.5%各300反復のcoverage・PASS率をPROTOCOLとresults JSONへ保存。限定Bernoulli条件で、MC誤差・分散境界・欠損・他の効果構造を含む保証ではない。追加条件の校正と統計レビューは確認計画承認前に残る。
4. F-C共同学習、多層、H-F4機能容量、Qwen/CUDA/Driveでの長時間resume stress testは別段階。

## 固定Qwen revisionとattention候補の静的照合（2026-12-05）

`Qwen/Qwen3-0.6B`の実験revision `c1899de289a04d12100db370d81485cdf75e47ca`から軽量`config.json`のみを取得して確認した。`use_sliding_window=false`、`sliding_window=null`、`max_window_layers=28`であり、現行profileの`sdpa`/`eager`切替にsliding-window由来のマスク差はない。これはrevision固定の設定JSONの確認であり、重みをloadしたforward/backward、Transformers環境統合、CUDA性能/VRAM、Colab実測の代わりにはならない。実機受入とprofile選択は未達。

[RUNBOOK](RUNBOOK.md) / [検査記録](VERIFICATION.md)

## 現在状態再監査（2026-12-05）

- 最新固定CLI 0.8.1の`whoami`はOS keyringからtokenを読めず、認証code入力を求めたため入力せず終了。認証済みidentity・専用sessionは確認されていない。通常PATHのCLIは0.8.0なので、専用venvの絶対パスを使う。
- RUNBOOKはアカウント確認をruntime作成より前に置き、`colab sessions`や既存sessionの`status`を実行しない。L4作成拒否は可用性が変わるまで再試行しない。認証、session作成、GPU実験のいずれもこの再監査では行っていない。
- 4時間の承認記録と固定累積budget ledgerは実装済み。ledger/job deadlinesは協調制御であり、Colab provider hard-stopではない。専用L4割当も保証されない。
- optimizer updateごとのatomic checkpoint、checksum、RNG/optimizer/data cursor/log境界、shutdown auditは実装済み。Qwen人工CPU fixtureでcheckpoint/resumeとNotebook同期回帰43件PASS、別途Qwen全CPU/fixture suite 189件PASSの記録がある。Colab Driveでの永続性・readback・別runtime復元、Qwen実機checkpointは未確認/未取得。
- 残る次段階は、研究者のCLI OAuth同意、承認済みaccount確認、利用可能な専用L4の確保、対象runtime依存lock生成、F1→profile→minimum trainingの順である。training checkpoint監査が通るまでruntimeを終了しない。task評価はlocal-cudaで行う。

## 2026-12-05 追加準備監査

- 現在の準備コードでは、Qwen実機検査・学習・生成・task評価を実行していない。local CUDA preflightは通るが、それはローカル評価用RTX 4060の属性と依存関係の確認であり、Colab Qwen/CUDA統合の証拠ではない。
- 上記は専用L4割当拒否より前のread-only snapshotであり、現在のsession inventoryを示さない。その時点ではWSL Colab CLI ADC認証が有効で、CPU-only `automation(drivemount)` sessionは所有者・用途が不明のため操作しなかった。CLI認証、GPU runtimeの利用可能性、計算承認は別条件である。研究者の別学習sessionは照会しない。
- profileの測定入力は、従来のeligible train例からの単純無作為抽出ではなく、prompt+target全系列長のequal-rank strataから1例ずつseed固定で抽出するよう変更した。特にminimumの4 micro-forwardが似た系列長に偶然偏るリスクを下げ、候補間の同一入力ペアリングは維持する。test専用15件、全Qwen CPU/fixture suite 153件、compileallがPASS。これはprofile sample設計の改善で、Qwen実機速度・VRAM測定ではない。
- profile result schemaを4へ移行し、`length_stratified_full_sequence_v1`をprofile artifactに必須化した。schema 3以前または未知sampling methodのartifactはprofile decision validatorで拒否する。関連43 testsと全153 CPU/fixture testsがPASS。
- Official-test-free offline planning with only the planned count argument (2,491) reconfirmed the f5 template workload: 1,693,880 eval requests, at most 54,204,160 generation forward calls, 2,560 eval processes at group size 1, 20,000 optimizer updates, and 320,000 training micro-forwards. The template's confirmation budget is null, so time and cost remain unestimated and the run remains non-runnable. No test file or provider was accessed.
- 最適化結果は未確定。次の実機ゲートは承認されたColab GPU上のF1、続いて同一runtimeのminimum/F3 train-only profileである。Notebook記載の6,300秒は協調deadlineの合計にすぎず、model/data setup、load、deadline overrunを含む実行時間・費用上限ではない。これらを含む明示的計算上限が承認されるまでGPU実行を開始しない。


2026-12-05: Profile selection gateをschema 5へ更新。2回のpaired timingが基準の観測range/medianを双方で超えること、peak reserved VRAM <= 90% total VRAM、数値レビュー記録をtrain gateで検査する実装を追加。実測profileは未実施で、最適設定は未選定。

## 2026-12-05 最新Colab CLI状態（bbd3a35以降）

- 専用WSL venvの`colab --auth=adc whoami`でADC tokenが有効であること、および以前に研究者が承認したアカウントであることを確認した。識別子は公開・commitしない。過去の「keyringにtokenがなくidentity未確認」という項目は当時のsnapshotとして残す。
- `colab sessions`、既存sessionへのstatus照会・接続・停止は行っていない。Colab runtime作成、GPU、モデル/データ取得、学習、Qwen checkpoint作成も未実施。
- GPU allocation拒否からの再試行可能性は確認していない。実験を開始しておらず、別学習sessionへ影響する操作もしていない。最新コードは学習CLI終了時に`checkpoint_audit.json`を生成し、停止前Notebookセルでも独立再監査するが、いずれも実Qwen/Colab/Drive上では未検証。


## 現在状態再確認（2026-12-05, CLI read-only）

- 専用WSL venvの`colab version`は0.8.1。`colab --auth=adc whoami`は研究者が承認したidentityを返し、tokenが有効期限内であることを確認した（個人メールアドレスは記録しない）。この確認は既存のL4割当拒否が解消した証拠ではない。
- `colab new --help`はL4を要求できることを示すが、現在の割当可用性は確認していない。`colab sessions`・既存sessionのstatus/接続・stop・runtime作成は行っていない。前回の`Allocation refused (precondition failed)`以降、専用GPUを要求していないため、Qwen/Drive上の実験・学習・checkpointは依然として未実施/未作成。
- 直近HEAD `5e91002`で、停止前terminal checkpoint auditと、強制終了後の明示確認・独立予算によるfailed-ledger recoveryを追加。WSL全CPU/fixture suite 200 passed。これはColab Driveのdurabilityまたは実機Qwen checkpointを検証しない。


## 現在状態再確認（2026-12-06, HEAD `d24c405`）

- `main` HEAD `d24c405`とorigin/mainが一致し、作業ツリーclean。
- この監査snapshotを記録する文書同期commit `75166e3`はcode変更を含まない。
- 隔離Colab CLI `/home/user/.venvs/ic-swpl-colab-cli/bin/colab` version 0.8.1でADC `whoami`をread-only実行。以前承認されたGoogle identityと一致しtoken有効。通常PATHの`~/.local/bin/colab`は0.8.0なので、runtime操作を行う場合は隔離CLIを使う。個人メールは記録しない。
- `colab sessions`、session status/接続/stop、runtime作成、GPU availability APIは照会していない。前回のL4 allocation refusal以後にavailability changeがあるとは確認できていないため、割当を再試行しない。ユーザーの別学習sessionへ操作なし。
- Colab target-runtime lockである`requirements.lock`、`requirements.lock.python.txt`、`requirements.lock.runtime.txt`はすべて存在しない。Notebook 01は実際のColab runtime上でoverlayを解決し、base PyTorch/CUDA/Python ABI provenanceを保存する設計。runtime lock取得とreviewed commit前に再現環境ゲートを通過したと扱わない。
- `src.checkpoint_watch`はmatrix出力train commandへ組み込まれ、CLI checkpoint auditと独立restore auditの全provenance/recovery fields一致を必須化した。WSL CPU/fixtureの全suiteは直近 full runで206 passed、以降checkpoint/resume suite 35 passed、monitor専用suite 7 passed。これは実Colab/Drive耐久性、Qwen/CUDA実機統合、学習動作の証拠ではない。
- F1、profile、最小学習、Qwen実生成、local real-model evaluation、独立確認はいずれも未実施。Qwen実験checkpoint・Colab lock・仮説を判定する経験的データは存在せず、H-F1〜H-F3は`UNCERTAIN — 未実施`のまま。公式testは未取得・未閲覧。
- 当該snapshot時点の判定: **実験開始ゲート未達（専用runtime未取得・Colab lock未生成）**。前回allocation refusal後のavailability changeは未確認のため、拒否状態のまま再要求しない。可用性が変化した証拠が得られた後、別sessionを照会せずに専用runtimeを取得し、Notebook 01でlock/provenanceを生成・review・commitする。そのclean revisionからF1→profile→最小学習へ進み、watcherとNotebook停止前監査を実機確認する。後続のlock回収と現状は、本節末尾の2026-12-06追記を参照。

## 2026-12-06 現状追記（検証対象code HEAD `8c8a106`）

- 上記`d24c405`時点の「lock未生成」は、その時点のsnapshotとしてのみ正しい。その後、Colab L4上で作成した三点lockはDriveから回収されcommit `643899b`に保存された。現在のfile SHA-256: lock `9cca1a15a6fd019c0ec5f356cf519d2f4549aab12e32810fabe9ba48bd8aa7f7`、Python provenance `02e735b3dfe1c32833eb550b7ff8ffa17f5f2bc3fa1e7bae61a8f5a3883ce398`、runtime provenance `36847ab0462012931fb95e9b944cd3219fde4f548755db5c322708982b05bbc0`。記録環境はPython 3.13.16 / PyTorch 2.14.1+cu130 / CUDA build 13.0。
- setup初回実行とlock生成は実機で行われたが、Colab base packageを含む全体`pip check`が失敗。overlay-only check/preflightへの修正はWSLで検査済みで、実Colabでの再実行、現在runtimeとのprovenance照合は未実施。従ってColab再現環境ゲートは未達。
- HEAD `8c8a106`のWSL全Qwen CPU/fixture suiteは216 passed / 26.17秒。monitor専用suiteは8 passed。CUDA・実Qwen重み・Drive耐久性を検証していない。
- OAuth identityは未確認。2026-12-05 18:29:19 UTC開始の承認4時間scopeは期限切れ。専用GPU runtime作成・モデル/データ取得・GPU計算は新しい明示的予算承認まで行わない。他学習sessionの一覧・状態照会・接続・停止も行わない。
- Qwen load/F1/profile/minimum training/local real-model evaluation/独立確認は未実施。仮説は経験的証拠不足のためUNCERTAIN。

## 2026-12-06 runtime lock再同期の改修（code HEAD `fffbf46`）

- 追跡済みlockのruntime-specific再生成後、colab cloneが更新を拒否する経路を修正。新lock三点がfetched `origin/main`と完全一致し、Drive archiveにも全三点一致で保存済みの場合のみ、未stagedのlock worktree変更を旧index版に戻してfast-forwardできる。staged/unrelated/partial/mismatched filesは拒否する。
- `tests/test_colab_sync.py`: 21 passed。全Qwen CPU/fixture suite: 218 passed / 29.48秒。`bash -n setup_env.sh`、`git diff --check` PASS。Colab/Drive FUSE実機検証は未実施。
- これにより既存lockからの初回installとruntime変更後lockの同期経路をfixtureで検査したが、Colab runtimeの再lock・修正版preflight、Qwen実機F1は未完了。承認された旧scopeは期限切れのままで、GPU操作をしていない。

## 2026-12-06 lock re-resolution操作の追加（code HEAD `9a6f5df`）

- Notebook 01に既定OFFの明示opt-in cellを追加し、runtime mismatchを確認した場合のみ旧lock三点をDriveへ退避・SHA再照合した後Colab cloneから除く。元のGit checkout/commitには変更を加えない。partial lock、archive不一致、途中書込み`.uploading`は失敗として保持する。
- 同期/退避suite 23 passed、全suite 220 passed / 30.32秒、shell構文/diff check PASS。実runtime mismatchの再resolve・Colab preflight・Drive再読は未実施。既存lockの完全性をfixtureで検査したがDrive remote durabilityは未確認。
- Colab認証と新しい予算承認がないため、GPU実験開始ゲートは引き続き未達。

## 2026-12-06 lock refresh end-to-end test（code HEAD `e76bec4`）

- bare Git remote fixtureで旧lock archive・再resolve・commit・新archive・Colab clone syncを連結し、24 sync/refresh testsと221件full CPU/fixture suiteがPASS。旧archive保持と同期後clean treeを検査。後日、archive-helper testsの重複定義2件を削除して再実行し、24/221件のPASSを再確認（27.58秒）。
- このfixtureはローカルfilesystem上のみ。Colab allocation、Google Drive copy/rename/readback durability、実runtime dependency check、Qwen/CUDA F1を検証しない。OAuth認証と新予算承認は未確認/期限切れ。


## 監視器wait最適化後のCPU再検査（2026-12-06）

- `src.checkpoint_watch`のpoll loopを固定`sleep`から子process `wait(timeout=...)`へ変更。worker終了時は直ちにjoinし、継続中はtimeoutをpoll周期と協調deadline残量の最小値に抑える。deadline直後にSIGTERMし、SIGTERM後は最大1秒周期でterminal化を監視。
- WSL全Qwen CPU/fixture suite 208 passed in 102.28s、monitor専用suite 8 passed、`compileall` PASS。synthetic fixtureがwait timeoutと終了wakeを確認する。
- Colab GPU/Driveでの実時間・SIGTERM挙動、remote checkpoint durabilityは未検証。Colab lock 3ファイル、専用runtime、Qwen実験checkpointは依然存在しないため、実験ゲート判定は変更なし。
- 追加のWindows CPU検査では `tests/test_checkpoint_monitor.py` が8 passed / 14.50s / exit 0。専用pytest basetempを使ったローカルfixture検査であり、Colab実行・Drive永続性・GPU処理の証拠ではない。
- Notebookのbest-effort resume previewが監視器を迂回する直接train argvを出していた点を修正。現在は承認済みcommand budget以下のconfig deadlineを検査し、`src.checkpoint_watch`を外側に置く。関連preview gate/fixture testは個別PASS。全同期suiteはWindows temp/I/O遅延で未完了のためPASS扱いにしない。修正はローカルのコマンド生成検査のみで、Colabでのcheckpoint/Drive実機検証ではない。
- 停止前Notebook監査も強化し、CLI `checkpoint_audit.json`とwatcher `checkpoint_watch.json`のPASSを必須化。Notebookで新規再計算したaudit結果が両記録のterminal state、checkpoint/log hash、step、provenance/recovery fieldと一致しなければ停止条件を満たさない。異常fixture（CLI失敗、watcher欠損、hash不一致）を含む停止監査test 1件PASS。これはfixture上のfail-closed動作で、Colab/Drive耐久性の証明ではない。

- 停止監査に強制終了後のbest-effort source recovery分岐を追加。通常runのCLI+watcher監査必須は維持し、両記録が無い場合だけ、failed sourceかつ `source_runtime_termination_confirmed=true` を持つpassed recovery auditとのfresh parityを要求する。再開先は通常監査を要求。fixture test 1件PASS、Colab/Drive実復旧は未検証。

- 2026-12-06に[Google Colab runtime version FAQ](https://research.google.com/colaboratory/runtime-version-faq.html)を確認。Colabは標準runtime内のライブラリ/バイナリを頻繁に更新し、既定のlatest runtimeを使ってNotebook内で必要なlibrary versionsを導入するよう案内している。ページのpast-runtime一覧は実際の割当runtimeを示さない。01_setupは実Python/OS/base Torch/CUDA/GPU/VRAM/driver/BF16/RAM/diskを記録後、同一runtimeでoverlay lockを解決する設計で、setup regression test 1件PASS。現時点でColab lock 3ファイルと専用runtimeは不在のため再現環境ゲート未達。

- 2026-12-06: 隔離Colab CLI 0.8.1でread-only `whoami`を行い、以前承認されたGoogle identityと一致・token有効（残り59分）を確認。ユーザーの他sessionは照会せず、専用L4 `colab new`を一度要求。scope start Unix `1796495359`を要求直前に記録したが、provider HTTP 503でallocation拒否、runtime未作成。F1/data/model download/profile/train/checkpointなし。別acceleratorやsession一覧照会、再試行はしていない。4時間承認の経過時間をbudgetから差し引き、start timestampをリセットしない。

## Colab専用L4実runtime setup検査（2026-12-05 UTC）

- CLIで割当済みの専用runtimeはL4/Standard、VRAM 23,034 MiB、NVIDIA Driver 580.82.07、CUDA 13.0、Python 3.13.16、PyTorch 2.14.1+cu130。Colab Drive authorization後、`/content/drive` mount成功。`/`は236 GiB、Driveは236 GiB中12 GiB使用と観測。CPU RAM値は未取得。
- 引き継ぎcommit `0ce3edc`のNotebook 01を実行。最初のlock resolverは`ensurepip`欠如により`python3 -m venv`で失敗し、lockは一つも生成されず、後続のarchive cellもFileNotFound。Qwen/data/model取得・CUDA model load・F1/profile/trainなし。
- Runtime内の`python3 -m pip`は26.2.2、標準site-packagesにuv 0.13.4が存在。Python `venv --without-pip`は成功し、system-site-packages環境内でbase Torchとpipをimportできる。`pip --target`で隔離した`uv==0.10.0`のCLI実行と、hash-check install fixtureが可能な経路を検査。
- overlay fixtureの`pip check`はColab baseのIPython 7.34.0が要求する未導入`jedi`で失敗。`jedi==0.19.2`と依存`parso==0.8.7`をvenvへ入れると`pip check`とTorch importがPASS。これをColab overlayに固定。
- setup scriptはColab CUDA backendだけpip-less venv + 一時targetの固定uv bootstrapへ変更。resolve/installは既存base torchを保持し、lock installは固定uv `--require-hashes`経由。全5 Colab notebookの全48 cellに安定IDを追加（Colab CLI/nbformatのmissing id warning対策）。Windows pytest `tests/test_colab_sync.py`: 19 passed、`bash -n setup_env.sh`、5 Notebook JSON parse、`git diff --check` PASS。
- 修正コードは現時点でlocal未commit。push後に同じruntimeで01_setupをやり直してColab lock三ファイル、依存install、offline suite、preflightを検査する。Driveの再接続耐久性やQwen実動作は未確認。
- 4h承認scopeの起点`1796495359`を維持。2026-12-05 20:27:18 UTC snapshotでは約2h残余で、approved GPU command sequence 9,000秒は収まらない。起点/予算をリセットせず、F1/profile/trainは未実施。追加実行枠は承認なしに作成しない。


## 2026-12-05 Colab setup retry: environment evidence

- `notebooks/01_setup.ipynb`を修正commit `e3b88ab`で専用L4 runtimeに同期。`NVIDIA L4` / 23,034 MiB / Driver 580.82.07 / CUDA 13.0 / Python 3.13.16 / PyTorch 2.14.1+cu130 / BF16 supported=true。CPU logical 12、RAM total 56,863,316,992 bytes、available 54,603,620,352 bytes、disk total 253,055,008,768 bytes/free 252,319,309,824 bytes。
- 実runtime依存lockの作成およびDriveへの三ファイル保存はPASS。config provenanceはQwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`、GSM8K `740312add88f781978c0658806c59bc2815b9866`、ARC-Challenge `210d026faf9955653af8916fad021475a3f00453`。いずれもこの段階ではdownload/読込みなし。
- 依存install後の従来 `pip check` は、仮想環境が継承するColab base全体の不整合を報告して失敗。`google-colab`対pandas/requests、複数base package対python-dateutil、gcsfs対fsspec等。プロジェクトoverlay自体の判定と混同するため、check時だけsystem-site-packagesを無効にする方法を実装中。CUDA venvへのbase Torch再表示、Qwen import、test suite、preflightはまだ実機確認していない。
- `test_colab_sync.py`は正しい作業ディレクトリで19 passed。別作業dirで行った初回testは2件が`src` import path不足で失敗したが、同一testを正しい作業dirで再実行し通過。
- `notebooks/01_setup_output.ipynb`に当該Colab実行出力を残し、repoには含めない。Google Driveのlock artifactは未回収。追加CLI ADC scope承認前は同専用sessionの状態を読めない。session停止・実験起動・再割当は行っていない。


## 2026-12-05 Colab lockとpreflightの証拠更新

- Drive archiveからColabで生成された`requirements.lock`、Python minor、Torch/CUDA runtime recordと`colab_environment.json`を回収。ファイルサイズとDrive artifact suffixをSHA-256 full digestで独立照合。依存入力`requirements-colab.in`は記録commit `e3b88ab`からHEAD `d8341bc`まで同一。固定lockと実環境記録をGitに格納予定。
- 実Colab出力でoverlay install後にTorch 2.14.1+cu130が読め、`cuda_available=true`、Transformers 4.52.4の`Qwen3ForCausalLM` importが成功。preflightはCUDA可用性とrecorded Torch/CUDA一致を検査した後、広域`pip check`でColab base内の無関係な依存衝突（google-colab/pandas/requests、base extras等）を検知し停止。重みload、CUDA演算、forward/backward、generateは行っていない。
- setup checkとCUDA preflightをlocked overlay検査へ統一するコードを更新。固定uv 0.10.0の`uv pip list/check --python`がvenv内のpackage metadataだけを見ることをWSLで実測（base pip 64 packages、system-site venvへのuv list/checkは継承package 0件）。pyvenv configを変更せずbase Torch可視性を維持する。ローカル回帰21 passedとbash構文検査PASSは得たが、この新経路のColab実機動作は未検証。
- runtime statusを取得できるColab CLI ADCは未設定。Driveコネクタでのartifact readだけではruntime状態の根拠にならない。停止前CLI checkpoint auditと独立shutdown auditが未実施のため、停止していない。実験・checkpoint・結果は未取得。


## 2026-12-05 固定uvの継承package検査

- WSLの一時 `--system-site-packages` venvに固定uv 0.10.0を指定。system pipはbase 64 packagesを表示したが、`uv pip list --python <venv>`は継承packageを列挙せず、`uv pip check --python <venv>`は0 packagesでPASS。既存local-CUDA venvのuv checkは59 installed packagesで全件適合を報告。
- この証拠からColab baseを隠すpyvenv.cfg一時書換を撤去。locked overlayの仮想環境package metadataだけをcheckし、Torchを継承した状態を維持する。関連21 tests、bash構文、5 Notebook JSON、diff check PASS。
- WSLのこのcheck証拠はColab runtimeでのlock install/package metadataとQwen/CUDA動作を証明しない。Colab修正版checkとpreflightは引き続き未検証。

## 2026-12-06 CLI認証の最新再確認（HEAD `f5fad80`）

- Windows側 `colab --auth=adc whoami` は `DefaultCredentialsError`、gcloud CLIも未導入。隔離WSL CLI 0.8.1の `--auth=adc whoami` も「No valid default credentials」で失敗し、過去の「ADC有効」記録はその時点の履歴としてのみ扱う。
- Windows CLIの `--auth=oauth2 whoami` で同梱OAuth2 browser-code flowが起動したが、コード入力前に中断。認証コード・token・identityは取得していない。RUNBOOKには対話terminalで自分がコードを入力する手順を記載した。
- 既存Colab sessionの一覧/status/接続/停止は行っていない。runtime状態は不明。2026-12-05に開始した4時間承認窓は有効期限を過ぎており、GPU作成・計算は新しい明示的な予算承認と専用runtime確認より前に開始しない。

## 2026-12-06 padding-free training forward最適化

- 学習/profileは各forwardに1つのunpadded sequenceを渡す。4番目のall-ones attention-mask bufferを削除し、`attention_mask=None`を使う。固定Transformers 4.52.4のQwen3 SDPAでall-ones maskの`torch.all`結果をPython分岐に使う暗黙同期も避ける。profile schema 6は新しい3-buffer配置を要求し、旧schema 5を拒否する。
- WSL Torch 2.6.0+cu124 / Transformers 4.52.4で関連63 tests PASS、全suite 214 passed / 27.71s。Qwen3 tiny CPU fixtureで系列長4と6、train/eval mode・eager/SDPAについてmask有無のlogits/loss/gradientを照合し、任意NLL評価forwardもmaskを省く。実Qwen重み、CUDA kernel、Colab VRAM/速度は未検査。
- さらに、paddingなしと分かっている評価promptでは、Transformers 4.52.4 `generate()`内のall-ones maskをQwen3 causal-mask builderだけで`None`に置換する一時経路を追加。出力はeager/SDPAで同一token列、成功/例外後のmethod復元を検査し、全suite216 passed / 32.82s（attention suite4 passed）。位置ID生成とmask bookkeepingは残す。実Qwen/CUDA生成性能は未検査。

## 2026-12-06 現在状態の追記（実装HEAD `97159a9`）

- `main`と`origin/main`は`97159a99d623f49c02cf42339fc2262e595a2d66`で一致し、実装更新後の作業ツリーはclean。WSL CPU/fixture suiteは234 passed / 23.78秒、関連watcher・Notebook suiteは37 passed / 7.50秒。Notebook 03の全22セルはJSON/Python compile検査PASS。
- F1と2つのtrain-only profileにDrive mountログと15秒heartbeat付き子プロセスwatcherを組み込み、timeout時に対象process groupだけを終了するfixtureを追加した。これはローカル合成試験のみで、Colab上のsignal動作、Drive FUSE遠隔耐久性、モデルloadの停止動作を証明しない。通常学習は従来のcheckpoint監視器を使う。
- 現行Colab CLI identity/session状態は今回も照会していない。最新履歴`f5fad80`のADC不在/OAuth中断記録以降は認証未確認。別学習sessionは触れていない。前の4時間scopeは期限切れで、GPU実行は未承認。
- Qwen重み取得/load、CUDA forward/backward、F1/profile、学習、Qwen生成、ローカル実モデル評価、確認試験は未実施。実機最適化結果・学習checkpointはない。公式testデータも未取得・未閲覧。

## 2026-12-06 現在状態追記（HEAD `b24a52d`）

- `main` / `origin/main`一致。WSL CPU/fixture suiteはHEAD `b24a52dd3830bf3502147bbe140bc3525922438b`で235 passed / 28.79秒。watcherは通常終了・非ゼロ終了・timeout・SIGTERM無視時のSIGKILL fallbackを合成子プロセスで検査した。
- Colab runtime、Drive mount、Qwen、CUDAでのwatcher動作は未検証。別sessionに触れておらず、現行CLI identity/session状態は未照会。GPU実行は期限切れscopeのため未承認。

## 2026-12-06 現在状態追記（HEAD `103d911`）

- `main` / `origin/main`一致。WSL CPU/fixture suiteは実装HEAD `103d911ee4336dbb7edc78b61ae5064517ca8385`で235 passed / 26.21秒。Notebook 03全22セルのJSON/Python構文検査もPASS。
- F1/Profile後段ゲートはwatcher terminal record・deadline・ログSHAを再照合する。期限超過、watch記録欠損、保存ログ改変はfixture上で拒否。Colab実機やDrive FUSE remote durabilityの証拠ではない。
- GPU scopeは期限切れで新しい実行承認なし。現行Colab identity/session状態は未照会。Qwen/GPU実機検査、profile、学習、生成、ローカル実モデル評価、確認試験は未実施。

## 2026-12-06 ADC認証更新

- 研究者がWSLで`gcloud auth application-default login --no-launch-browser`を完了し、gcloudはADC credentials保存を報告した。固定WSL CLIの`colab --auth=adc whoami`は終了コード0。identity値は記録していないため、以前承認されたaccountとの一致はGPU操作前に改めて確認する。
- gcloudのquota project未設定warningを確認。login成功と矛盾しないが、後続APIのquotaやAPI有効化要件に影響し得る。quota/billing帰属を変更する`set-quota-project`は実行していない。
- session一覧/status、新規runtime、GPU、モデル/データ取得、学習、評価は未実施。旧計算scopeは期限切れであり、新しい明示承認が必要。別sessionには触れていない。


## 2026-12-06 Qwen3-4B・新6時間scopeの準備状態

- ADC `whoami`はexit 0、研究者が承認済みaccountとの一致を確認。承認された新scopeは総21,600秒、job予約9,000秒（F1 2,700、minimum/F3 profile各1,800、minimum train 2,700）、setup等11,700秒、shutdown reserve 900秒。開始時刻は専用session要求直前に取得し、新ledgerだけを使う。
- Qwen3-4B configsを追加し、pinned model revisionとdown_proj target shapeを静的検査。2 model revisionsの共存を保ち、pilot/0.6B configsは変更していない。
- WSL全CPU/fixture suite 249 passed / 33.43秒。4B minimum計画は10 updates、40 micro-forwards、384 scoring requests、generation forward上限12,288。
- これはGPU前の準備証拠のみ。Colab runtimeはまだ要求しておらず、Drive mount、4B重み・データ取得、Qwen/CUDA F1/profile/train、ローカル実モデル評価は未実施。USD/CU単価・消費上限は提供/設定されておらず、計測できる場合のみ観測値を記録する。別sessionには触れていない。


## 2026-12-06 専用L4割当試行結果

- WSL Colab CLI ADC `whoami` exit 0、研究者確認済みaccountで専用L4作成要求を一度実行。開始値 `1796538858`（06:34:18 UTC）、総scope 21,600秒。
- CLIが`Allocation refused (precondition failed)`を返し、要求名だけのstatusは`Session not found`。所有runtimeはできていない。別sessionや他学習を列挙・操作せず、別acceleratorへのfallback/retryなし。
- 結果としてGPU, Drive, Qwen/data, F1, profile, training, checkpoint, local model evalはいずれも未実施。scope start/referenceは再使用しない。次回は可用性変化と新しい明示scope承認を待つ。


## 2026-12-06 4B workload plan refinement

- `plans/qwen3-4b-static-plan.json`にminimumとnormal-development計画、config SHA、budget内訳を保存した。Qwen3-4Bのtarget matrixは24,903,680座標、0.6B targetの7.9167倍。target BF16 matrix単体49,807,360 bytes、FP32 full-coordinate noise単体99,614,720 bytes。これらはindividual tensor sizesで、peak VRAMやfit guaranteeではない。
- Minimum計画: 10 updates、40 micro-forwards、384 local dev requests。Normal development: 1,500 updates、24,000 micro-forwards、15,360 local dev requests。Normal developmentは6h GPU scope外。時刻・USD・peak VRAMはnull、まだ一度も実測していない。
