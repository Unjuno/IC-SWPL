# IC-SWPL

入力に応じて、推論時の重み摂動の確率分布を変える学習法を調べる研究です。基礎モデルを固定し、摂動方向と入力依存の制御器を事後学習します。推論時は一度だけ有効重みを抽選します。

## 現在地：Phase 3 完了（2026-11-28 JST）

- 新規420学習軌道、うち110軌道を600から2400更新へ延長。新規530選択チェックポイントと既存220参照モデルを合わせて750件を評価しました。
- 2種類の2変数人工回帰課題、各条件5対応seed。主評価は新規8192入力上の厳密な「一回抽選の期待MSE」です。750件は独立750試行を意味しません。
- 代表条件（幅512、4方向、絶対幅0.05、2400更新）では、固定基盤からの誤差減少中央値は16.96% / 20.32%。ただし同じモデルのMAP、および通常の追加学習には両課題5/5seedで敗れました。
- 入力依存の重み調整による改善と、推論時に抽選を残す必要性は区別します。後者の再現性を伴う優位性は未確認です。
- 学習済み候補を正解を使って選ぶ診断ではさらに低い誤差が得られるため、次は基盤・候補を固定して入力制御器を切り分けます。この診断は実用推論の性能ではありません。

[実験報告（日本語）](experiments/phase3/README_JA.md) · [定義と証明](experiments/phase3/THEORY_JA.md) · [実験前の計画](experiments/phase3/PROTOCOL.md) · [全結果CSV](experiments/phase3/all_results.csv) · [比較集計](experiments/phase3/summary.csv)

![方向数と学習延長](experiments/phase3/direction_budget.png)

## 次段階：既存Qwenへの移植（Phase F / 計画のみ・未実施）

パイロットで示された入力依存の重み調整の有用性を、Qwen3-0.6Bの既存初期系列に加えてQwen3-4Bの別開発系列へ移植し、より大きいモデルで実機の時間・VRAM・計算予算と限界を測る。主系列では追加の通常SFTを必須とせず、基準重みを凍結して分布生成器のみを学習する。共通SFT基準からの比較は別系列とする。確率抽出固有の利得は独立した仮説として検証する。

[実行手順・環境](experiments/qwen/README.md) · [実験プロトコル・評価条件](experiments/qwen/PROTOCOL.md) · [実装仕様・受け入れテスト](experiments/qwen/IMPLEMENTATION.md)

## Phase F 現在の状態（2026-12-06）

- 最新のコード検証commit `26caed88caf2f652c8c7d275d65efd72ee76d915`でWSL CPU/fixture full suiteは279件PASS / 32.32秒（CUDA不可視）。その後のplanner/documentation更新もGitHub `main`へpush済み。Qwen重み・データ、CUDA演算、Colab runtime、学習・生成・評価は未実施です。
- WSLのColab CLI ADC `whoami`を再確認し、認証有効・必要scopeあり。これはCLI認証のみで、runtime接続やGPU割当ではありません。専用Qwen3-4B L4 allocation要求は拒否されruntime未作成。別sessionには触れません。拒否時の6時間scope/ledgerは再利用せず、新しいGPU実行scopeを待っています。
- 4B local CPU FP32感度評価経路は実装済みですが、実Qwenロード・RAM peak・推論速度・実評価は未測定。Colab lock三点はGit管理済みでも、overlay-only修正版のColab install/preflightは未再検証です。CUDA kernel preflightは明示的な承認flagがある時だけ実行し、Notebook 01/02はCPU/metadataのみです。
- 静的4B plannerではminimum 10 update runに2,700秒のtrain job reservationと4 local eval processesに10,800秒を算出。通常F3は15 train jobs/1,500 updatesに40,500秒（11.25時間）、24 local eval processesに64,800秒（18時間）を予約します。実測時間/USDは未算出。通常F3の実行にはminimum実測後のarm別時間計測・別budget・実行gate整備が必要です。再開条件は[GOAL.md](GOAL.md)・[PROGRESS.md](PROGRESS.md)、現行手順は[RUNBOOK](experiments/qwen/RUNBOOK.md)、未実施結果は[RESULTS](RESULTS.md)、既知制約は[LIMITATIONS](LIMITATIONS.md)を参照してください。
- 再開条件と詳細な履歴は[GOAL.md](GOAL.md)・[PROGRESS.md](experiments/qwen/PROGRESS.md)、現行手順は[RUNBOOK](experiments/qwen/RUNBOOK.md)、未実施結果は[RESULTS](RESULTS.md)、既知制約は[LIMITATIONS](LIMITATIONS.md)を参照してください。

履歴スナップショット（2026-12-06、HEAD d8dad7c以前）：**[最新版の実行手順（RUNBOOK）](experiments/qwen/RUNBOOK.md)**、revision固定、実行ガード、train-only profile、local handoff、ローカル解析Notebookを整備（[再監査](experiments/qwen/READINESS_AUDIT.md)、[検査記録](experiments/qwen/VERIFICATION.md)）。Colab用Notebookは`notebooks/01_setup.ipynb`〜`05_analysis.ipynb`。Colab dependency/runtime lock三点はGit管理済みだが、初回の全環境`pip check`はColab base package競合で失敗し、overlay-only修正をColabで再検証していないため環境再現ゲートは未達。2026-12-06に研究者がWSLでgcloud ADC loginを完了し、`colab --auth=adc whoami`は終了コード0。identityは研究者が承認済みaccountとの一致を確認済み。2026-12-06に新しい21,600秒（6時間）scopeが承認され、Qwen3-4B用revision固定config・Notebookと予算ガードを追加した。WSL CPU/fixture suiteはcommit `8dd9991`で251件PASS / 30.80秒（CUDA不可視）。専用L4要求は`Allocation refused (precondition failed)`、要求名のstatusは`Session not found`でruntime未作成。別session・GPU fallback/retryはなし。Qwen重み・データ取得、GPU F1/profile/学習・生成・ローカル実モデル評価・独立確認は未実施。実測前なので速度/VRAM/費用の結果はない。旧4時間scopeは再利用しない。研究者の別学習sessionには触れない。研究工程の進捗と再開ゲートは[GOAL.md](GOAL.md)と[PROGRESS.md](experiments/qwen/PROGRESS.md)、結果台帳は[RESULTS.md](RESULTS.md)、[Qwen3-4B静的workload plan](experiments/qwen/plans/qwen3-4b-static-plan.json)、方法上・実行上の限界は[LIMITATIONS.md](LIMITATIONS.md)を参照。

## 再実行

測定環境：Intel Xeon Platinum 8573C、CPU表示約2.30GHz（固定なし）、Python3.12.14、NumPy2.3.5/SciPy1.17.0、FP64、BLAS1スレッド、4学習プロセス、バッチ64。主実行は評価・保存込みで約9.09分。速度優位性の主張はしません。

```bash
python -m pip install -r experiments/phase3/requirements.txt
python experiments/phase3/phase2_core.py --out experiments/phase3/phase2_inputs --workers 4
python experiments/phase3/run_phase3.py --workers 4
python experiments/phase3/verify_phase3.py --workers 2
python experiments/phase3/analyze_phase3.py
python experiments/phase3/make_report.py
```

合成データは固定seedで生成します。最初のコマンド群では、前段階の基盤と参照を再学習してからPhase3を実行します。記録済みのチェックポイントを別途入手した場合は、対応する`groups/`と`phase2_inputs/groups/`を復元して学習を省略できます。大きな重み・入力点ごとの損失配列はGitの管理対象から外しています。

## 検証

学習コードをimportしない独立実装で全750モデルと750選択履歴を確認しました。数値比較8,796,630件、不一致0、最大絶対差1.38e-14。固定基盤の変化0、新規再学習した対照20件も旧係数と完全一致しました。[検証結果](experiments/phase3/verification_phase3.json)。

## 範囲

これは探索的な小規模実験です。言語モデルへの適用、大規模化の一般則、モデル族全般での優位性、研究の新規性を示したものではありません。コードの`rank`列は共有された摂動方向数を指し、通常の行列ランクやLoRAランクとは異なります。
