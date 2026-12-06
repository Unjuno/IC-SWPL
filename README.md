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

- 現行GitHub mainは`3b075ce1a9086f4b03f0caa46bfdcf4480689297`。感度校正起点は`9c8874fec3ee6e3fe87ce8e7952f08174d2e8256`。コード検証起点`de35241c0c3ac8091791030090d321ad44f2bd67`からの変更を含むWindows CPU / Hub offline / CUDA不可視の全Qwen suiteは282 passed / 3 skipped (167.41秒)、compileall PASS。CPU fixture証拠でQwen/CUDA/Colab動作を保証しない。
- `test_data_preparation` + `test_guards`: 30 passed; `test_profiling` + `test_colab_sync`: 52 passed; `test_resume`: 27 passed/2 Windows skip; `test_checkpoint_monitor` + `test_approval_budget`: 27 passed; `test_readiness`: 15 passed; `test_core` + `test_provenance`: 53 passed。すべてCPU/人工fixture。
- L4専用runtime要求は拒否され、失効した6時間scopeは再利用しない。最新作業でColabや別sessionに接続していない。新しいGPU実験には新scopeと専用runtimeが必要。Colab lock静的整合性は確認済みだが、現runtime install/preflightは未確認。
- Qwen3-4BのF1・profile・学習、ローカル実モデル評価、独立確認は未実施。H-F1〜H-F3はUNCERTAIN（未実施）。統計合成校正もFWER推定5.4%、MC区間4.2–7.0%で名目5%をまたぎUNCERTAIN。速度・VRAM・費用の実測はない。現在の再開条件は[GOAL.md](GOAL.md)・[PROGRESS.md](PROGRESS.md)、手順は[RUNBOOK](experiments/qwen/RUNBOOK.md)、結果台帳は[RESULTS](RESULTS.md)、制約は[LIMITATIONS](LIMITATIONS.md)を参照。
履歴スナップショット（HEAD d8dad7c以前）：**[現行実行手順（RUNBOOK）](experiments/qwen/RUNBOOK.md)**、revision固定、実行ガード、train-only profile、local handoff、ローカル解析Notebookを整備（[再監査](experiments/qwen/READINESS_AUDIT.md)、[検査記録](experiments/qwen/VERIFICATION.md)）。Colab用Notebookは`notebooks/01_setup.ipynb`〜`05_analysis.ipynb`。Colab dependency/runtime lock三点はGit管理済みだが、Colab base package競合を避けるoverlay-only修正のruntime install/preflightは未再検証で、環境再現ゲートは未達。過去にWSL gcloud ADC loginと固定Colab CLI `whoami`は成功し、研究者が当時のidentityを画面確認した。2026-12-06の21,600秒scope承認は専用L4 allocation拒否でruntime未作成、失効済みであり現在の承認ではない。Qwen3-4B用revision固定config・Notebook・予算guardは準備済み。旧snapshotのCPU/fixture 251件PASSはその時点の証拠（CUDA不可視）。Qwen重み・データ取得、GPU F1/profile/学習・生成・ローカル実モデル評価・独立確認は未実施。速度/VRAM/費用は実測していない。別sessionには触れない。最新の再開ゲートは[GOAL.md](GOAL.md)と[PROGRESS.md](PROGRESS.md)、結果台帳は[RESULTS.md](RESULTS.md)、[Qwen3-4B静的workload plan](experiments/qwen/plans/qwen3-4b-static-plan.json)、限界は[LIMITATIONS.md](LIMITATIONS.md)を参照。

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
