# IC-SWPL — Qwen移植実験

本ディレクトリはQwen3-0.6BへのIC-SWPL移植に関する実装、設定、検査、運用記録を含む。**実験実行前の準備段階**であり、Qwen/CUDAの統合検査・実学習・評価結果はまだない。

## 現在の構成

- `src/`: 分布生成器、Qwen実重み介入、学習・推論・評価・解析、budget/provenance gate。
- `configs/`: smoke、最小/通常開発、確認試験template、およびFP32別条件。
- `tests/`: CPU人工fixture中心の回帰・受入検査。CUDA buildのPython上で実行しても、GPU演算やQwen実機統合を証明しない。
- `notebooks/01_setup.ipynb`〜`05_analysis.ipynb`: Colab環境準備・検査・学習と、ローカル評価/解析の薄い実行層。
- `PRETRAIN_OPTIMIZATION.md`: 学習前の静的最適化と、GPU実測が必要な候補・profile手順。

## 必ず読む文書

1. [RUNBOOK.md](RUNBOOK.md): 現行のセットアップ、profile、Colab学習、ローカル評価、handoff、確認試験ゲート。
2. [PROTOCOL.md](PROTOCOL.md): 研究仮説・比較群・解析方針。
3. [IMPLEMENTATION.md](IMPLEMENTATION.md): 実装と技術受入要件。
4. [READINESS_AUDIT.md](READINESS_AUDIT.md): 数値精度、予算、未達ゲート。
5. [VERIFICATION.md](VERIFICATION.md) とリポジトリの [PROGRESS.md](../../PROGRESS.md): 実施済み検査の証拠と範囲。

## 現在地

2026-12-06時点で、Qwen CPU/fixtureの最新full-suite実行は221件PASS（27.58秒）。小型人工checkpointの復元・前世代fallback・SIGTERM停止検査・監視器deadline waitに加え、Qwen3 eager/SDPAのmask有無に関するlogit/loss/gradientとgreedy生成の等価性、任意NLL forward、method例外復元、Colab runtime lockの再生成からcommit/syncまでのend-to-end fixtureを確認済みだが、Colab Driveの耐久性やQwen/CUDAの実時間を示さない。現在のWindows環境と隔離WSL CLI 0.8.1の両方でADC credentialsが見つからず、OAuth2 code flowもコード入力前に中断しているため、承認済みidentityは未確認。Colab runtime lock三点はcommit `643899b`で回収済み（Python 3.13.16、Torch 2.14.1+cu130）。ただしoverlay-only check/preflight修正後のColab再実行は未完了で、現在割当てられるruntimeとの互換性も未確認。Qwenの事前学習済み重み取得/forward、GPU F1/profile/学習、ローカル実モデル評価、独立確認は未実施であり、実機動作や性能の保証とは扱わない。監査時点のcommitと最新状態は上位の`GOAL.md`、`PROGRESS.md`、`READINESS_AUDIT.md`を参照。

GPU実行・モデル/データ取得・課金計算は研究者の承認後のみ行う。Colabではモデル構築/学習を行い、評価はchecksum付きhandoff後にローカルで行う。最適化profileの結果だけでモデル品質を判定せず、10-update minimumも研究仮説の検証とみなさない。
