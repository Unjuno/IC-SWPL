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

2026-12-06時点で、WSLのQwen CPU/fixture full-suiteは現HEAD `adfa0fd`に対して247件PASS（CUDA可視性なし、32.77秒）。これはCPU/fixtureの範囲であり、Qwen/CUDA実機の証拠ではない。Colab runtimeで生成したlock三点はGit管理済み（Python 3.13.16、Torch 2.14.1+cu130）だが、初回の全環境`pip check`はbase package競合で失敗し、overlay-only修正後のColab再実行と現runtime provenance一致は未確認。2026-12-06に研究者がWSLでgcloud ADC loginを完了し、`colab --auth=adc whoami`は終了コード0。identityは以前承認されたaccountとの一致が未確認で、session/runtime statusは照会していない。Qwen事前学習済み重みload、GPU F1/profile/学習、ローカル実モデル評価、独立確認は未実施。前回の4時間計算scopeは期限切れとして記録され、新しい明示承認なしにGPU/CUを使用しない。正確な現状と未達ゲートは上位の[GOAL.md](../../GOAL.md)、[PROGRESS.md](PROGRESS.md)、[READINESS_AUDIT.md](READINESS_AUDIT.md)、結果台帳[RESULTS.md](../../RESULTS.md)を参照。

GPU実行・モデル/データ取得・課金計算は研究者の承認後のみ行う。Colabではモデル構築/学習を行い、評価はchecksum付きhandoff後にローカルで行う。最適化profileの結果だけでモデル品質を判定せず、10-update minimumも研究仮説の検証とみなさない。
