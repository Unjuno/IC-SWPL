# IC-SWPL — Qwen移植実験

本ディレクトリはQwenへのIC-SWPL移植に関する実装、設定、検査、運用記録を含む。Qwen3-0.6Bの既存系列は保持し、より大きなモデルで予算・性能・限界を測るため、別のQwen3-4B開発設定（revision `1cfa9a7208912126459214e8b04321603b3df60c`、layer 14 `down_proj` shape `[2560, 9728]`）を追加した。4Bの実機統合・学習・評価は未実施。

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

2026-12-06時点で、WSLのQwen CPU/fixture full-suiteは現作業tree（commit `e78796d`に今回の4B準備変更を加えた状態）で249件PASS（CUDA可視性なし、33.43秒）。これはCPU/fixtureの範囲であり、Qwen/CUDA実機の証拠ではない。Colab runtimeで生成したlock三点はGit管理済み（Python 3.13.16、Torch 2.14.1+cu130）だが、初回の全環境`pip check`はbase package競合で失敗し、overlay-only修正後のColab再実行と現runtime provenance一致は未確認。2026-12-06に研究者がWSLでgcloud ADC loginを完了し、`colab --auth=adc whoami`は終了コード0。identityは研究者が承認済みaccountとの一致を確認済み。全session一覧・別session statusは未照会。自分が要求した専用L4は`Allocation refused (precondition failed)`、その名前のstatusは`Session not found`。Qwen事前学習済み重みload、GPU F1/profile/学習、ローカル実モデル評価、独立確認は未実施。旧4時間scopeは期限切れ。新しい21,600秒scopeは承認済みで、専用runtimeは未作成。実測前なので速度・VRAM・費用結果はない。正確な現状と未達ゲートは上位の[GOAL.md](../../GOAL.md)、[PROGRESS.md](PROGRESS.md)、[READINESS_AUDIT.md](READINESS_AUDIT.md)、結果台帳[RESULTS.md](../../RESULTS.md)を参照。

Qwen3-4Bの静的workload計画（config hash、最小/通常開発の要求数、単体tensor bytes、未計測時間/USD）は[plans/qwen3-4b-static-plan.json](plans/qwen3-4b-static-plan.json)を参照。これは実測結果ではない。

GPU実行・モデル/データ取得・課金計算は研究者の承認後のみ行う。Colabではモデル構築/学習を行い、評価はchecksum付きhandoff後にローカルで行う。最適化profileの結果だけでモデル品質を判定せず、10-update minimumも研究仮説の検証とみなさない。
