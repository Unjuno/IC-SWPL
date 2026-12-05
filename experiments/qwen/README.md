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

2026-12-05時点で、隔離したWSL Linux CPU-only PyTorch 2.6.0+cpu環境をCPU lockから再構築し、preflightと当時のQwen CPU suite 137件PASS。CPU lockはCPython 3.12/Linux x86_64の公式PyTorch CPU wheelをSHA-256付きURLで固定している。現在のQwen CPU/fixture suiteは175件PASS（別のlocal-CUDA venvでも同じCPU fixture suiteを実行）。停止前監査/resumeは小型人工checkpointを別Pythonプロセスで復元し、payload/log破損時の前世代fallback、再開元checkpointの停止前再読照合、学習CLIのSIGTERMをfailed状態として記録する回帰を含む（強制VM終了は対象外）。Colab用Notebookとhandoff helperの静的/fixture検査も整備されている。Qwenのダウンロード/forward、Colab環境lockの実機生成、GPU F1、GPU性能profile、学習、ローカル実モデル評価、独立確認試験は未実施。これらを実施済みまたは動作保証済みとは扱わない。最新の詳細状態と現HEADはリポジトリ上位の`GOAL.md`および`PROGRESS.md`を参照。

GPU実行・モデル/データ取得・課金計算は研究者の承認後のみ行う。Colabではモデル構築/学習を行い、評価はchecksum付きhandoff後にローカルで行う。最適化profileの結果だけでモデル品質を判定せず、10-update minimumも研究仮説の検証とみなさない。
