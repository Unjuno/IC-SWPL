# IC-SWPL — Qwen移植実験

2026-12-26 の [4B実機検査](results/normal_t4_emulated_r15/README.md) では Colab CLI の専用T4で全重みと基準モデルの一致を確認した。方法、先行研究、負の結果を含む観測と判定の限界を [日本語の研究原稿](MANUSCRIPT.ja.md) にまとめた。通常開発の [固定32問](results/normal_t4_emulated_r15/local_panel_plan.json) は開発用の部分集合である。

本ディレクトリはQwenへのIC-SWPL移植に関する実装、設定、検査、運用記録を含む。Qwen3-0.6Bの既存系列を保持し、より大きなモデルで予算・性能・限界を測るため、Qwen3-4B（revision `1cfa9a7208912126459214e8b04321603b3df60c`、layer 14 `down_proj` shape `[2560, 9728]`）を開発系列に追加した。2026-12-11に専用L4上のF1、minimum profile、10-update学習、checkpoint監査・回収が完了し、同一64件のdev評価4条件をローカルCPU BF16で実施した。通常100-update開発比較と独立確認は未完了。結果は[`RESULTS.md`](RESULTS.md)、制約は[`LIMITATIONS.md`](LIMITATIONS.md)。

## 現在の構成

- `src/`: 分布生成器、Qwen実重み介入、学習・推論・評価・解析、budget/provenance gate。
- `configs/`: smoke、最小/通常開発、確認試験template、およびFP32別条件。
- `tests/`: CPU人工fixture中心の回帰・受入検査。CUDA buildのPython上で実行しても、GPU演算やQwen実機統合を証明しない。
- `notebooks/01_setup.ipynb`〜`07_artifact_export.ipynb`: Colab環境準備・検査・学習と、ローカル評価/解析の薄い実行層。
- `PRETRAIN_OPTIMIZATION.md`: 学習前の静的最適化と、GPU実測が必要な候補・profile手順。

## 必ず読む文書

1. [RUNBOOK.md](RUNBOOK.md): 現行のセットアップ、profile、Colab学習、ローカル評価、handoff、確認試験ゲート。
2. [PROTOCOL.md](PROTOCOL.md): 研究仮説・比較群・解析方針。
3. [IMPLEMENTATION.md](IMPLEMENTATION.md): 実装と技術受入要件。
4. [READINESS_AUDIT.md](READINESS_AUDIT.md): 数値精度、予算、未達ゲート。
5. [VERIFICATION.md](VERIFICATION.md) とリポジトリの [PROGRESS.md](../../PROGRESS.md): 実施済み検査の証拠と範囲。

## 2026-12-11 現在

Stage15のminimum実機試験とローカルdev評価に加え、Stage16通常F3 profileがL4で完了（16候補×2、1931.7秒）。選択config/decisionはprofile SHAと結び付けて保存。Colab sessionは最終ledger・一括artifact監査前に`Session not found`となり、停止確認待ち。通常学習・task評価・独立確認は未実施。

## 履歴（2026-12-06 snapshot）

文書同期前の基準HEAD `d8dad7cec96559434d340f78614f5cfaa40309d9`でのQwen CPU/fixture full-suiteは255件PASS（28.76秒、CUDA不可視）。これはfixtureの証拠で、Qwen/CUDA/Colab実機検査ではない。Colab lock三点はGit管理済みだが、overlay-only修正後のColab再実行とruntime provenance一致は未確認。最後に記録されたWSL ADC `whoami`は終了コード0で、研究者が承認accountとの一致を確認済み（このsnapshotでは再照会なし）。要求した専用L4は`Allocation refused (precondition failed)`、そのsession名のstatusは`Session not found`。拒否済み6時間scopeは再使用しない。Qwen実重み/data、F1、GPU profile、学習、ローカル実モデル評価、独立確認は未実施。実験は現在起動せず、準備を継続中。現行再開ゲートは上位の[GOAL.md](../../GOAL.md)、[PROGRESS.md](../../PROGRESS.md)、[READINESS_AUDIT.md](READINESS_AUDIT.md)、[RESULTS.md](../../RESULTS.md)を参照。

最新追記（main `ce7bc072184a729a132860a9765001a2e743b36f`、コード変更commit `dba64a15eff9b1925f9d1911025717df492618e1`）: D:のWindows CPU/fixture full-suiteは281 passed / 3 skipped (120.40秒)、handoff単体は25 passed。profile開始前に必ず失敗する入力準備時間の未初期化参照は修正済み。停止前Notebook監査が必須とするwatcher独立restore auditを新handoff schema 2で梱包・照合し、schema 1読込互換を確認した。F1、Qwen実機、Colab/CUDA profile、学習、評価は依然未実施で、CPU fixture証拠は実機動作を保証しない。

以下の進捗記録・結果記述は各記載時点の履歴である。

Qwen3-4Bの静的workload計画（config hash、最小/通常開発の要求数、単体tensor bytes、未計測時間/USD）は[plans/qwen3-4b-static-plan.json](plans/qwen3-4b-static-plan.json)を参照。これは実測結果ではない。

GPU実行・モデル/データ取得・課金計算は研究者の承認後のみ行う。Colabではモデル構築/学習を行い、評価はchecksum付きhandoff後にローカルで行う。最適化profileの結果だけでモデル品質を判定せず、10-update minimumも研究仮説の検証とみなさない。
