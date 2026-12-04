# IC-SWPL Qwen移植研究ゴール

## 目的

既存のIC-SWPLパイロットを維持し、入力依存の確率的な実重み制御を事後学習済みQwenへ移植する。Google Colab上で環境・データ・コードrevisionを追跡可能にし、実機検査、開発試験、独立確認試験、解析、報告を承認済み計算予算内で行う。成功結果を前提とせず、研究仮説を妥当な方法で検証して証拠と結論を残す。

## 中核条件

- 主方式では実際のモデル重みを入力依存分布から一度だけ抽出し、生成終了まで同じ実効重みを使う。
- 正解を用いた重み選択、best-of-N、投票、完成済みモデル選択を主方式にしない。
- 固定Qwen、学習済み同一分布の相関除去、期待重み等の対照を分け、有限精度の影響を記録する。
- H-F1（固定基準との比較）、H-F2（依存構造）、H-F3（確率性固有の寄与）を個別にPASS / FAIL / UNCERTAIN判定する。H-F4は拡張検証。
- 公式testは開発条件の選択に使わず、確認試験計画の固定・承認後にのみ開く。
- 不利な結果、失敗、欠損、計算資源不足も保存する。

## 完了条件

Colab環境再現、実装・実機の妥当性検査、中断後の再開可能性、公正な対照比較、事前固定した独立確認、適切な不確かさ解析、証拠に基づく結論と第三者向け再現手順を揃える。仮説否定でも研究工程は完了し得る。GPU・予算・権限が不足した場合は完了とせず、BLOCKEDまたはUNCERTAINと理由・再開条件を記録する。

## 現在地

引き継ぎ時点のHEADは `0d149df4063adb6cdfffd3af96b493834c73b3f4`。現在の実装HEADは2026-12-04時点で `937785463258a12b5e0381593916db29a600e78c`。Colab用5 Notebook、依存・実行手順、実験ガードとtrain-only profileを用意し、学習前のCPU最適化・診断を進行中。全86 CPU testsがPASSした。prompt condition batch cache、profile warmup形状、Windows lock同期、座標別BF16丸め診断、checkpoint write-time SHAを改善・検査済み。

Qwen実機、モデル・ベンチマークデータ取得、CUDA/Colab F1、GPU profile、学習、ローカル評価、独立確認試験は未実施。ユーザーの指示に従い本学習・本生成・評価を開始していない。GPU/Driveでの性能・VRAM・checkpoint永続化は未確認で、未実施を実証済みと扱わない。trainerはoptimizer/RNG/data cursorを含む更新境界snapshotによるbest-effort continuationであり、exact mid-training resumeを提供しない。仮説の結果・結論を示す `RESULTS.md` / `LIMITATIONS.md` と論文原稿は実験後の成果物で、現時点では未作成。
