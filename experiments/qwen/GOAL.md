# Qwen移植実験ゴール

IC-SWPLの入力依存確率的重み制御を事後学習済みQwenへ移植し、Colab CLI上の実機計算限界を測り、ローカルでdev評価・解析を行う。通常SFT、決定論的補正、独立化、期待重みを分け、正解条件づけ・best-of-N・投票・公式testによる条件選択を行わない。成功/失敗の両方を追跡可能な形で保存する。

## 現状（2026-12-11）

- Qwen3-4B pinned revision `1cfa9a7208912126459214e8b04321603b3df60c`のStage15 minimum F1/profile/10-update training、停止前checkpoint監査・回収、ローカル64件dev evaluationを完了。効果差0は最小試験であり有用性・同等性の結論ではない。
- Stage16通常形状F1と16候補×2回のprofileを専用NVIDIA L4/BF16で完了。計測時間は1,931.7秒、選択configは65,536/no-recompute/default AdamW/SDPA、2反復のspeedup 1.632x/1.615x、peak reserved VRAM 77.60%。生データとdecisionは`results/`・`configs/`に記録。
- Stage16 Colab sessionは最終approval-ledger/完全artifact監査前に`Session not found`。profile/watch recordはterminal completeを確認したが、full ledger/log/archiveは未回収。元runtime停止の研究者確認と新scopeなしにrun/ledgerを変更・再開しない。
- 通常100-update比較、ローカル通常評価、独立確認試験、最終論文は未完了。公式test splitは未使用。

詳細な研究上の恒久条件はリポジトリrootの[`AGENTS.md`](../../AGENTS.md)、進捗・証拠は[`PROGRESS.md`](PROGRESS.md)、方法は[`PROTOCOL.md`](PROTOCOL.md)を参照。
