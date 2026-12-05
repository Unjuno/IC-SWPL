# IC-SWPL Qwen移植実験結果

状態: 実験前の結果台帳。Qwen実機実験の結果・仮説判定はまだない。実験を開始した後は、失敗・欠損・不利な結果も含め、この記録を生artifactとcommitに結び付けて更新する。

## 現在の記録

| 項目 | 状態 | 根拠・理由 |
|---|---|---|
| Colab runtime / 実環境lock | 未実施 | 専用L4割当が過去に拒否された。割当可用性の変化は未確認。Colab runtime用lockと環境manifestはない。 |
| F1 Qwen/CUDA統合検査 | 未実施 | 実モデルload、forward/backward、KV cache、実効重み固定、VRAM/時間の実機記録なし。 |
| train-only profile / 実行最適化選択 | 未実施 | 16候補の実測profileがなく、chunk/recompute/optimizer/attention backendは未選定。 |
| minimum 10-update開発実験 | 未実施 | Qwen学習run/checkpointなし。CPU人工fixtureは代替にならない。 |
| 通常開発比較・ローカル実生成評価 | 未実施 | handoff可能な学習済みQwen artifactなし。 |
| 独立確認試験 | 未実施 | 確認条件・予算の最終固定、承認、公式test評価なし。 |
| 結果統計・論文原稿 | 未実施 | Qwen実験データがないため作成・結論付けを行っていない。 |

## 仮説判定

| 仮説 | 判定 | 根拠 |
|---|---|---|
| H-F1: 固定Qwen基準に対する移植上の有用性 | UNCERTAIN — 未実施 | GPU/runtimeがなく、事前登録したtask成績の比較を行っていない。 |
| H-F2: 同一周辺分布を保つ独立化対照に対する協調性 | UNCERTAIN — 未実施 | 学習済み相関controllerと独立化介入の実Qwen比較がない。 |
| H-F3: 期待重み対照との差としての確率性固有の寄与 | UNCERTAIN — 未実施 | BF16有限精度診断を含む実Qwen比較がない。数値積分fixtureだけでは因果帰属できない。 |
| H-F4: 保存容量を統制した機能容量 | 未実施・拡張対象 | 初期H-F1〜H-F3移植系列とは別の研究段階。 |

CPU/人工モデルのunit/integration fixtureは実装経路の限定的なソフトウェア検査であり、上表のH-F1〜H-F4の経験的証拠に含めない。現在のsuite結果と検証環境は[`experiments/qwen/PROGRESS.md`](experiments/qwen/PROGRESS.md)および[`experiments/qwen/VERIFICATION.md`](experiments/qwen/VERIFICATION.md)を参照。

## 実験開始後の追記規則

- 各runについて、コードcommit、model/tokenizer revision、dataset revisionとsplit hash、config、seed、arm、GPU/runtime/driver/software、artifact pathとSHA-256、checkpoint audit、予算実績を保存する。
- 原データとrun artifactは永続ストレージに保持する。Gitにはコード、軽量provenance、集計値、解析、図表と報告を保存する。大容量モデル・optimizer checkpoint・評価JSONLはGitへ入れない。
- 各仮説をPASS / FAIL / UNCERTAINに分類し、統計区間・多重比較・計算資源不足・実装失敗のどれが判定を制約したか記す。未実施を仮説の否定として扱わない。
- 確認試験は条件固定と研究者承認前に開始しない。公式testを開く前に、計画、解析、閾値、計算上限をcommitで固定する。

実験の再現・handoff・評価手順は[`experiments/qwen/RUNBOOK.md`](experiments/qwen/RUNBOOK.md)、既知の方法/環境制約は[`LIMITATIONS.md`](LIMITATIONS.md)を参照。
