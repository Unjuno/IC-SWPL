# 本学習前の実行最適化計画

更新日: 2026-12-04 JST

## 目的と境界

本学習・本生成を始める前に、研究仮説や学習データを変更せず、Qwen3-0.6Bの対象1行列に対する学習経路の実測時間とピークVRAMを下げる。公式test分割・ベンチマーク採点・seed/alpha/LR/支持範囲の探索は行わない。ここで選ぶのは計算実装設定だけで、モデル性能の優劣は結論しない。

## 現行コードの確認事項

- `f3.minimum.json`: 1 seed、相関生成器10 optimizer updates、grad accumulation 4、controller chunk 65,536、controller分布生成のactivation recompute有効、BF16。最小構成の学習は40 micro-forwards。評価384 requestsはこの予備最適化では実行しない。
- SWPL trainerはQwen基盤を`eval()`かつ凍結している。`recompute`はcontrollerの分布生成chunkに適用され、Qwen decoder本体のactivation checkpointingではない。
- Transformers 4.52.4のQwen3実装はdecoderを`GradientCheckpointingLayer`として構成する一方、attention dropoutを`self.training`に応じて適用する。checkpointingを有効にする目的でtrain modeへ切り替える変更は、dropout設定と既存eval modeとの数値差を検証せず採用しない。[固定tagのQwen3実装](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/models/qwen3/modeling_qwen3.py)

## 予備profileの候補

F1の必須実機受け入れを通した後、Colabで同一Qwen revision・同一GPU・同一token列・同一controller初期状態を使い、以下を比較する。

1. chunk: 32,768 / 65,536（現行） / 131,072
2. controller recompute: 有効 / 無効。ただしOOM時の代替候補として測り、推奨設定はメモリ制約を満たす場合だけ選ぶ。
3. まず各候補で固定したtrain-only入力を使ったforward+backwardを計測し、次に現行の勾配累積4を1 updateだけ実行して更新後controllerを比較する。候補ごとに初期状態を復元し、同一seed/RNGを使用する。

各runでColab runtime/driver/CUDA/PyTorch/Transformers/GPU/VRAM、model revision、config/code hash、初期controller hash、elapsed time、peak allocated/reserved VRAM、loss、gradient norm、更新後controller hash、OOM/非有限値を記録する。CUDA eventか明示同期を使い計時範囲を記録する。モデル読み込み時間とprofile時間を分離する。最低2回の計測を行い、順序効果を避けるため候補順を交互化する。

chunkによる数値差が許容できるかは、実測controller差・loss・gradient normと再現可能な差分に基づき判断し、結果を見てから都合のよい許容差を設定しない。非有限値、勾配消失、挙動の説明できない差があれば候補を採用せず調査する。最速でもGPUメモリに安全余裕がない候補は選ばない。profile条件の実測後に、設定・選択理由・差分を別commitで固定してからモデル構築へ進む。

## 実行ゲート

- Colab CLIでADC認証は確認済みだが、active runtimeは0件。Colab GPU runtime作成やprofileはCUを消費するため、開始前に研究者から上限時間またはCUの明示承認を得る。残高表示を利用承認と解釈しない。
- F1（ゼロ摂動一致、raw-logit/KV cache診断、有限勾配、基準重み不変、上限遵守、生成中の一回固定実効重み）合格前にprofile学習へ進まない。
- profileは公式test・dev accuracy比較・主学習を含まない。本生成と本学習はprofileの記録・設定固定後に別途承認を得て開始する。
- 評価は研究者のローカル環境で実施する方針。Colabからは検査済みcontroller artifactと軽量provenanceのみを引き渡し、ローカル評価のconfig/model revision/実行記録を一致させる。

## 状態

未実施。Colab runtime未割当、GPU時間/VRAM計測なし、最適設定は未選択。これは計画であり最適化結果ではない。
