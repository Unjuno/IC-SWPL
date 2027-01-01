# Qwen3-0.6B 最小開発試験の実行条件

実行承認前。固定モデル revision は c1899de289a04d12100db370d81485cdf75e47ca。ローカルで配布元の重みハッシュを照合し、CPUで実効重み・KVキャッシュ・FP32/BF16の勾配を確認した。[取得記録](../results/qwen3-0.6b-local-model-receipt.json)、[生成検査](../results/qwen3-0.6b-cpu-forward.json)、[勾配検査](../results/qwen3-0.6b-cpu-gradient.json)。

## Colab実機検査と学習

既存の minimum_development 台帳と Notebook 03 を使う。L4、ネイティブBF16、専用Colab CLIランタイムを候補とする。新しく承認される上限は総4時間を候補とし、割当待ちも含める。既存の別学習セッションは対象外。F1実機検査、最小形状プロファイル、10更新の順で進める。前段の失敗時は次段を開始しない。実行中は更新ごとの保存世代を監視し、予定停止の前にはCLIと独立Notebookでの復元監査・成果物照合を行う。[既存の実行手順](../RUNBOOK.md)

## ローカル開発評価

既存設定 configs/f3.minimum.json のオフライン件数試算を確認した。学習は10更新、勾配累積4、40 micro forward。開発のみを対象に、固定Qwen64件、相関あり128件、相関除去128件、期待重み64件、合計384件を個別に採点する。4ジョブの既存予約に合わせ、ローカル側の総上限は13,500秒を候補とする。これは実測時間ではない。保存したチェックポイントの検証を経て開始し、結果は0.6B最小開発系列として記録する。

Notebook 03の実行用コピーで MODEL_SERIES を 0.6b に設定する。承認テンプレートの既定値は無効のまま保持する。0.6BはネイティブBF16を要求し、プロファイルから作る最適化設定と判断記録は f3.minimum.0.6b.optimized.json と optimization_decision.minimum.0.6b.json に分ける。再開プレビューも同じ系列のファイルを参照する。

Notebook 01の環境記録セルでは ENV_CONFIG を experiments/qwen/configs/f3.minimum.json に合わせる。ローカル解析では検証済みのチェックポイントと同梱された設定を指定する。[固定分割の照合](../results/qwen3-0.6b-minimum-data-receipt.json)と[入力長の事前検査](../results/qwen3-0.6b-minimum-length-preflight.json)を再生成データの確認に使う。
