# Phase F 準備検査記録

2026-12-04 JST / **本実験未実施**。

## 検査結果

| 検査 | 結果 | 環境 |
|---|---|---|
| tests/test_core.py（分位点・数値積分、勾配、copula、chunk、BF16上限・重み固定、採点、対応bootstrap） | 7 passed | Linux x86_64, Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, pytest 9.0.2, OMP/MKL各1スレッド |
| tests/test_guards.py / tests/test_diagnostics.py（設定・matrix、起動禁止、計画hash、近重複、部分FLOPs） | 5 passed | Linux, Python 3.12.3, pytest 8.3.5（純Python単体検査） |
| Pythonソース構文、JSON設定、bash -n | PASS | ソース取得後にcompile/json.loads/bash -n |
| CLIの --execute なしでのデータ作成拒否 | PASS | 実行終了コード非ゼロ、出力ディレクトリ未生成 |

検査対象実装commit: 73a768969c7a858ac0f397d4f391e92f1fb00b98。CPU側はGitHub上の対象ファイルのSHA-256と、コンテナへ復元したファイルのSHA-256を一致させて実行した。ガード側は対象commitのソースを一時ディレクトリに取得して検査した。後続の準備commitでの変更はデータローダにstreaming=Trueを追加（開発時に未使用splitの実データを取得する可能性を減らす）、本検査記録とドキュメントの追加。実データ・モデルによる検査ではない。

参照した公式Qwen config（revision c1899de289a04d12100db370d81485cdf75e47ca）: num_hidden_layers=28, hidden_size=1024, intermediate_size=3072, vocab_size=151936, tie_word_embeddings=true, torch_dtype=bfloat16。対象down_projの形状は1024×3072。モデルの重みは取得していない。

## 未完了とゲート

- GPU用とCPU用の完全hash lockは未生成。直接依存候補と生成・インストールスクリプトを保存した。実際のLinux/Python 3.11/CUDA 12.4環境で依存解決・pip check・preflightを実施する。
- PyTorch/Transformers/Qwen実機統合検査、実際のtokenizerとデータセットの読込・採点検査、CUDA/BF16上限・KV cache・ピークVRAM・リソース計測は未実施。
- GPU ControlのGitHub Appは未設定との直近の接続確認結果。専用マニフェスト、費用・時間の承認、GPU環境が必要。
- F-C共同学習、多層摂動、機能容量拡張は後続の研究段階。初期の1行列主実験はコードを用意したが、動作保証や有用性の実証ではない。
- 実際のQwenモデルのダウンロード、学習、推論、実験用データの取得、GPUジョブは0件。単体検査における小型テンソルや解析用サンプルの演算は、本実験の性能測定ではない。

外部boxでrepoをcloneする試みはストレージ不足により失敗したため、公開ソースの直接取得と一時メモリ領域による純Python検査に切り替えた。既存のファイル削除やユーザー環境の清掃は行っていない。

次の実験開始時には [RUNBOOK.md](RUNBOOK.md) の順序を遵守し、F1に入る前に依存ロックとGPU予算を確定する。
