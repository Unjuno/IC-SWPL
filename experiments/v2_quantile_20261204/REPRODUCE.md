# 再現手順と実行上の前提

## 実行環境

今回の実測環境は `ENVIRONMENT.json`、解析対照の環境は `analytic/ENVIRONMENT.json` に保存した。Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0、pandas 2.2.3、matplotlib 3.10.8、threadpoolctl 3.6.0 を使用する。CPU float64 の計算で、PyTorch・CUDA・量子化backend・zero-pointは使用しない。BLAS実装やCPUによる丸め差はあり得るため、異なる環境で全ビット一致を要求する設計ではない。検査の許容誤差と同じCPU環境での保存再開の厳密一致を区別する。

`core_v2.py` と `run_pilot_v2.py` はスタンドアロンで、旧パイロットのコードへ依存しない。ファイルの相対位置を維持し、このディレクトリ内で以下を実行する。

## 検査してから実験を実行する

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python verify_v2.py --acceptance --runner
python analytic_toys.py
python run_pilot_v2.py --stage all --workers 6
python verify_evaluation_v2.py
python evaluate_v2.py --workers 3
python analyze_results_v2.py
python checks/verify_saved_v2.py
```

`verify_evaluation_v2.py` と保存結果検査のコマンドの引数は各ファイルの `--help` で確認できる。公開される保存結果検査のソースが必要とするCLIオプションは最終レポートにも記す。

本学習は `checks/implementation_acceptance.json` に記録されたコア・学習ドライバ・計画書のハッシュと実ファイルが一致しない限り実行しない。コードや条件を変更した場合は別ディレクトリ・別実験として、検査と計画の固定をやり直す。

既存の完了チェックポイントがあれば、ソース・データ・初期値・基準重み・設定の一致を確認して再利用する。最初から独立に再実行する場合は、この実験ディレクトリを別の場所へコピーし、コピー先の `results/`、`manifests/`、`evaluation/`、`analysis/` を退避して実行する。原データや公開結果を上書きする必要はない。

## 学習と評価の分離

- 学習ドライバはtrainとvalidationだけを参照し、全96条件・102最適化段階を終了してから評価を行う。
- checkpointの `phi` はvalidationで選んだ重み、`final_phi` は最終更新の重み。両者を混同しない。
- 乱数はデータ、初期化、minibatch、学習抽出、validation、testに分けて保存する。
- テストの32〜128反復は、一度抽出して推論する方式の期待損失を数値積分するための反復。32〜128予測を平均して一つの出力にする方式へ変更していない。
- `mean_prediction_mse_diagnostic` は参考用の平均予測損失であり、主指標 `mse` と置き換えない。
- `__mean` は入力ごとの条件付き平均重みで一度予測した診断。予測を平均したものではない。
- `__independent` は同じ学習済み分位点の連動だけを除き、`__shuffle` は入力をモデルへ渡したまま分布生成器への条件だけを固定順列で入れ替える。

## 件数・時間・費用

102最適化段階は、96最終条件と、比較用STATICの第一段階6個からなる。初期・選択・最終状態や平均重み診断を追加の独立学習試行と数えない。

`training_seconds` は更新ループ内のvalidationを含む壁時計時間。`validation_seconds` には初回validationも入る。この二つを足して総学習時間にしない。実験全体の壁時計時間は `manifests/base.json` と `manifests/post.json` の `wall_seconds` に記録する。並列workerの各所要時間の総和も経過時間とは異なる。

保存係数数はQAC/QSCが771、DETが770、RESIDが772、STATICが771。これは実メモリ・FLOPs・遅延の一致を意味しない。座標特徴とcapのキャッシュ、最適化状態、実行時に生成する重み・中間値が追加で必要である。

## 判定の範囲

数値検査のPASSは実装の指定範囲が検査を通過したという意味であり、研究仮説のPASSではない。Bは開発3 seedsの探索で、中央値・最小最大・同じseed内の差を報告する。一般的有効性、Qwenへの適用、言語能力、モデル幅のスケーリングは別実験である。
