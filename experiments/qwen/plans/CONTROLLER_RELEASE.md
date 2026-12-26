# Qwen3-4Bと学習済み分布生成器で1問を解く

[ローカル用CLI](../tools/controller_release.py) はR15のseed 101で学習した相関あり生成器を扱う。開発用のモデルである。性能の比較には[固定した開発パネル](../results/normal_t4_emulated_r15/panel32/README.md)を使う。以下の自由入力は採点しない。

## 用意するもの

- 書き出しには[5条件すべての監査レポート](../results/normal_t4_emulated_r15/seed_101/README.md#verifying-the-completed-seed)、独立に確認したそのダイジェスト、相関あり条件の引き渡しZIPと同名の `.manifest.json` が必要になる。単独の学習ログからは書き出せない。
- 推論には生成器の2ファイル、書き出し用コミットのクリーンなリポジトリ、Qwen3-4Bとトークナイザの[固定した10ファイル](../results/normal_t4_emulated_r15/model_receipt.json) を使う。学習データやoptimizerは要らない。
- [ローカル環境の設定](../LOCAL_EVAL_RUNBOOK.md) に従い、`HF_HOME` に検証済みのモデルを含むキャッシュを指定する。以下は `experiments/qwen` で実行する。出力先は新規ディレクトリとする。

## 監査済みモデルの書き出し

```sh
python -m tools.controller_release export --report "$TRAIN_REPORT" \
  --report-sha256 "$TRAIN_DIGEST" --handoff "$CORRELATED_HANDOFF_ZIP" --out "$MODEL_DIR"
```

`controller.safetensors` は90,782個のFP32パラメータを含む。この生成器は専用の分位点関数とコピュラを使うため、通常のLoRAローダーでは動かない。`manifest.json` に学習設定、基準モデルと引き渡し記録のハッシュ、書き出しコミットを保存する。CLIが最後に表示するのは、`src.data.digest` によるマニフェストの正規化JSONのSHA-256である。照合には独立に受け取ったこの値を使う。改行を含むファイルのSHA-256とは区別する。

## 1問に対して回答を生成する

UTF-8のテキストファイル1個に質問だけを用意する。末尾の改行も入力に含まれる。公式テスト問題、参照解答、出力を選び直すための複数候補は使わない。

```sh
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python -m tools.controller_release infer --controller "$MODEL_DIR" \
  --manifest-sha256 "$MANIFEST_DIGEST" --prompt "$QUESTION_TXT" \
  --approval-reference "$LOCAL_SCOPE" --out "$NEW_OUTPUT" --execute
```

思考モードを無効にする。テンプレート適用後の入力と生成枠128トークンが合計512以下のときだけ進む。学習seed、条件名、質問のハッシュ、抽出番号0と専用の用途名から乱数の鍵を定める。研究用パネルとは別の鍵を使う。実効行列を1回だけ抽出し、貪欲生成のすべての順伝播で同じ行列を使ったこと、摂動上限、基準重みの不変性を確認する。

`response.json` に回答、入力のハッシュ、実効行列のハッシュ、重み変化量、順伝播数と時間を保存する。`status.json` の `state` が `complete` であることを確認する。時間上限900秒は処理の区切りで検査する。ログには生成文が含まれるのでGitには自動で追加しない。
