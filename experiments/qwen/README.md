# IC-SWPL — Qwen移植実験（Phase F）実行手順

> 準備コードの追加後の最新版実行手順は **[RUNBOOK.md](RUNBOOK.md)**。以下は初回の研究計画（2026-12-04）を保存したものであり、実装前のCLI案・TODO記述は歴史的記録。実験は引き続き未実施。

**状態: PLAN ONLY / 未実施（2026-12-04 JST）**  
本ディレクトリは実験計画と実装・運用仕様のみを保存する。モデルのダウンロード、推論、学習、GPUジョブの送信、結果の生成はこの追加では行わない。以下のコマンドは将来の手順であり、現在のリポジトリに実行コードが存在することを意味しない。

## 1. 目的と既存成果との関係

人工回帰等のパイロットでは入力依存の重み調整の有用性が示された（[Phase 3](../phase3/README_JA.md)）。次に問うのは、既に事前学習・事後学習された実際の言語モデルに同じ原理を移植できるかである。パイロットの結果をQwenでの成功とみなさない。確率抽出自体の利得と、入力依存の平均重み補正の利得は別の仮説であり、前者の再現性ある優位性は未確立である。

主系列Fは公開済みの単一の Qwen/Qwen3-0.6B を凍結して使用する。入力ごとに実際の重みの有界な確率分布を生成し、回答生成前に一度だけサンプルする。回答生成中に再抽出しない。課題ごとに完成済みモデルを選択したり、複数出力を平均・選別したりしない。

### SFTの扱い

- F-A（主系列）: 公開済みの事後学習モデルをそのまま使う。追加の通常SFTなしで固定基準を評価し、分布生成器だけを教師あり学習する。これは広義の教師ありファインチューニング（PEFTに近い設定）だが、基準重みは変更しない。
- F-B（副系列）: 共通の混合課題SFT済み基準を一つ作成し、同じチェックポイントから固定基準、LoRA、決定論的制御、IC-SWPLへ分岐する。既存能力の不足や応答形式への未適応を調べる。Qwen3-0.6B-BaseからのSFTを行う場合も別系列とする。主系列の結果に混合しない。
- F-C（拡張系列）: 基準重みと分布生成器の共同学習。F-Aの移植検証後、別途計画を固定して実施する。

主系列の前にSFTする必要はない。通常SFTで得た能力を提案機構の効果に帰属させない。SFTの採否は開発データのみで決め、テスト結果を見て変更しない。

## 2. 将来の実行順序とゲート

| 段階 | 実行内容 | 次段階に移る条件 |
|---|---|---|
| F0 | 環境・モデル・データの版固定、実装、CPU単体検査 | 必須テスト全件PASS |
| F1 | GPUで1行列・1プロンプトの動作確認、ゼロ摂動、BF16/FP32の差、逆伝播、キャッシュ整合性、ピークVRAM測定 | 基準一致・勾配・上限・一回抽出・メモリ条件PASS |
| F2 | 公開済みQwenの固定基準評価（開発データのみ） | 課題・採点・生成条件・主要比較を固定できる |
| F3 | 小規模学習、3対応seed、対照群比較（開発データのみ） | 学習安定、少なくとも実装上の移植可能性が確認できる |
| F4 | 設定・予算・評価指標・データ分割・seed固定、独立確認計画を承認 | テスト未閲覧、全構成を再現可能 |
| F5 | 新規20対応seed、公式テスト分割を一度開封し比較・集計 | PROTOCOL.mdの判定。FAIL/UNCERTAINも保存 |
| F6 | 対象行列・層数拡張、機能容量の検証、必要なら別系列SFT | F5の証拠とコストから別途判断 |

F0〜F6は将来の実行順であり、本追加時点では全て未実施。3 seedsは開発目的で、20 seedsは暫定確認規模。予算不足時は確認試験を延期し、少数seedを確認成功と呼ばない。

## 3. 環境と準備

初回候補: Linux x86_64, Python 3.11, CUDA対応PyTorch、Transformers（Qwen3対応4.51以降）、Datasets、Safetensors、PEFT（LoRA対照用）、NumPy、pytest。実行前に互換性確認、Python/CUDA/driver/ABI・パッケージ・wheelハッシュ・モデルとトークナイザのrevisionを固定する。CPU参照はFP32/FP64、GPUはBF16基準モデルとFP32分布計算を候補にする。初期試験では量子化、torch.compile、分散学習を使わない。GPUはBF16対応24 GiB級が候補（例: L4/A10）、実際の必要VRAMは未測定で保証しない。FP32基準対照を別途行う。

環境調査（以下は将来実施）:

~~~bash
git clone https://github.com/Unjuno/IC-SWPL.git
cd IC-SWPL
git rev-parse HEAD
python --version
nvidia-smi
python -m venv .venv
source .venv/bin/activate
# GPU/ドライバに適合したPyTorch wheelを選定してから、
# 全依存をhash付きlockへ固定する。lock完成後にのみ実行:
python -m pip install --require-hashes -r experiments/qwen/requirements.lock
python -m pip check
~~~

モデル・データは公式配布元から取得する。版固定前にモデル重みを取得しない。公開済みリポジトリにアクセストークン、個人情報、モデル重み、生の外部データをコミットしない。モデル/データのライセンス、利用条件を確認する。

GPU Control経由で実行する場合、GitHub App接続・対象repoの選択、登録、commit固定、実行マニフェストとhash付き依存ファイルの適合、GPU/予算/時間の承認が必要。2026-12-04時点の接続確認ではGITHUB_APP_NOT_CONFIGUREDが返った。管理者設定を解消するまではこの経路はブロック中。GPU Controlの仕様は実行前に再取得する。ローカルGPU等での手動実行は別経路。課金を伴うジョブは別途明示的に承認する。本追加ではマニフェスト・自動実行workflowを作らない。

## 4. 実装予定の構造（未作成）

~~~text
experiments/qwen/
  README.md           # この手順
  PROTOCOL.md         # 条件・対照・評価仕様
  IMPLEMENTATION.md   # 実装詳細
  requirements.lock   # TODO: 環境選定後
  configs/f0.json     # TODO: スモーク検査設定
  configs/f3.json     # TODO: 開発試験設定
  configs/f5.json     # TODO: 確認試験固定設定
  src/
    data.py           # TODO: データ分割・正解抽出
    distribution.py   # TODO: 有界分位点・依存構造
    qwen_adapter.py   # TODO: 実重みへの適用・一回抽出
    train.py          # TODO: 教師あり学習
    evaluate.py       # TODO: 一回抽出の評価
    analyze.py        # TODO: 対応比較と信頼区間
  tests/              # TODO: 数値・勾配・漏洩・キャッシュ検査
~~~

将来のCLI契約（**現時点では実行不可**、実装時に各引数とエラー処理を整備する）:

~~~bash
python -m pytest experiments/qwen/tests -q
python experiments/qwen/src/data.py --config experiments/qwen/configs/f0.json --out runs/f0/data
python experiments/qwen/src/train.py --config experiments/qwen/configs/f0.json --arm swpl_corr --seed 101 --out runs/f0/seed101
python experiments/qwen/src/evaluate.py --config experiments/qwen/configs/f3.json --arm frozen --split dev --out runs/f3/frozen
# F4で確認計画を固定・承認した後のみ:
python experiments/qwen/src/evaluate.py --config experiments/qwen/configs/f5.json --split test --confirm-plan-sha <承認済み計画SHA> --out runs/f5/eval
python experiments/qwen/src/analyze.py --input runs/f5/eval --out runs/f5/report
~~~

runディレクトリの上書きは禁止する。途中停止時にはステータスと原因を保存し、再試行は新run IDで記録する。テスト評価は確認計画のhashと承認フラグを必須にする。

## 5. 成果物とチェックリスト

各runに config.json, environment.json, revisions.json, data_manifest.json, parameter_counts.json, train_metrics.jsonl, eval_items.jsonl, summary.json, resource_metrics.json, checkpoint hash, status.json を保存する。run ID、Git commit、seed、データID、パラメータ数、実効摂動、推論回数、デコード方法、失敗原因を追跡可能にする。学習済み重み等の大容量ファイルはGit管理外とする。

- [x] 実行手順・研究目的を文書化
- [x] 対照群・評価設計を文書化
- [x] 実装仕様・テスト項目を文書化
- [ ] 実装と依存lockの作成
- [ ] CPU単体検査
- [ ] GPU環境・費用・一回抽出検査
- [ ] 開発試験
- [ ] 事前固定・確認試験
- [ ] 結果公開

関連資料: [実験プロトコル](PROTOCOL.md) / [実装仕様](IMPLEMENTATION.md)

公式資料: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base), [Qwen3 Technical Report (arXiv:2505.09388)](https://arxiv.org/abs/2505.09388).
