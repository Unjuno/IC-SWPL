# Phase F 実行・停止手順（準備コードあり／本実験未実施）

2026-12-04。IC-SWPLを事後学習済みの単一Qwen3-0.6Bへ移植するための初期実装。パイロット結果は既存のまま。F-A主系列では通常SFTなしで基準を凍結し、IC-SWPL・決定論的補正・LoRAを学習する。F-Bの通常SFTは任意の独立系列。本書のコマンドを実行するには別途研究者の承認が必要。今回の準備では公開済みモデルの重み、実験用データセット、学習、推論、GPUジョブを取得・実行しない。

## 1. 環境（実行開始時）

リポジトリをcloneし、commitを記録する。Linux x86_64 / Python 3.11 / CUDA 12.4互換ドライバ / BF16対応GPUを候補にする。24 GiBは候補であって保証値ではない。ディスク空き容量も確認する（フルSFTモデル保存は別予算）。下記は将来の明示的な実行手順。

~~~bash
cd IC-SWPL/experiments/qwen
git rev-parse HEAD
nvidia-smi
df -h .
bash setup_env.sh resolve cuda
# requirements.lockの内容とhashを確認して保存・commitする。
bash setup_env.sh install cuda
source .venv-cuda/bin/activate
python -m src.preflight --backend cuda
python -m pytest -q tests
~~~

CPU参照は resolve/install の引数を cpu に置換する。GPU用とCPU用の依存ロックは別。requirements.in は直接依存の候補固定であり、生成済み完全hash lockではない。現在のコンテナは外部パッケージ取得不可、外部boxのディスクも不足しており、完全lock生成・CUDA・Transformersの実機統合検査は未完了。実際の環境でpreflightとpip checkを通過させること。GPU ControlのGitHub App設定も未解消のため、現段階では手動GPU経路向け。自動実行workflowや課金ジョブは作成しない。

## 2. 初回GPU動作検査 F1（承認後のみ）

~~~bash
python -m src.run smoke --config configs/f0.json --seed 101 --device cuda --out runs/f0/smoke --execute
~~~

このコマンドは実際のQwenを取得し、ゼロ摂動一致・キャッシュ有無のgreedy一致・丸め後摂動上限・制御器勾配・基準凍結を調べる。optimizer updateなし。異常はstatus.jsonに記録して停止。残りのT01-T15はIMPLEMENTATION.mdと照合し、必要な実機検査を補う。ここを通過するまではF3を実行しない。

## 3. 開発用データと固定モデル評価 F2

~~~bash
python -m src.run data --config configs/f3.json --data runs/data --split dev --execute
python -m src.run eval --config configs/f3.json --data runs/data --split dev --seed 101 --arm frozen --device cuda --out runs/f2/frozen_101 --execute
~~~

dev生成はtrain/devだけを要求する（公式testの採点・利用なし）。公式revisionはconfigに固定。ID・正規化hash・近重複監査・SHA-256で管理する。長すぎる入力は評価分母から黙って除外せず失敗として記録する。GSM8Kは最終数値、ARCは選択肢ラベルを厳格採点。独自の短答greedy評価であり、標準ベンチマークスコアとは区別する。

## 4. 開発試験 F3

まず1方式・1seedのみ。実際の時間/VRAMを見て次の計算予算を決める。

~~~bash
python -m src.run train --config configs/f3.json --data runs/data --arm swpl_corr --seed 101 --device cuda --out runs/f3/train/swpl_corr_101 --execute
python -m src.run eval --config configs/f3.json --data runs/data --split dev --arm swpl_corr --seed 101 --device cuda --checkpoint runs/f3/train/swpl_corr_101 --out runs/f3/eval/swpl_corr_101 --execute
python -m src.run eval --config configs/f3.json --data runs/data --split dev --arm swpl_corr_mean_eval --seed 101 --device cuda --checkpoint runs/f3/train/swpl_corr_101 --out runs/f3/eval/swpl_corr_mean_eval_101 --execute
python -m src.run eval --config configs/f3.json --data runs/data --split dev --arm swpl_corr_ind_eval --seed 101 --device cuda --checkpoint runs/f3/train/swpl_corr_101 --out runs/f3/eval/swpl_corr_ind_eval_101 --execute
~~~

全方式のコマンド生成（表示のみ、自動実行なし）:

~~~bash
python -m src.matrix --config configs/f3.json --data runs/data --out runs/f3 > runs/f3_commands.sh
# 内容とGPU予算を確認し、承認済みのコマンドだけ個別に実行する。
python -m src.run analyze --config configs/f3.json --data runs/data --input runs/f3/eval --split dev --out runs/f3/report --execute
~~~

matrixの既定は通常SFTを除外。既に完了したrunは上書き不可なので、一覧から除く。設定変更（alpha=0.01,0.10、FP32、更新数など）はコピーした別config/別run IDとして保存し、同一群に混ぜない。通常SFTは明示的に arm=sft で実行する（FP32学習候補、独立予算、評価は他群と同じcfg dtype）。保存済みSFTモデルを共通基準にする場合、新規configのmodel.local_checkpointにSFT run directory、model.local_manifest_shaにmodel_manifest.jsonのcanonical SHA（src.data.digest）を設定し、以後は別系列として全群を同一基準から開始する。Baseモデルを使うならmodel revisionをBase用に別途固定、tokenizer revisionを別途固定。F-C共同学習・多層摂動は未実装の拡張段階。

## 5. 独立確認 F4/F5

開発終了後、f5.template.jsonをf5.jsonにコピーし、結果を見ずに選んだ20seed・主比較・摂動幅・学習量・評価draw数・予算を確定。設定・lock・コードをcommitし、train/devの監査を終了してから確認計画を生成する。計画hashは実行時に照合される。これは操作ミス防止であり、悪意あるローカル書換えに対するセキュリティ境界ではない。

~~~bash
python -m src.run plan --config configs/f5.json --data runs/data --out runs/f5_plan.json --execute
# 計画を研究者が承認。以下の承認hashは上の出力値に置換する。
python -m src.run data --config configs/f5.json --data runs/data --split test --plan runs/f5_plan.json --confirm-plan-sha APPROVED_SHA --execute
python -m src.matrix --config configs/f5.json --data runs/data --out runs/f5 --plan runs/f5_plan.json --confirm-plan-sha APPROVED_SHA > runs/f5_commands.sh
# 承認された予算とジョブ上限内で必要なコマンドだけ個別実行。
python -m src.run analyze --config configs/f5.json --data runs/data --input runs/f5/eval --split test --out runs/f5/report --plan runs/f5_plan.json --confirm-plan-sha APPROVED_SHA --execute
~~~

確認テンプレートの16draw×20seed×全公式テスト例は重い。F3の実測時間から計算予算を算出し、承認前に必要な条件と抽出数を調整する。確認開始後は変更不可。欠損・OOM・タイムアウトはUNCERTAINまたは実装FAILとして保存し、有利なseedだけを採用しない。H-F1/F2/F3を独立判定。その他の群は探索比較。近重複の疑いはIDと類似度を監査記録に残す。公式testの完全一致重複を検出した場合は停止・計画見直しとし、黙って除外しない。

## 6. 実装上の選択と計測限界

- 実際のdown_proj重みを入力ごとに有界摂動。FP32分布、BF16変換後に上限を越える座標は基準値に戻す保守的処理（分布が離散化されるためBF16での周辺・変化率を別検査）。
- prompt-onlyの凍結embedding平均を利用。全座標に共有MLPを適用し、8区間非対称分位点、任意の支持範囲、4次元Gaussian copulaを生成する。
- LoRAは同一行列に対するrank 8の独自加算実装（32,768係数候補）。IC-SWPLは33,438係数の設計値。厳密一致ではない。detは不要な相関出力を削除。実測係数数/保存tensor bytesはparameter_counts.jsonへ。
- 学習・推論で同一の実効行列を使用し、生成終了まで再抽出なし。評価drawは別々に採点。gold answerを使うNLL forwardは生成後、同じ実効重みを用い、制御器を再呼出ししない。
- prefill/decodeの同期付きforward時間、制御器時間、CUDA peak memory、回答token NLL、摂動の最初の例/課題の診断を保存。計測フックにはオーバーヘッドがある。FLOPsは対象linearと制御器のdense積和だけの解析推定であり、モデル全体の計算量ではない。
- ベンチマーク性能、実用性、速度、VRAM、学習の収束、確率性固有の効果は未確認。CPU単体検査は実際のQwenの動作保証ではない。
- 本実装の確認ガードは手動承認とローカルhash照合。GPU Controlの専用マニフェスト、承認費用/時間上限、実機版依存lockは対象プロバイダ準備時に作成する。

## 7. ファイル

準備段階の検査結果と残件は [VERIFICATION.md](VERIFICATION.md) を参照。

src/distribution.py: 実効重み制御。src/data.py: 分割、採点、監査。src/run.py: CLI。src/analysis.py: 対応統計。src/matrix.py: dry-run command generator。src/preflight.py: 依存とGPU検査。configs/: 初期候補。tests/: offline単体検査。実験出力はruns/（Git除外）。手動操作に限り、--executeなしではモデル取得・推論・学習を開始しない。
