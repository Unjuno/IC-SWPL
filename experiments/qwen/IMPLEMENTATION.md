# Phase F — 実装仕様とQwen実機受け入れ基準

> **再開保証の範囲:** trainerはoptimizer updateごとのstate snapshotとbest-effort continuation pathを持つが、exact mid-training resumeは提供しない。CPU人工モデルでの限定一致試験はQwen/CUDA環境の再開保証ではない。最終`controller.safetensors`は推論用artifactでありoptimizer stateを含まない。

> 2026-12-04追補: 実装準備と再監査を実施。初期支持範囲、有限精度診断、予算・分割・同一checkpoint照合は [READINESS_AUDIT.md](READINESS_AUDIT.md) を優先する。Qwen実機統合は未実施。

本書は数理・実装契約と実機受け入れ基準である。Qwen/CUDA統合と実機性能は未検証だが、CPU単体検査を含む初期実装は存在する。対象は実重みへの直接摂動。LoRAや有限候補の選択を主方式に置き換えない。原案全体をGaussian copula等の特定分布族に限定しない。

## 適用モデル系列とshape

数理仕様の下記0.6B寸法は既存初期系列の例であり、全Qwen系列に共通するshapeではない。研究者の大規模モデル予算・性能測定用にQwen3-4Bを別の未実施開発系列として追加した。4Bはmodel/tokenizer revision `1cfa9a7208912126459214e8b04321603b3df60c` ([公式config](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json))、対象`model.layers.14.mlp.down_proj.weight`、shape `[2560, 9728]`、座標数`m=24,903,680`。0.6Bの`[1024,3072]`・3,145,728座標の記憶量・計算量を4Bへ流用してはならない。対応する実験configは`configs/*4b.json`でrevisionとtarget shapeを照合し、実行時にもモデルからshapeをassertする。4B実機load・CUDA動作・VRAM/速度は未検証である。

## 1. 数理仕様

記号表（全てSI単位1。モデル内部の無次元数値）:

| 記号 | 意味・定義 | 型・範囲 |
|---|---|---|
| x | prompt token列（回答を除く） | 整数ベクトル |
| h | 凍結した入力表現から得る制御器入力 | 実ベクトル |
| W0 | 初期基準行列 | 実行列。0.6B例は1024×3072、4B開発系列は2560×9728 |
| j | 行列要素の座標 | 1..m、整数 |
| m | 行列要素数 | 正整数。0.6B例は3,145,728、4B開発系列は24,903,680 |
| alpha | 最大相対摂動幅 | 実数、0..1 |
| a | 固定絶対摂動上限 | a=alpha×RMS(W0)、非負実数 |
| q_j,k | 8区間分位点の第k節点 | k=0..8、-a..aの実数、単調 |
| Q_j | 節点間線形補間した分位点 | [0,1]→[-a,a] |
| b_j | hに依存する相関方向 | d次元実ベクトル |
| d | 相関潜在次元 | 非負整数 |
| g | 共有乱数 | d次元標準正規ベクトル |
| e_j | 座標固有乱数 | 独立標準正規スカラー、gと独立 |
| Phi | 標準正規CDF | 実数→[0,1] |
| u_j | 条件付き分位点入力 | [0,1]の確率スカラー |
| delta_j | Q_j(u_j) | [-a,a]の確率スカラー |
| W_eff | 実効行列 W0+delta | 確率行列 |
| mu_j | 条件付き期待摂動 | [-a,a]の実スカラー |

a = alpha × sqrt(mean(W0^2)) をFP32以上で初期化時に計算して固定。凍結基準に対する変更では絶対上限も全群同一にする。alpha=0のゼロ摂動検査を必須にする。

独立乱数の場合は u_j=Phi(e_j)。相関ありの場合は

u_j = Phi((e_j + dot(b_j,g))/sqrt(1+dot(b_j,b_j))).

固定promptでは e_j+dot(b_j,g) は平均0、分散1+dot(b_j,b_j)の正規乱数。したがって正規化後は標準正規、CDF変換後のu_jは一様であり、相関を除いても理論上の周辺分布は同じ。実装ではFP32の丸め誤差とCDF端点を検査する。

Q_j は u=0,1/8,...,1 における節点の単調区分線形補間。生成器が9個の節点を直接学習する代わりに、10個のlogitをsoftmaxし、先頭から9個の累積和を[-a,a]へ写像する。最後の確率は右側の余白、最初の確率は左側の余白を表す。有限logitで支持範囲を狭くできる。固定端点版とは別アブレーション。節点間の確率幅は等しいが値幅は異なり、非対称・多峰性を表現できる。解析的期待値は

mu_j = (q_j,0 + 2*sum(k=1..7,q_j,k) + q_j,8)/16.

区間ごとの台形積分により厳密（浮動小数点誤差を除く）。中央値は期待値と区別する。

W_eff[j]=W0[j]+delta_j。全量をFP32で加算した後、使用するlinearの演算dtypeに変換。数学的上限と丸め後の実効変化を両方評価する。丸め後の上限違反は許容誤差を定義し、それを超えた場合は停止または表現可能な内側の値へ丸める。単位チェック: 全て無次元、同一スケールの基準重みと摂動の加算・上限は整合。

## 2. 共有生成器（初期候補）

prompt-only表現: 凍結したtoken embeddingのattention mask付き平均（または対象層より前の凍結hidden statesの平均を別アブレーション）。推論時に未来token、回答、gold label、損失は使用しない。trainでは回答系列と結合する前にprompt表現を抽出し、gradientを基準側に伝播させない。

生成器: 入力表現を16次元に射影し、対象行列の行・列の学習可能埋め込み（各4次元）と初期重み値のRMS正規化を共有MLPに入力する。例: 25→16→(10+d)、d=4。実装時のshape: 16+4+4+1=25。各座標の10 logitsと4相関係数を出力する。入力情報を共有しても座標ごとに分布を持つ。生成器係数・バッファは実測し、各対照群の容量を記録。明示的な全重み別パラメータ表、別モデル候補の保管は用いない。初期化は支持が狭く中心が0に近い設定を候補とし、ゼロ摂動そのものは別のalpha=0で厳密検査。飽和・勾配消失・過小/過大分散をdevで測る。

数百万〜数千万座標に対する中間テンソルは大きい（4B対象は24,903,680座標）。行または座標chunk（例65536座標）ごとに分布を生成してW_effを組み立て、必要ならactivation checkpointingで逆伝播時の再計算を行う。chunk分割で乱数系列を変えないようseedと座標対応を固定する。chunk化だけで学習時activationメモリが削減されるとは限らないので、ピークVRAMを測る。OOM時は停止し、chunk/対象範囲の変更は新しい開発条件として記録。固定した確認条件を黙って変更しない。

## 3. Qwenへの組み込み

- PyTorch eager + Transformers SDPAを初期backendとする。Qwen3-0.6BまたはQwen3-4Bの系列に対応するpinned configに従って対象パスとshapeを実行時に確認する。0.6B例の寸法を4Bへ流用しない。
- 基準モデルの全parametersをrequires_grad=Falseとし、optimizerへ制御器だけを渡す。model.eval()とcontroller.train()を独立に設定。eval()は勾配停止ではない。
- 実効重みをtorch.nn.functional.linearまたはtorch.func.functional_callで適用する。推論時の固定contextも同じ実効重みを参照する。Parameterの.dataへのin-place代入、detachしたコピーへの代入、学習時のモデル全体へのtorch.no_grad()は禁止（勾配切断・基準破壊を防ぐ）。事後の基準hash一致を検証する。tie_word_embeddingsは変更しない。
- 学習: 1 promptずつ実効重みを一回抽出し、prompt+targetの全forwardで同一行列を使用。prompt部分のlabelsは-100、targetとEOSのみに損失を与える。use_cache=False。FP32の制御器へ逆伝播し、勾配累積後にupdateする。
- 推論: promptを読み取った時点で実効行列を一度抽出して保持。prefillから最後のdecodeまで一切再抽出しない。実効行列とcacheは例ごとに破棄。初期microbatch=1、異なるprompt用の実効行列を同じlinearに誤適用しない。generate内のforward hookがtokenごとに抽出する設計は禁止。
- evalモードでdropoutを停止し、token greedy decodingを用いる。抽出seed、学習seed、データseedを分離する。CPU/GPU generatorのseedだけで異なるbackend間のbitwise一致を保証しない。

概念擬似コード（そのまま実行するコードではない）:

~~~python
prompt = build_prompt(example.question, example.choices)
h = prompt_only_encoder(prompt)  # 基準は凍結
q, b = controller(h, frozen_weight_metadata)
delta = sample_once(q, b, rng=weight_rng)
effective_weight = (base_weight.float() + delta).to(base_weight.dtype)

# training: differentiable replacement of the actual matrix
logits = forward_with_fixed_effective_weight(
    model, effective_weight, prompt_plus_target, use_cache=False
)
loss = response_token_cross_entropy(logits, labels)
loss.backward()

# evaluation: same tensor for prefill AND all decode calls
response = greedy_generate_with_fixed_effective_weight(
    model, prompt, effective_weight, use_cache=True
)
# scorer is separate; reference never enters controller or generator
score = exact_match(response, reference)
~~~

分布の期待値対照ではsample_onceを解析的muに置き換える。相関除去対照では同一qを使用してbをゼロにする。どちらも新たな学習・候補選択を行わない。学習時のdtype変換は通常自動微分上は勾配を通すが、実際の丸め・小摂動消失を別に確認する。

## 4. 実装受け入れ基準（Qwen実機は未実施）

以下は実機統合前後に満たす基準。人工モデル/CPUで対応する一部の数値・勾配・凍結・復元ケースをオフライン検査済みだが、表のQwen受け入れ条件を通過したという意味ではない。項目別の現状は [VERIFICATION.md](VERIFICATION.md) を参照。

| ID | 検査 | PASS条件案 |
|---|---|---|
| T01 | alpha=0 | 同一モデル・同一dtype/backendの直接forwardと出力一致（CPU FP32 atol=1e-6/rtol=1e-5候補、GPUは測定により事前固定）、生成結果も一致 |
| T02 | 基準凍結 | 学習前後でW0のtensor bytes/hash一致。基準gradなし |
| T03 | 上限・単調性 | 全節点単調、FP32 deltaが±a以内（丸め許容事前定義）、実効dtypeでの逸脱も検査 |
| T04 | 周辺分布 | 固定promptの独立化前後のuとqの周辺分布をFP64/FP32の小規模MCで検査。KS閾値は事前のサンプル数と多重比較に基づく。相関方向の変更も検査 |
| T05 | 期待値 | 解析式と数値積分・MC平均の差が許容範囲内 |
| T06 | 勾配 | 小型モデルFP64で固定乱数の有限差分/gradcheck（atol=1e-5, rtol=1e-3候補）。実Qwenで有限な非ゼロcontroller勾配を確認 |
| T07 | 一回抽出 | generate 1回で抽出counter=1、全tokenでW_eff ID/hash不変 |
| T08 | KV cache / 生成中重み固定 | 同一W_effでcached/uncached raw logits・greedy出力を比較。F1 smokeは系列・各step argmax一致とlogit有限性に加え、cached/uncachedそれぞれ対象linearの2回以上のforwardで同一W_eff objectと一回bindを要求・記録する。最大絶対差/RMS差・最小top1 marginを保存。backend依存の数値許容差は仮定せず、実測後F4前に固定 |
| T09 | 正解漏洩 | prompt固定で正解を書き換えてもq,b,W_effが同一（同一乱数） |
| T10 | 有限精度 | FP32/ BF16で実効変化座標率・摂動RMS/分位点を記録。非ゼロalphaで全座標が丸め消失する場合は停止 |
| T11 | データ | splitのID/hash非重複、採点規則、マスク、長さ条件確認 |
| T12 | 復元 | checkpointから同一条件の期待重み・一回抽出を再現（backend同一） |
| T13 | リソース | GPU型番/VRAM/driver/clock（実測可能な範囲）/batch、ピークVRAM、同期済み時間記録。承認上限内 |
| T14 | 群統制 | 対照のモデル版・入力・デコード・採点一致、係数/保存容量差を報告 |
| T15 | test guard | F4承認前にtestの採点・学習利用を拒否、設定SHAを照合 |

数値許容値は候補であり、F1の数値検査で定めた後F4で固定。T04の有限サンプル検査は理論証明の代替でない。全てのゲートは成功を捏造せずFAIL/UNCERTAINをログに残す。

## 5. 拡張条件

最初の対象行列で移植可能性と費用を確認した後、層数を4、14、28へ拡張する案を評価。前段階をクリアしただけで全層同時摂動が有効とは仮定しない。FP32とBF16、行列ごとの固定RMS、絶対上限対照、入力依存性、相関、支持範囲、同時学習を別々に切り分ける。将来の量子化はdequantization・scale/zero-point・丸めとkernel ABIを含む独立試験とする。

参照: [PyTorch functional_call](https://docs.pytorch.org/docs/stable/generated/torch.func.functional_call.html), [Transformers KV cache](https://huggingface.co/docs/transformers/kv_cache), [Qwen3 config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/167b8104f88905a951069f5f95f9776908da5f68/config.json).
