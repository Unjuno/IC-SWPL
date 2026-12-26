# Phase F — 実験プロトコル（暫定・未実施）

> 2026-12-04追補: 実装再監査で有限精度の期待重み対照、予算ゲート、評価分割、最小開発構成を追加した。最新条件は [READINESS_AUDIT.md](READINESS_AUDIT.md) と [RUNBOOK.md](RUNBOOK.md) を優先する。H-F3のBF16成績差だけで確率性固有の利得を証明しない。確認試験は未実施。

> 2026-12-06 scale extension: 研究者は「ある程度大きいモデルで計算予算・性能・限界を実測する」目的を明示した。元のQwen3-0.6B設定は保持し、開発用の別系列としてQwen3-4Bを追加する。4B系列の初期対象はlayer 14 `mlp.down_proj.weight`、shape `[2560, 9728]`、pinned revision `1cfa9a7208912126459214e8b04321603b3df60c`。[公式config](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json)は36層、hidden size 2560、intermediate size 9728を示し、[HF model metadata](https://huggingface.co/Qwen/Qwen3-4B)は約4.0225B parametersとApache-2.0を示す。4Bでの仮説検証結果はまだなく、6時間scope内で実機fit、F1、最小profile/学習の実行可否と所要時間・ピークVRAM・失敗条件を計測する探索的開発試験とする。これを独立確認やH-F1〜H-F3の判定とはみなさない。

日付: 2026-12-04 JST。確認試験の事前登録そのものではなく、そのための仕様案。開発試験後に、テスト非閲覧の状態でF4版を固定し、変更履歴とcommitを残す。

## 1. 仮説と検証範囲

- H-F1（移植可能性）: 既存の単一Qwenの重みに入力依存の有界分布を導入し、凍結基準モデルより一回抽出成功率を改善できる。
- H-F2（協調）: 同じ学習済み周辺分布を保った独立化対照より相関ありの一回抽出成功率が高い。
- H-F3（確率性固有の効果）: 同じ学習済み生成器の条件付き期待重み推論より、一回抽出成功率が高い。
- H-F4（容量・拡張性）: 同等保存バイト数で機能数を増やしたときに課題別性能を維持できる。F1〜F5の主目的ではなく、F6の別計画。

H-F1が成立してH-F2/F3が成立しないことも有用な結果。確率性の固有の優位性をH-F1の成功条件に含めない。既存モデルへの移植で新規能力の獲得や研究全般の新規性までは主張しない。

## 2. モデルと対照群

全群で同一モデルrevision・tokenizer revision・テンプレート、データ、順序seed、生成設定、評価器を使用。主系列はQwen/Qwen3-0.6B（事後学習済み）、28層、hidden size 1024、intermediate size 3072。対象はゼロ始まりのmodel.layers.14.mlp.down_proj.weight（1024×3072 = 3,145,728重み）。公式configで確認し、実行時にもshapeをassertする。バイアス、embedding、lm_headは対象外。

| ID | 方式 | 学習対象・推論 |
|---|---|---|
| frozen | 公開済み固定基準 | 追加学習なし |
| lora | LoRA | 同じdown_projに低ランク補正を学習、固定推論 |
| det | 決定論的入力依存補正 | 同じ共有生成器の容量と摂動上限に近づける。平均重みのみで学習 |
| swpl_ind | 入力依存・独立分布 | 有界分位点を学習、一回抽出 |
| swpl_corr | 入力依存・相関分布（主方式） | 有界分位点と相関を学習、一回抽出 |
| swpl_static | 入力非依存・相関分布 | 同等構造からprompt情報だけを除去 |
| swpl_corr_ind_eval | 相関除去 | swpl_corrの同じチェックポイント。周辺分布不変、推論時のみ独立化 |
| swpl_corr_mean_eval | 期待重み | swpl_corrの同じチェックポイント。抽出せず解析的平均 |
| sft | 通常SFT参考 | 共通モデルから混合課題を通常SFT、別計算予算群 |

swpl_indは独立分布として学習した対照、swpl_corr_ind_evalは学習済み同一分布の介入であり、混同しない。期待重み対照も同一チェックポイントの介入と、独立に学習したdetを区別する。追加係数数・保存バイト・更新数・訓練トークン・実行時間・実測ピークVRAMを全群記録。LoRAランク等で一致できない場合は差を明示し、完全一致と主張しない。追加係数を埋めるだけのダミーを容量統制と呼ばない。

## 3. 評価課題・データ管理

初期候補は既存能力の異なる2領域を測る英語公開ベンチマーク。公式の評価法と異なる制約付き生成なので、公開リーダーボードとの直接比較はしない。

| 課題 | 配布元 | 教師 | 採点 |
|---|---|---|---|
| 数学 | openai/gsm8k, main | trainのanswerの最終数値 | 最終数値の正規化完全一致 |
| 科学QA | allenai/ai2_arc, ARC-Challenge | trainのanswerKey | 公式choices.labelからの選択肢ラベル完全一致 |

訓練: 各課題768例、計1536例を初期案とする。GSM8Kの開発用128例はtrainから非重複で確保し、ARCは公式validationから128例を固定抽出。公式testはF5まで採点しない（GSM8K 1319例、ARC-Challenge 1172例は配布元で再確認）。条件ごとに同じ行ID・hashで固定。全分割間の完全一致および近重複を調べ、漏洩候補と除外理由を記録する。事前学習汚染は排除できないため既存能力の転用・制御の測定と限定する。新規機能の記憶容量を検証するF6では独立生成した人工規則と未知入力を用いる。

入力例は課題指示と問題文のみ。ARCは選択肢ラベルと本文を入力に含める。答えは独立フィールドに格納し、prompt-only controllerへの入力は禁止。GSM8Kは最終数値のみ、ARCはラベルのみを教師応答に使用し、例示・回答形式を全対照で共通化する。数値は厳格な単一数値出力を要求し、前後空白・桁区切りカンマ、等価な有限十進表記のみ正規化する。非数値・複数数値・空出力は不正解。ARCは空白除去後の有効ラベル一つだけを許す。採点コードの正例/負例テストを固定。失敗・長すぎる入力は黙って除外しない。事前に長さフィルタと分母を固定、件数を報告。公式テストでは全例の評価を原則とする。

### 2026-12-26 開発採点の手順差

最小試験R7の保存済み採点では、ARCで先頭の選択肢ラベルと説明、GSM8Kで一部の最終数値表現も許容していた。上記の厳格な形式要件との差を[再採点記録](results/qwen3-4b-r7-minimum-local-eval-2026-12-12/README.md#scoring-audit-on-2026-12-26)に残す。保存済みの正誤を上書きしない。

通常開発では各要求に対して、手順書どおりの厳格な得点を主報告し、過去実装の得点、明示的な太字の最終回答も許容した事後感度分析、形式適合数、生成上限到達数を別々に表示する。どの採点でも全要求を分母に含める。開発用の照合には `python -m tools.diagnose_dev_scoring` を使う。形式の違いで結論が変わる場合はその差を記録する。独立確認に先立ち、採点規則と実装の一致を境界例で検査し、主要評価指標、入力文、出力上限と併せて事前固定と研究者承認を要する。

## 4. 初期設定

| 項目 | F1/F3候補 |
|---|---|
| 対象 | 第14 indexのdown_proj 1行列 |
| 摂動上限 | 固定初期行列RMSの1%, 5%, 10%（5%を主条件候補） |
| 分位点 | 8区間、端点学習可能。対称性・ゼロ平均は強制しない |
| 依存構造 | Gaussian copula、潜在次元4（0で独立） |
| 訓練精度 | 基準BF16、制御器FP32、FP32参照 |
| Optimizer | AdamW, LR 1e-4候補、制御器のみ、weight decay 0候補 |
| batch | micro batch 1 prompt、勾配累積16 |
| 長さ | prompt+target上限512 tokens、生成上限32 new tokens候補 |
| 更新数 | F1: 1〜10、F3: 100→1000、必要に応じ4000（予算・dev基準で固定） |
| 開発seed | 101,102,103 |
| 確認seed | 1001〜1020を20 seed候補として提示。実測費用と検出力・被覆校正を踏まえ、test閲覧前に個数とIDを固定 |
| データ分割seed | 20261204、学習seedと独立 |
| 評価 | 1プロンプトにつき1実効重み抽出、greedy token decoding |
| MC | 開発は入力当たり4独立抽出、確認は16候補。各抽出は独立した一回推論として採点 |

Qwen chat templateでenable_thinking=Falseを固定。greedyはトークン抽出の乱数を除いて重みの寄与を分離する実験上の選択であり、公式推奨のサンプリング設定での最高性能は主張しない。対話履歴は各例独立。固定・決定論的群は同一出力をMC回数分複製して独立試行数に数えない。

確認seed数は20を固定要件としない。F3の実測時間、承認済み上限、事前に行う検出力・区間被覆校正から妥当な個数を選び、F4でconfig・plan hashとともに固定する。確認configの`minimum_decision_seeds`は、PASS/FAIL判定を出せるseed数の下限としてplan hashに固定する。未設定・設定不整合はconfig read時に拒否する。seed間成分の計算上の下限2と判定下限は別物である。既定templateは暫定的に20 seedを入れた候補だが、統計レビュー・実測budgetによる妥当性確定前は承認済み条件ではない。少数seedで判定下限未満、または不確かさが大きい場合はPASS/FAILを出さずUNCERTAINとする。

損失は回答トークンのみのcross entropy。trainだけで勾配を更新し、devのみで条件選択・早期停止。各方式の同等探索予算を記録し、確認試験で条件を変更しない。必要に応じ同一prompt/targetの切断位置をテストし、EOSを扱う。基準モデルを常に凍結（通常SFT参考と別系列F-Cを除く）。

## 5. 指標・判定

変数表（全て無次元、確率/実スカラーまたは整数）:

| 記号 | 意味 | 定義・範囲/型 | SI |
|---|---|---|---|
| s | 対応学習seed | 1..S、整数添字 | 1 |
| t | 課題 | 1..T、整数添字 | 1 |
| i | 課題内の評価例 | 1..N_t、整数添字 | 1 |
| r | 一回抽出の反復番号 | 1..R、整数添字 | 1 |
| c | 方式 | 群ID、カテゴリ | 1 |
| Y | 個別生成の成功 | Y[c,s,t,i,r]∈{0,1} | 1 |
| A | seed別マクロ成功率 | 課題内の例・抽出平均を課題間等重み平均、[0,1] | 1 |
| D | 対応差 | A[提案,s]-A[対照,s]、[-1,1] | 1 |
| S,T,N_t,R | 各添字の数 | 正整数 | 1 |

主要指標:
A[c,s] = mean_t(mean_i(mean_r(Y[c,s,t,i,r])))。
方式間効果は対応seed差Dの平均。百分率表示時の差はポイントとして100倍する。各Yは別々の一回抽出から生じる。反復抽出で出力を平均、投票、最適選別しない。単位チェック: YもAもDも無次元。副指標として課題別成功率、回答token NLL、摂動RMS・最大値・分位点・実際に変化した座標割合、相関、追加保存バイト、VRAM、レイテンシ（prefill/decode、同期済みCUDA timing）、FLOPs推定とその算出法を保存。

主比較 H-F1 = swpl_corr vs frozen。H-F2 = swpl_corr vs swpl_corr_ind_eval、H-F3 = swpl_corr vs swpl_corr_mean_eval。H-F1の暫定実用閾値は+5ポイント、H-F2/F3も同じ閾値を候補とする。F4で固定する。主要CIは、task別のseed/example/seed×example/within-cell MC分散成分推定値を組み合わせたSatterthwaite自由度のt区間とする。seed・課題内共通例を対応させ、群間の抽出は独立として分散を推定する。crossed percentile bootstrapも感度比較として保存する。MC反復・入力・seedを独立seedとして扱わない。課題は固定層。誤差率のファミリーを事前に定義する: H-F1は主要仮説として両側95% CIを個別に使い、H-F2/H-F3は副次仮説ファミリーとして各両側97.5% CIを使うBonferroni補正でファミリー内FWERを最大5%に抑える。これは3比較全体のFWERを5%に抑える設計ではない。各比較のdecisionは同じ補正済み主要CIから計算する。少数seedでは参考区間とし、全seedの差も報告する。現行解析は各課題・seed・例の完全な矩形データと両群同数drawを要求し、不均衡や欠損を検出した場合は区間を出さず失敗させる。分散成分の境界推定・均衡random-effects近似・自由度近似に依存するため、合成校正は限定条件での診断であり統計的妥当性を確定しない。異質性と確認候補seed/example構成に合わせた追加校正および統計レビューを、確認計画承認前に行う。

2026-12-05の探索的family校正は[`VERIFICATION.md`](VERIFICATION.md#副次比較ファミリーの探索的合成校正2026-12-05-jst)と [`results/secondary_family_synthetic_calibration.json`](results/secondary_family_synthetic_calibration.json) に保存した。80 simulation反復の独立null比較条件で、97.5% CIを各2比較に使ったとき同時null排除は0/80だったが、95% Wilson上限は4.58%。例数・seed数・効果DGPは確認候補と一致しないため、確認計画に使う校正としては不足である。

再監査の結果、上記JSONの`familywise_null_exclusion_rate`は各比較のCIが**すべて**nullを除外した割合（同時棄却）で、FWER（少なくとも1比較が誤棄却される率）ではないと判明した。過去のJSON・記述は履歴として保存するが、多重比較誤差率の校正根拠には使わない。修正版CLIではnull比較のいずれかが両側CIで0を除外する割合をFWERとして集計し、全比較同時棄却率は別fieldへ分ける。

## 課題間の効果異質性を含む探索的校正

確認候補の2課題例数（1,319/1,172）、20 seed、各例16 drawのCPU合成DGPに、課題効果を+8 / -8ポイントずらす条件を追加する。平均効果0の場合にも片課題では正、他方では負の効果がある。300 simulation × 300 interval-bootstrap反復では、主Satterthwaite CI被覆は名目95%区間で283/300=94.3%（Wilson MC 95%区間 .911–.964）、97.5%区間で289/300=96.3%（.936–.979）。独立した2 null比較に対する97.5% CIのFWERは17/300=5.7%（.036–.089）で、Monte Carlo区間が5%をまたぐため妥当性はUNCERTAIN。反復数300の点推定からFWER保証を主張しない。

真の平均効果5%のPASS率は95% CI条件で53.3%、97.5%で48.7%、7.5%では双方100%だった。5%で約半数となるのは点推定にも+5ポイントを要求する判定規則に沿う。この限定DGPは任意の課題効果分布、Qwen由来の効果、実データ検出力を保証せず、確認計画前の追加校正・統計レビューは残る。生記録: [`results/task_effect_heterogeneity_confirmation_shape.json`](results/task_effect_heterogeneity_confirmation_shape.json)。同じDGPで修正前に実行したJSONは旧集計（同時全棄却）として [`results/task_effect_heterogeneity_joint_exclusion_preliminary.json`](results/task_effect_heterogeneity_joint_exclusion_preliminary.json) に保持する。

### FWER Monte Carlo精度の追加確認（2026-12-06）

同じnull DGP・確認候補形状でsimulationを1,000回、interval bootstrapを各500回に増やした。主Satterthwaite CIのcoverageは97.0%（Wilson Monte Carlo 95%区間 .957–.979）、2比較familyのFWERは5.4%（.042–.070、MC SE約0.71ポイント）、全比較同時棄却は0.1%（.00018–.00564）。前回300反復のFWER 5.7%（.036–.089）よりMonte Carlo区間は狭いが、5%を含むため判定はUNCERTAINのまま。これは候補構成に合わせた独立比較の合成null DGPに限る。Qwen/実データ上の妥当性やFWER保証ではなく、統計レビューも未実施。生記録は [`results/task_heterogeneity_fwer_1000.json`](results/task_heterogeneity_fwer_1000.json)。

判定候補: PASS = 点推定が+5pt以上かつ対応差の95%CI下限が0より大きい。これは5pt以上の真の効果を証明する条件ではない（その主張には下限5pt以上が必要）。FAIL = CI上限が+5pt未満（実用閾値未達の根拠）。それ以外はUNCERTAIN。実装テスト未達・費用制限・不十分なseed数も理由を付してUNCERTAIN、または実装FAILとして別記。H-F1失敗でもH-F2/F3の結果を隠さない。

uncertainty report: task別のmethod-of-moments推定値はraw/nonnegative両方を保存する。MC分散をpaired per-draw差から推定しinteraction mean squareから除く。grand-mean分散はtask平均化と各成分の標本数を反映する。seed間分散から控除するwithin-seed sampling noiseはinteraction/MC成分のみ。同じtask例を全training seedに共有するため、example主効果はseed平均間の変動には含まれず、grand-mean example成分として別に加算する。Satterthwaite自由度は近似であり、成分境界・異質性・小seed数での被覆は十分確立していない。percentile bootstrap区間も感度分析用に保存する。数値丸めの影響は引き続き`precision.py`で別途扱う。成分を単純加算しない。確認試験停止は実装失敗、NaN、上限違反、OOMまたは承認予算上限に限り、有利な中間成績では停止しない。

### 旧percentile bootstrapの合成校正（履歴・主解析から除外）

実装commit `9f12c1e8d4706e221bd91551dd158bbc90a5eabb`、WSL2 Ubuntu 24.04.3 / Python 3.12.3 / NumPy 2.5.5 / PyTorch 2.6.0+cpuで、2固定task、20 seed、各task/seed 128例、各例16独立Bernoulli抽出、200 simulation反復、各CI 500 bootstrap反復を実行した。seed効果と例効果を両群で共有し、各群の抽出は独立。詳細な条件・seed・Wilson Monte Carlo区間は [`results/bootstrap_calibration_synthetic.json`](results/bootstrap_calibration_synthetic.json)。モデル・データ・GPUは使用していない。

既定のMC追加分散なしでは、名目95% CIの被覆は効果0/5/7.5/10%で200/200、199/200、200/200、200/200。名目97.5%では198/200、200/200、200/200、200/200。Wilson 95% Monte Carlo区間は成果JSONに保存した。効果0でCI下限が0を超えたケースは0/200。実用閾値5%と同じ真値のとき、現行PASS条件を満たした割合は95% CIで90/200、97.5% CIで98/200。点推定自体に5%以上を要求するため、真値が閾値ちょうどのとき約半数となる条件に整合する。真値7.5%・10%では各200/200だったが、200反復の合成条件だけから実試験の検出力を断定しない。セル内MC分散を正規近似で加える感度モードは区間幅を広げたため、二重計上を避ける既定モードにはしない。

この初期校正は均衡した二値データ・固定2 taskの一条件のみであり、Qwen性能の証拠ではない。名目被覆を確定したり、入力/seed/抽出の分散成分を個別推定したりするには不十分。欠損・不均衡、効果異質性、draw数、seed数、実際の確認例数に合わせた追加simulationと、統計レビューを確認計画承認前に行う。

さらに確認候補の不均衡なtask例数（1,319 / 1,172）で、同じ20 seeds・16 draws、100 simulation × 200 bootstrap反復を実行した。CPU実測所要は263.01秒。既定法のcoverageは95% CIで99/100、100/100、100/100、99/100、97.5% CIで100/100、99/100、100/100、100/100（真の効果0/5/7.5/10%）。nullでCI下限が0を超えたケースは0/100。真の5%効果でPASSは各区間53/100、真の7.5%・10%効果は各100/100だった。これは旧percentile法の履歴結果で、以下のSatterthwaite-t法が主要CIとなったため、現在の推論校正としては使わない。実test例は取得・参照していない。実行記録は [`results/bootstrap_calibration_confirmation_shape.json`](results/bootstrap_calibration_confirmation_shape.json)。

### variance-components Satterthwaite-t CIの合成校正（実験結果ではない）

解析commit `8c41f392b07dcad2f241d2156d48eef8d31b6bbc`（`analysis.py` SHA256 `1185f1155a9e3ca1f39ee24018d47ffa254856634fa9579ba26c42de628299c5`、`calibrate.py` SHA256 `ecb566cf9b5bb24b9864f1deac3e3aa7239a9a6b0be1165f2da80948a59a52e6`）で再実行。WSL2 Ubuntu / Python 3.12.3 / NumPy 2.5.5、CPUのみ。task別N=1319/1172、20 seeds、16 draws、共通seed shift Uniform(-.04,.04)、共通example shift Uniform(-.06,.06)、arm間独立Bernoulli。異質性条件ではcontrol成功確率を.5、treatment成功確率を.5+seed shift+example shift+真の効果とする。seed/example shiftは全seedで同じtask例に共有する。生JSONにCLI、seed、commit、source hashes、runtimeを記録。予算計算・モデル・公式データは使用していない。なお、共有example主効果をseed間分散補正から誤って控除していた前版の校正結果は履歴扱いとし、以下の値を差し替えた最終CPU校正とする。

効果0の500反復で95% CI coverageは473/500=94.6%（Wilson 95% MC区間 .923–.963）、CIが0を除外した割合は3.2%（.020–.051）。97.5% CI coverageは483/500=96.6%（.946–.979）、null除外は1.6%（.008–.031）。旧percentile bootstrapのcoverageはそれぞれ93.2%と95.8%、null除外は4.2%と2.2%で、t区間はこのDGPで改善したが、500反復の有限Monte Carlo誤差を含む限定的な校正である。corrected command elapsed 175.62秒。

真の効果5%/7.5%の各300反復では、95% CI coverageが93.3%/95.3%、97.5% CIが96.7%/97.0%。現在のPASS規則（点推定が5%以上かつCI下限が0超）を満たした割合は、真の5%で47.0%/51.7%、真の7.5%で300/300。5%時の約半数は点推定にも5%を要求する規則と整合する。corrected command elapsed 217.66秒。これらは合成Bernoulli DGPへの校正結果で、Qwen性能や実データ上の検出力を示さない。異なる効果構造・欠損・計算backendでの被覆保証にはならず、統計レビューと追加校正を確認計画承認前に要する。詳細は [`results/satterthwaite_null_heterogeneous_confirmation.json`](results/satterthwaite_null_heterogeneous_confirmation.json) と [`results/satterthwaite_power_heterogeneous_confirmation.json`](results/satterthwaite_power_heterogeneous_confirmation.json)。

#### 確認seed数感度（2026-12-04 CPU合成校正）

20 seed固定が妥当かを検討するため、task例数1,319/1,172、16 draws、shared seed/example heterogeneityありの同一DGPで、2/5/10/20 seedを各300 simulation × 200 interval-bootstrap反復で比較した。効果0/5/7.5%、95%/97.5%区間を評価。モデル・ベンチマーク実データ・GPUは使用せず、計算所要は各条件約44/90/174/299 CPU秒（計607秒）。

| seed数 | 効果0の95%/97.5%区間被覆 | 効果0の95%/97.5% null除外率 | 効果5%のPASS率 95%/97.5% | 効果7.5%のPASS率 95%/97.5% |
|---:|---:|---:|---:|---:|
| 2 | 76.7% / 84.3% | 10.3% / 7.0% | 19.7% / 15.0% | 38.3% / 22.7% |
| 5 | 92.3% / 97.0% | 3.0% / 2.3% | 46.7% / 48.0% | 100% / 99.7% |
| 10 | 95.7% / 95.7% | 3.0% / 2.7% | 52.3% / 50.0% | 100% / 100% |
| 20 | 93.7% / 97.3% | 3.3% / 1.7% | 46.3% / 53.0% | 100% / 100% |

各率の95% Monte Carlo区間は成果JSONに保存（例: 効果0・95%被覆のWilson区間はseed数2で71.6–81.1%、5で88.8–94.8%、10で92.7–97.5%、20で90.3–95.9%）。2 seed条件は強い被覆不足を示した。5 seedは95%被覆が名目未満だがMonte Carlo区間上限も94.8%で、このDGPでは注意が必要。10/20 seedの違いは300反復のMonte Carlo誤差が大きく、優劣を決められない。真の効果5%時のPASSは点推定にも5%を要求するため約半数となる規則上の挙動で、seed数の優劣を単独に意味しない。これは設計感度の限定的な合成証拠であり、実Qwen性能の検出力、統計的妥当性の保証、必要seed数の決定には使えない。実測GPU費用・Qwen由来の分散・より多いsimulation反復・統計レビューをF4で確認し、足りない場合はUNCERTAINとする。過去の解析実装は20 seedを判定に強制せず2 seedからdecision可能だったため、現在はconfig固定の`minimum_decision_seeds`をread/decision時に検証する。最低値は暫定20であり、確認条件承認前に再検討する。生記録は [`results/seed_count_power_sensitivity_summary.json`](results/seed_count_power_sensitivity_summary.json) とseed別JSONにあり、元コードcommit/source hashを含む。

#### task効果異質性の追加感度校正（2026-12-12 CPU）

確認候補形状（20 seed、task例数1319/1172、16 draws）で、平均真効果0/5/7.5%を保ち、2 taskの効果を反対方向へ±4/±8/±16ポイントずらした。各offset 250 simulation、各区間100 bootstrap、97.5% CI、family size 2。平均nullのCI被覆率は96.4–97.2%、Wilson 95% MC区間は約93.3–98.6%。独立に生成した2 null comparisonのFWER推定は6.8–7.2%、Wilson区間は約4.3–11.1%で全て名目5%をまたぐ。真の平均効果5%で現行PASS率は52.0–54.4%（Wilson区間下限約45.8–48.2%）、7.5%では3条件とも250/250だが、この限定DGPの結果である。

この解析はtask効果の大きさに対する粗い感度診断で、20 seedの妥当性を決めない。欠損shardは校正せず、現行analyzerが欠損/不完全shardを拒否しUNCERTAINにする。250反復のMonte Carlo幅、Qwen由来分散なし、正式な統計レビュー未実施のため、統計判定は引き続きUNCERTAIN。集計は[`results/task_effect_offset_sensitivity_summary.json`](results/task_effect_offset_sensitivity_summary.json)、rawは同summary内に列挙した3 JSON。

#### H-F2/H-F3共有arm依存の合成感度検査（2026-12-06 CPU）

同じnull DGP（20 seed、task例数1319/1172、16 draws、task効果offset ±8ポイント）で500 simulation×100 bootstrap、97.5% CIを実行した。独立比較familyでFWERは34/500=6.8%（Wilson MC 95%区間4.9–9.4%）、95%区間のnull被覆は482/500=96.4%（94.4–97.7%）。同じ提案armの結果を両比較へ再利用するfamilyでは、FWERは16/500=3.2%（2.0–5.1%）、同familyのnull被覆は483/500=96.6%（94.6–97.9%）。共有armでは比較間相関が出る合成設計となる。2 runの解析コードSHAは一致し、raw記録にコマンド・seed・環境・commit・dirty状態を保存した。

この2条件のMonte Carlo区間は名目5%を含む。DGPは、実Qwenで得る比較ごとの対応構造や効果・残差分散を推定したものではない。Bonferroni補正の誤差率上界は比較依存を仮定しないため、この診断は上界の証明ではなく、有限simulationでFWER実装をストレス確認する目的に限る。統計レビュー、他の相関/異質性条件、Qwen由来分散と実データ校正は未実施。結論はUNCERTAIN。rawは[`results/shared_target_family_independent.json`](results/shared_target_family_independent.json)と[`results/shared_target_family_shared_target.json`](results/shared_target_family_shared_target.json)。

#### task異質性・共有arm null校正の高反復再実施（2026-12-09 CPU）

確認候補と同じ20 seed、task例数1,319/1,172、各例16 draw、shared seed/example heterogeneityとtask効果offset ±8ポイントを用い、1000 simulation × 200 interval-bootstrap反復で再実施した。平均効果0/5/7.5%、95%/97.5% CI、独立比較familyと共有target familyを記録した。Windows 11 / Python 3.12.12 / NumPy 2.3.5のCPUで1,853.43秒。Qwen、benchmark実データ、GPU、公式testデータは使っていない。

| 真の効果 | CI水準 | primary CI coverage (Wilson 95% MC区間) | 現行PASS率 (Wilson 95% MC区間) |
|---:|---:|---:|---:|
| 0% | 95% | 93.9% (92.2–95.2%) | 0% |
| 0% | 97.5% | 97.5% (96.3–98.3%) | 0% |
| 5% | 95% | 95.6% (94.1–96.7%) | 48.5% (45.4–51.6%) |
| 5% | 97.5% | 96.7% (95.4–97.6%) | 50.9% (47.8–54.0%) |
| 7.5% | 95% | 93.1% (91.4–94.5%) | 100% (99.6–100%) |
| 7.5% | 97.5% | 97.2% (96.0–98.1%) | 100% (99.6–100%) |

null時の97.5% CIで、2つの独立比較familyのFWERは48/1000=4.8% (3.6–6.3%)、共有targetを使うfamilyは28/1000=2.8% (1.9–4.0%)。独立familyのMonte Carlo区間は5%をまたぐ。共有targetの値はこの特定のBernoulli DGPでは名目値未満だが、Bonferroni妥当性の一般証明や実QwenデータでのFWER保証ではない。95% CIのnull coverageは名目95%より点推定が低くMonte Carlo区間は95%を含む。task offset ±8pt以外の異質性、欠損・非Bernoulli outcome、実Qwen効果分散には一般化できない。5%真効果で約半数がPASSするのは、現行基準がCI下限>0に加えて点推定≥5%を要求するためであり、真効果5%を検出するpowerが約50%という主張と同一ではない。seed数・確認予算は依然UNCERTAINで、Qwen開発結果による分散仮定、異なるDGP感度、統計レビューが必要。結果/provenanceは[`results/confirmation_statistical_calibration_2026-12-09.json`](results/confirmation_statistical_calibration_2026-12-09.json)（校正時commit `48eec8f5ea41526c28144e1fd8652f67f189f8c2`、clean worktree、source hashesを含む）。

## 6. 限界

タスク・モデルサイズ・対象行列・分布族・学習量・評価形式が限定される。動作成功と性能改善、協調の寄与、確率性固有の寄与を別々に判定する。H-F4は総係数でなく実際の保存バイト（基準・生成器・補助メタデータを含む）と機能数を統制して別途実施。いずれも未実施。

参照: [Qwen3設定](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json), [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-0.6B), [GSM8K](https://huggingface.co/datasets/openai/gsm8k) ([arXiv:2110.14168](https://arxiv.org/abs/2110.14168)), [ARC](https://huggingface.co/datasets/allenai/ai2_arc) ([arXiv:1803.05457](https://arxiv.org/abs/1803.05457)).
