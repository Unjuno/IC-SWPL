# 本学習前の実行最適化計画

更新日: 2026-12-11 UTC

## 現在の実機結果（2026-12-11）

Qwen3-4Bの専用L4上F1と通常shape profileは完了した。F1のzero摂動一致、基準重み凍結、有限なcontroller勾配、入力条件変化、生成中の実効重み固定、3-step KV-cache greedy一致はPASS。profileは16候補×2更新を32/32完了し、chunk=65,536 / recomputeなし / default AdamW / SDPAを事前規則で選択した。選択候補は21.595秒/update、peak reserved VRAMは18.36/23.66 GB（77.60%）。100-update/armは約2,160秒の外挿であり、本学習時間ではない。結果・部分的artifact handoff・仮説への限界は[`RESULTS.md`](RESULTS.md)と[`NORMAL_DEVELOPMENT_PLAN.md`](NORMAL_DEVELOPMENT_PLAN.md)を参照。

profile結果、decision、最適化configはcommit済み。現行`training_code_sha`はprofile provenanceと一致し、config validatorもPASS。通常5-arm学習、ローカルタスク評価、独立確認試験は未実施。過去の日付を付した以下の未実施/未測定記述はその当時の記録として残し、現在状態の根拠にはしない。

## 2026-12-09 Windows CPU FP32 load guard

The CPU FP32 evaluation path first loads the pinned Qwen3-4B base weights in BF16 and casts the model to FP32. A raw-weight-only preflight could admit a host with almost no commit headroom for conversion temporaries, tokenizer/runtime state, or generation. `require_host_weight_memory_floor()` now requires available physical RAM and any reported process commit allowance to meet the estimated FP32 weight bytes plus `max(10% of the estimate, 1 GB)`. This headroom is a conservative fail-fast heuristic, not a measured peak, a fit guarantee, or a change to evaluation precision.

On 2026-12-08T21:36:20Z, the Windows CPU-only preflight observed 25,556,209,664 bytes available physical RAM and 15,962,230,784 bytes per-process commit allowance. The raw FP32 weight floor was 16,120,000,000 bytes; the guard required 17,732,000,000 bytes and refused before model/tokenizer/data load. Focused tests were 4/4 and the complete `tests/test_guards.py` suite was 32/32 on the pinned Windows CPU environment. The preflight JSON is `results/local_qwen3_4b_cpu_fp32_preflight_2026-12-09.json`. Because the shared training source hash includes `src/run.py`, any future F1/profile evidence must be generated against the clean committed source containing this guard.

## 2026-12-09 Colab割当拒否の解釈と再開手順

Colab CLIのread-only `usage`は111.73 CU、0.00 CU/時、active assignments 0を返した。これはCU残高の存在を示すだけで、特定GPUの割当資格・空き容量・作成成功を示さない。Google Colab APIの公式説明では、runtime作成の`FAILED_PRECONDITION`はGPU容量不足、利用quota消費、アクティブruntime数超過など複数の事情で起こり得る。従って過去のCLI `Allocation refused (precondition failed)` / HTTP 503だけからCU不足、GPU容量不足、規約未承認のいずれかを断定しない。2026-12-09に読み取りで得たsession一覧は空だったが、これは将来の状態やprovider内部quotaを証明しない。

新しい割当を調べるために、GPU付きruntime作成自体を「無料のavailability probe」と扱わない。作成成功時はCU利用が始まり得るため、新しい明示承認scopeの中で一度だけ要求する。実行前にCLI identityが研究者の選んだaccountと同じであること、Colab UIのSettings/Subscriptionでtier・残高・利用規約/初回案内を確認する。CLIで選べるだけ、settings画面にGPU radio optionが見えるだけでは実行権や空きを保証しない。要求名は一意にし、成功後は直ちに実機GPU/VRAM/dtype/environmentを記録する。拒否時はresponse全文とUTC時刻を保存し、そのscope内で止める。曖昧なtimeout時は同じ要求を重複発行せず、要求名を指定した個別statusだけで結果を調べる。別sessionの一覧・status、GPU fallback、連続retryはしない。

利用できる実機status/usageと失敗分類を見て、次回の候補GPU・CU上限・runtime上限を改めて決める。GCP MarketplaceはColab managed runtimeと別の直接課金経路で、GPU quotaはglobal/region単位で必要となり、Colab管理のruntime制限やDrive mountとは挙動が異なる。利用可能性の保証が必要なら有力な代案だが、Google Cloud料金とGPU quotaを先に審査する。出典: [Colab FAQ](https://research.google.com/colaboratory/faq.html)、[Colab API runtime作成の失敗分類](https://developers.google.com/colab/api/reference/mcp)、[Colab on GCP Marketplace](https://research.google.com/colaboratory/marketplace.html)。

## 2026-12-07 学習micro-forwardの固定重み変換を再利用

コード監査で、IC-SWPLの凍結4B down-projection（shape `[2560, 9728]`、24,903,680要素）を各micro-forwardのたびにFP32へflatten/castし、全行列のRMSを再計算していることを確認した。追加したController内cacheはbase tensorのdata pointer、in-place version、device、dtype、shapeが同一の間だけFP32 flat view/copyとRMSを再利用する。摂動上限を適用する`bounded_cast`にも同じFP32 base referenceを渡し、BF16 baseの再castも省く。基準重みの置換・移動・dtype変更・in-place mutationを検出すると作り直す。cacheはstate_dictに含めず、学習対象パラメータや摂動分布は変えない。BF16の4B対象行列では追加常駐FP32 cacheは約99.6 MB（約95 MiB）。これをVRAM profileで測る必要がある。

またoptimizer update後に個別`.item()`でlossとgradient normを読む経路を、単一のstack→CPU copyへまとめた。通常学習の既存同期境界は保ち、profileではこのtransferを計測区間内に含める。CPU人工モデルの値一致・mutation invalidation・diagnostic testsはPASS。CUDA時間短縮、帯域効果、最大VRAMへの影響は未計測であり、最適化効果を実測値として扱わない。この変更はtraining code SHAに入るため、将来profile/F1 evidenceが存在してもコード照合が不一致なら再利用せず、最新commitで採り直す。

## 2026-12-07 実行順の最適化（準備のみ）

最初のGPU scopeから通常F3用profileを外し、minimum開発scopeを`f1_smoke → minimum_profile → minimum_train`に分割した。従来案は最小runを確認する前に、16候補×（warmup 1 + 計測2）のF3 profileを追加で予約していた。これは最大48 optimizer updates / 768 micro-forwards / 1,800 GPU秒の協調deadlineであり、10-update経路の成立確認には不要。新stageの予約はF1 2,700秒 + minimum profile 1,800秒 + minimum train 2,700秒 = 7,200秒。歴史上の21,600秒総上限を仮に再申請する場合、setup/download/overrun枠は11,700秒から13,500秒へ増える（shutdown reserve 900秒）。これは新しい予算承認ではない。

`src.approval_budget`に専用の`minimum_development` job sequenceを追加し、`src.run`とNotebook 03で`f3_profile`をこのscopeから拒否する。Notebookはminimum用train/dev dataだけを取得し、minimum profileの選定記録にはchunk/recomputeに加えて、profile validatorが照合する`optimizer_backend`と`attention_backend`もconfigへ反映する。通常F3 profileはminimum artifactのレビューとローカル評価後、別途承認された段階に延期する。通常F3向けprofile結果をminimum configへ流用しない。

この変更は計算予定の段階化であり、GPU利用の承認・取得、実時間削減、Colab挙動を示さない。guardrail、承認ledgerとNotebook同期のWindows CPU/fixture検査は80 passed / 57.75秒。これはscope sequenceとNotebook構造の検査で、CUDA/Drive動作は未確認。

通常F3の候補scope・計算上限・未実装ゲートは[`NORMAL_DEVELOPMENT_PLAN.md`](NORMAL_DEVELOPMENT_PLAN.md)。通常shapeはminimum profileと別に実測し、seedごとに5 train armsを15 jobで処理するため、profile込みで計24時間の候補総上限となる（実測・承認なし）。

## 目的と境界

本学習・本生成を始める前に、研究仮説や学習データを変更せず、主対象のQwen3-4B（固定revision `1cfa9a7208912126459214e8b04321603b3df60c`、layer 14 `mlp.down_proj`）の学習経路について実測時間とピークVRAMを測り、計算実装設定を選ぶ。従来の0.6B向け静的検査・CPU回帰は候補を絞る根拠に限り、4B最適設定や速度/VRAMの実機証拠へ外挿しない。公式test分割・ベンチマーク採点・seed/alpha/LR/支持範囲の探索は行わない。最適化結果だけでモデル性能の優劣を結論しない。

## 2026-12-06時点の実行状態（履歴）

4B F1、GPU profile、profileに基づく最適化判断は未実施。専用L4 allocationは拒否され、失敗した6時間scopeは失効扱いで再利用しない。GPU依存の候補は一つも選定済みではない。Colab runtimeと新しい予算scopeが得られた場合も、現行code SHAに対してF1とminimum/F3 profileを採取し、profile decisionをレビュー・commitするまで学習を始めない。以下の過去のCPU/0.6B回帰や設計候補は4Bの実測を代替しない。

### GPU候補の実装適格性

**Colab G4は4B実験の有力な将来候補:** 固定WSL CLI `google-colab-cli==0.8.1`のread-only `colab new --help`は `G4` をGPU acceleratorとして受け付け、利用可否はColab subscription tierによると表示する。Google Cloud G4 machine familyはNVIDIA RTX PRO 6000 Blackwellを使い、full-GPU shapeは96 GB、fractional shapesは12/24/48 GBを提供する。Qwen3-4B BF16重みfloor約8.06 GBと今回の単GPU開発経路には有力候補。現行Colab lockのTorch `2.14.1+cu130`について、PyTorch v2.14.1公式ソースはCUDA 13.0 x86_64 wheel targetにCC 12.0（`sm_120`）を含む。従ってwheelの静的architecture targetはG4に適合する見込みだが、Colabが実際に配るTorch buildの一致、実デバイス上のCUDA kernel実行、Transformers/Qwen3 SDPA・BF16・KV cache統合、割当可否、CU/費用は未確認。既定preflightはGPU演算をせずarchitecture metadataを照合する。小さなCUDA kernel smokeは新しい明示予算scope内で、F1直前にNotebook 03からのみopt-in実行する。これはQwen実機統合の合格ではない。Colab設定画面のG4選択肢やCLIのhelpは、割当権利・空き容量・session作成成功を意味しない。新しい専用scopeを承認する場合はG4を候補に含め、要求直後にruntime内`nvidia-smi`/Torch provenanceで機種と実VRAMを確かめ、実費率と予算を再見積もる。期限切れL4/6時間scopeを転用せず、別GPUへの無承認fallbackもしない。

根拠: [Google Colab CLI official README](https://github.com/googlecolab/google-colab-cli#quickstart)（G4候補とtier別availability）、[Google Cloud G4 machine family](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines#nvidia-rtx-pro-6000-blackwell-gpu)（RTX PRO 6000 Blackwell、shapeにより12/24/48/96 GB）、[NVIDIA CUDA GPU compute capability table](https://developer.nvidia.com/cuda/gpus)（RTX PRO 6000 Blackwell=12.0）。Colab経由のGPU identity・shape・価格・利用権はruntime作成前には確認できない。

PyTorch wheelの根拠: [PyTorch v2.14.1 CUDA source](https://github.com/pytorch/pytorch/blob/v2.14.1/torch/cuda/__init__.py#L2750-L2765)はCUDA 13.0 / x86_64 target setに`120`を記載する。これは配布wheel系統のbuild targetであり、Colab imageで実際にロードしたTorchの`get_arch_list()`確認とCUDA演算を省略する根拠にはしない。

Colab CLI 0.8.1はT4をGPU候補として受け付けるが、これはQwen3-4B実験との適合やアカウント上の割当可否を意味しない。T4はcompute capability 7.5で、CUDA機能表では7.xにBF16演算対応がない。既存の4B BF16 `f0.4b.json`は実機load前の受け入れを通らず、`src.run.load_model`もBF16非対応CUDA deviceを明示的に拒否する。代替のFP32 configは約4.02B parameters×4 bytesで重みだけでも概算16.08 GBとなり、T4の公称16 GBを超えるため、activation等を含むF1/profileには不適格と判定する。従って現在のQwen3-4B構成ではT4を割当候補にしない。FP16、量子化、offloadへの切替は実装・実験条件を別途固定する新系列であり、現在のprofileでは代替しない。GPU要求前に、候補をCLI対応だけで選ばず、対象runtimeの実GPU名、VRAM、`torch.cuda.is_bf16_supported()`、実装configのdtypeを照合する。

根拠: [NVIDIA T4仕様（16 GB）](https://www.nvidia.com/en-us/data-center/tesla-t4/)、[NVIDIA CUDA GPU compute capability表（T4=7.5）](https://developer.nvidia.com/cuda/gpus)、[CUDA機能表（7.xでBF16演算非対応）](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)、[固定Qwen3-4B config](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json)。これは仕様値からの適格性判断で、Colab T4上での実測結果ではない。

F1前のNotebook setupはGPU名、CUDA compute capability、総VRAM、他processを含む現在のfree VRAM、BF16対応を記録する。CLI run artifactにもcompute capabilityを保存し、F1/profile hardware identity照合とローカルtiming source identityに含める。G4候補の期待値はRTX PRO 6000 Blackwell/CC 12.0だが、Colab上の実割当で実測照合するまでは既知扱いしない。F1は`swpl_corr` smoke armだけをloadするため、その選択dtypeについて保守的な4.03B-parameter weight-only floorを算出し、free VRAMが下回る場合だけモデル/データ取得前に停止する。configに列挙されたSFT等の後続control dtypeはF1 gateに混ぜず、それぞれのarmを実行するCLI load時に選択dtypeで照合する。floor通過はactivation、CUDA context、controller等を含むF1のfit保証ではない。実際のF1 load/forwardとprofileが引き続き受け入れ条件となる。

## 現行コードの確認事項

- 本学習の`resource_metrics.json`は学習loop内の累積optimizer update時間、各update後のmetrics fsync+checkpoint保存時間、両方を含む更新ごとのwall time sample、最後の推論用artifact保存時間を分けて記録する。確認予算の`train_step_seconds`には、同一runtime/GPU・dtype・保存先で完了した通常開発trainの`resource_metrics.json`に100以上の有効sampleがあるrunを使い、全代表runの`optimizer_update_checkpoint_seconds_samples`最大値以上にColab runtime差の余裕を加える。sample数/`optimizer_updates`はそのrun区間だけの値であり、resume runでは`training_steps_target`と一致しない場合がある。10-update minimum runや単発profile timingのみでは決めず、profileのoptimizer updateだけの時間を本学習の1 step rateへ流用しない。`elapsed_seconds`はloop開始から最終artifact保存まで。`setup_seconds_before_training_loop`はdata/model/cache/restore等を含み、そのうち`input_cache_preparation_seconds`は内数なので加算時に二重計上しない。GPU/Drive実測前にcheckpoint I/Oの差や割合を推定しない。
- `resource_metrics.json`はupdate境界snapshotの最大サイズ・総書込bytes・保存後hashのために省かれた再読込bytesも記録する。SHA-256はcheckpoint serializerのappend-only write時に計算し、非連続writeがあれば停止するため、保存fileの再読込はしない。CPU artificial checkpointでstream hashと保存後file hashの一致、およびwrite失敗時に旧checkpointを維持する検査を行う。総書込bytesはrun中に出力されたgeneration payloadの合計であり、Driveへの永続化・fsync耐久性や帯域性能を保証しない。書込頻度は現状毎optimizer updateのまま。
- 実装詳細: 過長例のtoken列はCPU cacheに保持して順序/skip記録を保ち、GPUへは転送しない。学習対象となるeligible例のprompt/full/labelsを各1本の連続flat bufferへpackし、loop前に一度GPUへstageして例ごとのviewをoptimizer更新間で再利用する。各例は単独の可変長系列でpaddingがないため、all-ones attention maskは渡さずQwen3のcausal mask経路に任せる。profileも全eligible例を同じ3-buffer形式でresident cacheへstageし、常駐token bytesをピークVRAMへ含める。staging時間・bytes・例数・device buffer数を記録する。GPU上の速度効果・VRAM余裕は未測定で、profileで確認する。
- CUDAの学習ループはgradient accumulationのmicro-batchごとに`loss.item()`、GPU上labelsの`sum().item()`を呼ぶと、各microごとにCPU/GPU同期が発生する。loss finite判定はGPU tensor上でaccumulateし更新前に一度確認、token数は既に得たsequence shapeから数え、loss scalarは更新単位でまとめて取得するよう変更した。train-only profileもmicroごとのloss同期をなくし、更新全体の診断値として取得する。これは計算グラフ/抽出/optimizer更新を変えない静的な同期削減であり、実GPU速度の改善幅は未計測。
- ローカル評価の通常生成計時はforward hook/CUDA Eventを登録せず、forwardごとのprefill/decode内訳とcall数を`null`にする。`generate_wall_timed`が壁時計計時を開始し、hookなし生成後に一度CUDA同期してからタイマーを止める。前版は同期をタイマー停止後に実行しており、GPU非同期実行時間を過小計測し得たため順序を修正した。詳細diagnostic時だけ`generate_timed(..., detailed=True)`でforward hook/Event内訳を記録する。実GPU上の性能差は未測定。
- 評価JSONLは従来要求ごとに明示`flush()`していた。各requestの行順・即時writeは維持し、Pythonのbuffered fileへ任せて、正常終了・協調deadline等の例外exitでclose時に未flush分を書き出す。明示flush回数を評価request数から0へ減らすが、実際のDrive I/O削減量は未計測。fsyncを行わないため、OS/ランタイム強制終了時の末尾耐久性は保証しない。評価shardはresumeせず、新規attemptで全体を再実行する。
- 同じ評価例の複数stochastic drawでprompt/answer tokenizationを繰り返していた処理を例ごと一度にする。各drawの重み生成APIにはprompt tensorだけを渡し、事前にtokenizeしたanswer idsは生成終了後のNLL採点だけに使う。answer token数はmaskを再集計せずsequence shapeから取得する。
- GSM8K/ARCの反復draw採点で変化しないreference parseを1要求ごとに繰り返さないよう、評価例につき一度scorerを準備し、GSM8K reference Decimal解析とARC labels集合化をdraw間で再利用する。answerの正規化と成功判定は従来と同じで、scorerは生成後にのみ呼ばれ、controller APIには渡らない。reference/labelの前処理を関数化したCPU等価テストPASS。Windows Python 3.11 CPUで同じGSM8K成功answerを300,000回採点した単発microbenchmarkは旧score 0.335秒、prepared scorer 0.181秒（約1.85倍）。一環境・一回答の関数microbenchmarkでありQwen評価全体、GPU/Drive時間、異なる回答分布の速度を示さない。
- 学習時は全データ例のtoken列をCPU上に一度だけ準備し、eligible例のmean prompt embeddingをGPUに保持して抽出ごとに再利用する。`PROMPT_CONDITION_BATCH_SIZE=8`で最大8 promptずつのembedding batchへまとめ、従来の例ごとのlookup launch数を最大約8分の1に減らす（最終batchを除く概算比。GPU所要時間は未測定）。batch sizeと実lookup batch数をtrain/profile両方のcache metadataに記録する。padding tokenは長さmaskで平均から除外し、answer tokenはconditioningに渡さない。4Bの通常F3（1,536例）・hidden size 2560ではcondition cacheは最大約15 MiB（FP32）、minimum（256例）では約2.5 MiB。profileも全eligible例のcondition cacheを作るため、常駐cacheのVRAM量を学習本体と合わせ、条件準備時間は別記録する。これは静的見積もりでGPU学習速度/VRAMの実測結果ではない。CPU単体テストでbatch cacheとsingle例の条件ベクトルが許容誤差内で一致すること、入力順とbounded batch lookup数を確認する。
- Training state保存時に`code_tree_sha()`が毎optimizer updateごとにソース・文書・config・lockを走査/hashしていたため、run開始時に一度tree hashを再確認し、その固定値をresume検査と以後の各checkpointへ渡すよう変更した。run初期化後にtreeが変われば停止する。研究計算・checkpoint頻度・復旧内容は変えない静的なCPU/I/O削減であり、実測の速度改善幅は未確認。
- `f3.minimum.4b.json`（または明示FP32の`f3.minimum.fp32.4b.json`）: 1 seed、相関生成器10 optimizer updates、grad accumulation 4、controller chunk 65,536、controller分布生成のactivation recompute有効。最小構成の学習は40 micro-forwards。評価384 requestsはこの予備最適化では実行しない。旧`f3.minimum.json`は0.6B条件。
- 生成経路の実機性能確認はtrain-only profileと別に必要。学習済み最小条件のWSL dev評価は384 requests（64 dev例/arm）を実際のQwen生成経路で処理し、各requestのcontroller/generation/end-to-end時間、評価全体時間、peak CUDA memoryを保存する。長さ失敗要求は実生成p95から除外し、件数とloop平均への寄与を別記録する。少数dev評価を最初のローカル生成pilotとしてレビューし、速度/VRAM制約に応じたコード変更があれば同じdev条件で再計測してから大規模生成へ進む。公式testを使わず、専用合成ベンチマークを追加しない。request/sample数が小さいため確認予算の速度保証には使わない。
- 人工CPU tensor（12×16 base、hidden 8、固定条件/target/seed）で4つのchunk/recompute候補を同じcontroller初期状態・AdamW設定から1 update比較する回帰を追加。loss、全controller勾配、更新後stateの差がテスト許容幅以内か確認し、Windows CPU backendでPASS。この診断はQwen decoder/実データ/BF16/CUDA kernel、実時間、VRAMを代表せず、GPU profileの数値整合ゲートを置き換えない。
- checkpointingが保持するcontroller座標indexはint32を使う。PyTorch 2.6.0 CPUでint64対照と分位点/依存出力および全controller勾配の完全一致を検査した。4B対象の24,903,680座標ではindex一式の理論サイズは約190 MiB→95 MiB（約95 MiB減）。これは割当VRAMや速度の実測値ではなく、GPU実機F1でCUDA kernel compatibilityとpeak VRAMを確認する。
- SWPL trainerはQwen基盤を`eval()`かつ凍結している。`recompute`はcontrollerの分布生成chunkに適用され、Qwen decoder本体のactivation checkpointingではない。
- Transformers 4.52.4のQwen3実装はdecoderを`GradientCheckpointingLayer`として構成する一方、attention dropoutを`self.training`に応じて適用する。checkpointingを有効にする目的でtrain modeへ切り替える変更は、dropout設定と既存eval modeとの数値差を検証せず採用しない。[固定tagのQwen3実装](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/models/qwen3/modeling_qwen3.py)

## 予備profileの候補

選択ルールはprofile測定前に固定する。測定基準はchunk=65,536・recompute有効・default AdamW・SDPA。非基準候補を採用できるのは、両方の対応測定で基準/候補の時間比が基準2反復の`range_over_median`を加えた1を厳密に上回り、候補の最大reserved VRAMが総VRAMの90%以下で、数値レビューが`acceptable`の場合だけとする。いずれかを満たさなければその候補は不採用とし、基準自体も90%上限を超える場合はprofileから学習へ進まない。基準を採用する場合も数値レビューと理由を記録する。2反復は統計的信頼区間ではなく、実行環境内の明らかな差をふるい分ける保守的ゲートである。90%はプロセス外のGPU利用やColabの将来割当を保証しないため、実行時のOOM検査を置き換えない。

decision artifactはprofile schema 6を要求し、選択規則、測定から再計算できる時間/VRAM証拠、数値レビューをprofile結果SHAへ束縛する。旧schema 5以前のprofileは再利用できず、F1とprofileを現行コードで取り直す必要がある。

F1の必須実機受け入れを通した後、同一Qwen revision・同一GPU・同一token列・同一controller初期状態を使い、以下を比較する。`src.run profile`は学習用splitから長さ条件を満たす例だけを使う。勾配累積数が4の最小設定で系列長分布が偶然偏らないよう、eligible例をprompt+target全系列長で順位付けし、同数のrank stratumからseed固定で1例ずつ抽出する。抽出は重複なしで、選択順はseedから再現する。これはtrain-onlyの計算shapeを広く代表させるprofile設計であり、実データ全体の性能保証ではない。split/manifest・example ID・prompt/target token数を記録するが、公式test/devの例やtask scoreは読まない。

1. `(chunk,recompute)`は(32,768,true)、(65,536,true)、(131,072,true)、(65,536,false)の4候補。AdamWはPyTorch既定 (`default`) / 明示`fused=True`、attentionはQwen3がサポートする`sdpa` / `eager`を交差させ、合計16条件とする。`fused`未対応は失敗として記録し、既定実装へfallbackしない。全候補を一度warmupし、2反復測定するため、上限は48 optimizer updates（warmup 16、計測32、各gradient accumulation分を含む）。profileはattention configをvariantごとに切替える。Transformers 4.52.4のQwen3 attention forwardはconfigの実装名からdispatchするが、target revision・CUDAでのkernel可用性と数値はF1/profileで確認する。
2. 参照は `(65,536,true,default,sdpa)`。各反復で候補順を反転し、referenceを中央近くへ置く（16候補なので反復0は8番目、反復1は9番目）。実行順を`profile_inputs.json`に記録する。各variantのwarmupも`grad_accum` micro-forwards・backward・clip・AdamW stepまで通し、その更新を破棄して計時対象から除く。これによりwarmupと計時updateのgradient accumulation/optimizer形状を揃える。全候補/反復でcontroller state、optimizer初期状態、CPU/CUDA RNG、各microのsampling RNG、tokenized inputを一致させる。GPU演算がbitwise決定的とは仮定せず、同一variant反復間のcontroller update差も記録する。各反復内の他候補の更新差はreferenceとの差で比較する。controllerは最初に作ったstate dictをsnapshotし、後続controllerへ直接loadする。
3. モデル読み込み後のprofile区間を明示同期して計時し、controller生成・Qwen forward/backward・clip・optimizer updateを含む時間とpeak allocated/reserved VRAMを保存する。tokenize/モデル読み込み時間はupdate時間の区間外とし、それぞれ別計測して保存する。計測update直後はphase=`measurement_saved`としてraw time/VRAM/診断値を部分JSONへ保存し、その後にcontroller CPU snapshot/hashを計算してphase=`measured_update`へ遷移するため、測定窓をCPU hashingに含めず中断時の計測値も先に保全する。hash未完了recordはvalidation/学習に使用できない。OOM・非有限値・deadline超過は失敗記録に残す。profile後のcontrollerは破棄し、本学習状態には引き継がない。

このprofileのfused比較とattention比較は、SWPL controllerのparameter形状・Qwen forward/backward経路だけを実測対象とし、LoRA/SFTなど異なるparameter集合・全層勾配の速度・VRAM・kernel互換性を検証しない。選択backendは設定/provenance全体へ記録されるが、別系列の性能最適化を実証した意味にはならない。各armの通常開発計測は別途必要。

このprofileは対象Qwen/controller更新の計算経路を比較する実装profileであり、task性能を評価しない。`eager`/`sdpa`の差によるlogit・loss・controller更新差はraw diagnosticsに残し、結果を見てから都合のよい許容差を定めない。採用したattentionも決定JSON/config/checkpoint/handoffで照合する。

## 2026-12-05 train-only profile実装監査

コード監査では、profile CLIは`checked_rows(data, "train", config)`だけを読み、長さ条件を満たす行からseed固定・非復元抽出した`grad_accum`件を全候補で使う。prompt conditionはtrain promptのみから一括事前計算され、各microの摂動抽出は候補共通のseed/例indexに結び付く。全候補でcontroller初期state、optimizer初期state、attention設定以外のQwen基盤重みを揃え、同一runtime/deviceをF1 artifactと照合する。warmupを候補ごとに一度行い、測定順は反復ごとに反転する。

候補の勾配更新はプロセス内controllerにのみ適用する。profile経路は評価dataset split、scorer、task score、通常学習用checkpointを呼ばず、raw profile timing・VRAM・診断値のみを保存する。したがって、このprofile単独でモデル品質の比較や開発学習の成果物は生成しない。

### profile計算枠とdeadline

現在の候補集合は4つのcompute設定×2つのAdamW backend×2つのattention backendで16条件。各条件にwarmup 1 updateと計測2 updateを行うため、最大48 optimizer updates/profileとなる。最小設定の`grad_accum=4`では最大192 micro-forwards、通常F3の`grad_accum=16`では最大768 micro-forwards。Stage15 minimum profileは32/32候補を540秒で測定した。単純な累積4→16の外挿では通常profileは2,160秒候補となるため、通常profileのCLI協調deadlineを3,600秒に引き上げる。minimum profileは1,800秒のまま。F1 2,700秒 + minimum profile 1,800秒 + normal profile 3,600秒で設定上は8,100秒。これは実測時間・課金額の予測でもprovider側hard capでもなく、データ準備、モデル取得/読込、環境起動、deadline超過余裕を含まない。通常profileが3,600秒内に完了しなければ部分成果を保持して停止し、上限をその場で延長しない。

Stage15 minimumの10 optimizer updatesは累積4で135秒だった。100 updates、累積16への線形外挿は1 armあたり5,400秒である。通常開発の各arm deadlineは7,200秒（外挿値に33%の余裕）へ更新した。これはprofileによる直接のper-update推定が得られるまでの保守的な候補であり、実行前にprofile時間から100-update総時間を再推定する。推定が7,200秒を越えるarmは開始せず、新commit・新profile・新承認scopeを準備する。cooperative watcher deadlineはprovider側のhard stopではない。

DeadlineはCUDA処理やモデル読込を強制中断するハードtimeoutではない。単一処理が続いている間は設定秒数を超過し得るため、実行承認時はColab runtimeの実時間上限と必要な余裕を含め、profile合計だけでなくF1/準備/終了処理込みの総上限を明示する。NotebookのprofileコマンドはこのCLI値と同期させる。実機計測前に所要時間や費用を断定しない。

この節はprofile実施前のコード監査記録である。12/11の実機profileで候補間の時間/VRAM差と採択設定を記録したが、task性能と全armの本学習は依然未検証。実測結果は本書冒頭と`RESULTS.md`を参照。

Profile result schema 6はattention backend軸、sequence-length stratified sampling provenance、事前固定のpaired-timing/VRAM選択ルール、3-bufferのpadding-free token cacheを含む。旧schemaおよび不明なsampling methodはtrain gateで拒否する。コード変更によりtraining-code SHAも変わるため、過去のprofile結果を新しい学習設定に流用せず、同一新commit上でF1/profileを取り直す。

profileは以下で実行する。F1 smokeにPASSしてから起動し、GPU予算承認と`--execute`を必要とする。`${APPROVAL_REFERENCE}`、`${APPROVED_TOTAL_RUNTIME_SECONDS}`、`${APPROVED_COMMAND_BUDGET_SECONDS}`、`${APPROVAL_LEDGER}`は研究者の承認情報とDrive上の同一budget ledgerに置換する。CLIはjob期限を起動前予約し、同じ承認下の累積command budgetを超えるretry/jobを拒否する。Drive実測耐久性とprovider hard capは未検証である。

~~~bash
python -m src.run smoke --execute --config configs/f0.4b.json --out runs/f1-smoke --seed 101 \
  --approval-reference ${APPROVAL_REFERENCE} --approved-total-runtime-seconds ${APPROVED_TOTAL_RUNTIME_SECONDS} \
  --approved-command-budget-seconds ${APPROVED_COMMAND_BUDGET_SECONDS} --approval-ledger ${APPROVAL_LEDGER} --approval-job f1_smoke
python -m src.run profile --execute --config configs/f3.minimum.4b.json \
  --data runs/dev-data --out runs/pretrain-profile --seed 101 --device cuda \
  --f1-run runs/f1-smoke --max-seconds 1800 \
  --approval-reference ${APPROVAL_REFERENCE} --approved-total-runtime-seconds ${APPROVED_TOTAL_RUNTIME_SECONDS} \
  --approved-command-budget-seconds ${APPROVED_COMMAND_BUDGET_SECONDS} --approval-ledger ${APPROVAL_LEDGER} --approval-job minimum_profile
~~~

profile CLIは、同一commit/code hash・seed・凍結基準重みの完全hash・model/tokenizer revision・対象層・摂動設定・Python/PyTorch/CUDA/GPU/VRAM/driverを持つ完了済みF1 smoke artifactを要求する。環境またはF1証拠が異なれば、profile forward前に停止する。F1とprofileは同一commitで実施する。

最適化後の`train` CLIもprofile時のPython/platform/PyTorch/CUDA/GPU/VRAM/BF16能力/driver/package identityを再照合し、一つでも違えばQwenをロードする前に停止する。Colabランタイム再接続後に異なるGPU・runtimeが割り当てられた場合は、そのruntime上でF1とprofileを取り直し、旧profileのchunk/recompute選択を流用しない。

`profile_results.json`は各候補/反復の実時間、peak VRAM、loss（診断だけ）、gradient norm、初期/更新controller hash、baseline更新との差分、同一variant反復間の更新差、profile commit/code/config/seedと、後続設定commitをまたいで比較する専用training-code SHAを保存する。更新差分に自動合否閾値や自動winner選択を設けず、結果から都合よく許容差を設定しない。最適設定の採用には数値差・勾配・OOM・VRAM余裕の人手レビューを要する。レビュー記録は結果JSONのSHA、選択したchunk/recompute/AdamW backend、事前固定選択規則の数値証拠、数値レビュー、理由、profile済commitに結び付ける。決定JSONは結果SHA・選択設定・数値証拠・数値レビュー・理由・reviewed profile commitを含める（自分自身を含むGit commit SHAは循環参照になるため記録しない）。実行CLIはprofile commitとは異なるclean HEADを要求し、そのHEADをtrain run provenanceへ記録する。以後の`train` CLIはその証拠を検証し、profile結果・選択設定・profile後にcommitされた決定ファイルを照合し、学習実装/依存lockのSHAが同じ場合だけ許可する。さらにprofile入力のsource provenanceとtrain splitのSHA-256を本学習時manifestと照合する。dev/test splitの追加は許すが、train splitまたはdataset source provenanceが変わればprofileを無効化する。configの他条件を変えるときはprofile感度設定（特にgrad accumulation、optimizer、max_tokens）が同じか検証し、異なる場合はそのconfigで再profileする。

結果JSONにはraw measurementsに加えて、variantごとの成功update数・失敗記録、反復時間の中央値/範囲、最大peak allocated/reserved VRAM、同一variant反復の更新差、referenceとの対応時間比/更新差を導出したsummaryを保存する。summaryはraw measurementsから再計算して一致を検査し、意思決定の根拠を読みやすくする。候補の自動順位付けはしない。事前固定した対応時間・ばらつき・VRAMゲートを満たさない候補は選択validatorが拒否する。各条件2反復は単発計時のばらつきを見る計算経路診断に限り、信頼区間・有意差・速度の一般化可能な推定には使わない。実測後の手動レビューでこの制約を維持する。

部分profile結果とrun metadataのJSON更新は一時ファイルを書いてfsyncした後に同一ディレクトリ内でatomic replaceする。切断がreplace前に起きた場合は直前の完全なJSONを維持する。これはprofile全体のexact resumeやDrive側の耐久性を証明せず、部分試行は新規attemptへ退避して原因確認する。

各runでColab runtime/driver/CUDA/PyTorch/Transformers/GPU/VRAM、model revision、config/code hash、初期controller hash、elapsed time、peak allocated/reserved VRAM、loss、gradient norm、更新後controller hash、OOM/非有限値を記録する。CUDA eventか明示同期を使い計時範囲を記録する。モデル読み込み時間とprofile時間を分離する。最低2回の計測を行い、referenceの中央2位置を交互化して他候補順を反転する。

chunkによる数値差が許容できるかは、実測controller差・loss・gradient normと再現可能な差分に基づき判断し、結果を見てから都合のよい許容差を設定しない。非有限値、勾配消失、挙動の説明できない差があれば候補を採用せず調査する。最速でもGPUメモリに安全余裕がない候補は選ばない。profile条件の実測後に、設定・選択理由・差分を別commitで固定してからモデル構築へ進む。

## 実行ゲート

- 2026-12-05の今回試行は、研究者が別の学習に使うL4 sessionへ触れず、専用L4をColab CLI ADCで作成しようとしたが`Allocation refused (precondition failed)`で拒否された。要求名のstatusは`Session not found`であり、IC-SWPL用runtime/モデル/データ/GPU計算/checkpointは存在しない。承認済みの4時間は総runtime上限であってGoogle側allocationやhard-stopを保証するものではない。別GPUへの変更・追加試行はしていない。
- F1（ゼロ摂動一致、raw-logit/KV cache診断、cached/uncached各forwardで同一W_eff objectを維持する一回bind検査、有限勾配、基準重み不変、上限遵守）合格前にprofile学習へ進まない。
- profileは公式test・dev accuracy比較・主学習を含まない。本生成と本学習はprofileの記録・設定固定後に別途承認を得て開始する。
- 評価は研究者のローカル環境で実施する方針。Colabからは検査済みcontroller artifactと軽量provenanceのみを引き渡し、ローカル評価のconfig/model revision/実行記録を一致させる。

## 状態

profile CLIとCPU単体検査は準備済み。12/11時点でColab F1、train-only profile、レビュー済み設定commitまで完了し、通常学習gateはこれらの証跡を照合する。Colab学習とローカル評価の実行準備状態は`NORMAL_DEVELOPMENT_PLAN.md`/`LOCAL_EVAL_RUNBOOK.md`の最新記録を参照。

学習開始ゲートは実行CLIだけでなく`src.matrix`のtrain/all command generationでも必須である。`--profile-results`と`--optimization-decision`がないとき、学習用commandを表示せず停止する。評価専用command生成は引き続き許可する。

F1→profile接続の再監査で、profile結果の`profile_config`がF1照合に必要なbaseline `chunk`と`recompute`を記録しておらず、実際のprofile開始時にF1 artifact validatorが拒否する不整合を修正した。共通`profile_config_record()`をserializerで使い、profile validatorはbaseline `65536/True`を必須化する。選択後のchunk/recomputeは別のoptimization decisionとtrain configで検証する。

## 2026-12-05 追加ホットパス監査と未解決項目

- ローカル評価の主指標は生成回答の採点であり、各要求後にanswer NLL用のteacher-forced full-sequence forwardを追加していた。確認設定は`compute_nll=false`を明示し、不要な追加forwardを省く。副次指標のNLLが必要な場合のみ全比較arm/seedで`compute_nll=true`へ固定し、異なる設定のtimingを同一候補へ混ぜない。configにbooleanを記録し、run/config hashとtiming auditで識別する。追加forward分の削減量は概ね評価要求ごと最大1回のQwen full forwardだが、wall-time/VRAM削減幅は実測していない。全configで既定値をfalseにし、型検査とtiming identityのCPU regressionを追加した。
- Offline plannerの追跡も合わせた。`compute_nll=false`ならNLL追加forward上限は0、trueなら評価要求数と一致する。従来は全計画でNLL forwardを要求数分と表示しており、実装と計画の計算量が不一致だった。dry-run planningで新しい集計を確認したが、時間値・GPU実測への変換はしていない。

- 学習loopを再確認。各microのinput staging、controllerによる実重み生成、Qwen forward/backward、optimizer stepと更新境界checkpointは既存のprofile/resource記録で識別できる。microごとのloss/token GPU同期、prompt conditionの反復算出、更新ごとのcheckpoint hash再読込は既に除去済み。
- `h.effective()`は各入力のpromptだけでconditionを作り、一回の実重み抽出後、bind contextをその入力のforward/generate完了まで保持する。評価requestのbatch化は、現行`BoundLinear`が単一の実効行列を保持する設計と「入力ごと一回の独立抽出」に触れるため、単純なbatch化を最適化として採用しない。
- 現行profileでAdamW default/fusedは比較候補に追加した。foreach個別指定、pinned-memory・nonblocking転送、より大きな転送単位、attention backendの切替は未計測の候補として残す。Qwen実機profile未実施のため、fusedの効果も未確認。
- したがって、現在はソフトウェア上の既知同期・CPU前処理の削減を実装済みだが、Qwen本学習/本生成に対する実機最適化完了とは言えない。次の最適化判断にはColab認証、F1実機受け入れ、計算上限承認、および同一GPU上の候補profileが必要。本学習・本生成・評価は未開始。
- 2026-12-06追加変更とCPU回帰: eligible学習token tensorをmicro-forwardごとに転送する代わりに、prompt/full/labelsを各一つの連続bufferへpackしてloop前に一度CUDAへstageする。各例はviewを使い、最大768個の例単位token tensor allocationを3つのbufferへ減らす。各例は単独のunpadded sequenceであるため、all-ones maskを作って渡す代わりにmask引数を省略する。固定Transformers 4.52.4のQwen3 SDPAはall-ones maskを`torch.all`で検査し、GPU tensorをPython条件分岐へ使うと同期が生じる。mask省略はこの検査と1本のint64 mask bufferを避ける。Qwen3 tiny modelで可変長の4/6 token系列を使い、train/eval mode・eager/SDPA双方でlogits/loss/全勾配がmask有無で許容誤差内に一致。任意NLL評価も同じmask省略forwardを使う。WSL Torch 2.6.0+cu124/Transformers 4.52.4の全suiteは214 passed（27.71秒、関連suite63 passed）。これはCPU等価性検査であり、実Qwen weights・CUDA速度・VRAMは未測定。profile schemaは6へ上げ、旧artifactを拒否する。
- `f3.minimum.4b.json`の最大256 train rows、`max_tokens=512`から、prompt/full/labelsのtoken payload上限は256×(512+512+512)×8 = 3,145,728 bytes（3 MiB）。hidden size 2560のFP32 prompt-condition cache上限は256×2560×4 = 2,621,440 bytes（2.5 MiB）。合計約5.5 MiBはテンソルpayloadのみの静的上限で、allocator fragmentation・Python/container overhead・モデル・gradient/activation等を含まず、GPU VRAM安全性の証明ではない。run/profile artifactの実bytesとCUDA peakで照合する。
- Train gateのprofile validatorは、eligible condition数とstaged token例数の一致、3本のdevice token buffer、非ゼロのresident cache bytes、finiteなstaging所要時間、condition batch lookup数を照合する。不完全/旧形式profileはtraining選択に利用できない。
- 固定ones maskの意味を固定依存Transformers 4.52.4の[Qwen3実装](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/models/qwen3/modeling_qwen3.py#L2876-L2878)で照合。`Qwen3Model.forward`はmaskを`_update_causal_mask`へ渡し、[mask builder](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/models/qwen3/modeling_qwen3.py#L3191-L3214)はcausal maskに1を足し、0になった箇所（padding）だけをmasked fillする。全要素1ならpadding箇所はなく、既存causal制約が残る。CPU toy modelではmaskをforwardで実際に使用し、元tensor対packed viewのloss/gradient一致を確認する。Qwen本体・BF16・SDPAのlogit/loss一致はCUDA実機未検証。
- gradient accumulationの後に別々だったloss finite判定と`clip_grad_norm_(error_if_nonfinite=True)`のCPU同期を統合。finite lossとclipped global gradient normのfinite statusをGPU上で一つのstatus scalarにまとめ、optimizer update前に一回だけCPUへ読み戻す。profile warmupでcontroller parameterごとに行っていたfinite gradientのPython bool化もGPU tensor上でaggregateする。clip・更新・失敗時のoptimizer未更新条件は維持する。CPU regressionでloss failure、gradient norm failure、両方のfailureを検査。実CUDAで同期数/速度差は未測定。
- ローカル評価では確率drawごとに生成用prompt attention maskを再生成していたため、request単位で作りdraw間共有する。`generate_timed`/`generate_wall_timed`に既成maskを渡せるようにし、未指定時のones生成は維持。NLL用full attention maskは系列にpaddingがないため生成せずforwardへ渡さない。Qwen `generate`内部のcache更新と実CUDA結果は未実測。
- 2026-12-06生成経路の静的最適化: Transformers 4.52.4の`generate()`は全mask省略でもones maskを生成し、Qwen3 SDPAの`_update_causal_mask`はdecodeごとにその全要素を検査する。ローカル評価promptはtokenizerが作る単独unpadded sequenceのため、明示`assume_unpadded=True`時だけ一時contextでQwen3 causal-mask builderへ`None`を渡し、終了時に元methodを復元する。maskを削除したと誤認させず、position id等のGenerationMixin処理は保持する。tiny Qwen3 CPU fixtureでeager/SDPAのgreedy token列が通常生成と一致し、builder引数がall-onesからNoneへ変わること、例外時にも元methodへ復元することを確認。attention suite4件・全suite216件PASS（32.82秒）。実Qwen/CUDAの同期・速度効果は未測定。未paddingを保証しない呼出しでは既定動作を保持。
- matrixの多数shard評価では従来、各shard processがQwen全体を再ロードし、基準hash計算とsplitファイルのhash/parseも繰り返していた。`eval_shards_per_process`と`eval-shards`を追加し、レビューされた有界group内ではmodel/base hash/dataset split検証と読み込みを一度だけ行い、各shardへ共有する。各shardは個別run/status/resultsとして順次保存し、process全体で一つの`max_job_seconds` deadlineを使う。単独評価summaryはcheckpoint validation、split validation、model load、base hash、checkpoint load、各要求のp95、JSONL書込み込みのloop平均、全評価時間を分け、batch manifestもsplit validation/model load/base hashと全batch elapsed時間を記録する。confirmationの`eval_draw_seconds`にはp95とloop平均の大きい方へruntime余裕を加え、`job_overhead_seconds`にはtrain/eval setupの最大値へ余裕を加える。確認テンプレートはgroup size=1のままなので今の計画は未短縮。F3同一runtime上でstartup・shard実時間とjob上限を測り、その結果からF4で値を固定するまで、時間短縮は未測定で主張しない。テストではmock model/dataのload/hash/validation再利用、shard別成果物、重みwrapper復元、planning/budgetのprocess countを確認。
- `src.timing_audit`はcompleted development artifactだけからtrain update、evaluation request、setup時間の保守候補とsource SHAを作る。minimum 100 optimizer updatesと各evaluation runで実生成100 requestsを要求し、training sources内とevaluation sources内のGPU/runtime・各用途のtiming configをそれぞれ揃え、Colab trainingとlocal CUDA evaluation間の異なる環境は区別して保持する。モデル識別・dtype・attentionとcode provenanceは共通とし、raw request sampleからsummary統計を再照合する。評価速度候補のp95は長さ条件を満たして実際に生成した要求のみから計算し、length failure件数・loop平均への寄与も照合する。結果を自動でconfirmation configへ設定せず、runtime/Drive余裕を加えた人手レビューを必須にする。公式test fileもmodel本体も読まず、dev `eval_items.jsonl`などのartifactのみ読む。
- timing auditをWSL local evaluation後に実行できるようhandoff ZIPへColab train runの軽量な`config.json`、`environment.json`、`resource_metrics.json`を含める。大きいmodel/optimizer中間stateは追加せず、各fileはarchive manifest SHA-256の対象。

## 2026-12-06 学習コマンド生成ゲート

`src.matrix`でtrain/all commandを作る場合、profile JSONとoptimization decision JSONの存在に加えて、profile/decisionのschema・hash・モデル/データ/設定/seed・現在のtraining code SHA・profile計測時commitとの関係・選択されたchunk/recompute/optimizer/attentionの一致を検証する。profileの`environment.json`とtrain manifestのSHA一致も必須。CPU suiteのsynthetic profile fixtureで拒否/受理経路を検査した（全suite247件PASS、implementation commit `e5623f5`）。これはprofile測定を実施した証拠ではない。実測profile、最適化候補選択、Qwen本学習は未実施であり、最適条件が確定したとは扱わない。

## 2026-12-06 オフラインprofile経路監査

- `profile_training()`をGPU実行前に読み直したところ、profile入力準備時間を集計する`input_preparation_seconds += ...`が初期代入より前にあり、F1後のprofileが必ず`UnboundLocalError`で停止する欠陥を発見。重複する加算を削除し、tokenize開始からcondition cacheとdevice staging完了までの既存elapsed計測を唯一の総準備時間として記録するよう修正した。
- CUDA専用経路をCPUで走らせずに守るため、profile関数のASTを検査し、`input_preparation_seconds`の初期代入が最初のreadより先にあることを回帰テストへ追加。関連profile suite 17 passed、全suite 279 passed / 128.63秒（Windows Python 3.11.9 / Torch 2.6.0+cpu、CUDA不可視・Hub offline）。実Qwen、CUDA、Colab profileの実動作は未検証。
- `src/run.py`の静的解析でこのunbound-local問題がなくなったことを確認。既存unused import警告が1件残る。F1/profileは未実施で、実機性能設定・所要時間・ピークVRAMは未測定。
