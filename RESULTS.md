# IC-SWPL Qwen移植実験結果

## 最新状態（2026-12-11）

### Stage10/11 実機結果と評価修正

Stage10ではQwen3-4B固定revisionをColab L4/BF16で検査し、F1全ゲートPASS、minimum profile 32/32更新成功、seed 101の10-update `swpl_corr`学習を完了した。step10 checkpoint SHA-256は`f86ca5aeba3de97da2f513352030a46df42d4f4424fb69b105e6f818a7a6ba1d`。CLI checkpoint auditとcheckpoint watcher独立restore auditが一致し、handoff ZIP 16 memberも専用verifierでPASS。stage10 profile測定とcheckpointはGit外`D:\IC-SWPL-runtime\results\minimum_qwen3_4b_stage10_f410006_swpl_corr_101`に保存し、profile集計は[`experiments/qwen/results/qwen3-4b-stage10-minimum-profile-2026-12-11.json`](experiments/qwen/results/qwen3-4b-stage10-minimum-profile-2026-12-11.json)。

最初のCPU BF16 frozen-baseline評価試行は生成後の計測メタデータ不備で最初の項目を記録する前に失敗した（`eval_items.jsonl` 0 bytes、task scoreなし）。原因は評価で要求されるgeneration forward countを`generate_wall_timed`が返していなかったこと。修正をcommit `78a5518`でpushし、関連unit tests 3件PASS。失敗runとそのledgerを保持し、同scopeで再試行していない。性能上のFAILとは扱わない。

この修正はtraining code fingerprint対象にも含まれるため、stage11でF1とprofileを新commitから再実施。F1 PASS、minimum profile 32/32成功。raw profileは[`experiments/qwen/results/qwen3-4b-stage11-minimum-profile-2026-12-11.json`](experiments/qwen/results/qwen3-4b-stage11-minimum-profile-2026-12-11.json)。chunk=65536, recompute=false, default AdamW, SDPA候補は基準updateと両反復で完全一致し、中央値5.5574秒/update、reference 8.9323秒、paired speedup 1.6197x/1.5948x、最大reserved VRAM 77.05%。これは計算設定の選択根拠で、task efficacyの証拠ではない。stage11の最終decision/config固定後に最小10-updateを再学習予定。

2026-12-11 02:28 UTC、専用Colab L4上のNotebook 01で実GPU・runtime環境検査とオフラインunit testを実施した。NVIDIA L4 / 23,659,151,360 bytes / BF16 supported、Python 3.13.18、Torch 2.14.1+cu130、CUDA 13.0、Transformers 4.52.4。固定モデルrevisionとGSM8K/ARC revisionを含む詳細記録は[`experiments/qwen/provenance/colab-environment-stage09-20261211.json`](experiments/qwen/provenance/colab-environment-stage09-20261211.json)。39 package lock checkと339 testsはPASS、bottleneck optional-dependency warningが1件。

依存lock gateもPASS。Git commit `5ed91ff`のblobを直接hashし、Colabのrequirements lock SHA `9cca1a15a6fd019c0ec5f356cf519d2f4549aab12e32810fabe9ba48bd8aa7f7`とruntime provenance SHA `30b66d9343a8175596fd6dff0d50f03e4785c5f3161bd7522eb22b16571c40d1`が一致した。Windows checkout上のCRLF SHAを使った比較は無効だったため訂正した。F1/kernel smoke、minimum profile、学習、評価の成績ではない。

Qwen3-4Bを固定したColab L4で実機F1 smoke、16候補のminimum profile（32/32計測成功）、seed 101の10-update IC-SWPL学習が完了した。step 10 checkpointのSHA-256は`1c867f1bbb65d95ed3d47101f63b4c05b18fb716b84f773b4ad39ec237c7aab6`で、学習時CLI checkpoint auditとindependent watcher restore auditはいずれもPASS。手元で22-entry handoffを検証・展開し、checkpoint SHAもsidecarと一致した。初回の新規監査はWindows上でcode-tree mismatchと誤判定したが、115 Git blobをPOSIX相対パスで再計算したSHAはrun記録と一致し、LF checkoutも全ファイルbyte一致だった。原因はWindows path separatorとCRLF checkoutの非正規化と判明し、`code_tree_sha`で両方を正規化（commit `03bf123`, `408240c`）。現Windows checkoutの116 tracked fileでもGit blob hashと一致することを確認。CPU auditは次のCUDA RNG復元段階で停止し、GPU上の新規Notebook shutdown auditは未完了のためsessionは停止していない。

2026-12-11のローカルCPU BF16 runtime probeはQwen3-4B固定revisionを使い完了。137-token synthetic prompt、32-token greedy generation、2測定/候補で、中央値は1/4/8/16 threadに対して0.477/1.477/1.649/2.055 tokens/s。model load 6.75秒、process peak RSS 9,199,587,328 bytes。出力token列は全threadで一致、前後のmodel-weight SHAも一致した。development/test dataを読まず採点もしていない。監視記録とbudget ledgerはPASSし、経過464秒、reserve 1,800秒を課金計上、local CPU実行はColab CUを消費していない。raw artifactsはGit外の`D:\IC-SWPL-runtime\runs\qwen3-4b-cpu-bf16-probe-20261211T011500Z`。

GSM8K/ARCのローカルtask評価と仮説判定は未実施で、H-F1〜H-F3はUNCERTAIN、H-F4は未検証。正確なtraining source snapshotを再構成できるまでtask評価は開始しない。公式testにはアクセスしていない。詳細と再開条件は[`experiments/qwen/PROGRESS.md`](experiments/qwen/PROGRESS.md)および[`LIMITATIONS.md`](LIMITATIONS.md)。

## 現在の記録

### 2026-12-06 CPU合成比較依存診断

| 条件 | null CI被覆 | 2比較FWER（Wilson MC 95%） | 解釈 |
|---|---:|---:|---|
| 独立生成null比較 | 96.4% (94.4–97.7%) | 6.8% (4.9–9.4%) | synthetic sensitivity |
| 同じproposal結果を再利用 | 96.6% (94.6–97.9%) | 3.2% (2.0–5.1%) | synthetic shared-arm sensitivity |

20 seed、task例数1,319/1,172、16 draws、±8pp task effect offset、500 simulation×100 bootstrap、97.5% CI。FWER区間はいずれも名目5%を含む。共有armのBernoulli DGPは実Qwen比較の残差構造にfitしておらず、2点差も乱数系列を対応させた推定ではない。統計的有効性・FWER保証・Qwen結果の根拠ではなく、結論UNCERTAIN。provenance付きrawは`experiments/qwen/results/shared_target_family_*.json`、詳細は`experiments/qwen/PROTOCOL.md`と`VERIFICATION.md`。

| 項目 | 状態 | 根拠・理由 |
|---|---|---|
| Colab runtime / 実環境lock | 実機記録あり・現在runtime再現性は未確認 | 2026-12-11 L4実験ではPython 3.13.18 / Torch 2.14.1+cu130 / CUDA 13.0 / Transformers 4.52.4。保存済みlockと一致する環境でF1/profile/trainが完了。現在割当のowner/runtimeとの照合はできていない。 |
| F1 Qwen/CUDA統合検査 | PASS（smoke範囲） | ゼロ摂動一致、基準重み凍結、有限controller勾配、入力依存実効重み、生成中の重み固定、KV-cache greedy一致をL4で確認。task性能の証拠ではない。 |
| Qwen3-4B CPU load-only準備診断 | PASS（重量loadのみ） | 2026-12-09 Windows CPU BF16で4,022,468,096 parameters / 8,044,936,192 bytesを74.67秒でロード。2026-12-11 probeでは同revisionのmodel load 6.75秒。 |
| Windows CPU BF16 synthetic runtime probe | PASS（速度のみ） | 16 threadで32-token生成中央値2.055 tokens/s、request中央値15.574秒、peak RSS 9.20 GB。2反復・137-token synthetic promptのみ。task結果、IC-SWPL controller overhead、長時間負荷を示さない。 |
| Windows CPU FP32評価readiness | 現在BLOCKED | 最新preflightはavailable RAM 25,556,209,664 bytes、process commit 15,962,230,784 bytes。raw weight floor 16,120,000,000 bytesに対し、headroom付きguardのrequired値は17,732,000,000 bytes。モデル/Tokenizer/dataのload前に拒否。根拠JSON: `experiments/qwen/results/local_qwen3_4b_cpu_fp32_preflight_2026-12-09.json`。 |
| train-only profile / 実行最適化選択 | PASS（minimum profileのみ） | 16候補×2計測、32/32成功、OOMなし。chunk 65536、recompute off、default AdamW、SDPAを選択。1 L4・短時間のresource profile。 |
| minimum 10-update開発実験 | PASS（経路・保存確認のみ） | Frozen Qwen3-4B上seed 101で10/10 optimizer updates。task scoreは取得しておらず仮説判定には使用しない。 |
| 通常開発比較・ローカル実生成評価 | 未実施・監査ゲート待ち | handoffは内容検証済み。run code-tree SHAをexact training commit上で再構成できず、新規独立監査とtask evaluationは未完了。 |
| 統計合成校正 | UNCERTAIN / 確認計画には未確定 | 確認候補形状の2比較null FWERは1000 simulationで5.4%、Wilson MC 95%区間4.2–7.0%、97.5% CI被覆97.0%（95.7–97.9%）。名目5%をまたぐ限定Bernoulli DGPの結果で、Qwen由来分散・実データ被覆を示さない。統計レビューとDGP感度追加が残る。raw: `experiments/qwen/results/task_heterogeneity_fwer_1000.json`。 |
| task効果offset感度校正 | UNCERTAIN | ±4/±8/±16 point task offsets、各250 simulationで2比較FWER 6.8–7.2%、Wilson MC区間が5%をまたぐ。平均効果5%時のPASS率52–54%。独立比較Bernoulli DGPで、実Qwen/共有arm依存/欠損を再現しない。`experiments/qwen/results/task_effect_offset_sensitivity_summary.json`参照。 |
| 確認判定seed floor | CPU fixture検証PASS / 統計選定未完了 | confirmation config/hashに`minimum_decision_seeds`を固定し、未達は理由付きUNCERTAIN。template候補は20だが、合成校正は10対20を選べず、統計レビューと実測budgetに基づく最終選定が残る。 |
| 独立確認試験 | 未実施 | 確認条件・予算の最終固定、承認、公式test評価なし。 |
| 結果統計・論文原稿 | 未実施 | Qwen実験データがないため作成・結論付けを行っていない。 |

## 2026-12-06 Qwen3-4B runtime割当要求

- 対象scope（履歴のみ）: Qwen3-4B開発系列、総壁時計上限21,600秒の明示承認を受け、専用L4を一度要求。開始時刻 `1796538858`（2026-12-06 06:34:18 UTC）、要求時コードcommit `a44df9ab35e2c05804a781966b2dda240aab2010`。allocation拒否で専用runtime未作成となり、このscopeは失効・再利用禁止。現在有効な承認ではない。
- Colab CLIは`Allocation refused (precondition failed)`を返却。要求したsession名だけstatus照会し`Session not found`。別sessionの列挙・照会・操作はなし。割当が拒否されたためGPU runtimeはなく、model/data download、Qwen load、F1、profile、学習、評価、checkpointは発生していない。
- これは実験結果やH-F仮説の判定ではない。新しいscopeの開始値は再利用せず、代替GPUへの切替・再要求もしない。可用性変化後に新しいscopeが明示承認されるまで待つ。

## 2026-12-11 Qwen3-4B L4 minimum development (Colab CLI)

- Dedicated existing L4 session only; no new allocation and no interaction with the researcher’s other session. Runtime: NVIDIA L4 23,034 MiB, Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.52.4, BF16 supported; model revision `1cfa9a7208912126459214e8b04321603b3df60c`; train/dev data only, GSM8K and ARC-Challenge pinned splits; official test untouched.
- Setup suite: 337 passed, 1 existing pandas/bottleneck warning. Real Qwen F1 smoke on L4 passed the zero-perturbation match, frozen base, finite controller gradient, input-dependent effective weights, fixed effective weights throughout generation, and KV-cache greedy equality gates. This is an integration smoke, not task scoring.
- Profile attempt04: 16 compute candidates × 2 measured updates = 32/32 succeeded, no OOM. Selected chunk=65536, recompute=false, default AdamW, SDPA: update times 5.288/5.384 seconds (median 5.336); paired speed ratios over reference 1.5492×/1.5892×; paired controller updates and repeats matched exactly; peak reserved VRAM 18,228,445,184 bytes (77.05% of 23,659,151,360). This short resource profile does not establish task efficacy or long-run stability.
- Minimum development attempt03 completed 10/10 optimizer updates on frozen Qwen3-4B, seed101. Training metrics were recorded; no task evaluation was run on Colab. Terminal `status=complete`; CLI checkpoint audit PASS and independent checkpoint watcher restore audit PASS. Step10 checkpoint SHA-256 `1c867f1bbb65d95ed3d47101f63b4c05b18fb716b84f773b4ad39ec237c7aab6`; uncheckpointed log bytes 0. CU observed after work: 101.75 at 2.73 CU/hour; stage ledger charged its reserved 7,200 seconds with zero overrun.
- Local handoff archive (22 run/data entries) passed ZIP integrity and per-entry SHA-256 verification. External evidence is under `D:\IC-SWPL-runtime\monitor\ic-swpl-qwen3-4b-l4-cu-20261210T220133Z`; it is not committed to Git. The independent Notebook audit rerun was blocked by its strict assumption that audit source HEAD equals the recorded training commit after the decision record was finalized. The already-published CLI audit and watcher restore audit both passed, but this Notebook audit-path mismatch remains recorded as a process limitation. Runtime was left available pending the project’s independent notebook/shutdown audit requirement.
- H-F1/H-F2/H-F3 remain UNCERTAIN: this was a 10-update implementation/compute smoke only, no local task evaluation or fair-control scores. H-F4 not tested. Failed attempts and the earlier audit mismatch remain preserved externally.

## 仮説判定

| 仮説 | 判定 | 根拠 |
|---|---|---|
| H-F1: 固定Qwen基準に対する移植上の有用性 | UNCERTAIN — 未実施 | Qwen3-4B実機F1と10-update学習は完了したが、ローカル生成評価・対照群比較が未実施で、性能上の有用性は不明。 |
| H-F2: 同一周辺分布を保つ独立化対照に対する協調性 | UNCERTAIN — 未実施 | 学習済み相関controllerと独立化介入の実Qwen比較がない。 |
| H-F3: 期待重み対照との差としての確率性固有の寄与 | UNCERTAIN — 未実施 | BF16有限精度診断を含む実Qwen比較がない。数値積分fixtureだけでは因果帰属できない。 |
| H-F4: 保存容量を統制した機能容量 | 未実施・拡張対象 | 初期H-F1〜H-F3移植系列とは別の研究段階。 |

CPU/人工モデルのunit/integration fixtureは実装経路の限定的なソフトウェア検査であり、上表のH-F1〜H-F4の経験的証拠に含めない。現在のsuite結果と検証環境は[`experiments/qwen/PROGRESS.md`](experiments/qwen/PROGRESS.md)および[`experiments/qwen/VERIFICATION.md`](experiments/qwen/VERIFICATION.md)を参照。

## 実験開始後の追記規則

- 各runについて、コードcommit、model/tokenizer revision、dataset revisionとsplit hash、config、seed、arm、GPU/runtime/driver/software、artifact pathとSHA-256、checkpoint audit、予算実績を保存する。
- 原データとrun artifactは永続ストレージに保持する。Gitにはコード、軽量provenance、集計値、解析、図表と報告を保存する。大容量モデル・optimizer checkpoint・評価JSONLはGitへ入れない。
- 各仮説をPASS / FAIL / UNCERTAINに分類し、統計区間・多重比較・計算資源不足・実装失敗のどれが判定を制約したか記す。未実施を仮説の否定として扱わない。
- 確認試験は条件固定と研究者承認前に開始しない。公式testを開く前に、計画、解析、閾値、計算上限をcommitで固定する。

実験の再現・handoff・評価手順は[`experiments/qwen/RUNBOOK.md`](experiments/qwen/RUNBOOK.md)、既知の方法/環境制約は[`LIMITATIONS.md`](LIMITATIONS.md)を参照。
