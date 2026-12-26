# One frozen-model format diagnostic

The [original 32-item baseline](panel32/README.md) had no strictly formatted responses. After observing that outcome, we registered one additional development-only instruction per task in the [probe plan](format_probe_plan.json). The only prompt change is an appended reminder of the original output format. The task name determines the reminder. We keep every response and make no selection between the two versions.

This is a post hoc diagnostic on the same 16 ARC-Challenge and 16 GSM8K inputs. The frozen Qwen3-4B model, revision, BF16 CPU precision, four intra-op threads, greedy generation, 128-token limit and scoring rules stay fixed. No controller or test data enter this run. Its separate scope and prompt digest keep it out of the original model comparison.

Count the change in format compliance by task. Record transitions in both directions and all correct-answer counts under the three pre-existing parsers. Invalid or truncated responses stay in the denominator. Describe the result without an efficacy test. The original intervention comparisons keep their original prompts, regardless of this outcome.

From a clean checkout of this plan, use the [CPU environment](../../LOCAL_EVAL_RUNBOOK.md) and verified development directory. The local command deadline is 2,700 seconds within a fresh 4,500-second scope.

```sh
CFG=configs/f3.optimized.t4-r15.json
DIGEST=bc924da5c885802813da0a39815071e9384536d4b18a5925798a42606bd41f15
python -m tools.normal_panel --format-probe --config "$CFG" --data "$DATA"
python -m tools.normal_panel --format-probe --config "$CFG" --data "$DATA" \
  --plan-sha256 "$DIGEST" --out "$PROBE" --approval-reference "$REF" --execute
python -m tools.format_probe --root "$PROBE" --data "$DATA" --out "$REPORT"
```

Use a fresh output directory and local scope reference. The public archive preserves original per-response bytes. Any change to a prompt or source ID invalidates the plan check.

## Observed on the locked development prompts

![Response-format acceptance and correctness under three parsers for each prompt condition and task](figures/format.svg)

The [run](format_probe/panel/frozen_101/run.json) used commit `2ace178b8bd32ce55241c624417877c290356a94`. Its 32 CPU requests took 952.57 s including model setup in the evaluation routine. The recorded process time was 955.64 s. The independent [budget audit](format_probe/budget_audit.json) passed. The [raw log](format_probe/panel/frozen_101/eval_items.jsonl), [transition counts](format_probe/transitions.json) and [file hashes](format_probe/file_receipts.json) preserve every response, including four generations at the 128-token limit.

| Task and prompt | Format accepted | Strict correct | Original parser correct | Markdown sensitivity correct | At token limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARC-Challenge, original | 0/16 | 0/16 | 12/16 | 12/16 | 0/16 |
| ARC-Challenge, reminder | 16/16 | 12/16 | 12/16 | 12/16 | 0/16 |
| GSM8K, original | 0/16 | 0/16 | 0/16 | 6/16 | 5/16 |
| GSM8K, reminder | 7/16 | 1/16 | 1/16 | 1/16 | 4/16 |

All 23 changes in strict format acceptance were gains. The other nine inputs remained invalid. The strict score rose from 0 to 13 correct, while the Markdown sensitivity score fell from 18 to 13. The reminder changes the computation as well as the presentation. In particular, asking for the number alone may affect how the model solves a word problem. These paired counts cannot isolate that mechanism. They show that a strict score of zero can hide answers recoverable by another parser. They do not estimate any effect of changing weights.

To replay the published audit with the original development data, run `python -m tools.format_probe --root results/normal_t4_emulated_r15/format_probe --data "$DATA" --out "$FRESH_REPORT"` from `experiments/qwen`. File receipts identify the local paths removed from the three metadata files. The response file retains its original line endings.
