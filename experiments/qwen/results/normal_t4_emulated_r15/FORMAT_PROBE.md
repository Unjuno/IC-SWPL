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
