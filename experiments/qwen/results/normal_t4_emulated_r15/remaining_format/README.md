# Does a stricter prompt change what the score measures?

Frozen Qwen3-4B gave no bare answers on these 169 development inputs with the original instructions. A reminder specifying the required form led to 130 bare answers. Of those, 79 were correct. The effect on the number of correct answers depends on the parser.

![Paired gains and losses on 85 ARC-Challenge and 84 GSM8K development questions](../figures/remaining_format.svg)

## Matched results

The [study design](../../../plans/REMAINING_FORMAT.md) fixed these inputs after a [32-question pilot](../FORMAT_PROBE.md). This separate set excludes that panel and the earlier R7 minimum evaluation by ID. All 338 requests used frozen Qwen3-4B with no weight controller, seed 101, disabled thinking, CPU BF16, greedy decoding, four threads and 128 new tokens. One output per prompt variant was retained. All input lengths were eligible.

| Task | Prompt | N | Bare answer | Strict correct | Historical correct | Markdown correct | At token cap |
|---|---|---:|---:|---:|---:|---:|---:|
| ARC-Challenge | Original | 85 | 0 | 0 | 69 | 69 | 1 |
| ARC-Challenge | Reminder | 85 | 85 | 71 | 71 | 71 | 0 |
| GSM8K | Original | 84 | 0 | 0 | 5 | 33 | 33 |
| GSM8K | Reminder | 84 | 45 | 8 | 15 | 15 | 10 |

For ARC-Challenge the reminder retained all 69 previously correct answers under the historical and Markdown rules and gained two more. On GSM8K the historical count rose by ten (13 gains and 3 losses). The Markdown count fell by 18 (8 gains and 26 losses). Seven GSM8K answers were correct under that rule in both variants. Hitting the cap includes a possible final EOS.

Averaging the two task rates equally gives strict accuracy of 0.00% and 46.53%, historical accuracy of 43.56% and 50.69%, and Markdown sensitivity accuracy of 60.23% and 50.69%, respectively. The extra instruction can change the generated reasoning as well as the answer's presentation. These observations do not isolate a change in underlying capability. Keep the original prompt and strict score for the [learned-weight comparison](../panel32/README.md). No official test examples were accessed.

## Audit and reproduction

- Generation and initial replay used [15a9f27](https://github.com/Unjuno/IC-SWPL/commit/15a9f2778a08a155894ed20c7ca1c42ad6328353). The [registered prompts and IDs](../remaining_format_plan.json) are common to both conditions. The [transition report](transitions.json) retains the task-level denominators and counts in both directions.
- The [original responses](original/panel/frozen_101/eval_items.jsonl) took 4,922.80 s including evaluation setup. The [reminder responses](reminder/panel/frozen_101/eval_items.jsonl) took 3,553.20 s. The original ran first on a shared host. The two wall times provide no controlled speed comparison.
- Both local budget checks passed ([original](original/budget_audit.json), [reminder](reminder/budget_audit.json)). The process durations recorded there include overhead and overlap the evaluation timings. Neither used Colab. The [file receipts](file_receipts.json) record replacement of local absolute paths in six metadata files. The response logs preserve all original bytes.

Use the verified development directory as `$DATA`. To audit the checked-in records from `experiments/qwen` without inference, run the following on fresh output paths.

```sh
STUDY=results/normal_t4_emulated_r15/remaining_format
python -m tools.format_remainder --data "$DATA" --replay "$STUDY" --out "$NEW_JSON"
python -m tools.plot_format_pairs --data "$DATA" --study "$STUDY" --out "$NEW_SVG"
```
