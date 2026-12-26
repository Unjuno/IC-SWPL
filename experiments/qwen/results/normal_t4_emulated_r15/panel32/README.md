# R15 local development panel

The [frozen plan](../local_panel_plan.json) selected 16 ARC-Challenge and 16 GSM8K development IDs before inference. This is a small overlapping development subset. The full 256-item evaluation and independent confirmation remain separate. The primary endpoint is bare-label or bare-number correctness with invalid formats counted as incorrect. The two additional analyses use exactly the same generations.

## Frozen Qwen3-4B

On 2026-12-26 UTC the Windows host ran BF16 on CPU with four Torch/OpenMP/MKL threads, Idle process priority and no visible CUDA devices. [Model and source](baseline/panel/frozen_101/run.json) match the frozen model in the T4 study. Peak process RSS was 8,554,831,872 bytes. The evaluation took 960.70 seconds including setup, 29.26 seconds per request in the evaluation loop and 964 seconds charged as actual process time rounded up in the [local ledger](baseline/budget_audit.json). These clocks overlap. No Colab GPU time is attributed to CPU inference.

| Development stratum | Requests | Strictly formatted | Strictly correct | Historical parser correct | Exploratory Markdown correct | At token cap |
|---|---:|---:|---:|---:|---:|---:|
| ARC-Challenge | 16 | 0 | 0 | 12 | 12 | 0 |
| GSM8K | 16 | 0 | 0 | 0 | 6 | 5 |
| Total | 32 | 0 | 0 | 12 | 18 | 5 |

The [replay](baseline/scores.json) gives strict macro accuracy 0%, historical 37.5%, and exploratory 56.25%. All 32 responses failed the bare-answer format. This floor limits interpretation of small accuracy differences. The [original summary](baseline/panel/frozen_101/summary.json) uses the historical parser. Reaching 128 tokens includes possible EOS at the last step. There were no input-length failures.

[Original generations](baseline/panel/frozen_101/eval_items.jsonl) preserve every request, timing, historical score and original CRLF line ending. The [file receipts](baseline/file_receipts.json) retain original and published SHA-256 hashes. Absolute workstation paths in ledger and run metadata were replaced with relative names for publication. The public ledger is a record and cannot resume a run.

Reconstruct the verified train and development files as described in the [local runbook](../../../LOCAL_EVAL_RUNBOOK.md). From `experiments/qwen` with `DATA` pointing to that directory, verify the frozen run without model access.

```sh
python - "$DATA" <<'PY'
from pathlib import Path
import sys
from src.data import read_json
from tools.report_panel import read_scope
root = Path("results/normal_t4_emulated_r15/panel32/baseline")
rows = read_scope(root, Path(sys.argv[1]), True)
assert [{k: v for k, v in r.items() if k != "scores"} for r in rows] == read_json(root / "scores.json")
print(rows[0]["macro_accuracy"])
PY
```

This baseline alone gives no comparison of trained methods. H-F1 through H-F3 remain UNCERTAIN. H-F4 requires a separate capacity experiment.

The [design simulation](../calibration/README.md) tests the interval estimator on hypothetical data. With a real five-point gap the probability of obtaining a positive interval ranged from 18.3% to 33.1% in the two single-seed scenarios. This sensitivity analysis does not estimate Qwen's effect.

## Initial controller timing

[Full CPU timing record](initial_cpu_timing.json) · [Timing tool](../../../tools/time_initial_controller.py) · [Step-zero receipt](../seed_101/first_update_restore.json)

At [7b4c1f8](https://github.com/Unjuno/IC-SWPL/commit/7b4c1f8846542b0a1fac5349106cb68f97126f71), the local CPU restored the audited Colab initialization and constructed all 24,903,680 entries of the target matrix once per condition and synthetic prompt. The three mode orders were cyclically counterbalanced. No answers were generated, and no task dataset entered this timing run. Four threads, idle priority, BF16 and Torch 2.10.0+cpu matched the intended evaluation host.

| Initial controller | Median construction (s) | Range (s) | Equal to base after casting, mean | Largest absolute change |
|---|---:|---:|---:|---:|
| Correlated | 2.666 | 2.582–2.782 | 17.89% | 0.00048828 |
| Independent inference | 2.582 | 2.579–2.589 | 17.39% | 0.00048828 |
| Mean before rounding | 2.123 | 2.100–2.134 | 92.21% | 0.00006104 |

The nine matrices had distinct byte hashes. All stayed below the absolute cap of 0.00114859. Equal-to-base entries include any exact zero changes before casting. The difference in unchanged fractions illustrates why the mean control needs a separate rounding analysis. These values concern the initialization and reveal no task effect.

As a scheduling check, combining 128 frozen requests at the observed mean time with 128 correlated constructions at their median, frozen setup, and two first-task diagnostics gives about 4,114 seconds. Retain the 4,800-second per-method CPU deadline. Host load, generation lengths and checkpoint startup may alter actual elapsed times. A previous [separate timing probe](../../qwen3-4b-local-batch-probe-2026-12-26/README.md) illustrates host variability.

To reproduce the timing check in the clean timing checkout, set `HF_HUB_OFFLINE=1`, empty `CUDA_VISIBLE_DEVICES`, and set both `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to four. Supply the externally archived initial ZIP with its manifest in the same directory, the pinned local Qwen snapshot, a dedicated new directory and a local scope reference. The initial controller, base and source hashes are checked. An independently rerun training job has its own archive identity and needs its corresponding receipt.

```sh
python -m tools.time_initial_controller --initial "$INITIAL_ZIP" --out "$OUT" --approval-reference "$REFERENCE" --execute
```

## Response diagnostics after all arms finish

Check the complete seed-101 ledger, frozen model, prompts, controller digests and per-request scores before comparing exact decoded strings. The score report and response diagnostics each require a new output path.

```sh
python -m tools.report_panel --baseline "$BASELINE" --methods "$METHODS" --data "$DATA" --out "$SCORES"
python -m tools.response_changes --baseline "$BASELINE" --methods "$METHODS" --data "$DATA" --out "$CHANGES"
```

For each prompt, the response analysis compares each arm with frozen Qwen and with the correlated arm. It reports exact decoded text differences including whitespace, correctness transitions under each scoring rule, and request timing. Within a stochastic arm there are six unordered pairs of four requests. Between two stochastic arms there are sixteen cross-pairs. These pairs reuse requests and cannot increase the effective sample size. The signed difference in correct-only counts divided by the number of pairs must reproduce the original per-request accuracy gap. Every prediction retains its own score. A change in text alone implies no correctness gain.

To regenerate the task-level figure after the completed comparison, place the verified scopes under `$PANEL/baseline` and `$PANEL/methods_101` and run `python -m tools.plot_methods --panel "$PANEL" --data "$DATA" --out "$NEW_SVG"`. This repeats the scoring audit from the raw logs. The columns show bare-format acceptance, correct counts under the three rules, and generations reaching the cap. Each row uses that condition's number of individual requests for that task.
