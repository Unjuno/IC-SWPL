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

## Response diagnostics after all arms finish

Check the complete seed-101 ledger, frozen model, prompts, controller digests and per-request scores before comparing exact decoded strings. The score report and response diagnostics each require a new output path.

```sh
python -m tools.report_panel --baseline "$BASELINE" --methods "$METHODS" --data "$DATA" --out "$SCORES"
python -m tools.response_changes --baseline "$BASELINE" --methods "$METHODS" --data "$DATA" --out "$CHANGES"
```

For each prompt, the response analysis compares each arm with frozen Qwen and with the correlated arm. It reports exact decoded text differences including whitespace, correctness transitions under each scoring rule, and request timing. Within a stochastic arm there are six unordered pairs of four requests. Between two stochastic arms there are sixteen cross-pairs. These pairs reuse requests and cannot increase the effective sample size. The signed difference in correct-only counts divided by the number of pairs must reproduce the original per-request accuracy gap. Every prediction retains its own score. A change in text alone implies no correctness gain.
