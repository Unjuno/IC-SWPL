# Replay the completed development scores

These files preserve 32 requests each for the frozen model, deterministic correction and LoRA, and 128 requests each for the correlated, independently trained and input-independent perturbation arms from the same 32 development examples. The generation JSONL files retain their original bytes so the SHA-256 values in each summary still match. The published run metadata uses relative references in place of workstation paths.

Prepare the verified training and development splits following the [local evaluation runbook](../../../LOCAL_EVAL_RUNBOOK.md). The expected development file digest is in each arm's data manifest. Use the Qwen Python environment and run the following from `experiments/qwen`, replacing the data path with the directory that contains `manifest.json` and `dev.jsonl`. The replay does not load Qwen weights.

```python
from pathlib import Path
from tools.compare_dev_scoring import audited_draws

data = Path("/path/to/verified-data")
panel = Path("results/normal_repeat_01/panel")
for arm in ("frozen_101", "swpl_corr_101", "swpl_ind_101", "swpl_static_101", "det_101", "lora_101",
            "swpl_corr_ind_eval_101", "swpl_corr_mean_eval_101"):
    record = audited_draws(panel / arm, data, panel_only=True)
    print(arm, record["macro_accuracy"])
```

All six arms give historical 37.5%. LoRA gives strict 37.5%; the other five arms give strict 0%. Markdown sensitivity gives 56.25% for frozen, correlated and deterministic correction, 57.03% for the independently trained control, 57.81% for input-independent perturbations, and 37.5% for LoRA. [Frozen comparison](../paired_frozen_correlated.json) · [Independent training comparison](../paired_correlated_independently_trained.json). · [Input-independent training comparison](../paired_correlated_input_independent.json). · [Deterministic correction comparison](../paired_deterministic_correction.json). · [LoRA comparison](../paired_lora.json).

The same-controller correlation-removal arm is also complete. Add `swpl_corr_ind_eval_101` to the replay loop for its 128 additional requests. It reproduces the correlated arm's macro accuracy under all three scoring rules. The [paired audit](../paired_correlation_removal.json) records three zero differences and the lack of spread in the intervals. With a single seed and 32 questions, H-F2 remains UNCERTAIN.

The expected-weight arm contributes 32 additional requests and reproduces the correlated arm's macro accuracy under all three scoring rules. The [complete paired report](../paired-panel-report.json) covers 640 requests and can be reproduced by passing the four primary records to `paired_report` from the same module.
