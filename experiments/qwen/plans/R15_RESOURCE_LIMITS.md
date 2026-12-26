# Resource boundaries for a 4B follow-up

**Planning only.** The old [confirmation template](../configs/f5.template.json) targets Qwen3-0.6B with a 32-token limit. Its configuration is unapproved. No official inputs or scores are required for these estimates. The counts 1,172 ARC-Challenge and 1,319 GSM8K are the planning assumptions from the existing [statistical calibration](../PROTOCOL.md). They have not been checked against the official splits here.

## Separate ordinary SFT

The [frozen parameter inventory](../results/normal_t4_emulated_r15/panel32/baseline/panel/frozen_101/parameter_counts.json) has 4,022,468,096 parameters. The current [configuration](../configs/f3.optimized.t4-r15.json) uses FP32 for full ordinary SFT. The [loader](../src/run.py) puts the dense model on one device. FP32 weights alone need 16,089,872,384 bytes. This exceeds the [observed T4 device capacity](../results/normal_t4_emulated_r15/environment.json) of 15,637,086,208 bytes by 452,786,176 bytes. Adding dense gradients and two FP32 AdamW moments gives 64,359,489,536 bytes before activations, buffers and temporary storage.

The separate full SFT comparison is **BLOCKED on this T4** under these conditions. This is a [lower-bound calculation](../results/normal_t4_emulated_r15/sft_memory.json). No full SFT run was launched, no GPU OOM was imputed, and no silent precision change or offloading was made. A resource-compatible design needs its own profile and approval. LoRA and the trained controllers leave the base frozen. They do not measure the outcome of full SFT.

From `experiments/qwen`, reproduce the calculation offline with `python -m tools.cost_r15 --sft-only --out "$NEW_FILE"`.

## Confirmation workloads

The current four-arm schedule repeats frozen Qwen and deterministic mean once per seed and prompt. It independently scores each of the correlated and decorrelated draws. Thus the number of requests is `2,491 × seeds × (2 + 2 × draws)`. Recomputing a deterministic response does not add independent statistical evidence. One draw per stochastic cell prevents estimation of within-input draw variance. The last row is a cost sensitivity check only.

| Seeds | Updates per seed | Draws per stochastic cell | Optimizer updates | Evaluation requests |
|---:|---:|---:|---:|---:|
| 20 | 1,000 | 16 | 20,000 | 1,693,880 |
| 20 | 100 | 16 | 2,000 | 1,693,880 |
| 20 | 100 | 4 | 2,000 | 498,200 |
| 5 | 100 | 4 | 500 | 124,550 |
| 3 | 100 | 2 | 300 | 44,838 |
| 2 | 100 | 2 | 200 | 29,892 |
| 2 | 100 | 1 | 200 | 19,928 |

[The estimator](../tools/cost_r15.py) only projects 4B time once the full 100-update training report, paired 640-request score report and response diagnostics agree on provenance. Projections apply measured task-specific CPU times at 128 tokens, separate setup and checkpoint costs, and the assumed account rate. The local machine and Colab have separate clocks and costs. An account-wide CU balance change need not equal one job's charge.

```sh
python -m tools.cost_r15 --training "$TRAIN_REPORT" --scores "$PANEL_REPORT" \
  --diagnostics "$RESPONSE_REPORT" --cu-per-hour "$OBSERVED_RATE" --out "$NEW_FILE"
```

No row fixes a statistical design, counts as researcher approval or starts a job. A viable independent trial requires a separate release, fixed prompts, complete code and data provenance, precision and power review, and approval of that exact plan before any official test access.

## A fixed-cost sensitivity study before choosing a trial

The [synthetic resource grid](r15-budget-calibration.json) compares alternatives before the trained R15 answers are available. No official item, reference answer or actual model score enters the calculation. All rows assume two equally sized task strata. S is the number of independent training seeds, N the number of unique inputs **per task**, and D the number of single-draw requests per stochastic condition. The existing four-arm schedule counts `2 × N × S × (2 + 2D)` requests.

| S | N | D | Total requests |
|---:|---:|---:|---:|
| 3 | 16 | 2 | 576 |
| 3 | 64 | 4 | 3,840 |
| 5 | 64 | 2 | 3,840 |
| 10 | 32 | 2 | 3,840 |
| 20 | 16 | 2 | 3,840 |
| 5 | 128 | 2 | 7,680 |

Equal request counts can have different training costs and wall times. The same frozen output is repeated only in accounting. The simulated target is reused across all three comparisons. Input difficulty is shared across seeds. The two stochastic conditions receive independent draw noise. The expected-weight score is constant across draws. The current plan makes no provision for omitting invalid or truncated answers.

The original [development calibration](r15-panel-calibration.json) supplies the interior and near-floor risks and latent variance assumptions. A third scenario keeps the interior risks and increases the common and target-only seed shifts to ±3 and ±5 percentage points. Each of 54 cells uses 1,000 independent simulations with a population gap of 0, 5 or 10 points. The analysis uses the same crossed variance components and Satterthwaite t intervals as the existing multi-seed analysis. The accompanying 200 bootstrap replicates do not determine these intervals. Report the frequency of intervals entirely above zero separately from the frequency also reaching a 5-point observed difference. The primary interval is 95%. Each of the two mechanism comparisons uses 97.5% with Bonferroni correction within that pair. Under the shared null, record how often either mechanism interval excludes zero. Keep the frequency of collapsed intervals and Wilson Monte Carlo intervals.

Run `python -m tools.calibrate_panels --budget-grid --out "$NEW_DIR"` on a clean CPU checkout from `experiments/qwen`. The default command continues to exercise the original two small development panels. Results describe these simulated assumptions only. Any proposed official subsample needs its own sampling rule, release, review and explicit researcher approval.
