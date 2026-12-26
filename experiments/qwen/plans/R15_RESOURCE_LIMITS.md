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

## Observed simulation results and limits

![Simulated probability of an H-F1 interval entirely above zero, with and without requiring a five-point estimate](../results/normal_t4_emulated_r15/figures/budget-grid.svg)

[All 54,000 simulated trials](../results/normal_t4_emulated_r15/calibration/budget-grid.json) ran on CPU in 349.02 seconds using the preregistered [simulation code](https://github.com/Unjuno/IC-SWPL/commit/6011fb16ab7c330a2deb01d35c2e1fc86f0566dd). The columns below separate two questions. When the population H-F1 gain is five points, how often is the 95% interval above zero? When all population contrasts are zero, how often does at least one of the H-F2 and H-F3 intervals exclude zero in either direction? The latter is the simulated familywise error rate (FWER) within the two mechanism comparisons. These percentages are not Qwen accuracies.

| S, N, D | H-F1 interior | H-F1 near floor | H-F1 larger shifts | FWER interior | FWER near floor | FWER larger shifts |
|---|---:|---:|---:|---:|---:|---:|
| 3, 16, 2 | 14.4% | 21.5% | 13.2% | 1.0% | 0.0% | 8.2% |
| 3, 64, 4 | 58.5% | 93.1% | 22.3% | 5.4% | 9.9% | 24.7% |
| 5, 64, 2 | 71.4% | 99.4% | 25.7% | 3.1% | 5.0% | 7.8% |
| 10, 32, 2 | 44.3% | 89.4% | 32.6% | 3.0% | 1.0% | 5.3% |
| 20, 16, 2 | 22.7% | 45.7% | 21.0% | 2.8% | 0.4% | 3.2% |
| 5, 128, 2 | 91.3% | 100.0% | 26.8% | 6.4% | 9.4% | 7.4% |

At 3,840 requests and the interior probabilities (65% and 30%), five seeds with 64 inputs per task and two draws gave 714/1,000 intervals entirely above zero (Wilson 95% Monte Carlo interval 68.5–74.1%). Only 539/1,000 also reached a five-point estimate. With larger seed shifts, these counts fell to 257 and 248. More seeds at a fixed request count reduce the number of distinct questions. Spending more on training alone did not consistently improve sensitivity.

For the near-floor probabilities (3% and 2%), 3 seeds, 16 inputs per task and two draws, 157/1,000 null H-F1 intervals collapsed to a point. Raw coverage was 99.6%, while 83.9% of trials produced a usable interval covering zero. Across all designs and gaps, the lowest raw coverage for H-F1 was 86.4%. H-F2 and H-F3 each target 97.5% and reached minima of 76.1% and 77.4%. The Monte Carlo intervals in the JSON quantify repetition error for individual rates. They do not account for selection of extreme cells or uncertainty about the simulation assumptions.

### Why the largest error count occurred

A [post hoc replay](../tests/test_panel_calibration_evidence.py) stratified the worst observed null cell. In the larger-shift regime each training seed independently gives the target a +5 or −5 point offset with equal probability relative to the two mechanism controls. The population effect is zero. With three seeds the chance that all three signs coincide is 1/4. In that event the realized conditional effect is five points in one direction. Within those three seeds the sampled offset has no variation.

| Realized signs | Trials | At least one spurious exclusion of the population null |
|---|---:|---:|
| All positive | 119 | 118 |
| All negative | 129 | 129 |
| Mixed | 752 | 0 |

The resulting 247/1,000 familywise exclusions (pointwise Wilson interval 22.1–27.5%) include adverse effects. H-F2 had 115 intervals above zero and 124 below. H-F3 had 110 above and 116 below. The counts above zero that also reached the five-point estimate criterion were 66 and 62. Bonferroni adjustment relies on each marginal interval having its stated error control. It cannot repair undercoverage caused by a badly estimated seed distribution.

**No design in this grid has been adopted for confirmation.** Do not infer a training-seed population effect from a few controllers on the strength of these intervals alone. A conditional comparison for fixed controllers would answer a narrower question and would need its own prospective sampling and error analysis. Any new population-level method must be tested on additional held-out simulation scenarios before review. No change was made to the registered development scores.

To redraw the figure from the archived results run `python -m tools.plot_budget --out "$NEW_SVG"`. The horizontal scales show simulated frequencies. GPU hours scale the measured seed-101 correlated process time only. Run `python -m pytest -q tests/test_panel_calibration_evidence.py tests/test_plot_budget.py` to check counts, intervals, denominators, figure and the signed replay.
