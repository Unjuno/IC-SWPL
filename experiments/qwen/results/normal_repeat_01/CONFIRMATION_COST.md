# Qwen3-4B independent confirmation cost sensitivity

These estimates use the observed seed-101 training process times on one Tesla T4 with emulated BF16 and the observed single-runtime rate of 1.32 CU/hour. They cover optimizer training with checkpoint writes at 100 updates and gradient accumulation of 16. Rates and elapsed times can vary. Allocation, setup, transfers, separate audits, inference and retry overhead are excluded.

| New seeds | Correlated training hours | Correlated training CU | Five-arm training hours | Five-arm training CU |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 4.64 | 6.12 | 17.98 | 23.73 |
| 3 | 6.95 | 9.18 | 26.97 | 35.60 |
| 5 | 11.59 | 15.30 | 44.94 | 59.33 |
| 10 | 23.18 | 30.59 | 89.89 | 118.65 |
| 20 | 46.35 | 61.19 | 179.78 | 237.31 |

H-F1 through H-F3 use the correlated checkpoint against frozen Qwen, independent draws from the same trained marginal distributions, and the same controller's expected-weight inference. The latter two inference conditions share the correlated checkpoint. Independently trained perturbations, input-independent perturbations, deterministic correction and LoRA are additional training comparisons. Preserve their development results when reviewing the confirmation scope.

These are cost scenarios, with seed count, precision and evaluation draw count pending. The development panel can measure request throughput and within-example draw variability. Its single seed cannot identify between-seed variance. Selecting a confirmation design requires power and coverage sensitivity across plausible seed variances, measured evaluation time, an explicit end-to-end ceiling and researcher approval. The official test split was not used for this estimate.

## Local evaluation workload sensitivity

For a planning benchmark, the correlated development run took 30.17 seconds per request in its CPU loop. The estimates below assume a frozen result reused across seeds, one expected-weight result per example and seed, and independently scored draws for the correlated and correlation-removed conditions. With N examples, S training seeds and D draws in each stochastic condition, the resulting request count is N × [1 + S × (2D + 1)]. The reuse of deterministic responses in statistical analysis requires validation and prior approval.

| Examples | Seeds | Draws per stochastic condition | Requests | CPU loop hours at 30.17 s/request |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 5 | 1 | 4,096 | 34.3 |
| 256 | 5 | 4 | 11,776 | 98.7 |
| 512 | 10 | 1 | 15,872 | 133.0 |
| 512 | 10 | 4 | 46,592 | 390.5 |

These are workload sensitivity cases. They use the same latency for each arm and exclude setup. Latency will vary with task, prompt length, generated length and CPU load. The source benchmark overlaps a concurrent frozen-model evaluation for part of its run. No candidate example IDs were selected and no power claim follows from the timing. Select sample size and draw count jointly after checking coverage and power across plausible task and seed variances.

## Synthetic calibration of the 5-seed, 256-example, 4-draw candidate

With 300 simulated trials, task effect offsets of ±8 percentage points and a shared target arm, null coverage was 92.7% for nominal 95% intervals and 93.3% for nominal 97.5% intervals. For the two 97.5% comparisons, 20 of 300 shared-target null families had at least one interval excluding zero (6.7%, Monte Carlo Wilson 95% interval 4.4–10.1%). This simulation leaves nominal error control unresolved. For a true +5-point effect, the 95% interval rule with a minimum +5-point estimate passed about 51% of trials. The generator uses balanced Bernoulli draws and has no interaction variance in its population truth. It does not reproduce the strict scoring floor or deterministic controls in the Qwen runs.

[Calibration output](confirmation_calibration_5x256x4.json)
