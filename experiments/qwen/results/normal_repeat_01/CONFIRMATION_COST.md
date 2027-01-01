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

## Same-size rerun with 1,000 replicates and a 10-seed comparison

With 256 examples, four draws and shared-target null comparisons, the two nominal 97.5% intervals had familywise null exclusion of 8.9% for five seeds (Wilson 95% interval 7.3–10.8%) and 6.1% for ten seeds (4.8–7.8%). Under the specified synthetic generator the five-seed design exceeds 5%. The ten-seed result leaves nominal control unresolved. Null coverage of nominal 95% intervals was 90.9% and 94.6%, respectively. With a true gain of 7.5 points, the nominal 95% interval and five-point estimate rule passed in 95.1% and 99.6% of trials. These predictions are conditional on the simulated distribution and do not repair the observed Qwen scoring floor.

[Five seeds](confirmation_calibration_5x256x4_1000.json) · [Ten seeds](confirmation_calibration_10x256x4_1000.json)

## Twenty-seed candidate

With 20 seeds, 256 examples and four draws, the same synthetic design gave 94.0% and 96.7% null coverage for the nominal 95% and 97.5% intervals. The shared-target familywise null exclusion rate across two nominal 97.5% comparisons was 5.8% in 1,000 simulated trials (Wilson 95% interval 4.5–7.4%). The result leaves nominal 5% control unresolved. With true gains of 5 and 7.5 points, the 95% interval and five-point estimate rule passed in 49.5% and 99.9% of trials, respectively. These are conditional simulation results. The generator omits deterministic controls and the observed strict scoring floor.

Training the correlated arm at the observed T4 rate would take about 46.35 GPU hours and 61.19 CU before overhead. The development CPU benchmark yields 46,336 requests and about 388 CPU loop hours for the two stochastic arms plus paired deterministic outcomes. The workload uses the assumptions described above. It was computed without official test access and has no execution approval.

[Twenty-seed calibration output](confirmation_calibration_20x256x4_1000.json)

## Wider secondary intervals

In a new run of the 10-seed, 256-example, four-draw synthetic design, the familywise null exclusion rate across two shared-target comparisons was 6.6% (Wilson 95% interval 5.2–8.3%) at nominal 97.5% intervals and 2.7% (1.9–3.9%) at nominal 99% intervals. Each scenario used 1,000 simulated trials. With 99% intervals, the rule requiring a positive lower bound and a point estimate of at least five points passed in 51.1% of trials with a true five-point gain and 99.3% with a 7.5-point gain. These are unpaired simulation estimates across confidence levels. Their differences include Monte Carlo variability.

The 10-seed workload under the same cost assumptions is 23,296 evaluation requests, approximately 195 CPU loop hours and 23.18 hours of correlated-arm T4 training (30.59 CU before overhead). The 99% secondary intervals are a design candidate. The simulation uses one response generator and leaves error control under different response and variance assumptions unverified. The development scoring protocol remains as recorded.

[Wider-interval calibration output](confirmation_calibration_10x256x4_99_1000.json)

## Audited inputs for a compute ceiling

The [timing audit](timing_audit_r59.json) uses 100 measured correlated-training updates on T4 and 256 generated development requests from the correlated and same-controller correlation-removal arms on local CPU. It records 84.17 seconds as the largest measured training update, 62.73 seconds as the larger evaluation request p95, and 86.26 seconds as the larger per-process overhead. These values precede the runtime margin and account-specific review required for a ceiling. The earlier workload table uses a mean loop time and represents expected workload rather than a conservative ceiling.

The public audit shortens source paths relative to the verified run bundle and recomputes the report digest. The source file digests are preserved. The timing measurements bind the recorded model/config identity and original run commit; they do not replace validation of a new executable release.

## Existing CLI workload and conservative dry run

The [10-seed offline configuration and budget report](confirmation_10_seed_budget_dryrun.json) uses the actual confirmation CLI workload. The CLI evaluates frozen Qwen for every seed, giving 25,600 requests. The earlier 23,296-request estimate assumed frozen-response reuse. Using eight evaluation shards, the audited maximum training-update time, evaluation request p95, overhead, and an illustrative 25% margin gives 596.72 serial hours including overhead. The longest estimated training and evaluation jobs are 10,629 and 10,145 seconds. The dry run passes the illustrative 650-hour and 12,000-second-per-job limits at the estimates layer. These limits are unapproved and the report does not attest to execution readiness.
