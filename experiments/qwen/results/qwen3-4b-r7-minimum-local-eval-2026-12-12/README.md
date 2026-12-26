# Qwen3-4B R7 minimum local development evaluation (2026-12-12)

Status: four-arm minimum development evaluation completed on local CPU. This is a one-seed, 10-update implementation/minimum-run result; it is not an efficacy or confirmation result.

## Provenance

- Training/runtime source: commit `82654ec39e0e36047690c6c7b05015adfda56e2f`; code-tree SHA `0c5d9f352666ffe980f235700d50a379fc585eaf6905a3b8bf24eed9b39fb58f`.
- Model: `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c`. Three weight shards totaling 8,044,982,000 bytes were materialized locally and SHA-256 checked against the fetched model receipt. The complete 10-file snapshot totals 8,060,896,856 bytes. The model cache and controller checkpoint remain outside Git; the receipt is included here.
- Controller: seed 101, `swpl_corr`, 10 optimizer updates, trained on the dedicated Colab T4 profile condition, BF16 emulated on T4. The transferred controller checkpoint and its training audit are in the external verified R7 artifact bundle.
- Data: GSM8K main and ARC-Challenge at the pinned revisions in `arms/frozen_101/data_manifest.json`; 32 fixed development examples per task. No official test split was accessed.
- Local evaluator: Windows CPU, Python 3.11.9, PyTorch 2.10.0+cpu, Transformers 4.52.4, `datasets` 3.6.0, AVX2, 4 Torch/OpenMP/MKL threads. Inference used BF16. This does not estimate GPU throughput.
- Each draw is scored independently. Stochastic arms use two independent draws per example; no voting, output averaging, best-of-N, or answer-conditioned selection.
- The CLI aggregate analysis reports the comparisons as `DEVELOPMENT_ONLY`; with one seed and a 64-example sample, zero observed differences do not establish equivalence or no effect. BF16 rounded-mean confounding also leaves H-F3 attribution `UNCERTAIN`.

## Results and measured local cost

| Arm | Examples | Scored draws | Macro accuracy | ARC | GSM8K | Eval elapsed (s) | Mean s/request |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen Qwen | 64 | 64 | 0.359375 | 0.71875 | 0.0 | 1,611.1 | 24.88 |
| Correlated IC-SWPL | 64 | 128 | 0.359375 | 0.71875 | 0.0 | 3,628.6 | 28.20 |
| Same controller, correlation removed | 64 | 128 | 0.359375 | 0.71875 | 0.0 | 3,595.7 | 27.94 |
| Same controller, expected weight | 64 | 64 | 0.359375 | 0.71875 | 0.0 | 1,720.2 | 26.58 |

All jobs exited successfully, each produced a summary and complete per-request JSONL, and the four-job CLI approval ledger audit passed (4/4, no failed jobs, 10,575 s unspent wall-clock, 0 s command-budget remaining). The reserved command budget was 16,800 s; actual job times were 1,615, 3,631, 3,599, and 1,725 s.

## Interpretation limits

All four aggregate scores tie because ARC is the only task with nonzero accuracy and its observed answers happened to be identical under these settings. GSM8K is at floor (0/32 for every arm). The paired bootstrap intervals are exactly [0, 0], but this degenerate one-seed development bootstrap is not evidence of equality. The expectation arm is a BF16-rounded pre-cast expectation and need not equal the expectation of rounded sampled weights. These results leave H-F1, H-F2, and H-F3 `UNCERTAIN`; H-F4 was not tested.

Raw `eval_items.jsonl`, summaries, run metadata, statuses, resource metrics and environments are stored under `arms/`. `analysis_summary.json` is from the repository paired-bootstrap CLI. `approval_audit.json` records the terminal local compute accounting.

## Scoring audit on 2026-12-26

All 384 saved item/draw outcomes reproduced with the historical evaluator. Section 3 of the protocol instead requires one bare valid ARC label or one number. The historical evaluator accepts a leading ARC choice with an explanation and some final-number phrases. This materially changed absolute accuracy. None of the ARC outputs consisted solely of a valid label. On GSM8K, the deployed parser also missed explicit answers inside Markdown emphasis.

| Arm | ARC correct as saved | GSM8K parsed as saved | GSM8K at 128 calls | Protocol macro | Exploratory GSM8K correct | Exploratory macro |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 23/32 | 2/32 | 16/32 | 0 | 9/32 | 0.500000 |
| Correlated | 46/64 | 3/64 | 31/64 | 0 | 20/64 | 0.515625 |
| Correlation removed | 46/64 | 4/64 | 33/64 | 0 | 20/64 | 0.515625 |
| Expected weight | 23/32 | 2/32 | 16/32 | 0 | 9/32 | 0.500000 |

The exploratory rule additionally recognizes a bold, explicitly labeled number on the last line. It was developed after seeing outputs and cannot support a confirmatory claim. No reference is used for extraction. All denominators include failed parses. Reaching 128 calls can include an EOS token on the last step. It does not establish truncation. Every input fit. The 64 draws for a stochastic arm comprise two requests on each of 32 examples. No response is selected or combined. The historical results above remain unchanged.

Reproduce from `experiments/qwen` with the original development bundle or the regenerated minimum split whose dev SHA-256 is `ffcac1e74e4122948fb88e7c6a66ed3af5ef7d1db37e548c54477989da663293`. The diagnostic reconstructs and verifies the original per-arm JSONL checksums even after Git line-ending normalization.

```bash
R=results/qwen3-4b-r7-minimum-local-eval-2026-12-12
python -m tools.diagnose_dev_scoring --data "$MINIMUM_DATA" \
  --arms "$R"/arms/{frozen,swpl_corr,swpl_corr_ind_eval,swpl_corr_mean_eval}_101 \
  --out /tmp/r7-scoring-diagnostic.json
diff --strip-trailing-cr "$R/scoring_diagnostic.json" /tmp/r7-scoring-diagnostic.json
```

### Paired effects conditional on the single development seed

![Accuracy and conditional paired intervals for the R7 development draws](scoring.svg)

The [paired replay](paired_scoring.json) matched the data, base weights, precision, code and controller checksums. Each draw was scored separately. We resampled paired examples within task 10,000 times with seed 741, holding training seed 101 fixed. Differences are correlated IC-SWPL minus the named control, in percentage points.

| Contrast | Strict protocol | Historical score | Post hoc Markdown sensitivity | Descriptive interval for sensitivity |
|---|---:|---:|---:|---:|
| H-F1 against frozen | 0 | 0 | +1.5625 | 95% [0, 4.6875] |
| H-F2 against decorrelated | 0 | 0 | 0 | 97.5% [−4.6875, 4.6875] |
| H-F3 against expected weights | 0 | 0 | +1.5625 | 97.5% [0, 6.25] |

The strict and historical paired bootstrap distributions had zero spread. No informative interval or equivalence claim follows from that outcome. The exploratory intervals include zero and omit between-training-seed uncertainty. H-F2 and H-F3 use the protocol's within-family Bonferroni levels. Changing the parser after seeing these outputs limits all sensitivity findings to exploration. No official test data entered the analysis.

```bash
python -m tools.compare_dev_scoring --data "$MINIMUM_DATA" \
  --arms "$R"/arms/{frozen,swpl_corr,swpl_corr_ind_eval,swpl_corr_mean_eval}_101 \
  --out /tmp/r7-paired-scoring.json
diff --strip-trailing-cr "$R/paired_scoring.json" /tmp/r7-paired-scoring.json
python -m tools.plot_r7_scoring --out /tmp/r7-scoring.svg
diff --strip-trailing-cr "$R/scoring.svg" /tmp/r7-scoring.svg
```
