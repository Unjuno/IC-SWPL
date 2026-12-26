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
