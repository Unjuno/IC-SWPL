# Qwen3-4B on a dedicated Colab T4, R15

The allocation, model receipt and integration test concern a frozen model. The F1 smoke check is a software gate. H-F1 is the task performance hypothesis and remains UNCERTAIN.

## Allocation and setup on 2026-12-26 UTC

[Allocation records](allocation.json) cover 23 CLI processes across six separate windows. L4 returned three precondition refusals and four HTTP 503 responses. G4 returned seven HTTP 503 responses and two uncertain host timeouts. Account usage subsequently showed no active assignment after each timeout. A100 returned six HTTP 503 responses. The first R15 T4 request returned a usable assignment at 01:38:08 UTC. Process outcomes alone do not identify the origin of a service failure or prove that a particular accelerator was unavailable. The timestamps mark observed outcomes. CPU, storage and network delays are included where timing was recorded.

The initial checkout `d5b095d793ce1aabdc6a1e55e667ea33171cafbd` failed an offline Notebook 04 test. The planning cell used a subprocess forbidden in its offline test. After fixing Git metadata discovery, the full suite on the same VM passed 381 tests with one warning about pandas' optional bottleneck dependency (1.4.2 installed, 1.5.0 or newer requested). The original scope start was retained. No official test data were used.

| Observed property | Evidence |
|---|---|
| Profile checkout | `b677ccaba3db8d824f18c2a9af611ec05c41dcf7` |
| Training source fingerprint | `5167b0d2c0d9c8ce2ab35ed2b5b562819f5e93b4c93c4a13fe8545288245cb47` |
| GPU | [Tesla T4](colab_environment.json), CC 7.5, 15,637,086,208 bytes usable, driver 580.82.07 |
| Software | [CUDA kernel check](preflight.json) passed with Python 3.13.18, CUDA 13.0, PyTorch 2.14.1+cu130 and Transformers 4.52.4 |
| Precision | BF16 with emulation explicitly enabled, no native BF16 support |
| Model | [Qwen/Qwen3-4B](model_receipt.json), revision `1cfa9a7208912126459214e8b04321603b3df60c` |
| Data | [GSM8K and ARC-Challenge](manifest.json), 768 train and 128 development examples per task, [zero pairs flagged by the trigram heuristic](dedup_audit.json) |

All ten snapshot files (8,060,896,856 bytes) matched the pinned SHA-256 records. Three shards account for 8,044,982,000 bytes and 398 indexed tensors. The frozen base digest after load matched the [independent local CPU run](../qwen3-4b-local-batch-probe-2026-12-26/probe.json). The controlled matrix `model.layers.14.mlp.down_proj.weight` has 2,560 × 9,728 = 24,903,680 entries.

## Normal development

The [seed-101 measurements](seed_101/README.md) give the process time, memory, losses, controller size and checksums of each completed training condition. The first correlated run took 8,772.83 seconds. It produced a 363,128-byte array of learned parameters (90,782 FP32 numbers, excluding file metadata) for the 24,903,680-weight projection. The [local evaluation panel](panel32/README.md) and [secondary likelihood plan](../../plans/R15_ANSWER_LIKELIHOOD.md) specify how to assess responses and reference probabilities separately.

The [169 additional prompt pairs](remaining_format/README.md) quantify the sensitivity of frozen Qwen to answer-format instructions. A [replay of the training examples](seed_101/README.md#reconstructing-the-training-inputs) checks the prompt boundary and supervised token counts independently of the optimization logs.

## Integration evidence

[Smoke seed 101](smoke/run.json) passed. The [watcher](f1_watch.json) recorded 134.02 s including process overhead. The [CLI process](smoke/status.json) recorded 131.51 s. The [resource tracker](smoke/resource_metrics.json) recorded peaks of 8,952,122,368 allocated and 9,181,331,456 reserved bytes. These clocks overlap and must not be summed.

- [Checks](smoke/summary.json) show exact zero-perturbation agreement, input-dependent marginals and a frozen base. The smoke code requires finite controller gradients with at least one nonzero entry.
- Cached and uncached generation each bound a single effective matrix for three forward calls. All three greedy choices agreed. The maximum absolute logit difference was 0.5, RMS 0.05888. This prompt does not establish numerical equivalence on other inputs.
- For the sampled effective matrix, 82.28% of entries changed. Maximum absolute change was 0.00048828125 under a cap of 0.00114859156. The 128-coordinate quadrature gave a 0.000007005 RMS gap between the expected rounded weight and the deterministic mean path. This estimate is local to those coordinates. A task contrast against the mean path could include effects of rounding.
- Train and development file digests matched the [local reconstruction](../qwen3-4b-local-verification-2026-12-26.json). The training and profile code use the prompt for conditioning. Answer tokens enter the supervised loss.

From `experiments/qwen`, run `python -m pytest -q tests/test_normal_r15_evidence.py` to check the archived evidence offline. This checks file relationships and the F1 gate. A new GPU execution requires its own ledger and runtime checks.

## Normal-shape profile on the same device

![All T4 timing pairs, peak reserved memory and the four configurations that exhausted memory](figures/profile.svg)

Rebuild the profile and [separate frozen-model format diagnostic](FORMAT_PROBE.md) figures from `experiments/qwen` with `python -m tools.plot_r15 --out "$FRESH_DIRECTORY"`. The renderer checks the profile decision, plan and raw response digests. The two dots show separate observations on the same training batch. They do not represent confidence bounds.

At commit `b677ccaba3db8d824f18c2a9af611ec05c41dcf7`, the [profile](profile_results.json) completed with four failed candidates. [Sixteen length-stratified training inputs](profile_inputs.json) were reused in two orders of candidates. Every measured update started from the same controller. No test inputs or task scores entered selection.

| Configuration | First update (s) | Second update (s) | Max reserved (bytes) |
|---|---:|---:|---:|
| 65,536, recompute, default AdamW, SDPA | 87.5893 | 87.9156 | 9,657,384,960 |
| 131,072, recompute, default AdamW, SDPA | 86.8136 | 86.6241 | 9,653,190,656 |

Twelve variants completed 24 measured updates. All four variants without recomputation ran out of memory in warmup. Their eight skipped measurements are recorded separately. All four 131,072 variants cleared the paired speed threshold of 1.003718 and the 90% memory limit. The [decision](../../configs/optimization_decision.t4-r15.json) retains the reference backends. The [chosen settings](../../configs/f3.optimized.t4-r15.json) give paired speed ratios 1.008935 and 1.014909 with a maximum absolute controller difference of 1.1921 × 10⁻⁷ relative to reference. Replicate updates matched each other exactly. These are short-run throughput and numerical checks.

The [watcher](profile_watch.json) recorded 3,304.54 s, including the [process](status.json) at 3,301.97 s. The [ledger audit](budget_audit.json) shows no overrun. Its charged seconds are internal deadline reservations. Colab account readings were 71.90 CU before allocation and 70.54 CU at 02:42:56 UTC. These include setup and integration and are subject to billing lag. The independently verified 40-file export has archive SHA-256 `1e591b4a311cc6023215da2912b4dfaef48a97fc1ae54a2e0c91a3a3fbf3fe57`.

The [4B resource calculation](../../plans/R15_RESOURCE_LIMITS.md) separates full FP32 SFT memory requirements, the controller training budget and request counts for possible independent studies.
