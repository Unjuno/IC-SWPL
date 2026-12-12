# IC-SWPL Qwen experiment results

## Stage18 R7 Qwen3-4B minimum training and local development evaluation (2026-12-12)

A dedicated Colab CLI Tesla T4 session fetched the pinned Qwen3-4B weights (revision `1cfa9a7208912126459214e8b04321603b3df60c`), passed the real-model F1 smoke, profiled 16 candidates (12 recompute-enabled candidates completed; all four recompute-off candidates OOM), and completed the 10-update minimum controller training. The T4 has 15,637,086,208 VRAM bytes; BF16 was emulated, not native. The selected conservative profile was chunk 65,536 with recomputation, default AdamW, and SDPA. CLI checkpoint audit, watcher audit, independent restore audit, artifact checksum and local model shard checks passed. The verified 45-file training bundle was 2,949,320 bytes; its archive SHA-256 is `67f4ab29a6decde7c913d467d6700eb1c78c5a797c06b7d7ddd582feb215f9a2`. This training is an implementation/minimum-run validation, not converged training.

The controller was evaluated locally on CPU against 32 development examples each from pinned GSM8K and ARC-Challenge. No official test data was accessed. The four arms (frozen, correlated IC-SWPL, same controller with dependence removed, and expected weight) all scored macro 0.359375, ARC 0.71875, GSM8K 0.0. Correlated arms had two independent draws per prompt, scored separately. The paired bootstrap effects were zero with degenerate [0, 0] intervals; with one seed and this small development sample, the analysis correctly marks comparisons `DEVELOPMENT_ONLY`. This is not evidence of equivalence or no effect. H-F1–H-F3 remain `UNCERTAIN`; H-F4 was not tested. BF16 rounding leaves the expectation comparison confounded for stochasticity attribution.

Detailed provenance, per-request JSONL, four arm manifests, resource metrics, analysis, and sanitized compute audit are in [the R7 local evaluation record](results/qwen3-4b-r7-minimum-local-eval-2026-12-12/README.md). Model weights, controller checkpoint, and complete runtime bundle remain outside Git. The normal development sweep and independent preregistered confirmation remain outstanding.

## Stage15 minimum development evaluation (2026-12-11)

The corrected-source Qwen3-4B minimum run used the pinned pretrained model, seed 101, BF16, and a 10-update IC-SWPL controller checkpoint produced on a dedicated NVIDIA L4. Evaluation was local on CPU against 64 development requests (32 GSM8K and 32 ARC-Challenge). The official test split was not accessed. Provenance and aggregate output are in [`stage15 minimum summary`](results/qwen3-4b-stage15-minimum-dev-2026-12-11/analysis/summary.json); complete per-request outputs, runtime manifests, and approval ledgers remain outside Git at `D:\IC-SWPL-runtime\local-eval\stage15\corrected-minimum-20261211T101024Z`.

| Arm | Draws | Correct | Macro accuracy | ARC | GSM8K | Eval seconds |
|---|---:|---:|---:|---:|---:|---:|
| Frozen Qwen | 64 | 23 / 64 | 0.359375 | 0.71875 | 0.0 | 1,247 |
| Correlated IC-SWPL | 128 | 46 / 128 | 0.359375 | 0.71875 | 0.0 | 2,810 |
| Correlation removed | 128 | 46 / 128 | 0.359375 | 0.71875 | 0.0 | 2,788 |
| Expected weight | 64 | 23 / 64 | 0.359375 | 0.71875 | 0.0 | 1,362 |

Every arm had zero length failures. The two stochastic arms had two independent one-draw generations per prompt. Scoring counted each draw separately; there was no vote, averaging, best-of-N, or answer-conditioned weight selection.

The paired bootstrap analysis (2,000 resamples) found effect 0 and interval [0, 0] for correlated IC-SWPL against the frozen baseline, the same checkpoint with correlation removed, and its expected-weight intervention. Because this is one seed and only 64 prompts, all three comparisons are `DEVELOPMENT_ONLY`; these point estimates do not demonstrate efficacy, equivalence, or absence of a real effect. In particular, GSM8K accuracy was zero for every arm. The expected-weight comparison remains `UNCERTAIN` for stochasticity-specific attribution because BF16 rounding changes the finite-precision mean path.

This is an implementation and minimum-run result, not the main efficacy experiment. The next research step is a budget-measured normal development sweep on train/dev data, followed by a separately approved, preregistered confirmation plan only if the development evidence justifies it.


## Stage16 normal-shape profile and Qwen F1 (2026-12-11)

A fresh dedicated L4 scope ran against commit `fc546184a291b4fc7d18533795f58b356015f9be`, Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`, BF16, and the pinned CUDA environment (Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, 23,659,151,360-byte L4). The Qwen F1 smoke passed: exact zero-perturbation baseline, frozen base, finite controller gradient, input-conditioned change, fixed effective weight across all generation forwards, and greedy KV-cache equivalence across three tested steps. It was a smoke only; no task scoring was performed.

All 16 normal-shape candidates completed two measured optimizer updates (32 records), with no candidate failures. The profile job watcher reported terminal `complete`, exit 0, after 1,931.7 seconds. The reference (65,536, recompute on, default AdamW, SDPA) measured 35.065 s/update median and 9,535,750,144 peak reserved bytes. The manually reviewed choice is 65,536, recompute off, default AdamW, SDPA: paired speedups were 1.6322x and 1.6152x; the predeclared reference repeat-spread threshold was 1.0204x. Peak reserved VRAM was 18,360,565,760 / 23,659,151,360 bytes (77.60%). The controller update difference from the reference was max 9.83e-5 and RMS 6.63e-7 over 90,782 values. Decision and config were validated locally against the committed profile-selection validator. The 100-update duration estimate is approximately 2,160 seconds per matching IC-SWPL arm from 21.60 s/update; this is a profile-based extrapolation, not a completed training measurement. The 7,200-second per-arm budget provides headroom for run overhead and variability.

The complete measured profile JSON and a lightweight audit record are committed in [`profile results`](results/qwen3-4b-stage16-normal-profile-2026-12-11.json) and [`profile audit`](results/qwen3-4b-stage16-normal-profile-audit-2026-12-11.json). After the profile and watcher had completed, Colab CLI returned `Session not found`; the profile status, results, watcher JSON, and F1 summary had already been downloaded. The approval ledger, full watcher log, full F1 run, data/environment bundle, and artifact archive could not be recovered. Thus the experiment computation completed, but transfer/ledger/shutdown audits are incomplete. This is not a confirmation result and no official test data was accessed.
