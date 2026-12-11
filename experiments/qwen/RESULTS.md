# IC-SWPL Qwen experiment results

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
