# Qwen3-4B T4 minimum profile — R7

Status: minimum profile, 10-update training, verified artifact handoff, and local four-arm development evaluation completed. See the linked [R7 Qwen3-4B local evaluation](../qwen3-4b-r7-minimum-local-eval-2026-12-12/README.md). The old statements below describe the profile stage and are preserved as stage-specific provenance.

## Execution provenance

- Colab CLI session: `ic-swpl-qwen3-4b-minimum-seed101-t4-20261212T-r7` (dedicated project session)
- Repository commit profiled: `e7a9756e992ae856ed7e969de1fcbcccdd2fd1ed`
- Model: `Qwen/Qwen3-4B`, immutable revision `1cfa9a7208912126459214e8b04321603b3df60c`
- GPU: Tesla T4, compute capability 7.5, 15,637,086,208 VRAM bytes
- Runtime: Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.52.4
- Precision: BF16 through PyTorch emulation on T4; this is kept distinct from native BF16.
- Runtime setup lock: 39 packages checked compatible; environment lock and actual environment are recorded with the artifacts.
- Offline suite on Colab: 352 passed in 47.90 seconds; one pandas/bottleneck version warning.
- Official test data was not read. The profile sampled four train rows and computed no task scores.

## F1 implementation smoke

The pinned Qwen weights were fetched into the R7 runtime and loaded as three checkpoint shards. F1 exited 0. All required gates passed: zero perturbation matched the base, cached and uncached greedy output matched, input conditioning changed the draw, the effective weight stayed fixed through generation, controller gradients were finite, and base weights remained frozen. This was an implementation check, not an efficacy score.

The runtime emitted a Transformers attention-mask warning because the pad token equals EOS. It did not fail the specified cache-equality gate; preserve it as a limitation for subsequent evaluation review.

## Minimum profile measurements

The train-only profile performed two measured optimizer updates for each of 16 compute/backend candidates (36 raw outcome records including warmups and failed/skipped attempts). Twelve recomputation-enabled candidates completed both updates. All four no-recomputation candidates failed with CUDA OOM while attempting a 20 MiB allocation, with under 4 MiB free. These failures are part of the result, not discarded runs.

The reference configuration (`chunk=65536`, recomputation enabled, default AdamW, SDPA) took 20.5304 and 20.2506 seconds per update (median 20.3905 s), with peak reserved VRAM 9,409,921,024 bytes (60.18% of the T4). Controller updates matched exactly across repeats, and the reference gradient was finite.

No alternative delivered a paired speedup above the 1.3722% reference repeat spread in both repeats. The decision therefore retains the reference configuration. This is the measured conservative choice; the experiment provides no evidence of task-quality improvement.

## Artifacts

- `profile_results.json`: all raw variants, failures and summary
- `profile_inputs.json`: sampled rows, model/data provenance and profile input record
- `profile_status.json`: terminal process state and elapsed time
- `environment.json`: runtime and package provenance
- `data_manifest.json`: train/dev source and split provenance
- `../../configs/optimization_decision.minimum.t4-emulated.json`: validated selection rationale and evidence
- `../../configs/f3.minimum.4b.t4-emulated.optimized.json`: selected 10-update training config

The full Qwen weights are stored outside Git. Local snapshot and receipt are under `D:\IC-SWPL-runtime\hf-cache-qwen3-4b-r6` and `D:\IC-SWPL-runtime\model-snapshots`; each of the three local shard SHA-256 values matched the Colab R6 receipt. No model weights or credentials are committed.
