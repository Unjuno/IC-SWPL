# Qwen3-4B development results (running record)

## R15 normal development (2026-12-26 UTC)

The [T4 run record](experiments/qwen/results/normal_t4_emulated_r15/README.md) documents the model hashes, GPU integration check and actual training profile. The [frozen local baseline and prompt diagnostic](experiments/qwen/results/normal_t4_emulated_r15/FORMAT_PROBE.md) quantify a format sensitivity that can dominate strict accuracy. With identical frozen weights and 32 shared inputs, an additional instruction changed strict accuracy from 0/32 to 13/32. The Markdown sensitivity score went from 18/32 to 13/32. These are paired prompt diagnostics and cannot answer the hypotheses about the controller. See [results](experiments/qwen/RESULTS.md), [limitations](experiments/qwen/LIMITATIONS.md) and the [Japanese manuscript](experiments/qwen/MANUSCRIPT.ja.md).

## Stage13 mechanism and optimization checks

- Real Qwen3-4B/L4 F1 integration smoke: PASS for frozen base weights, finite controller gradient, input-conditioned effective-weight change, one effective weight held across generation, and greedy KV-cache sequence equality. F1 records a raw cached logit maximum difference of 0.2754 despite equal greedy sequence (minimum top-1 margin 10.75); do not claim backend-independent logit equivalence.
- Train-only profile: 32/32 measured updates succeeded. The selected setting (65,536 chunk, no recompute, default AdamW, SDPA) achieved paired reference/candidate speed ratios 1.5738 and 1.5711. Both paired controller updates had max absolute and RMS difference 0; repeat update difference was also 0. Peak reserved VRAM was 77.05% of reported L4 VRAM. This measures a short synthetic/profile workload, not task efficacy or long-run stability.
- Profile artifact: `experiments/qwen/results/qwen3-4b-stage13-minimum-profile-2026-12-11.json`; decision is bound by SHA-256 in `experiments/qwen/configs/optimization_decision.minimum.json`.

## Task results

No valid paired task evaluation is complete yet. Earlier local attempts used a mismatched optimization config or stale profile provenance; preserve them as failed/incomplete and exclude from hypothesis estimates. The first matrix preflight correctly rejected an optimization config inherited from the 0.6B template (model mismatch); the approval ledger confirms no training job was started. The corrected 4B config, 10-update controller training and valid local development evaluation remain pending. No official test data has been accessed. H-F1 through H-F3 are UNCERTAIN; H-F4 is untested.

## Evaluation instrumentation correction

The first valid local BF16 attempt completed the frozen Qwen3-4B baseline. The correlated arm reached post-generation diagnostics but failed because `torch.quantile` cannot accept the full 24,903,680-coordinate weight matrix on this CPU build. No successful paired task comparison exists from this scope. Diagnostic quantiles now use exact `kthvalue` order statistics; the corrected code must be re-profiled/retrained so checkpoint provenance matches before rerunning local evaluation. Preserve both failed scope ledgers and their partial outputs.

## Stage14 corrected-code F1/profile

The corrected exact large-matrix quantile code passed the pinned Qwen3-4B/L4 F1 smoke. The train-only profile completed 32/32 measured updates. Selected `(chunk=65536, recompute=false, AdamW=default, attention=SDPA)` at 1.6297× and 1.6340× paired speedup over the reference; both paired controller-update differences and repeat-update difference were exactly zero. Peak reserved VRAM was 77.05%. Raw profile is `experiments/qwen/results/qwen3-4b-stage14-minimum-profile-2026-12-11.json`. This remains performance profiling, not task-efficacy evidence. A clean-provenance minimum checkpoint is still being regenerated before valid local scoring.

## Stage14 minimum local development evaluation (supersedes the pending-evaluation note above)

- Checkpoint/base/data provenance matched the Stage14 training handoff and commit `0f85f56ca8f611127f301bf48bd9d01d31bd6702`. Evaluation used only the pinned development split, Windows CPU BF16, seed 101, greedy generation, and the existing 10-update controller. The official test split was not accessed.
- Each arm contains the same 64 unique examples (32 GSM8K + 32 ARC-Challenge). Frozen and expected-weight arms make one request/example; stochastic arms make two independent one-draw requests/example. No request hit the length cap/failure path.

| Arm | Requests | Wall seconds | GSM8K accuracy | ARC-Challenge accuracy | Macro accuracy |
|---|---:|---:|---:|---:|---:|
| Frozen Qwen | 64 | 617 | 0/32 | 0/32 | 0/64 (0%) |
| IC-SWPL correlated | 128 | 1,547 | 0/32 | 0/32 | 0/64 (0%) |
| Correlation removed | 128 | 1,546 | 0/32 | 0/32 | 0/64 (0%) |
| Expected weight | 64 | 733 | 0/32 | 0/32 | 0/64 (0%) |

- These floor-level outcomes give no useful efficacy separation. They do not establish equivalence, a null effect, or failure of H-F1/H-F2/H-F3. All three remain **UNCERTAIN**: one seed, ten training updates, and 32 examples per task are inadequate for hypothesis decisions. The expected-weight contrast also remains subject to BF16 rounding confounding.
- Evaluation process time totaled 4,443 seconds (74.1 minutes); the fixed ledger charged its full four reservations, 10,800 seconds, with no overrun. Correlated and independentized arms each took about 1,546 seconds for 128 requests; frozen and expected-weight arms took 617 and 733 seconds for 64 requests. This is a local Windows CPU observation, not a Colab GPU timing or general throughput guarantee.
- Raw run artifacts (JSONL outputs, summaries, configs, run/environment/status/resource metadata) are in `experiments/qwen/results/qwen3-4b-stage14-minimum-dev-2026-12-11/eval/`. Full approval ledger and the interrupted 108/128-row attempt remain outside Git; the replay ledger is audit-passed, and the interrupted attempt is marked failed and excluded.
- The repository analyzer initially rejected frozen/expected-weight comparisons because it required equal draw counts. It now pairs deterministic one-draw outcomes across the stochastic target's draw axis without treating repeats as new observations. Regression coverage was added; all Qwen tests passed (340 passed, 4 skipped).
- Final analysis artifact: `experiments/qwen/results/qwen3-4b-stage14-minimum-dev-2026-12-11/analysis/summary.json`. All three paired development contrasts have an observed effect of 0 percentage points. The reported percentile intervals collapse to `[0, 0]` because every observed answer was incorrect; per-task variance-component estimates explicitly return UNCERTAIN with only one seed. These intervals are degenerate at the outcome floor and are not useful evidence about population effects.
- Analysis provenance records evaluation source commit `0f85f56ca8f611127f301bf48bd9d01d31bd6702` separately from analysis commit `b240ee7deec8df1290d3048fea27a51df582416a`. The code now requires all arms to share one evaluation source revision, while permitting a later analysis-only commit and recording both hashes. Approval ledger and its PASS audit are stored alongside the run artifacts; the earlier 108/128-row failed attempt is preserved under `interrupted_attempts/` and excluded.

## Scorer and generation-cap validity audit

- The 0% table above records what the original strict scorer reported, but it is **not valid efficacy evidence**. ARC scoring accepted only an answer exactly equal to a bare label, while Qwen produced label-prefixed answers such as `D. cloudy and rainy`. Re-scoring the stored ARC strings with a conservative label-prefix parser yields 23/32 correct baseline examples and 46/64 correct responses for each stochastic arm; this is a parser diagnostic, not a replacement prespecified result.
- GSM8K used a 32-token generation cap. `generation_forward_calls` shows 30/32 frozen requests and 60/64 requests in each sampled arm reached the cap, commonly ending mid-solution before the answer. The zero GSM8K score is therefore censored by generation length.
- The old four-arm evaluation remains useful for end-to-end execution and CPU cost accounting only. No H-F1/H-F2/H-F3 efficacy conclusion may rely on those scores. The scorer now recognizes exact/final numeric answers and label-prefixed ARC choices; all F0/F3 evaluation configs use a 128-token cap. New F1/profile/training provenance and a fresh local evaluation are required before task-performance interpretation.

## Stage15 corrected-source F1 and minimum profile

- On 2026-12-11, commit `eea6f63e64be8fa711785f36b451a28b0c1717c7` passed the dedicated Colab L4 CUDA cubin smoke (`pass_compatible_cubin`) and the Qwen3-4B F1 gates. Runtime: Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.52.4, BF16 supported; 23,659,151,360 bytes VRAM. The run records frozen base weights, finite controller gradients, input-conditioned changes, fixed per-request effective weights through generation, KV cache checks, and provenance; see the Git-external Stage15 notebook output and runtime artifacts.
- Minimum profile completed 32/32 measured variants with no failures/OOM. The reviewed candidate is `chunk=65536`, `recompute=false`, default AdamW, SDPA: median 5.3316 s/update versus 8.6992 s for the reference; paired speedups 1.6405x and 1.6229x, above the reference repeat spread 0.3606%; maximum reserved memory 18,228,445,184 / 23,659,151,360 bytes (77.05%). Both paired controller updates exactly matched the reference. A nearly as fast fused candidate had max absolute controller update difference 5.96e-8 and was not selected. This is compute-path evidence only, not task efficacy.
- Full raw profile JSON is stored at `experiments/qwen/results/qwen3-4b-stage15-minimum-profile-2026-12-11.json`; the decision binds its hash and profile commit. A fresh 10-update checkpoint and corrected local evaluation are still required.
