# Qwen3-4B development results (running record)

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
