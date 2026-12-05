# IC-SWPL Research Rules

- Preserve existing pilot results and all unfavorable or incomplete outcomes.
- The primary mechanism perturbs actual model weights with an input-conditioned distribution. Draw once per input and hold the effective weight fixed throughout autoregressive generation.
- Never condition weight selection on the answer, use best-of-N, vote, or select among completed models as the primary method.
- Do not treat Gaussian copulas, zero-mean symmetry, independence, or low rank as requirements of the full research idea; they are implementation choices or controls.
- Keep the frozen pretrained Qwen series distinct from ordinary SFT and any jointly trained base-weight series.
- Do not access official test data before the confirmation plan, code, revisions, seeds, comparisons, analysis and compute ceiling are fixed and approved.
- Do not claim experiments, downloads, hardware checks or results that were not actually run. Record PASS, FAIL and UNCERTAIN with evidence.
- Store credentials and large model/data artifacts outside Git. Keep code, configs, lightweight provenance and aggregate reports in Git.
- GPU runs, paid compute and budget increases require researcher approval. Preparation and offline tests may proceed without it.
- The current Qwen trainer does not provide exact mid-training resume. Do not describe its final controller checkpoint as an interruption-resume checkpoint.
- Before a planned Colab runtime stop, require terminal run status, a passed CLI checkpoint audit, and the independent Notebook shutdown audit; preserve artifacts and keep the runtime available if any audit fails.
- Generated training commands must run through `src.checkpoint_watch`; it records published checkpoint generations, enforces the cooperative job deadline with SIGTERM, and requires the CLI audit to match an independent restore audit before reporting stop-safe.
- After abrupt runtime loss, do not mutate a running run or approval ledger until the researcher confirms the source runtime is stopped. Recovery requires a separate approved budget scope and remains best-effort continuation, not exact resume.
