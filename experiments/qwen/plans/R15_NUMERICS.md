# Precision and dependence checks on the R15 development inputs

[Fixed diagnostic design](r15-weight-diagnostics.json) · [CPU implementation](../tools/precision_panel.py)

The prompt, training and scoring rules remain fixed. This diagnosis compares numerical operations on the same selected coordinates. It never generates answers or selects a perturbation for inference. The design was recorded before the final correlated controller became available.

## Paired arithmetic

Use the 32 original development prompts and the verified initial and final correlated checkpoints. Sample the same 128 row-stratified coordinates used by [the conditioning analysis](../tools/measure_conditioning.py). The 8,192 midpoint quantiles per marginal give 1,048,576 coordinate-grid entries for each prompt and checkpoint. Match the original BF16 mean-path gap and changed fraction before accepting the extra comparisons.

Start from the same stored BF16 weights. Add the same FP32 perturbation, apply the configured absolute cap and compare the output stored as FP32 with the BF16 output. Report the fraction equal to the base separately from the fraction of **nonzero FP32 changes lost** in BF16. Report how often the BF16 candidate first rounded outside the cap and was replaced by the base. Check the post-fallback bound in both conditions. In each precision report the RMS difference between the integrated rounded weights and evaluating the marginal mean once through that precision path. The FP32 arithmetic control cannot recover higher-precision model parameters or measure FP32 answer accuracy.

## Copula diagnostic

At fixed input and generator, each latent coordinate has the form

```text
Z_i = (e_i + b_i · g) / sqrt(1 + ||b_i||²)
```

The scalar noises and shared factors are independent standard normals. In exact arithmetic this gives each coordinate unit variance. For distinct coordinates the covariance is the dot product of their loadings divided by the two standard deviations before normalization. Zeroing the loadings keeps the same marginal quantile functions and removes the common latent contribution. Applying the same scalar mapping to equal marginal laws preserves those laws even when it creates ties. Finite arithmetic and finite noise samples merit separate numerical checks.

For each prompt use 8,192 numerical draws. Reuse independent noise within the diagnostic across modes and across checkpoints. Measure empirical deviations from the uniform CDF at the seven internal eighths and RMS Pearson correlation of 64 fixed adjacent coordinate pairs. Compare the uniform variates, FP32 weights and BF16 weights separately. Count pairs with zero sample variance as undefined. A finite sample can have positive RMS correlation under independence. The empirical marginal checks do not prove equality. The Monte Carlo calculations never enter generation or scoring.

## Reproduce after the complete seed-101 audit

First run [the original conditioning check](../LOCAL_EVAL_RUNBOOK.md#input-dependence-on-the-fixed-development-ids) on its pinned training checkout. Use the reporting commit that contains the numerical plan and the original R15 training library hash. From `experiments/qwen` on the offline four-thread CPU host, with no visible GPU, pass the external transfer report and its canonical JSON digest, the completed conditioning directory and the two matching watcher archives with manifests. Use a new output directory.

```sh
python -m tools.precision_panel --data "$DATA" --training-report "$TRAIN_REPORT" \
  --report-sha256 "$REPORT_DIGEST" --conditioning "$CONDITIONING" \
  --initial "$INITIAL_ZIP" --terminal "$TERMINAL_ZIP" \
  --out "$NEW_DIRECTORY" --approval-reference "$LOCAL_SCOPE" --execute
```

The local time allowance for this diagnostic is 1,800 seconds. No Colab units are consumed.
