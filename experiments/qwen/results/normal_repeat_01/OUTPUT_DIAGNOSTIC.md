# Correlated perturbations changed some generations

On the locked Qwen3-4B development panel, 15 of 128 correlated requests produced a raw answer string different from the frozen answer to the same question. On 7 of the 32 questions, the four correlated draws produced more than one distinct raw answer. Each draw was generated and scored separately. String differences include format or wording changes and do not establish a change in correctness. All three scoring rules gave a paired accuracy difference of zero for this seed.

The correlated arm completed 128 requests in 3,946.18 seconds including setup. Its loop averaged 30.17 seconds per request. The frozen arm completed 32 requests in 1,396.02 seconds including setup, with 36.59 seconds per request in its loop. The two processes overlapped early and finished at different times. These timings describe the observed runs and do not isolate the incremental cost of perturbing weights.

[Paired score audit](paired_frozen_correlated.json)

## BF16 perturbation and expected weights

The correlated arm recorded diagnostics on the first example per task. The largest realized absolute perturbation was 0.00048828125 for both examples, within the configured cap of 0.00114859. The fraction of effective weights that changed on the diagnostic draws was 82.14% for ARC and 81.90% for GSM8K. This is an observed draw-level check on those inputs.

Midpoint quadrature over 128 selected coordinates per input estimated a mean probability of a BF16 change of about 82.12% on ARC and 82.13% on GSM8K. The estimated mean of rounded weights differed from the pre-rounding ideal by RMS 2.15e-6 and 2.17e-6, respectively. Compared with rounding the ideal mean once, the RMS differences were 1.773e-5 and 1.775e-5. Quadrature refinement RMS was below 1.7e-7 on these samples. The finite-precision discrepancy must be considered when interpreting the expected-weight contrast. The selected coordinates cannot quantify its task-level effect or establish a bound over the full matrix.

[Raw diagnostic fields in the evaluation summary](panel/swpl_corr_101/summary.json)
