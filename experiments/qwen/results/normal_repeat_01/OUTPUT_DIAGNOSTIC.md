# Correlated perturbations changed some generations

On the locked Qwen3-4B development panel, 15 of 128 correlated requests produced a raw answer string different from the frozen answer to the same question. On 7 of the 32 questions, the four correlated draws produced more than one distinct raw answer. Each draw was generated and scored separately. String differences include format or wording changes and do not establish a change in correctness. All three scoring rules gave a paired accuracy difference of zero for this seed.

The correlated arm completed 128 requests in 3,946.18 seconds including setup. Its loop averaged 30.17 seconds per request. The frozen arm completed 32 requests in 1,396.02 seconds including setup, with 36.59 seconds per request in its loop. The two processes overlapped early and finished at different times. These timings describe the observed runs and do not isolate the incremental cost of perturbing weights.

[Paired score audit](paired_frozen_correlated.json)
