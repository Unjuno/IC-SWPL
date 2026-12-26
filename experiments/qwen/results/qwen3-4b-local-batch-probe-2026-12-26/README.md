# Qwen3-4B local generation timing and token parity

The [probe](probe.json) ran from `a9948bca88ffd4a1b13ac539375db6757734a09d` in the [recorded Windows environment](environment.json) with four CPU threads, BF16 and below-normal priority. The 4,022,468,096 base parameters had the same fingerprint before and after as the archived Colab Stage17 model. The extra 90,782 generator parameters used 363,128 bytes. The generator was initialized with seed 101 and was untrained.

Four distinct 35-token synthetic prompts each received one effective matrix. All four weight hashes differed. The timing experiment replayed those matrices in both execution modes. For every input, the 32 generated tokens matched the first serial run in all four measurements. This checks fixed-weight replay on the tested prompts. It does not establish parity on variable-length or benchmark inputs.

| Order | Mode | Seconds for the same four requests | Token matches |
|---|---|---:|---:|
| 1 | Serial | 56.930 | 4/4 |
| 2 | Batched | 39.474 | 4/4 |
| 3 | Batched | 287.531 | 4/4 |
| 4 | Serial | 411.314 | 4/4 |

The serial-to-batch timing ratios were 1.442 and 1.431 in the two adjacent pairs. The ratio of median generation times was 1.432. Adding the same one-time 62.110 seconds for generation of the four weight matrices to both medians gives 1.313. The last ratio uses the recorded component timings. Absolute times varied more than sevenfold on this shared host. Keep ordinary sequential evaluation for now. Do not project the timing ratio to the development or official test sets.

The full process measured 2,695.688 seconds inside the timed section, including model loading, hashing, warm-ups and replay. The load timer ended before the first full parameter hash. No dataset was read and no answers were scored.

Reproduce using a clean checkout of the source commit, the exact local model snapshot, the recorded dependencies, an authorized CPU timing scope and an unused output directory. Run from `experiments/qwen` with four OpenMP and MKL threads.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' \
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m tools.probe_local_batch --execute \
  --approval-reference "$CPU_TIMING_REFERENCE" --out "$NEW_PROBE_DIR"
```
