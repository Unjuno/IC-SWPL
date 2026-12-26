# Can these small development panels distinguish a five-point gain?

**Only weakly under the simulated conditions.** This analysis uses generated binary observations. It contains no Qwen outputs, training examples or official tests. The [design](../../../plans/r15-panel-calibration.json) was committed after the frozen baseline and before any trained R15 answers. A low observed success rate and a small panel can hide sizable effects. A constant observed difference cannot establish equivalence.

[Raw estimates and Wilson intervals](simulation.json) · [Generator](../../../tools/calibrate_panels.py) · [Interval estimator](../../../src/analysis.py)

## If there really is a five percentage point gain

Each cell gives three percentages in H-F1 / H-F2 / H-F3 order. A positive interval requires a strictly positive lower bound and nonzero width. The final column also requires a point estimate of at least five points. Neither criterion turns development evidence into a confirmation decision.

| Training seeds × inputs per task | Control rates by task | Interval covers population gap and is usable | Positive interval | Positive and estimate ≥ 5 pp |
|---|---|---|---|---|
| 1 × 16 | 65%, 30% | 89.3 / 92.2 / 91.7 | 20.5 / 33.1 / 23.0 | 20.4 / 30.4 / 22.2 |
| 1 × 16 | 3%, 2% | 79.9 / 87.7 / 85.7 | 27.5 / 24.7 / 18.3 | 25.8 / 22.3 / 17.3 |
| 3 × 8 | 65%, 30% | 93.3 / 96.8 / 96.2 | 7.4 / 14.1 / 7.5 | 7.3 / 14.0 / 7.5 |
| 3 × 8 | 3%, 2% | 77.8 / 83.0 / 82.1 | 3.4 / 2.6 / 1.8 | 3.4 / 2.6 / 1.8 |

The panels differ in prompt count, seed count **and interval method**. These comparisons cannot isolate the effect of adding training seeds. The smaller common subset is useful for checking variation across training runs.

## If the population gain is zero

The family event is that either H-F2 or H-F3 has a usable interval excluding zero in either direction. Its Wilson 95% interval describes Monte Carlo error. H-F1 is assessed separately. A collapsed interval is withheld even when it happens to include the true value.

| Seeds × inputs per task | Control rates | Collapsed (%) H-F1 / H-F2 / H-F3 | H-F1 usable interval excludes zero | H-F2 or H-F3 excludes zero (Wilson 95%) |
|---|---|---|---|---|
| 1 × 16 | 65%, 30% | 0 / 0.5 / 0.2 | 89/1,000 | 87/1,000 (7.11–10.61%) |
| 1 × 16 | 3%, 2% | 34.4 / 35.4 / 43.7 | 10/1,000 | 5/1,000 (0.21–1.17%) |
| 3 × 8 | 65%, 30% | 0.2 / 0 / 0.2 | 30/1,000 | 2/1,000 (0.05–0.73%) |
| 3 × 8 | 3%, 2% | 33.4 / 27.8 / 35.3 | 0/1,000 | 0/1,000 (0–0.38%) |

In the single-seed interior case, the two 97.5% intervals together excluded zero in 8.7% of null studies despite the Bonferroni adjustment. Their marginal error rates were 4.7% and 4.3%. The nominal marginal rates do not hold for this sampling model. A single-seed bootstrap also omits uncertainty across training runs. At the floor, the high apparent raw null coverage includes many zero-width intervals. The archive distinguishes raw coverage, coverage conditional on an available interval, the unconditional probability of an available interval covering the population gap and the same probability for the sampled-seed gap.

## Model and reproduction

Each of eight scenarios used 1,000 simulated studies. The seed, input count and four independent stochastic requests per cell match each planned design. The frozen outcome is fixed for an input across seeds and draws. Mean-weight outcomes are fixed per seed and input. A shared Gaussian input component, seed-by-input component and independent per-request noise contribute 85%, 10% and 5% of latent stochastic variance. Symmetric shared and target-only seed effects shift probabilities by 0.5 and 1 point. The three comparisons reuse a common target. Those are illustrative assumptions. No model response was used to fit them.

With one seed, resample inputs within each task and use a percentile interval. With three seeds, use the existing crossed variance-component interval with Satterthwaite degrees of freedom. The code calculates 10,000 bootstrap replicates in both cases. H-F1 uses 95% and H-F2 and H-F3 each use 97.5%. The control rates, effect, and seed heterogeneity are population parameters.

Run in a clean checkout of [aaee5e4](https://github.com/Unjuno/IC-SWPL/commit/aaee5e4777eb7645ec7f6f19c5ccde2f8fa13457) from `experiments/qwen` with a fresh external output directory. Windows CPU execution used Python 3.11.9 and NumPy 2.3.5 at idle priority. The simulation took 218.16 seconds. An initial Windows priority-setting assertion failed before importing the driver. The successful launch supplied the Windows process handle as a pointer and checked the resulting priority. Each scenario file was compared with the corresponding object in the combined archive.

```sh
python -m tools.calibrate_panels --out "$NEW_DIRECTORY"
```

Compare the JSON after excluding elapsed times. The commit, code hashes, plan hash and RNG spawn keys are recorded. In the reporting checkout, run `python -m pytest -q tests/test_calibrate_panels.py tests/test_panel_calibration_evidence.py` to check population means, deterministic controls, collapsed intervals and archive consistency.
