# Uncertainty from drawing weights on fixed development inputs

This secondary analysis was specified after seeing the frozen-model format problem and the [synthetic calibration failure](R15_RESOURCE_LIMITS.md#why-the-largest-error-count-occurred), before any seed-101 trained normal-development responses. It concerns the strict score on the **exact listed questions and trained controllers**. The existing analyses of questions, seeds and draws retain their own scope. No new generation or reference-based weight selection is allowed.

## Estimand and fixed family

Estimate the change in mean single-request success probability if only the weight draws were repeated. Hold prompts, answer criteria, training seeds, learned parameters, precision, implementation and greedy generation fixed. Compare the correlated generator with frozen Qwen, the same generator with dependence removed, and its deterministic mean path. Each binary score is retained separately. Invalid or truncated requests stay in the denominator according to the registered strict rule.

- The [32-input study](../results/normal_t4_emulated_r15/local_panel_plan.json) requires all 640 verified requests at seed 101. Each of the two stochastic conditions of interest contributes 128 scores. Frozen and deterministic mean each contribute 32 observed outcomes.
- The [16-input study](primary-seeds-4b-20261226.json) requires all three same-configuration seeds 101, 102 and 103 and its audited comparison. Each stochastic condition contributes 192 scores. The mean path contributes 48 and the common frozen comparator contributes 16. Omit this study if these requirements fail. Never pool its observations with the first study.
- Only the two stochastic probabilities per study are uncertain under this definition. Reserve familywise error 0.05 across all four, regardless of whether both studies finish. The two panels share observations. A union bound does not require independence between panels or between conditions. No simultaneous claims are made for other scoring rules or arms.

## Assumptions and calculation

Within one stochastic condition and one panel, assume independent Bernoulli outcomes conditional on the fixed design. The success probabilities may vary by input and seed. Each draw uses the release's separate key built from seed, arm, input ID, draw and evaluation purpose. Check the requested counts and distinct CPU generator states. These checks can detect key collisions. Independence of the pseudorandom draws and deterministic evaluation of the fixed controls remain assumptions. Equal task sizes and draws make the pooled request mean identical to the task macro average.

Invert [Hoeffding (1963), Theorem 1, equation 2.1](https://www.cs.rpi.edu/academics/courses/spring06/random/hoefding.pdf#page=4) for each mean. For observed proportion q and candidate average probability p retain the interval satisfying

```text
n [q log(q/p) + (1-q) log((1-q)/(1-p))] ≤ log(160).
```

Use the continuous limits at zero and one. The lower tail follows from the same bound for one minus the observations. Each of eight tails receives 1/160 error. Find endpoints by integer comparisons on a grid with denominator 38,400,000,000 and round outward. Even if no successes occur the upper endpoint is positive. Subtract each known deterministic score from the target interval. For the decorrelated comparison subtract its upper endpoint from the target lower endpoint and vice versa.

This conditional bound quantifies Monte Carlo uncertainty for these two fixed designs only. It cannot quantify generalization to other questions, training seeds or hardware. It cannot resolve changes to the parser, saturation of strict scores, or the finite-precision issue in the mean control. Report as a diagnostic without assigning PASS or FAIL to any hypothesis.

## Reproduce the 32-input check

From `experiments/qwen`, verify the full seed-101 report directly against the two raw scopes. Use a new JSON path.

```sh
python -m tools.fixed_draws --data "$DATA" --baseline "$BASELINE" --methods "$METHODS" --out "$NEW_JSON"
python -m pytest -q tests/test_fixed_draws.py
```

The output records the source digest and hashes of the initial random states in order. It also checks the low 32 bits of the integer seeds for duplicates. These are reconstructed from the keys, without generating scores. Divide each integer limit by the reported scale for the probability or contrast. The tests independently evaluate both neighboring grid points at every interior endpoint for every possible count at n = 128 and n = 192. They also sum the exact count probabilities by convolution for four pairs of heterogeneous Bernoulli rates.

## Reproduce the three-seed check

The [supplemental audits](PRIMARY_REPRODUCTION.md) must verify each control and the full training chain. The three optimized configurations must agree before pooling scores. The script fails if either seed or its report is missing.

```sh
python -m tools.fixed_draws --data "$DATA" --baseline "$BASELINE" --methods "$METHODS" \
  --training-report "$TRAIN_101" --supplement "$PANEL_102" "$TRAIN_102" \
  --supplement "$PANEL_103" "$TRAIN_103" --out "$FIXED_16"
```

The conditional limits apply only to the 16 matching IDs and the three listed controllers. The seed-101 rows also appear in the 32-input study. Each analysis keeps its own denominator.
