# IC-SWPL Phase 3 — absolute perturbation bounds, number of shared directions, and optimization budget

Written before Phase 3 fitting on 2026-11-28 (JST). Exploratory follow-up to Phase 2; not an independent confirmatory study. Prior task/architecture knowledge informed this design. The new probe data are not used for training, checkpoint selection, or adapting this matrix.

## Research question

Can input-dependent distributions over bounded weight perturbations improve a frozen small network? Separate the permitted absolute weight change, the number of shared perturbation directions, and extra optimization. Stochastic inference means ONE draw of the effective hidden weight matrix per input, not ensemble averaging, test-time training, or selecting a sample using a label.

## Frozen inputs and common conditions

- Reuse all 40 selected Phase 2 base models: tasks smooth2/switch2; widths 8,32,128,512; paired seeds 0..4. The source ZIP SHA256 is recorded in phase2_inputs/provenance.json.
- Bias-augmented input has 3 coordinates. Base model is a single hidden tanh layer with scalar linear readout. Only its hidden weight matrix (including hidden biases) is perturbed. Base hidden weights, output weights, and output bias are frozen in all arms except ordinary continuation.
- Same 256 training and 512 validation examples and training-only standardization as Phase 2. A NEW independent 8192-point IID probe and NEW 4096-point OOD probe use SeedSequence([20261128,3,seed,task_index,split_index]), split indices 0/1. No probe selection.
- K is the number of shared binary latent signs / weight-perturbation basis matrices. It is NOT the matrix rank or a LoRA rank. The compatibility CSV column remains `rank`.
- Latent signs are independent conditional on input, each with linear logistic probability. The coefficient matrices are otherwise unrestricted matrices. Every weight coordinate obeys the sum-of-absolute-coefficients cap.
- Primary score: exact expected single-draw standardized MSE, enumerating 2^K states. Also report trained deterministic mean-weight controller, MAP sign choices of the same stochastic fit, input-independent probabilities, shuffled input probabilities, hidden-unit coordination broken, expected success within 0.5 standardized target units, and OOD. Ensemble mean is diagnostic only.
- FP64 NumPy/SciPy, CPU, one BLAS thread per worker, four training workers, mini-batch 64. Record hardware, Python/NumPy/BLAS, clock observation, and unfixed clock status in environment.json. No inference speed claim.

## Fixed finite matrix

1. Absolute cap rho=0.02,0.05,0.10; K=2; cond and det; all 2 tasks x 4 widths x 5 seeds: 240 new trajectories.
2. Input-independent probabilities at rho=0.05,K=2; all widths: 40 new trajectories.
3. K=1,4 at rho=0.05, widths32/512; cond and det: 80 new trajectories.
4. Fixed ordinary residual networks whose added parameter counts approximately match K=1/4 controllers, widths32/512: 40 new trajectories.
5. Ordinary continuation and K=2 matched residual are refitted for width512, both tasks/all seeds, to recover an exact 600-step prefix plus optimizer state: 20 new trajectories. Compare the 600-step selected states against archived Phase 2 states before interpreting results.

Total: 420 new training trajectories. All have a 600-update primary checkpoint. All 110 width512 trajectories at absolute rho=.05 across K=1/2/4 cond/det, K2 uncond, matched residual K1/2/4, and continuation continue to 2400 updates. Thus 530 new selected checkpoint records. Reevaluate 220 distinct archived reference models on the new probes: all bases, continuation/residual K2 except width512 duplicates, and relative-cap10% K2 cond/det/uncond. Total final records: 750. Do not count an extended checkpoint as an independent training seed or trajectory.

## Optimization

Adam beta=(.9,.999), epsilon=1e-8, global gradient norm clip5, mini-batch64 without replacement within each batch. The first600 updates use the previous cosine learning-rate cycle .01 to .001. Extended runs repeat this cycle every600 updates, preserve Adam moments, step counter and mini-batch RNG, and run to2400. This tests a longer cyclic schedule, not a claim of convergence.

Validation at update0 and every100. For budget600/2400 separately retain the lowest validation MSE seen up to that budget, including all earlier checkpoints. Probe scores are computed only from selected states. The last state, Adam moments, RNG state and learning curves are retained for future reproducible continuation.

Perturbations parameterized as A=rho*U. Initialize U~Normal(0,.1/K), then radial coordinate-wise L1 feasibility scaling; C=0. Same RNG and initial normalized U for cond/det/uncond at the same K. Project U by dividing by max(1,sum_K|U|) after each step; this is radial scaling, not Euclidean projection. Controller coefficients clipped to[-12,12]. Base/continuation retain prior 1e-4 mean L2 penalty, while validation uses data MSE. Residual starts with random hidden weights and zero readout. No entropy floor or variance regularizer.

Important confounds: changing rho changes both the admissible set and the effective Adam step scale in A; changing K changes parameter count, initial stochastic SD, and exact-training compute. We report these limits and do NOT interpret any win as isolated stochasticity, pure capacity, or compute efficiency. Total stored parameters are explicit; residual is unconstrained in output and is a distinct baseline family.

## H / T / D / C / U

- H1: at width512, absolute rho=.05 improves expected single-draw probe MSE over relative cap10% K2, assessed separately for each task after600 updates. Smaller widths and other rho values map the response, not independent confirmations.
- H2: at fixed absolute rho=.05, K4 improves over K2/K1 on widths32/512. Compare corresponding deterministic and matched residual controls before attributing gain to stochastic routing.
- H3: actual sampling improves MSE over the separately trained same-K deterministic controller and/or same-fit MAP. This is a distinct hypothesis from improvement over the frozen base.
- H4: the preregistered2400-update width512 conditions improve over their own600-update selected checkpoint; record whether last update remains best and whether learned probability variation collapses.
- T: two fixed analytic tasks; five paired seeds per condition; minimum n=5 seeds. Run the entire specified matrix, with no significance-based early stopping or test-driven extension. Stop only for nonfinite calculations, numerical verification failure, or resource failure; disclose an incomplete set.
- D: exploratory PASS if at least4/5 paired seeds each reduce MSE by at least5% and median absolute reduction is at least1e-4. FAIL symmetrically requires at least4/5 paired seeds each increase MSE by at least5% and median absolute increase at least1e-4. Otherwise UNCERTAIN. Also show all paired values and median[min,max]. No corrected-significance or universal superiority claim.
- C: competing explanations include absolute bound changing with width, optimization step scaling, additional parameters/compute, deterministic conditional adaptation, validation selection, finite-data fit, low-rank-in-parameter-space restriction, and failure to extrapolate.
- U: five training/data seeds, finite probe integration, finite optimization and constrained hypothesis family dominate. Enumerating all signs eliminates Monte Carlo error over weight draws, not uncertainty over inputs/training. Report paired input-level SE of mean loss differences, seed dispersion, and seed-level SE separately; do not collapse dependent nested errors into an unjustified combined uncertainty. For optional descriptive coverage k=2 means two standard errors and is not an exact95% CI at n=5.

## Numerical acceptance gate

- Original analytic gradients agree with central differences below1e-7 for K1/2/4 cond/det/uncond and fixed MLP.
- Independent verifier constructs effective weight matrices (no import of training forward), checks validation/probe MSE, distribution normalization, expectation=ensemble-mean loss+prediction variance, coordinate bound, and frozen parameters. Tolerance1e-9 for scalar metrics,1e-12 for bound coordinates.
- Fresh holdouts have no exact duplicate raw points with training/validation. Data fingerprints are recorded.
- Refit600-step ordinary continuation and K2 residual agree with saved reference states to numerical tolerance; otherwise mark the mismatch and investigate before broad conclusions.

## Scope limits

No language-model experiment, no joint base-weight learning, no proof of inability from an unsuccessful controller, no new GitHub publication in this phase. Full coordinate-box oracle and best-of-state oracle use labels and are unattainable diagnostics, not actual inference algorithms. Their gap includes representational, control, statistical, and optimization restrictions.
