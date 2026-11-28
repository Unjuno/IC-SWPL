# IC-SWPL continuous input-conditioned weight-distribution pilot

2026-11-29 JST. This document selects an execution scope from the saved plan `inputs/IC-SWPL_Experiment_Plan_v1_JA.md` before new neural-network fitting. That plan remains unchanged. This is a development pilot, not the 20-seed confirmatory phase.

## Fixed scientific definition

Frozen pretrained all-layer weights and biases. Single hidden tanh feedforward network, input dimension 2, hidden width16, P65. Stochastic effective weights are generated from an input-dependent bounded continuous distribution using all65 latent normal coordinates. The affine input-dependent strictly-lower matrices and input-dependent diagonal, amplitude and (for S) mean are trained. S0 has exactly zero conditional perturbation mean. S permits learned mean displacement. No inference labels, inference gradient updates, best-of selection, or predictive averaging in the primary score.

## Execution order

1. Analytic controls and independent implementation acceptance checks. No interpretation of fitted performance before these pass.
2. All four 2D tasks (quadratic, cubic, quartic, sine), development seeds100/101/102, common cap .10 and initial amplitude .20. Fit base B then S0/S/D:48 training trajectories including12 shared bases.
3. Before examining their test outputs, include ordinary continuation C and input-independent distribution U for both previously designated main tasks (quartic, sine), all3 development seeds:12 additional trajectories. These diagnose whether initial wins over frozen bases justify further effort. They are exploratory, not the20-seed main test.
4. Run all prespecified development sensitivities before selecting any claim: caps .02 and .50, S0/S/D for all4 tasks and3 seeds (72 extra fits); initial amplitude .80 at cap .10, S0/S for all4 tasks and3 seeds (24 extra fits). Thus the complete run is156 fits:12 bases,132 planned posttraining fits,12 additional U/C controls. These resolve bound/initialization uncertainty already exposed by the analytic controls. They remain developmental; never change the primary .10/.20 result after seeing another cap win.

## Training

Fresh train1024/validation1024 points for each task/seed. Train-only standardization. Targets from the saved plan, no noise. Base4000 updates and post4000, Adam0.003 to0.0003 cosine, moments .9/.999, epsilon1e-8, global gradient norm clip5, batch64. Training stochastic samples4 per input. Validation every100 updates including0,16 fixed draws/input; earliest strict minimum selects checkpoint. Selected checkpoints are evaluated independently. Continuation starts at the selected base weights with fresh Adam state; this optimizer reset is explicit. No weight decay or entropy/variance reward.

Generator hidden width16. S0/S output weights initially zero, hidden weights Gaussian with variance2/(fan_in+fan_out), biases per .20 range, unit diagonal, zero mean. D width156 and zero output initial state. Base initialization uses the same variance rule. Source code defines exact flattening and RNG allocation; those are archived with snapshots.

## RNG and evaluation

Root SeedSequence entropy20261129; stable task indices0..3 and stream codes, independent data, base-init, controller-init, minibatch, train-noise, validation-noise, test-noise streams. All methods for a task/seed reuse its base and data. Minibatch sequences are paired for posttraining. Inputs and explicit noise arrays determine replay, independent of batching.

Fresh IID8192 and OOD4096 (first raw coordinate absolute value uniform[1,1.5], balanced random sign, other coordinate uniform[-1,1]). These development probes do not become the confirmatory probes. Average losses per independent draw, not predictions. Test repeats8→16→32→64→128 only to reduce MC error; target standard error≤10% of max(.05*base_MSE,1e-4), ceiling128. Report achieved precision, full seed values, median/range. Three seeds are exploratory; do not apply the20-seed PASS interval to these data.

Record same-fit mean-weight, input-context shuffle (fixed permutation of IID inputs), and marginal-preserving independence diagnostics, separately from retrained controls. Report actual weight mean/noise RMS, relative cap, output variance, realized bound maximum, per-input losses and tail summaries. Do not equate output-variance collapse with weight-distribution collapse.

## Required validation

Independent forward reconstruction; numerical gradients with fixed explicit noise; frozen base bytes; bounds; antithetic mean symmetry; input/row/noise replay invariance; parameter count; no nonfinite values; no train/validation/test duplicates. Save initialization, selected/final weights, histories and optimizer states. Summarize metric verification residuals.

## Decision for a real model

This pilot alone cannot establish universal efficacy or stochasticity necessity. Moving to a Qwen0.6B training experiment requires: acceptance checks passed; reproducible unseen-input gains; evidence from deterministic and ordinary continuation controls; no unexplained numerical/optimization failure; and a scalable intervention architecture that does not allocate covariance over every language-model weight. If the developmental evidence is promising, finish a separately frozen independent-seed comparison before attributing high confidence. If it is not, report which hypothesis remains supported and which does not; do not declare the general idea impossible.

No Qwen training, paid GPU job, or model download is started by this protocol. Read-only feasibility checks are permitted in parallel. A later actual run must identify model revision, task/split, causal conditioning, intervention layer, budget and controls. This is a scope statement, not a request for extra permission for already authorized reversible pilot work.

## Reporting and resource account

CPU FP64 NumPy/SciPy, actual BLAS threads limited to1, up to4 workers; observed CPU model/clock and library versions logged. Time measurements include a clear boundary; do not infer compute efficiency from matched updates or parameter counts. All results, including adverse ones and executed sensitivity studies, are retained. Any implementation fix after fitting invalidates affected fits and requires rerunning them.
