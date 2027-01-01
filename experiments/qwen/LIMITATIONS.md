# Current limitations

## R59 normal development

- The locked panel has 32 examples and one training seed. The strict scoring rule gives frozen and correlated IC-SWPL zero correct responses. LoRA improves strict ARC scores through answer formatting on this panel. Task-level results under alternate scoring rules and per-request outputs are available in the [output diagnostics](results/normal_repeat_01/OUTPUT_DIAGNOSTIC.md).
- The expected-weight comparison uses one BF16 rounding of a pre-rounding mean. Sampling and rounding can yield a different mean. The recorded coordinate-level quadrature uses 128 selected coordinates on each of two inputs and leaves the magnitude of the task-level effect unresolved. Attribution to stochasticity requires a control that accounts for this rounding difference.
- Terminal checkpoint copies for all five trained arms passed independent CPU restoration. The original runtime disappeared before the independent Notebook shutdown audit and original ledger could be recovered. The copies establish the saved training endpoint. Exact resumption and complete runtime handoff remain unverified. See the [training record](results/normal_repeat_01/TRAINING.md).
- Extrapolating the tested emulated-BF16 T4 and local CPU to new hardware or prompts requires new measurements. The [confirmation cost analysis](results/normal_repeat_01/CONFIRMATION_COST.md) includes scenarios and synthetic calibration. Between-seed uncertainty is unidentified by the single-seed development trial.


## R15 development (2026-12-26)

- [R15 lost its runtime](results/normal_t4_emulated_r15/seed_101/interruption/README.md) during a gap in host monitoring. Only the first two arms have verified terminal copies. Step 51 of the static control appears in the log, while its last externally restored checkpoint is step 50. No whole-seed comparison can be made. The new host collector needs a running host, network access and valid CLI credentials.

- The original frozen model returned no bare answers on the 32-input panel. An intervention can change the probability of complying with an instruction, the probability of solving the task, or both. Report format acceptance and each predeclared score separately. The [extra-instruction results](results/normal_t4_emulated_r15/FORMAT_PROBE.md) reuse these inputs after observing that floor. They provide no independent evidence for IC-SWPL.
- In the [additional 169-input comparison](results/normal_t4_emulated_r15/remaining_format/README.md), a shorter answer requirement could also change the solution strategy. A gain in strict correctness coincided with a loss in GSM8K correctness under the Markdown sensitivity rule. The initial 32 questions motivated this diagnostic and remain separate. Both batches come from development data.

- Four-draw scores on one question share the input and controller. Repeated deterministic responses in paired tables are bookkeeping, with no extra sample size. The [planned supplemental panel](plans/PRIMARY_SEEDS.md) would reuse 16 of the same questions. Its results cannot be added to the 32-question panel as if they were disjoint.
- The emulated BF16 T4 timings include costly recomputation. Local CPU generation has its own throughput and memory characteristics. The [two successful measurements of the chosen profile](results/normal_t4_emulated_r15/README.md) do not bound cost on longer or different inputs. Colab account changes can include billing lag or other assignments.

- In the [synthetic sensitivity analysis](plans/R15_RESOURCE_LIMITS.md#why-the-largest-error-count-occurred), the small-seed intervals could badly understate uncertainty across training seeds. A partially or entirely collapsed interval does not establish equivalence. Population-level confirmation requires additional calibration. The signed replay was performed after the largest null error count was observed.

## Stage18 R7 Qwen3-4B minimum result

- The dedicated T4 run fetched the actual pinned Qwen3-4B weight shards, passed F1, completed the profiled 10-update minimum controller training, and passed checkpoint export/restore audits. The four-arm evaluation was performed locally on CPU. These checks do not establish that the method improves task performance.
- Evaluation is one seed (101), 32 development examples per task, with GSM8K at 0/32 for every arm. All four arm accuracies tie. The observed zero differences and degenerate bootstrap intervals do not show equivalence or prove no effect. H-F1–H-F3 are `UNCERTAIN`; H-F4 has not been tested.
- T4 used emulated BF16. CPU evaluation latency must not be extrapolated to GPU or Colab costs. Profile timing and memory apply only to the pinned Qwen3-4B layer-14 down projection and recorded T4 environment.
- The expected-weight condition rounds a pre-cast expectation; this need not equal the expectation of rounded stochastic weights, so H-F3's stochasticity attribution is finite-precision confounded.
- No 100-update development sweep, multi-seed analysis, or independently preregistered confirmation has run. The official test split was not accessed.
- Large model, controller, and complete training artifacts remain outside Git; the committed record contains raw local development responses, summaries and lightweight provenance only.

- The completed Qwen3-4B run trained the distribution controller for only 10 optimizer updates. It validates the instrumented training/checkpoint path, not a converged or competitive method.
- Current scored results use one seed and 64 development requests. They cannot establish generalization, a null effect, equivalence, or statistical power for confirmation.
- All arms scored 0 on GSM8K in this small sample. The tied aggregate score must not be described as evidence of utility.
- The stochastic correlated and correlation-removed arms used two independent generations per prompt. The matching draw-level accuracy does not establish that dependence structure is irrelevant.
- The expected-weight intervention is sensitive to finite precision: rounding a pre-cast mean to BF16 need not equal the expected rounded sampled weight. H-F3 stochasticity attribution is therefore uncertain under this comparison.
- Local evaluation used CPU BF16. Its measured latency is useful for local planning only; it does not estimate GPU throughput, Colab cost, or large-scale runtime.
- The profile and L4 measurements apply to one Qwen3-4B layer-14 down-projection on the recorded Colab environment. Other model sizes, layers, hardware, or optimized kernels may have different memory and speed behavior.
- The development evaluation used GSM8K and ARC-Challenge dev splits only. No official test data was accessed; no confirmation result exists.
- Complete raw outputs, checkpoint, package/runtime manifests, and budget ledger are stored outside Git in the researcher-controlled `D:\IC-SWPL-runtime` directory. The repository contains lightweight summaries and provenance, not a self-contained copy of multi-gigabyte artifacts.

- The Stage16 F1 and 16-candidate normal profile completed, but the Colab session disappeared before the approval ledger, complete watcher log, complete F1 run bundle, environment/data bundle, and packaged artifact could be recovered. The downloaded profile artifact validates locally and its watcher JSON records exit 0, but the final ledger audit and independent shutdown audit are not available. Do not claim a fully audited handoff or exact resume.
- The Stage16 profile measured two one-update repetitions per candidate on a small fixed train subset. The selected 100-update duration is extrapolated from these updates; normal training and its task evaluation have not yet run.
