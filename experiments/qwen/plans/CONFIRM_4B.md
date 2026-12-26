# Qwen3-4B confirmation candidate on Colab and a local CPU

**Status — unapproved.** This branch contains execution support for a possible future design. It has no approval, final plan, official items, GPU validation of this release or confirmation result. It cannot use the development approval. Do not change the release on an active development runtime.

## Decision before any official data

Complete development, review its adverse results and uncertainties, and decide whether a confirmatory study is justified. The original 0.6B template would issue 1,693,880 requests. Keep it unexecuted. A smaller seed count still requires prospective power and interval-coverage work. In particular, [the stress test](R15_RESOURCE_LIMITS.md) exposed severe undercoverage with large seed effects. A constant measured contrast does not establish equivalence.

This path holds the 4B frozen base, tokenizer, data revisions, layer-14 projection, 5% RMS cap, 100 updates and accumulation of 16 fixed. Use distinct confirmation seeds outside 101–103. The only training arm is `swpl_corr`. Include the four primary inference conditions in the [declared order](../src/planning.py). Each stochastic request uses one independently sampled weight matrix, held fixed during greedy generation. The independent inference and mean-weight controls use the exact same saved controller. Every draw is scored. Abstentions, length failures and malformed responses count as wrong.

The protocol endpoint accepts one exact ARC choice label or one normalized GSM8K number after stripping whitespace. A label with an explanation, an answer line after a derivation or Markdown formatting does not qualify. Analysis recalculates each score from the decoded text. The historical development parser remains available for old results. A test plan must lock the decision threshold, number of seeds, minimum for decisions, uncertainty procedure, sample counts and scientific limits. Use 95% for H-F1 and Bonferroni-adjusted 97.5% intervals for H-F2 and H-F3. A difference against the pre-cast mean under BF16 does not identify a pure effect of randomness.

## Prepare one auditable release

1. Use a fresh, separately authorized development F1 and profile on the proposed T4 release. The T4 precision is explicitly emulated BF16. The exact development profile seed is 101, outside the confirmation seeds. The training source fingerprint must match. This branch changes the fingerprint. The archived R15 profile still verifies on its original release. Reusing it to start this branch fails validation.
2. Review the 16 profile candidates and commit the chosen settings and decision. Keep the approved projection, model and data unchanged. Capture the profile, decision and environment digests. The driver, GPU, memory, dtype and software identities will be checked on the training runtime.
3. Build a timing report with `python -m src.timing_audit` from a completed correlated development training run and representative development evaluation runs. Each source requires at least 100 actual updates or 100 generated requests. A frozen 32-item run alone fails. All source runs must use one development release and one model identity. The training sources must agree on CUDA hardware. CPU timing records must agree on software, CPU capability, threads, MKL-DNN state and the parallel-runtime report. Reproduce those settings at evaluation. Keep detailed absolute host paths private.
4. Generate a new reviewed confirmation configuration. Preserve the model and optimizer fields from the reviewed development settings, use `stage=confirm`, include only the primary arms, and specify the independent seeds and number of draws. Set `max_job_seconds=9900`. Choose the number of shards for the measured CPU p95 and startup costs. Use the existing [confirmation budget checks](../src/guardrails.py) with a positive margin and its rationale. Keep the verified timing report at the same relative path on both hosts.
5. Commit the configuration, analysis and dependencies before running [Notebook 04](../../../notebooks/04_confirmation.ipynb) locally. Review the exact generated payload and digest with the researcher. Any change to the plan, approval scope, configuration, code or release requires review of a new digest. Store the timestamped approval outside Git. Notebook 04 cannot grant permission.

### Required budget fields for this path

Use canonical JSON digests from `src.data.digest`. The timing report is bound by its `report_sha256`, computed before adding that field. In `confirmation_budget`, set `evaluation_device` to `cpu` and `evaluation_environment_sha256` to the digest of `environments.evaluation` in that report. Include the following fields under `confirmation_budget.colab`.

| Field | Meaning |
|---|---|
| `device`, `precision` | `Tesla T4`, `bfloat16_emulated` |
| `development_profile_seed` | 101 |
| `profile_sha256`, `decision_sha256` | Exact reviewed development profile and decision digests |
| `training_environment_sha256` | Digest of `environments.training` in the timing report |
| `scope_seconds_per_seed` | Total approved seconds for this seed, including setup, 9,900 job seconds and at least 900 audit seconds |
| `max_gpu_seconds` | Number of planned seeds times the entire per-seed window |
| `max_cu_per_hour`, `max_cu` | Positive approved ceilings covering all GPU windows |

Serial hours count the full GPU windows and CPU evaluation. Only GPU time enters the optional Colab hourly charge calculation. Distinguish account-wide CU observations from estimated study cost. These are cooperative limits. The operator must track rate changes, remaining CU, elapsed time, copies and runtime availability. A user-side clock cannot guarantee provider enforcement. Never purchase additional CU under an existing-balance authorization.

## Train and verify a single approved seed

Open [Notebook 08](../../../notebooks/08_confirmation_training.ipynb) in the dedicated checkout. Its default mode executes no job. The remote Python is `experiments/qwen/.venv-cuda/bin/python`. The notebook uses the offline cache and delegates to [the stage runner](../tools/confirmation_stage.py). Commands use the `experiments/qwen` working directory. Keep the frozen train and development inputs on Colab. Only the local machine needs the official data after approval.

Set `IC_SWPL_CONFIRM_REQUEST` to an absolute private JSON filename. Each request needs the following values.

| Keys | Source |
|---|---|
| `config`, `plan`, `plan_sha256`, `approval` | Reviewed config, immutable plan file, full digest and separate researcher attestation |
| `profile`, `decision` | Files for the approved selection, with `environment.json` beside the profile |
| `seed`, `scope_started_unix_seconds` | One planned integer seed and the original UTC start of its approved window |
| `data`, `out` | Verified train/dev directory and a dedicated output root below `artifacts/runs` |
| `observation` | Object containing `remaining_cu`, `cu_per_hour`, `observed_unix_seconds` from the current Colab CLI readout |

1. Set `IC_SWPL_CONFIRM_ACTION=review`. Review the generated command and its digest. Its training executable must be wrapped by `src.checkpoint_watch`. No reservation is made in this step.
2. Recheck the current CLI rate and account balance. Record the observation for this window. Supply the reviewed digest through `IC_SWPL_CONFIRM_COMMAND_SHA`. Set the action to `train` and run once. A persistent single-job ledger binds the seed and plan. Do not reset the clock or repeat a run in a new directory. The watcher publishes checkpoints, including the training state, throughout the job.
3. Keep external copies of every watcher milestone, including the terminal transfer. Verify them with `tools.report_checkpoints`. The notebook performs a fresh restore, checks the ledger against the CLI and watcher, and creates a handoff. The `audit` action can complete a pending verification after training exits. Keep the runtime available if any check fails. A successful audit alone cannot authorize shutdown.
4. Use [Notebook 07](../../../notebooks/07_artifact_export.ipynb) with a new export tag. Verify the archive and manifest against the remote SHA-256 and recheck the handoff externally. Preserve the full training directory, including `notebook_shutdown_audit.json`. The compact controller file alone lacks the required evidence. Respect the recovery rules in [AGENTS.md](../../../AGENTS.md).

## Local analysis boundary

After development closes, the exact approval is recorded, and the required seeds have been verified, reproduce the clean approved checkout, timing evidence and local CPU settings. Keep the verified train/dev files intact. Only then can the approved test split be prepared locally. For the test matrix select `--phase eval --device cpu` with the same plan, sidecar and digest and the restored output root containing `train/swpl_corr_<seed>`. Verify the matrix, its full cost and every transfer before any generation. Keep each result shard and the individual text logs. Run the analysis only on this exact release. Preserve missing results, adverse comparisons and numerical attribution limits. H-F4 is outside this study.

## Validation status

The notebook executed top to bottom in disabled mode on a local CPU. Its rendered preview showed the expected inactive messages. Synthetic fixtures exercise command parsing and approval checks up to the training boundary, with no model or official items. Neither the new training nor the confirmation path has run on a GPU. No confirmation effect has been measured.
