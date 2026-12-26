# Qwen3-4B normal development, seed 101

**R15 interrupted.** [External evidence](interruption/README.md) confirms 100 updates each for correlated and independent training. For the input-independent control, 51 updates were observed and 50 are recoverable. The dedicated runtime was gone on recheck. Whole-seed verification and the paired trained comparison remain incomplete.

## Measured training on the dedicated T4

![Training loss, measured time and peak reserved memory by condition](../figures/training.svg)

Each linked record covers 100 optimizer updates, 1,600 micro-forwards and 4,272 target tokens. Length skips per condition were 0. All records below passed the individual CLI and watcher restore checks. The independent Notebook and full export are separate checks.

| Training arm | Trainable parameters | Process (min) | Update median (s) | Update p95 (s) | Peak allocated / reserved (GiB) | Update saves (s) |
|---|---:|---:|---:|---:|---:|---:|
| [IC-SWPL, correlated](swpl_corr/measurement.json) | 90,782 | 146.21 | 86.61 | 87.88 | 9.09 / 10.40 | 2.58 |
| [Independent training](swpl_ind/measurement.json) | 90,714 | 141.16 | 83.52 | 84.72 | 9.09 / 10.40 | 2.69 |

Process times include setup. Update timings include writing and syncing the checkpoint. The final column is part of the elapsed time. The loss columns below are averages over the first and last ten training minibatches. Different minibatches can have different difficulty.

| Training log | First ten | Last ten | Zero gradient steps | Steps above clip | Controller entries changed since initialization | Restored steps |
|---|---:|---:|---:|---:|---:|---|
| [IC-SWPL, correlated](swpl_corr/train_metrics.jsonl) | 10.1227 | 9.3932 | 0 | 0 | 90,782 | [0, 1, 25, 50, 75, 100](swpl_corr/events.jsonl) |
| [Independent training](swpl_ind/train_metrics.jsonl) | 10.1185 | 9.3835 | 0 | 0 | 90,714 | [0, 1, 25, 50, 75, 100](swpl_ind/events.jsonl) |

The changed-entry count concerns the learned controller or LoRA tensors. The effective projection has 24,903,680 weights in every case. The restore column covers external CPU checks. Each CUDA RNG byte string is retained for the on-device audit. Intermediate states and binary artifacts remain outside Git.

To regenerate the figure from the committed measurements, run `python -m tools.plot_training --out "$NEW_SVG"` from `experiments/qwen`. The renderer verifies log digests, counters, update slices and common training provenance. No task response enters the figure.

## Which parameters changed?

The [component audit](components.json) compares the original and terminal tensors for each condition above. Windows and Ubuntu use separate verified copies. Reproduce from `experiments/qwen` with `python -m tools.controller_components --copies "$COPIES" --out "$NEW_JSON"`. It reads the original ZIP files and manifests in the layout below. Both endpoints must match the corresponding published watcher receipts.

The independent and correlated training arms began with identical bytes for every shared parameter. Their 90,714 common entries include 40,960 prompt matrix entries and a 16-entry bias. The loading head adds four outputs, each with 16 weights and one bias. All 68 entries changed in the correlated run. Only the same-controller inference ablation isolates removal of the copula dependence while keeping the trained marginal maps fixed. Separate training can change both.

The input-independent control passes a zero prompt vector through the projection. With weight decay zero, the prompt matrix should stay fixed and its bias can still learn. For LoRA the two factors have no corresponding controller entries. A missing common-parameter comparison is recorded as `null`. The change counts compare stored endpoints only.

## Reconstructing the training inputs

The [offline replay](training_input_replay.json) used five tokenizer files from the pinned snapshot and all 1,536 training rows. Replacing each reference with an unrelated string left its prompt tokens unchanged. The training labels masked the whole prompt. The suffix contained the answer and one EOS token. The longest complete example occupied 206 of 512 tokens.

For seed 101, the replay gave 798 ARC and 802 GSM8K presentations. All 1,536 unique IDs occur once, with 64 presentations from the next shuffle. Every cumulative target-token and length-skip count agreed with every completed log above. The logs record counts, so this agreement cannot identify every row actually visited. The seed 102 and 103 schedules in the file are predictions from the sampler.

EOS accounts for 1,600 of 4,272 supervised tokens (37.45%). Each training micro-forward averages over the target tokens of a single example. Consequently EOS has 41.26% of the scalar loss coefficients before gradient propagation, obtained by averaging the reciprocal of target length including EOS. This coefficient does not measure the realized share of the loss or gradient. In particular the training loss alone cannot distinguish stopping, answer formatting and correctness.

Reproduce on an offline CPU checkout of [833dae2](https://github.com/Unjuno/IC-SWPL/commit/833dae22d8d2a9f0abe375906aed944d51b2d246) with the verified cache. From `experiments/qwen` run `python -m tools.replay_training_inputs --data "$DATA" --out "$NEW_JSON"` with CUDA hidden and `HF_HUB_OFFLINE=1`. The command requires no model inference.

## Launch and first update

The dedicated T4 ran [commit 4266a0b](https://github.com/Unjuno/IC-SWPL/tree/4266a0b0c67091b934c396e0e082e80ecac269d1) after the [profile review](../README.md). The Colab Python environment passed 400 offline checks with one pandas warning about optional bottleneck 1.4.2. The local and remote source tree digests matched. The five reviewed commands have canonical SHA-256 `2cc854207bcfda509a425ef9306b9716398bcbcb9cc061c55431986e8ae95ae0`.

The scope opened 2026-12-26 at 02:47 UTC with 70.43 account CU observed immediately beforehand. It reserves 9,900 seconds per job and 58,500 seconds in total, including setup and shutdown. The ceiling is 21.45 CU if the rate stays at 1.32 CU/hour. Report actual account observations separately.

The [first watcher events](first_update_events.jsonl) and [CPU restore report](first_update_restore.json) cover correlated IC-SWPL only. The initial controller matched the profile's initial parameters. After one accumulated update, 90,782 of 90,782 **controller parameters** changed, with RMS change 0.00009653. The frozen model digest matched the F1 record. The 24,903,680 entries of the controlled projection are a different quantity. These checks give no evidence about answer accuracy.

Step zero and step one were downloaded independently. Their CPU restores checked the controller, AdamW, data cursor, metrics prefix and host RNG states. The source CUDA RNG bytes are present. A CPU check cannot test CUDA restore or authorize shutdown.

With the original ZIP files and manifests outside Git in `COPIES/<tag>*/<tag>.zip` and `COPIES/<tag>*/<tag>.manifest.json`, repeat from `experiments/qwen` on a checkout containing the reporting tool.

```sh
python -m tools.report_checkpoints \
  --events results/normal_t4_emulated_r15/seed_101/first_update_events.jsonl \
  --copies "$COPIES" --commit 4266a0b0c67091b934c396e0e082e80ecac269d1 \
  --out "$NEW_REPORT"
```

Use the training commit for evaluation. The analysis tool can run on a later checkout. Never use these intermediate copies as completed inference artifacts.

[Extra host copies](../../../plans/HOST_CHECKPOINTS.md) can preserve a more recent generation between watcher transfers. The independent-training step-seven check is recorded separately from the six correlated watcher archives.

## Verifying the completed seed

Run this only after all five terminal jobs, the independent notebook restore audit, and handoff verification on Colab. Use the exported `runs` archive, its sidecar, the independently recorded remote ZIP digest, an unchanged extraction directory and the separate directory of watcher copies. The lightweight Git records alone do not contain the optimizer tensors.

```sh
python -m tools.report_training \
  --archive "$ARCHIVE" --manifest "$MANIFEST" --archive-sha256 "$REMOTE_SHA256" \
  --extracted "$EXTRACTED" --copies "$COPIES" --seed 101 --key 25a1ee148397 \
  --commit 4266a0b0c67091b934c396e0e082e80ecac269d1 --out "$NEW_REPORT"
```

This rechecks every exported file and handoff against its manifest, binds the archived ledger to the notebook audit and compares the restored controller and optimizer checkpoints against the observed generation hashes. It requires the cumulative target-token and skipped-example counters to agree at every step between arms. The training loss and gradient series are diagnostics. Only paired evaluations on held-out prompts address answer quality.

## Individual terminal records

For a finished arm, use its final watcher JSONL with the terminal transfer event, the external copies and the original commit. From `experiments/qwen` in the reporting checkout, run the following offline command.

```sh
python -m tools.record_training_arm --events "$EVENTS" --copies "$COPIES" \
  --commit 4266a0b0c67091b934c396e0e082e80ecac269d1 --out "$NEW_ARM_RECORD"
```

This verifies each transfer and the chain of training logs, re-extracts the terminal archive, and checks the CLI and watcher restore audits against the inference artifact. The record preserves the event stream and all individual training losses, unclipped gradient norms, token counts, skipped inputs and update times. Each time includes the checkpoint save for that update. Large binary states remain in the external archive.

A single-arm record cannot authorize a runtime stop or CPU method evaluation. Those require the independent Notebook audit of the whole approved sequence and a checked external export. The training loss averages micro-forwards within each update. Changes across steps also reflect different minibatches and cannot measure accuracy.
