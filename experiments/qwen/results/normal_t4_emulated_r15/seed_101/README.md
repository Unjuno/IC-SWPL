# Qwen3-4B normal development, seed 101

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
