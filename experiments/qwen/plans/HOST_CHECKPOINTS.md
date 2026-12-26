# Extra host copies during a long Colab job

[Colab's FAQ](https://research.google.com/colaboratory/faq.html) describes variable VM lifetimes and resource limits. The account balance and a job's own deadline do not predict when the VM will disappear. The CLI can read files while a watched training job runs. This optional check is useful between the normal 0, 1, 25, 50, 75 and terminal transfers. Use only the assigned research session. No second training process, keep-alive or change to the running kernel is needed.

## Acquire a single generation

1. Retain the original step-zero watcher ZIP, its manifest and the independently observed archive SHA-256. First check the complete watcher bundle with `tools.verify_training_copy`.
2. Download the active arm's `<arm>_<seed>.checkpoint-watch.jsonl` to a fresh local directory. Inspect the last `checkpoint_published` record. Stop this procedure on a failed event, a deadline, a terminal event or an ambiguous identity. Use the normal terminal transfer path for completed work.
3. While that generation remains available, download the **named** generation, its own `.sha256` sidecar and then `train_metrics.jsonl`. Use the approved session with `colab --auth=adc --config "$REGISTRY" download -s "$DEDICATED" "$REMOTE_FILE" "$NEW_LOCAL_FILE"`. Keep the original generation and sidecar basenames. Take all paths from the verified arm. Do not download credentials or use any other session.
4. If rotation removes the observed file, retain the failed attempt and inspect the next observed generation separately. Never mix a new payload with an old watcher entry. Do not create a pointer, replace existing runs, rewrite the log, or change an approval ledger.

From `experiments/qwen` on the CPU host, set `CUDA_VISIBLE_DEVICES` to an empty value and run the following command. The event stream, metrics and binary file arguments refer to the raw local downloads. Supply a fresh receipt path.

```sh
python -m tools.verify_recent --initial "$ZERO_ZIP" --initial-sha "$ZERO_SHA" \
  --commit "$TRAIN_COMMIT" --events "$EVENTS" --payload "$GENERATION" \
  --metrics "$METRICS" --out "$NEW_RECEIPT"
```

The checker matches the watcher to the step-zero archive, validates the generation name, size and SHA-256, reloads controller and optimizer tensors, replays the data position and host RNG states, and checks the exact metric prefix. It leaves any subsequent metric bytes intact. It checks only the presence and shape of CUDA RNG data. A host receipt cannot count as an official watcher transfer, terminal model, resumption authorization, CLI shutdown audit, independent Notebook restore, or full-seed export.

## R15 observations

The first [correlated training record](../results/normal_t4_emulated_r15/seed_101/swpl_corr/measurement.json) was rebuilt from all six transferred archives on both Windows (PyTorch 2.10.0+cpu) and Ubuntu under WSL (PyTorch 2.6.0+cpu). Both outputs matched byte-for-byte, including the event and metric logs. The compressed archives and manifests were copied to separate Windows and WSL paths and verified by hash and ZIP CRC. Those paths are on the same host and do not constitute geographic redundancy.

An offline test used the retained step-99 generation with its watcher prefix and the full 100-step log. It recovered exactly the first 11,453 bytes and cursor 48. This was a retrospective test. The [independent-training step-seven receipt](../results/normal_t4_emulated_r15/seed_101/independent_step007_host.json) reports a separate live CLI download of the named file, sidecar, events and metrics. It records 112 processed examples, 290 target tokens and an intermediate CPU restore. Neither operation wrote to Colab.
