# Incomplete T4 run, seed 101

On 2026-12-26 UTC, the last copied [watcher log](events.jsonl) covers input-independent training through update 51. The separate [metrics log](train_metrics.jsonl) also ends at 51. Its SHA-256 is `00b62b36f045ba4da8b798389969af397122c78d9b3ccad24cf44a8d6f427d70`. Both were retrieved around 08:53 UTC. The [CPU restore report](restores.json) covers updates 0, 1, 25 and 50. The last recoverable generation contains 800 presentations and 2,127 target tokens. Its 49,822 changed entries exclude all 40,960 prompt matrix weights. The last line of the metrics log has no matching state in external storage.

At 22:37 UTC the Colab CLI reported zero active assignments, 0 CU/hour and 58.55 CU remaining. The exact session lookup pruned a stale local entry and returned no session. The prior usage observation at 08:40:52 UTC showed one assignment, 1.32 CU/hour and 62.62 CU. The timing and cause of runtime loss and the allocation's final charge are unknown. There was a gap in host monitoring. A checkpoint written inside a disposable runtime does not guarantee external persistence.

The host rechecked all 16 transferred generations across three arms against their watcher records. The two terminal controller files matched both their recorded file hashes and separate tensor digests. No final transfer for the static arm, deterministic arm, or LoRA was found. There is no verified whole-seed Notebook shutdown audit or complete five-arm export. R15 cannot enter the paired 640-request comparison. The observed prefix cannot be used as a final model. No source ledger has been repaired and no recovery has been performed.

From `experiments/qwen`, point COPIES at the external transfer directory and compare the resulting JSON to the restore report here.

```sh
python -m tools.report_checkpoints --events results/normal_t4_emulated_r15/seed_101/interruption/events.jsonl \
  --copies "$COPIES" --commit 4266a0b0c67091b934c396e0e082e80ecac269d1 --out "$NEW_JSON"
```
