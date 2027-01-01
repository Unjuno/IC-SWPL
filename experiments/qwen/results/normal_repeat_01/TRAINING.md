# Qwen3-4B development training, seed 101

Five training arms completed 100 optimizer updates each on the dedicated Colab Tesla T4 with emulated BF16. All terminal copies were transferred and independently restored on the local CPU. The run used commit `20d841e5783aa0379e76c20321870ca3bc025726` and the profiled configuration in `configs/f3.optimized.repeat.json`. The verified metrics have matching target-token and skip counters at every update across all arms.

| Arm | Process seconds | Peak reserved VRAM (GiB) |
| --- | ---: | ---: |
| Correlated perturbations | 8343.7 | 10.398 |
| Independent perturbations | 8035.8 | 10.398 |
| Input-independent perturbations | 8336.1 | 10.395 |
| Deterministic correction | 6303.4 | 10.398 |
| LoRA | 1341.3 | 9.893 |

The host log records exit code 0 and `AUDIT_HANDOFF_OK` for the Notebook shutdown audit and inference exports. The dedicated runtime was unavailable on recheck. The shutdown audit JSON, approval ledger and final export manifests are unavailable locally. The terminal checkpoint copies contain matching CLI and watcher audits. Their local restore receipts bind the training metrics and inference artifacts. The local CPU development evaluation uses those copies and the fixed panel. This record establishes training completion and resource measurements. Accuracy comparisons and independent confirmation remain pending.
