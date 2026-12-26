# Reproducing the supplemental development study

Read the [locked plan](PRIMARY_SEEDS.md) and [machine-readable selection](primary-seeds-4b-20261226.json). This is the conditional, small-panel extension. It does not change the five-arm design for seed 101. The commands below only cover development inputs. They never establish eligibility for confirmation.

## Release boundary

- The original R15 controller and its CPU panel use commit `4266a0b0c67091b934c396e0e082e80ecac269d1`. Keep that checkout for evaluation. Record a separate full commit for supplemental training and evaluate each controller on the exact checkout that produced it.
- The supplemental budget and command checks change the training fingerprint. Re-run the F1 gate and profile on the dedicated T4 with explicit BF16 emulation. The shared method digest `41ad196df96f4c86d6aef337a9457e589eea692f5d2ad53edc218fe8a13c92a2` covers the unchanged Python sources under `src` except `approval_budget.py` and `matrix.py`, plus the base config, setup script and dependency inputs. It supplements the full release hashes. Never reuse the R15 profile for this release.
- In [Notebook 06](../../../notebooks/06_normal_development.ipynb) select the profile stage first. Use a distinct authorized reference and time origin. Preserve all measured variants, failures, device details, model hashes, smoke artifacts and the budget audit under `results/normal_t4_emulated_primary/`. Review the selection rule with the default optimizer, SDPA and recomputation. Commit the evidence and the selected `configs/f3.optimized.t4-primary.json` and `configs/optimization_decision.t4-primary.json` before opening the training stage. These files depend on a successful real profile.
- Run seed 102, then 103, only when prior restoration, available time and CU have been checked. Use the same training release for the pair. Each seed uses its own ledger. Do not mutate an earlier scope. Retain failed or partial results outside the source tree.

## Colab and transfer

1. Start from the external seed-101 report verified using `tools.report_training` on the actual full export. Store the report on the dedicated runtime under `artifacts/runs/replication_proofs/seed_101.json`. For 103 use the corresponding verified 102 report. Use the canonical digest returned by `src.data.digest(read_json(path))`. It differs from a hash of the pretty-printed file.
2. Set `STAGE='primary'`, the seed, approved reference, fresh start, `PROFILE_REFERENCE`, `PREVIOUS_REPORT_SHA` and the explicit T4 precision choice in a temporary copy. Run the common snapshot verification and training preview. Compare the single command to the plan, including the watcher, 9,900-second job deadline and external milestone path.
3. Enter the command digest in `REVIEWED_PRIMARY_SHA`. Enable only `RUN_PRIMARY_TRAINING`. The final three cells run one job, independently restore the terminal state and package the checkpoint. Preserve the watcher log and download intermediate and terminal copies during execution. Keep the CLI, watcher and notebook audits. A host-only restoration cannot check the live CUDA RNG.
4. Export the complete runtime run tree with [Notebook 07](../../../notebooks/07_artifact_export.ipynb). Compare the remote archive checksum and all manifest entries after transfer. Retain the original tagged archives. From `experiments/qwen`, the following commands use paths to verified inputs and fresh outputs. Use the preceding report only for a supplemental seed.

```sh
python -m tools.report_training --archive "$ARCHIVE" --manifest "$MANIFEST" \
  --archive-sha256 "$REMOTE_SHA" --extracted "$EXTRACTED" --copies "$COPIES" \
  --seed "$SEED" --key "$KEY" --commit "$TRAIN_COMMIT" \
  --previous-report "$PREVIOUS_REPORT" --out "$REPORT"
```

The report reconciles the host files, saved ledger, output paths, checkpoints, training logs and handoff archive. Keep it with the export. A failed audit requires investigation before planned shutdown. A successful supplemental receipt never completes a five-arm ledger.

## Offline scoring and analysis

Follow the [CPU environment instructions](../LOCAL_EVAL_RUNBOOK.md). Use the original development directory and the verified seed directory inside the export. Use a low-priority process, no visible GPU and four intra-op threads. Check the preview against the registered digest before execution.

```sh
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
CFG=configs/f3.optimized.t4-primary.json
SHA=a61929385adafc293cfcd6c4c20632eadcbea689e7fb23a4d92e1ba1d5da363d
python -m tools.normal_panel --primary --training "$TRAINING" --seed "$SEED" \
  --data "$DEV" --config "$CFG"
python -m tools.normal_panel --primary --training "$TRAINING" --seed "$SEED" \
  --data "$DEV" --config "$CFG" --plan-sha256 "$SHA" --out "$PANEL" \
  --approval-reference "$LOCAL_REF" --execute
python -m tools.report_primary --data "$DEV" --baseline "$BASELINE101" \
  --methods "$METHODS101" --training-report "$REPORT101" \
  --supplement "$PANEL102" "$REPORT102" --supplement "$PANEL103" "$REPORT103" \
  --out "$FRESH_ANALYSIS"
```

Omit uncompleted trailing seeds from the analysis command and disclose missing work. The original full panel is checked before subsetting. The 160 reused requests are 16 frozen, 64 correlated, 64 independent-coordinate and 16 mean-path responses. Each further seed contributes 144 individual requests. The analysis preserves release differences, verifies a single controller per seed, keeps configuration changes apart and compares paired effects to direct counts. It reports no usable interval for a degenerate difference. Keep the frozen format diagnostic and full 32-item analysis separate.
