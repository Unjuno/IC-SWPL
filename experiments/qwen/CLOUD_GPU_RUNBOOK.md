# Alternate cloud GPU runbook

Status: preparation guide only. No cloud instance has been created, no provider credentials have been used, and no GPU workload has run through this path. A separate researcher approval is required before creating a billable instance or requesting GPU execution.

## Why this path exists

Colab's [official FAQ](https://research.google.com/colaboratory/faq.html) states that GPU availability and usage limits vary dynamically, including for paid plans; a remaining compute-unit balance does not reserve a GPU. Google points users who need dedicated hardware to a GCP Marketplace VM or Colab Enterprise. This alternative keeps the research code and approval gates, while replacing the Colab-hosted runtime and Drive persistence layer with a dedicated Linux GPU VM and provider-backed persistent storage.

This is not yet an operationally validated end-to-end path. The existing Colab notebooks assume `/content`, Drive mounts, and Colab CLI session management. Do not run those notebooks unchanged on another provider. Use the repository CLI and `src.checkpoint_watch` directly from a clean checkout instead.

## Candidate provisioning

For the first run, prefer a single NVIDIA A100 with at least 40 GB VRAM, Linux x86_64, and a persistent volume. It has materially more memory headroom than the local RTX 4060 8 GB and is a practical single-GPU target for the current one-matrix Qwen3-4B experiment. This is a candidate, not a proven fit; F1 preflight and the approved profile must still establish actual compatibility and memory use.

As a current public price reference (checked 2026-12-09), [RunPod's pricing page](https://www.runpod.io/pricing) lists A100 PCIe at $2.09/GPU-hour on Secure Cloud, billed per second; six GPU-hours would be $12.54 before storage, tax, setup time, or other provider charges. [Lambda's GPU page](https://lambda.com/instances) lists single A100 PCIe 40 GB instances at $1.99/GPU-hour, billed by the minute, or $11.94 for six GPU-hours before applicable tax. Availability is separate from list price. Recheck the provider's live checkout quote, storage charge, region, and stop/delete semantics before approval. A six-hour estimate is not a budget authorization.

## Preparation before provisioning

1. Select one provider and region, a single A100 40 GB instance, and a persistent volume. Record the exact SKU, live compute/storage rates, billing granularity, and an external maximum-spend control. Confirm the volume survives instance stop/recreate. Do not create the instance yet.
2. Keep the intended Git commit, HF cache, data, run output, approval ledger, logs, and handoff archives on durable storage. Keep credentials outside Git and restrict access to the account owner.
3. Inspect `requirements-local-cuda.lock.runtime.txt`. It currently records Python 3.12 and Torch 2.6.0+cu124 resolved under WSL2. The dependency lock may be reusable if the target remains Python 3.12/Linux x86_64 and its driver and GPU architecture support the pinned CUDA build; this has not been verified on a cloud VM. If the lock must be re-resolved, do so before the GPU run, review and commit the resulting lock/runtime record, then use a fresh clean checkout. Never edit a runtime record merely to claim an environment that was not observed.
4. Before any billable instance request, fix a new provider-specific approval reference and ledger, the commit, model/data revisions, ordered jobs, GPU time and monetary ceilings, persistent storage, provider-side duration/spend controls, and the stop/audit plan. Include environment setup, downloads, and audits in the approved ceiling. The expired Colab allocation approval cannot be reused.

## Setup after explicit provisioning approval

1. Create only the approved Linux x86_64 GPU VM and persistent volume; disable auto-restart. Record actual GPU model/VRAM, driver, CUDA runtime, Python, CPU/RAM/disk, Git commit, and model/data revisions. If provider startup or environment differs from the approved plan, stop before model/data access and request a revised scope.
2. Install the committed lock with `bash experiments/qwen/setup_env.sh install local-cuda` from the checkout. This writes the observed Python/OS/Torch/CUDA runtime record; preserve and review it, commit it, and restart from that exact clean commit before any guarded GPU command. Then run `python -m src.preflight --backend local-cuda`. The tiny `--cuda-kernel-smoke` is an actual GPU operation and may run only within its separately budgeted approved phase.
3. Confirm the source contains `src.approval_budget`, `src.job_watch`, `src.checkpoint_watch`, CLI checkpoint audit, and `notebooks/_qwen_handoff.py`. Use `src.job_watch run` and `src.job_watch verify` for F1/profile commands; use `src.checkpoint_watch` for every generated training command. Their cooperative deadlines do not enforce a provider hard stop. The provider-side cap is the outer limit.
4. Run `python -m src.matrix` to print commands for review. After the approved profile evidence and committed optimization decision exist, `src.matrix_runner --execute -- ...` may run the selected training matrix; each command still carries its own ledger guard and training watcher. Do not use Colab-specific notebook cells or Drive code on this VM.

For F1/profile, use `python -m src.job_watch run --record-path <persistent-path>/f1.watch.json --log-path <persistent-path>/f1.log --deadline-seconds <approved-job-seconds> -- <venv-python> -u -m src.run smoke ...` and the corresponding `profile` command with its F1 artifact. Put the exact approved CLI arguments from the scope after the command; do not copy old approval timestamps or deadlines. Before the next stage, run `python -m src.job_watch verify --record-path <same-path>/f1.watch.json --log-path <same-path>/f1.log --deadline-seconds <same-approved-seconds>`. The verifier requires a complete exit-0 record and an unchanged SHA-256 of the saved log. Keep each attempt's record/log paths unique; retries require a new approved attempt and ledger state.

## Execution and stop conditions

After explicit approval only, use the existing approved stages in order. Run F1/profile through `python -m src.job_watch run` and verify each completed watch record against its exact log with `python -m src.job_watch verify`. Run every generated training command through `python -m src.checkpoint_watch`; preserve its log, published-checkpoint event log, run status, `checkpoint_audit.json`, and `checkpoint_watch.json` on the persistent volume. Do not stop or delete the VM until the trainer is terminal, the CLI and independent restore audits agree, the approval ledger passes audit, and artifacts have been checksum-verified from the persistent volume. If any condition fails, stop new jobs, leave the VM available only within the approved provider ceiling and investigate; do not report stop-safe.

After a successful stop audit, copy a checksum-verified handoff archive and manifest to local storage. Continue task evaluation locally as planned. The training GPU environment must not access official test data or perform confirmation evaluation.

## Evidence and limits

- Colab's documented dynamic availability supports having this fallback, but does not establish that a third-party instance will be available.
- Provider prices above are public list-price snapshots, not checkout quotes, guaranteed availability, or total cost.
- The existing local-CUDA lock/preflight and checkpoint watcher have repository-level offline coverage; no Qwen CUDA load, forward/backward, training update, checkpoint restoration, or persistent-volume durability has been validated on a cloud provider.
- A100 40 GB suitability is a capacity-based candidate. Actual memory, speed, cost, thermal/runtime behavior, and checkpoint write durability must be measured under a separately approved F1/profile run.
