# Alternate cloud GPU runbook

Status: preparation guide only. No cloud instance has been created, no provider credentials have been used, and no GPU workload has run through this path. A separate researcher approval is required before creating a billable instance or requesting GPU execution.

## Why this path exists

Colab's official FAQ states that GPU availability and usage limits vary dynamically, including for paid plans; a remaining compute-unit balance does not reserve a GPU. Google points users who need dedicated hardware to a GCP Marketplace VM or Colab Enterprise. This alternative keeps the research code and approval gates, while replacing the Colab-hosted runtime and Drive persistence layer with a dedicated Linux GPU VM and provider-backed persistent storage.

This is not yet an operationally validated end-to-end path. The existing Colab notebooks assume `/content`, Drive mounts, and Colab CLI session management. Do not run those notebooks unchanged on another provider. Use the repository CLI and `src.checkpoint_watch` directly from a clean checkout instead.

## Candidate provisioning

For the first run, prefer a single NVIDIA A100 with at least 40 GB VRAM, Linux x86_64, and a persistent volume. It has materially more memory headroom than the local RTX 4060 8 GB and is a practical single-GPU target for the current one-matrix Qwen3-4B experiment. This is a candidate, not a proven fit; F1 preflight and the approved profile must still establish actual compatibility and memory use.

As a current public price reference (checked 2026-12-09), RunPod lists A100 PCIe at $2.09/GPU-hour on Secure Cloud, billed per second; six GPU-hours would be $12.54 before storage, tax, setup time, or other provider charges. Lambda lists single A100 PCIe 40 GB instances at $1.99/GPU-hour, billed by the minute, or $11.94 for six GPU-hours before applicable tax. Availability is separate from list price. Recheck the provider's live checkout quote, storage charge, region, and stop/delete semantics before approval. A six-hour estimate is not a budget authorization.

## Required setup before requesting approval

1. Select one provider and region, a single A100 40 GB instance, and a persistent volume. Record the exact SKU, live compute/storage rates, billing granularity, and an external maximum-spend control. Do not enable auto-restart or leave an instance allocated after the run.
2. Confirm the volume survives instance stop/recreate and mount it at a stable path. Put the Git checkout, HF cache, data, run output, approval ledger, logs, and handoff archives there. Keep credentials outside Git and restrict access to the account owner.
3. Provision a clean Linux x86_64 VM with a supported NVIDIA driver. Record GPU model/VRAM, driver, CUDA runtime, Python, CPU/RAM/disk, Git commit, and model/data revisions. Do not reuse files from an unverified runtime.
4. Inspect `requirements-local-cuda.lock.runtime.txt`. It currently records Python 3.12 and Torch 2.6.0+cu124 resolved under WSL2. The local-CUDA lock is hash-pinned but its runtime provenance is not from the candidate cloud VM. First verify the candidate's driver, supported GPU architecture, Python ABI, and CUDA compatibility against the lock. If any differ, resolve and review a new lock in that exact target environment, commit the lock and provenance, then start from a fresh clean checkout. Never edit the committed runtime record in place to claim a different environment.
5. On the candidate host, install with `bash experiments/qwen/setup_env.sh install local-cuda` only when the reviewed Python/lock/runtime provenance matches. Run `python -m src.preflight --backend local-cuda` as an inspection. The tiny CUDA-kernel preflight is an actual GPU operation and must wait for explicit GPU-execution approval; it is not a free connectivity check.
6. Confirm the source contains `src.approval_budget`, `src.checkpoint_watch`, CLI checkpoint audit, and `notebooks/_qwen_handoff.py`. The provider's billing cap is the outer limit; the program's cooperative deadline is not a provider hard stop. Configure a provider-side maximum duration/spend where supported and retain time for terminal CLI audit, independent watcher restore audit, notebook-equivalent output/ledger audit, artifact checksum verification, and explicit instance stop.
7. Use a new, provider-specific approval reference and ledger. The previous Colab allocation attempt and its expired approval are not reusable. Fix commit, model/data revisions, job sequence, command and total runtime ceilings, storage location, and stop/audit steps before creating the VM.

## Execution and stop conditions

After explicit approval only, use the existing approved stages in order. Run every generated training command through `python -m src.checkpoint_watch`; preserve its log, published-checkpoint event log, run status, `checkpoint_audit.json`, and `checkpoint_watch.json` on the persistent volume. Do not stop or delete the VM until the trainer is terminal, the CLI and independent restore audits agree, the approval ledger passes audit, and artifacts have been checksum-verified from the persistent volume. If any condition fails, leave the VM available only within the approved provider ceiling and investigate; do not report stop-safe.

After a successful stop audit, copy a checksum-verified handoff archive and manifest to local storage. Continue task evaluation locally as planned. The training GPU environment must not access official test data or perform confirmation evaluation.

## Evidence and limits

- Colab's documented dynamic availability supports having this fallback, but does not establish that a third-party instance will be available.
- Provider prices above are public list-price snapshots, not checkout quotes, guaranteed availability, or total cost.
- The existing local-CUDA lock/preflight and checkpoint watcher have repository-level offline coverage; no Qwen CUDA load, forward/backward, training update, checkpoint restoration, or persistent-volume durability has been validated on a cloud provider.
- A100 40 GB suitability is a capacity-based candidate. Actual memory, speed, cost, thermal/runtime behavior, and checkpoint write durability must be measured under a separately approved F1/profile run.
