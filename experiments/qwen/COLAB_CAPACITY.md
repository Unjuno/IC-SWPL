# Colab GPU capacity and execution path

Checked against Google documentation on 2026-12-09. This note distinguishes
authentication, runtime allocation, and GPU capacity; success at one stage does
not establish success at the next.

## What the current evidence means

- The official `googlecolab/google-colab-cli` supports Linux and macOS, can
  request GPU runtimes, and supports ADC authentication. The documented ADC
  login scopes include `openid`, `cloud-platform`, `userinfo.email`, and
  `colaboratory`, matching the login command used in the handoff. A successful
  `gcloud auth application-default login` means credentials were saved; it
  does not show that a runtime was allocated or that a GPU was attached.
- A remaining Colab compute-unit balance is not a reservation. Google's FAQ
  says GPU types, access, usage limits, and runtime duration vary dynamically;
  even paid plans do not guarantee a particular GPU. Google does not publish
  the dynamic usage limits.
- Colab's runtime-create API can reject requests with `FAILED_PRECONDITION`
  and a more specific reason in the returned `google.rpc.ErrorInfo` details.
  The API also has per-project and per-user request-rate quotas. Preserve the
  complete sanitized error response instead of inferring that a request failed
  because the GPU is unavailable or the account lacks CU.
- The runtime-type picker showing a GPU option only establishes that the option
  is presented in the UI. It is not allocation evidence.

## Recommended sequence for this repository

1. Use the official `google-colab-cli` from WSL/Linux. Confirm its version and
   perform a non-allocating authentication/usage check with the intended
   Google account. Do not use `colab sessions` against unrelated sessions or
   stop them; use a named, dedicated session for this project.
2. Before another GPU allocation attempt, capture the CLI version, UTC time,
   requested accelerator, account identity (redact addresses in Git), Colab
   subscription tier/CU balance, and full sanitized API error including
   `ErrorInfo` details. Avoid repeated rapid requests because the API itself
   has request-rate quotas.
3. Request only the smallest accelerator that can establish the F1 gate and
   minimum development workload. Start with a single named session; do not
   request T4, L4, G4, and A100 in a retry loop. Stop only this project's
   session after terminal status and both checkpoint audits pass.
   Before starting work, record the account's current CU balance and the live
   usage rate shown by `colab usage`. The no-session rate of `0.00/hr` is not a
   GPU price quote. For an approved CU spend ceiling `C` and reserved balance
   `R`, the initial runtime ceiling is `(C - R) / live_CU_per_hour`; recheck
   the displayed rate and remaining balance during the run. Do not substitute
   a rate quoted in third-party posts or infer a future rate from a past run.
4. If Colab's dynamic service continues to refuse allocation, compare a
   dedicated Colab Enterprise / GCP Marketplace runtime with a rented GPU VM.
   These are paid choices: calculate the complete VM, accelerator, disk, and
   storage estimate for a fixed region and wall-time budget before approval.
   Direct Compute Engine also requires the relevant regional and global GPU
   quotas, and quota does not itself guarantee zonal capacity.
5. Keep the experiment code and local evaluation path unchanged. For a
   non-Colab runtime, save checkpoints and logs to durable object storage and
   retrieve a verified handoff pack for evaluation on the researcher's local
   machine. Google's local-runtime and dedicated-runtime options do not support
   mounting Google Drive as the runtime filesystem, so do not make Drive FUSE
   a durability assumption.

## Evidence still needed

The previous dedicated G4 request is documented in `PROGRESS.md`: it returned
HTTP 503 and a query for that exact requested session returned `Session not
found`. The complete server error details were not preserved, so the precise
refusal cause remains **unknown**; it cannot be attributed to CU shortage or
GPU capacity from the status code alone. A read-only ADC usage query succeeded
as recorded below; it does not show that a runtime was created or guarantee
that a future request will succeed. The account email, subscription tier,
project quota view, and dedicated-runtime quote are not recorded.

### Read-only WSL check, 2026-12-09

The installed official CLI was `0.8.1`. `colab --auth=adc usage` succeeded and
reported a nonzero CU balance, `0.00/hr` usage, and `0` active assignments for
the ADC account queried at that time. The exact balance is intentionally not
stored in this public repository because it is transient account billing
information. No `colab sessions` request was made, so this did not enumerate or
inspect any user's runtime sessions. `colab new --help` confirmed the installed
CLI accepts T4, L4, G4, H100, and A100 requests; it did not request a GPU.

This proves the ADC credential can query Colab usage. It does not identify the
account email in the output, prove that every separate Google account/runtime
is idle, or prove that GPU allocation will succeed. No allocation request was
made during this read-only check.

No GPU allocation or paid runtime was started while writing this note.

## Official references

- [Google Colab FAQ: resource limits and GPU availability](https://research.google.com/colaboratory/faq.html)
- [Google Colab CLI source and usage](https://github.com/googlecolab/google-colab-cli)
- [Colab API: create a runtime and inspect refusal details](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes/create)
- [Google Cloud GPU quotas](https://docs.cloud.google.com/compute/resource-usage)
- [Google Colab local runtimes](https://research.google.com/colaboratory/local-runtimes.html)
- [Colab Enterprise pricing](https://cloud.google.com/colab/pricing)
