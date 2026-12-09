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
- Google's public Colab runtime-create API documents structured
  `FAILED_PRECONDITION` details and per-project/per-user request-rate quotas.
  However, source inspection of installed CLI 0.8.1 shows `colab new` calls its
  legacy assignment-tunnel endpoint; its `--public-api` switch does not change
  that `assign()` path. The public API's `ErrorInfo` therefore cannot be
  assumed to explain the earlier CLI request.
- In CLI 0.8.1, HTTP 412 is collapsed to a generic active-session/usage/capacity
  hint, HTTP 400 to an entitlement/quota hint, and HTTP 502/503/504 to generic
  terms-of-service-or-temporary-capacity guidance. The source keeps the
  response body in its private CLI log, but the repository does not contain
  the prior response body. The prior HTTP 503's precise cause remains unknown.
- The runtime-type picker showing a GPU option only establishes that the option
  is presented in the UI. It is not allocation evidence.

## Recommended sequence for this repository

1. Use the official `google-colab-cli` from WSL/Linux. Confirm its version and
   perform a non-allocating authentication/usage check with the intended
   Google account. Do not use `colab sessions` against unrelated sessions or
   stop them; use a named, dedicated session for this project.
2. Before another GPU allocation attempt, capture the CLI version, UTC time,
   requested accelerator, account identity (redact addresses in Git), Colab
   subscription tier/CU balance, exact CLI classification, and sanitized
   response body. For a deliberate single CLI allocation attempt, set
   `COLAB_CLI_ASSIGN_RETRIES=0`; CLI 0.8.1 otherwise defaults to three retries
   for 502/503/504 and read timeouts, with exponential backoff. Do not add
   automatic accelerator fallbacks. If calling Google's public REST API
   directly in a separately reviewed implementation, preserve its
   `ErrorInfo` details and request quota metadata.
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
found`. The installed CLI source maps that response to terms-acceptance or
temporary-capacity guidance, but the complete response body and effective retry
environment were not preserved. The precise refusal cause and actual number of
POST attempts therefore remain **unknown**; it cannot be attributed to CU
shortage or GPU capacity from status alone. A read-only ADC usage query
succeeded as recorded below; it does not show that a runtime was created or
guarantee that a future request will succeed. The account email, subscription
tier, project quota view, and dedicated-runtime quote are not recorded.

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

### Public report of a similar CLI assignment failure, 2026-12-09

The official `googlecolab/google-colab-cli` repository has an open issue
[#282](https://github.com/googlecolab/google-colab-cli/issues/282) describing
repeated HTTP 503 responses from `POST /tun/m/assign` for L4, A100, and G4
requests, while the reporter could allocate an L4 through the Colab browser
UI. Other commenters reported remaining CUs, valid OAuth/Colab scopes, no
active sessions, and the same symptom from Japan. This is consistent with a
CLI assignment-path or backend problem and shows that a nonzero CU balance
does not rule it out. It does not establish the cause of this project's earlier
503: issue reports are user evidence, not a Google incident diagnosis, and the
reported CLI versions (0.7.4/0.8.0) differ from this machine's 0.8.1. The issue
was still open when checked; no official fix or supported browser-runtime to
CLI attach procedure was confirmed.

For this project, the lowest-friction diagnostic is one explicitly approved,
single CLI allocation attempt with retries disabled and the selected account
verified first. If that returns 503 again, stop requesting other GPU types in
sequence. Preserve the sanitized response, timestamp, CLI version and exact
session name. At that point there are two choices requiring researcher
direction: wait for the CLI allocation path to recover, or use a separately
named Colab browser runtime and run the prepared notebook there. The latter is
a change from the CLI-only operating preference and has not been started.
There is no confirmed supported handoff that lets this CLI manage an already
browser-created runtime; do not assume the two paths can share one runtime.

If a predictable runtime is more important than keeping the run on Colab,
Google identifies Colab Enterprise and GCP Marketplace as guaranteed-resource
options, subject to their separate billing and setup. A rented GPU VM is another
option: the provider's current rate card is only an estimate until region,
machine, storage and shutdown behavior are selected. For example, RunPod's
rate card lists L4 and 48 GB RTX 6000 Ada offerings, but their displayed rates
vary by cloud tier and do not include every storage/network cost. These paid
paths need a new explicit budget approval. None is authorized or provisioned
by this note.

## Official references

- [Google Colab FAQ: resource limits and GPU availability](https://research.google.com/colaboratory/faq.html)
- [Google Colab CLI source and usage](https://github.com/googlecolab/google-colab-cli)
- [Colab API: create a runtime and inspect refusal details](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes/create)
- [Google Cloud GPU quotas](https://docs.cloud.google.com/compute/resource-usage)
- [Google Colab local runtimes](https://research.google.com/colaboratory/local-runtimes.html)
- [Colab Enterprise pricing](https://cloud.google.com/colab/pricing)
- [Colab CLI issue #282: allocation returns 503 while browser UI connects](https://github.com/googlecolab/google-colab-cli/issues/282)
- [RunPod official GPU rate card](https://www.runpod.io/pricing)
