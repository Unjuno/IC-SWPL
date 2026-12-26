# Secondary answer-token likelihood on the fixed 32 development questions

[Registered design](r15-answer-likelihood.json) · [Scoring panel](../results/normal_t4_emulated_r15/panel32/README.md) · [Protocol](../PROTOCOL.md)

The original R15 timing configuration disables the optional extra NLL forward. A separate replay will estimate this secondary quantity after the full five-arm training audit and the complete CPU scoring panel. This decision follows the observation of a format problem in frozen Qwen and precedes any normal trained generation results. Retain the raw generation logs and their original latencies. Keep this diagnostic separate from accuracy and confirmation.

## What it measures

For each existing request, reconstruct the prompt and the original evaluation RNG key. Condition on the original question alone. Bind the resulting effective matrix once before constructing the target sequence. Compute the loss of the reference answer followed by one EOS token in a single teacher-forced causal forward. Mask the entire prompt. Reconstruct the token losses from shifted logits and check against the model's scalar loss. Save the content-only mean, first-token and EOS components to distinguish answer preference from stopping behaviour. All losses are in nats. A smaller value means more probability assigned to the fixed reference. This measurement cannot establish free-generation correctness.

Every draw retains one row. Summarize total target loss divided by total target tokens, including EOS. For each component also report equal-weighted item means within task, averaging the per-request statistic within item first. Compute paired differences of these means for correlated IC-SWPL minus frozen, independent inference and mean weights. No deterministic response is repeated to match the stochastic draw count. No response is generated, selected or rescored. An ineligible request or missing pair invalidates a complete-panel summary. Preserve partial data if interrupted.

## Controls and resources

Use the original four-thread BF16 CPU environment, offline cache, 128-token generation eligibility check and unmodified R15 training library. Require the training report and its digest, the complete verified score report and its digest, both sets of logs and all five terminal controller receipts. The max local CPU wall-time allocation is 5,400 seconds including loading and audits. No Colab CU is assigned. Run after the main performance comparison, subject to available time for the secondary analysis.

The original generation logs omit effective-matrix hashes. Identical source, release settings, inputs and pseudorandom keys allow reconstruction. Comparing a stored hash from this replay with a later replay can check its reproducibility. It cannot retroactively prove arithmetic identity with a matrix used during generation. This is a development diagnostic with no decision threshold.

## Reproduction

Use a clean reporting checkout containing this script and the original training-library digest. Obtain both canonical JSON hashes using `src.data.digest` on the complete reports. Supply the untouched watcher transfer directory. All inputs are development records. Use a new directory for output.

```sh
python -m tools.replay_likelihood --data "$DATA" --baseline "$BASELINE" --methods "$METHODS" \
  --training-report "$TRAIN_REPORT" --copies "$COPIES" --report-sha256 "$TRAIN_DIGEST" \
  --scores-sha256 "$SCORE_DIGEST" --approval-reference "$LOCAL_SCOPE" --out "$OUT" \
  --plan-sha256 e2e6a89c27c9f58df9b14c088ea21af310cbd682ea8641f88cb5de704b7dfc37 --execute
```
