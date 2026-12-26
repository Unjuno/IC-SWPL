# Running the supplemental T4 stages through Colab CLI

The [stage adapter](../tools/t4_notebook_stage.py) runs selected cells of [Notebook 06](../../../notebooks/06_normal_development.ipynb) inside the dedicated runtime. It leaves the notebook and checkout unchanged. No allocation, account selection, polling, reconnection, shutdown or data export is implicit. See the [full sequence](PRIMARY_REPRODUCTION.md) for prerequisites, the previous seed proof, external copies and audits.

Use the dedicated runtime after setup and a clean checkout at the exact reviewed commit. The following is a template for a temporary local Python file outside Git. Replace the example placeholders only after recording an authorized reference and start time. Do not put credentials or tokens in it. The reference is a short, nonsecret scope label of letters, digits, underscores, periods or hyphens.

```python
import hashlib, json, subprocess
from pathlib import Path

q = Path("/content/IC-SWPL/experiments/qwen")
request = {
    "mode": "profile",
    "reference": "REPLACE",
    "start": 0,
    "seed": 101,
    "commit": "REVIEWED_FULL_COMMIT",
    "training_sha": "REVIEWED_TRAINING_CODE_SHA256",
    "approved": False,
    "allow_emulated_bf16": False,
}
key = hashlib.sha256(request["reference"].encode()).hexdigest()[:12]
logs = q.parents[1] / "artifacts/runs/cli" / key
logs.mkdir(exist_ok=True, parents=True)
log = logs / (request["mode"] + ".log")
with log.open("x") as out:
    process = subprocess.run([str(q / ".venv-cuda/bin/python"), "-u", "-m",
        "tools.t4_notebook_stage", "--request-json", json.dumps(request)],
        cwd=q, stdout=out, stderr=subprocess.STDOUT)
print(log.read_text(errors="replace")[-2000:])
if process.returncode:
    raise RuntimeError("Review the stage log before proceeding")
```

Run a single reviewed file at a time from the authenticated WSL host. Use the private session registry and the dedicated session name. Preserve the output and stage logs. CLI timeouts do not stop GPU billing.

```sh
colab --auth=adc --config "$REGISTRY" exec -s "$DEDICATED" --file "$ONE_STAGE" --timeout 0
```

1. For the fresh profile, enter its previously recorded positive Unix start, scope reference, full commit and `src.run.training_code_sha()` at that release. Both opt-ins must be true after authorization for a Tesla T4 emulating BF16. The profile runs cells 1, 3, 6 and 7. Preserve the F1 result, success and failure rows, hardware, timing and budget receipts. Commit the reviewed decision before preview.
2. For `preview`, open a separate approved training scope. Use its own reference and start, the training release commit, and seed 102 or 103. Add `profile_ref` and `previous_report_sha256`. The latter binds the audited previous seed export described in the reproduction guide. Cells 1, 3, 6 and 9 verify the model, data and environment, exercise storage and save exactly one watched command under `artifacts/runs/cli/<key>/reviewed_commands.json`. Inspect its arguments and digest.
3. For `train`, retain that same training scope and add `commands_digest` using the verified preview. The adapter repeats the checks and compares against the saved command before running cells 16, 17 and 18. Require a zero exit and the audited handoff. Always download and verify the external evidence before a planned stop. After interruption, preserve the original run and inspect its status and ledger before any recovery attempt.

This adapter covers the supplemental release only. The original seed-101 five-arm execution uses its pinned Notebook 06. Additional seeds use the same reviewed supplemental training release as each other.
