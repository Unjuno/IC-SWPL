# Additional frozen-model format diagnostic on 169 development inputs

[Fixed inputs, prompts and outcomes](../results/normal_t4_emulated_r15/remaining_format_plan.json) · [Initial 32-input diagnostic](../results/normal_t4_emulated_r15/FORMAT_PROBE.md)

The parent panel had no bare-format answers. A single task-specific reminder raised acceptance on 23 of the 32 prompts. This follow-up asks whether that formatting problem persists on other development IDs. It was specified after the first diagnostic and before these responses. Keep the main IC-SWPL comparison on its original prompts. No model, checkpoint, training choice, primary score or threshold changes.

- Start with the 256 development IDs already fixed for the R15 training series. Exclude all IDs in the R7 minimum baseline and all IDs on the R15 parent panel. The R7 baseline overlaps 61 of the 256, including six parent IDs. The remaining 85 ARC-Challenge and 84 GSM8K inputs were selected solely by ID. The unused IDs are disjoint from those two panels, with no guarantee of absence from the model's pretraining corpus.
- Run frozen Qwen3-4B once per remaining ID using the original instructions. Run once again with the previously specified reminder for that task. Preserve order, revision, disabled thinking, greedy decode, 128-token cap, BF16, seed 101, and the pinned development data. There are no additional candidates. Do not select a response. Save both.
- Primary diagnostic by task is the number of bare formats gained and lost with the reminder. Report paired correct/incorrect transitions for the protocol, recorded and exploratory Markdown parsers separately. The denominator includes invalid responses and length failures. These counts have no hypothesis pass/fail threshold. They do not estimate a controller effect.
- Two separate local CPU scopes allow 9,000 job seconds each plus 900 setup and 900 shutdown seconds per scope. The parent frozen measurement projects about 4,946 loop seconds for 169 requests with unchanged mean time. The larger ceiling allows for host contention. Use four CPU threads at idle priority, no CUDA and no online model or dataset access. No Colab units are assigned to this diagnostic.

The design digest is `0d7dd823fcbc21c632b3f07429c9b7fe89cb1f7f7f45306f26de3f7da20a7001`. Execute at a clean commit containing the registered design and matching R15 training sources. Use the pinned local model cache, reconstructed train and development files only, and the host controls above. From `experiments/qwen`, each output must be new.

```sh
python -m tools.format_remainder --data "$DATA" --design --out "$PLAN_COPY"
python -m tools.format_remainder --data "$DATA" --out "$OUT" --execute \
  --plan-sha256 0d7dd823fcbc21c632b3f07429c9b7fe89cb1f7f7f45306f26de3f7da20a7001 \
  --approval-reference "$LOCAL_SCOPE"
python -m tools.format_remainder --data "$DATA" --replay "$OUT" --out "$REPLAY"
```

Each run has its own ledger. A failed scope is retained. Both must pass before reporting paired transitions. An incomplete ledger or a partial response log cannot stand in for a completed pair.

To check the saved transitions against the complete raw logs and draw the paired counts, save the verified replay as `$OUT/transitions.json`. Use a fresh SVG path. Each row counts each prompt once. The rows for the three parsers reuse identical model responses.

```sh
python -m tools.plot_format_pairs --data "$DATA" --study "$OUT" --out "$NEW_SVG"
```
