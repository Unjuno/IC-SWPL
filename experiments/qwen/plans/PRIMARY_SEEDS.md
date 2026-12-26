# Supplemental development across training seeds

[Locked scope and IDs](primary-seeds-4b-20261226.json) · [Parent panel](../results/normal_t4_emulated_r15/panel32/README.md)

## Rationale and timing

The first 20 update boundaries of the R15 correlated controller were about 86.54 seconds apart. At that speed, five 100-update conditions on each of three seeds would occupy about 36.1 GPU hours before setup. Individual arm costs remain unknown. This prospective allocation targets the three primary questions on a smaller, common panel. It was designed **after** observing the seed-101 frozen baseline and **before** any normal trained responses. It cannot serve as independent confirmation.

Retain the full five-arm seed-101 training and all 640 individual CPU requests planned for its original panel. Start supplemental GPU work only after complete training, CLI, independent watcher and notebook restore audits plus verified external copies for that seed. Keep the two additional training runs separate, in order 102 then 103, only if the device, remaining time, and existing CU allow. Stop at a scope boundary if resources are insufficient. Preserve incomplete runs.

## Workload and controls

- On the same T4 emulated BF16 condition, fit a fresh input-dependent correlated controller for each additional seed. Keep the frozen Qwen3-4B revision, target layer 14, relative cap 5%, shape, optimizer, data and 100 updates with accumulation 16. Require a new F1 and reviewed profile if training code or the runtime changes. Recheck the predeclared performance rule. Retain default AdamW, SDPA and recomputation. Document any chunk change and report that seed separately if the compute configuration differs.
- Use the first eight development IDs per task in the parent hash order for all three seeds. The selected IDs are the first 16 in the interleaved list. They are unrelated to training order, answers and model scores. Preserve the ordinary input template. Exclude the suffix diagnostic. Do not generate the seed-101 responses twice.
- Within each seed use the same trained artifact for correlated inference, independent copula coordinates keeping the marginal maps, and the deterministic mean. Four separately scored single-draw requests for each stochastic arm and one deterministic request give 144 new requests per additional seed. Use the matching 16 existing frozen responses for all contrasts against Qwen. The 16-item analysis reuses part of the 32-item panel and does not add independent evidence to it.
- Compare paired, equal-task-weighted accuracy for correlated minus frozen, same-generator independent inference and same-generator mean. Report each seed's estimate, training-seed dispersion and descriptive input/draw uncertainty where estimable. Use 95% for H-F1 and 97.5% each for the H-F2/H-F3 family. A constant observed contrast cannot establish equivalence. Record strict format first and both sensitivity scores separately. Preserve finite-precision caveats. No H-F4 claim.

## Budget gates

A fresh profile scope reserves 6,300 job seconds within 14,400 seconds. Each separate training scope reserves a single 9,900-second watched job within 16,200 seconds including setup and a 900-second audit reserve. At 1.32 CU/hour the combined three ceilings correspond to 17.16 CU at a constant rate. Verify account observations and each available runtime window separately. Use existing CU only. The CPU scopes each reserve three 2,700-second jobs within 9,900 seconds. Do not charge those to Colab.

The trained method, data, sampling, inference and scoring functions must remain unchanged across releases. Record release-specific full fingerprints. Retain the five-arm scope and separate notebook checks. A supplemental audit never authorizes treating a one-arm seed as completed five-arm development. Do not load any official test split.
