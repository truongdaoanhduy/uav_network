# V380 Step03 — D1-C02: Vector-step vs transition warmup units

**Source evidence:** user audit ZIP `03_arbiter_verified_reports/domain1_arbiter.md` and `04_synthesized_root_cause_fixes/domain1_synthesized_fix_plan.md`, item `D1-C02`.

**Parent:** Step02 `11b98531ae4fd880252b0ef305a5f94abbe483a4`.

## Verified cause

The three pilot entrypoints `train_one_hop_power_v365.py`, `train_joint_radio_v345.py`, `hello_data_experiment_v338.py` compare `learning_starts` to loop index `t` (vector steps), whereas canonical trainer and source reports use transitions. Setting warmup 4096 for a <=1000-vector-step pilot yields zero gradient updates and all-random warmup actions. The magnitude of the mismatch depends on env count, e.g. 1024 environment transitions are generated per vector step at 1024 envs.

## One-root-cause fix

- Added `scripts/gpu/warmup_units_v380.py` with an explicit, type-checked choice between `learning_starts` (legacy vector-steps) and `learning_starts_transitions` (new, total per-env transitions).
- Added the new argument to all three pilot entrypoints and CLI tools; simultaneous use of both is an error before World initialization.
- New transition mode decides exploration using `transitions_before=t*envs` and first gradient update when `transitions_after=(t+1)*envs >= requested_threshold` and replay has a batch. This avoids off-by-one ambiguity.
- Legacy mode **preserves original t-based warmup AND original t-based update**, including the historical one-vector-step gap between end of random actions and start of updating. Do not convert it silently to the new mode.
- Explicit transitions exceeding `envs * steps` with `updates_per_step > 0` raise a clear error instead of silently producing a never-learning run.
- V379 effective manifest additionally records `learning_starts_transitions` and `learning_starts_unit` for new runs; existing `learning_starts` manifest is resolved to the original legacy default 2.

## Why this fix rather than directly replacing `t >= learning_starts`

Changing the meaning of the pre-existing `learning_starts=2` argument from vector steps to transitions would alter legacy V365/V375 pilot runs, their RNG sequences and update counts. The new explicit parameter fixes production unit semantics *without silently redefining historical experiments*. JSON support for the new schema is a separate audited issue `D1-C04`; it is not included in this patch.

## Proof, limitations and recovery

- RED regression: `tests/test_v380_step03_learning_starts_units.py` initially failed import because the new unit conversion interface did not exist.
- GREEN: seven dedicated tests for helper validation, all three pilots using explicit transitions, legacy update count, and impossible-warmup error.
- Historical pilot same seed44, 2env×8step, legacy `learning_starts=2`: all **79 pre-existing top-level result fields** identical to Step02, ignoring only the additional manifest metadata; both had 6 learning updates.
- Final selected regressions: **171 passed**, including the impossible-warmup fail-closed case. 100x train-profile self-review verification: **3/3 selected gates passed** (diff check, targeted unit, training smoke). Neither GPU nor 20k-episode convergence is claimed.
- Original D1-C02 involved three pilot entrypoints; all three were modified. V336 production is unchanged because its transition semantics were already explicit.

Recovery of unchanged original training source:

```bash
git show 11b9853:scripts/gpu/train_one_hop_power_v365.py > /tmp/v380_step02_previous_trainer.py
```

**Next separate issue:** D1-C06 replay capacity, or D1-C04 JSON Neighbor82 support. Not addressed here.
