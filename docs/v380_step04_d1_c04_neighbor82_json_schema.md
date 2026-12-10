# V380 Step04 — D1-C04: Validated Neighbor82 JSON / local-radio configuration

**Parent:** V380 Step03 `34ef9f3c601d8c6be092b98b954b6f6370678bc1`. **Issue origin:** user audit ZIP `01_ALL_CONFIRMED_ISSUES_MATRIX.csv` and domain1 arbiter/synthesis, ID `D1-C04`.

## Verified root cause

`load_pilot_config_v365()` only accepted historical V365/V368/V369/V370/V371 schemas and explicitly rejected HELLO82 plus Neighbor82 routing semantics. `parse_v376_localobs_config()` accepted only HELLO90+nopeer60 or HELLO110+compact90 and never forwarded `neighbor82_v377` to its World. CLI flags by themselves can run Neighbor82, but JSON-only prior to this patch cannot reproduce the V379 protocol.

## Fix (one configuration issue only)

- Added **new, strict** `V380_NEIGHBOR82_ONE_HOP_V1` parser in `scripts/gpu/v380_neighbor82_schema.py`; the old schemas and old JSON files are **unchanged**, with their existing DSDV frozen semantics.
- Checks the exact JSON key set (rejects unknown/missing), `enabled=true`, HELLO82, `neighbor82_v377=true`, routing label `neighbor82_direct_one_hop_no_dsdv`, decoded `compact90`, provenance semantics, fixed ACK/GCS100mW, 25–100mW learned-P cap, and declared source power bounds.
- Requires **explicit** `learning_starts_transitions` from Step03; never interprets `learning_starts` legacy vector-steps under the new schema.
- Enforces mode-dependent pruning: `learned_both` → Actor90D, `fixed_hello_learn_data` → Actor89D, `fixed_both_learn_route` → Actor88D. EVAL-only `fixed_100mw` requires `updates_per_step=0`.
- Three runnable test configs in `configs/v380_neighbor82_{learned_actor90,fixed_hello_actor89,fixed_both_actor88}.json`. All use bounded 2env×8step test scale, not full training defaults.
- Added optional `V380_LOCAL_RADIO_MODE_NEIGHBOR82_100MW_V1` to `train_localobs_v376.py` with 82B+compact90+neighbor82 flag; the original V376 schema is unchanged.
- Running JSON + scientific CLI overrides is still prohibited by Step02 fail-closed validation.

## Why not modify V371 or accept all 82B values?

Reinterpreting V371 would change the meaning of old benchmark files. Accepting 82B without the protocol flag and proper observation ABI can silently execute DSDV, or select the wrong actor dimension. A distinct schema is a compatibility boundary. Unknown-key rejection catches accidental typos that would otherwise alter a scientific run without changing its visible label.

## Verification and limits

- Initial red: new JSON profiles rejected by the old parser; fixed via isolated schema.
- After patch: **21 dedicated tests passed**, covering three full JSON-only CPU pilot runs, three Actor dimensions, negative validation, and actual standalone local-radio Neighbor82 execution.
- **192 selected regressions passed** across V338–V380, including historical V376/DSDV modes; Python3.11-targeted Ruff parser pass; no unrelated PHY/MAC change.
- CPU pilot only; neither 1024-env GPU nor 20k-episode convergence is claimed.
- Restoring the previous parser is possible with `git show 34ef9f3:scripts/gpu/train_one_hop_power_v365.py` and `git show 34ef9f3:scripts/gpu/train_localobs_v376.py`.

**Next independent issue:** D1-C06 replay capacity/ring buffer or D1-C03 full checkpoint/resume, not modified here.
