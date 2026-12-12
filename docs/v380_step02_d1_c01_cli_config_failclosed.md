# V380 Step 02 — D1-C01: CLI scientific flags silently ignored by --config

**Original finding:** V379 deep audit, 03_arbiter_verified_reports/domain1_arbiter.md, D1-C01.
**Immutable ancestors:** V379 `76dd49e`; V380 Step01 `f4d98b3`.

## Root cause and reproducible defect

In `scripts/gpu/train_one_hop_power_v365.py`, the `--config` branch parses JSON and skips copying scientific flags explicitly supplied through CLI. A valid V371 config requesting HELLO110, combined with `--hello-frame-bytes=82 --power-mode learned_both`, returned exit code **0** on unfixed code while actually running the JSON's HELLO110 settings. This could silently invalidate experiment comparisons.

## Single-issue patch

1. Use `ArgumentParser(allow_abbrev=False)` so abbreviated flags cannot silently match a different option.
2. When `--config` is present, derive scientific option names from the parser's actual actions and detect explicitly supplied flags (both `--key=value` and `--key value` forms).
3. Fail closed with parser error (exit code 2, list of conflicts) before loading JSON or creating World.
4. Permit operational flags `--config`, `--output`, `--learner-device` and `--help`. CLI-only execution is unchanged.

Why this instead of CLI-always-wins or JSON-always-wins? Neither precedence choice warns when the user intended a different experiment. An explicit opt-in override system with a manifest can be added separately if justified. Using `ArgumentParser._actions` is a contained internal API; tests guard it, and future science flags are rejected automatically. The operational allowlist must be updated if new non-science flags are introduced.

**Separate task not fixed:** D1-C04 (JSON HELLO82 schema). Historical V371 schemas remain untouched.

## Tests

- **RED:** Before patch, the newly added failure test observed exit **0**, not expected exit **2**.
- **GREEN:** 12 specific CLI/config tests pass, including flags with and without `=`, JSON+output, JSON+learner-device, and abbreviated flag rejection.
- **Selected regression:** 154 tests passed (V365–V380).
- **Paired CPU pilot:** 2 env × 8 steps, seed44, HELLO82, Actor90, 6 MATD3 updates; 79 result fields matched Step01 after normalizing the intentionally different absolute YAML source location. MAC overflow=0.
- **100x verification:** `logic` profile PASS, 2/2 selected gates. **SELF-REVIEW**, not independent review.
- **Not run:** entire historical suite, GPU world parity, full 20k episode training.

## Skeptical self-review

- Strict rejection applies even if an explicit CLI value happens to equal the JSON value, making provenance unambiguous.
- CLI-only flows keep the same semantics; the observed outputs match in the seed44 pilot.
- JSON-only configs still run; tests cover this separately.
- New scientific flags default to fail-closed through parser action discovery.
- The use of parser `_actions` is nonpublic but contained; potential future Python compatibility should be checked when changing Python versions.
- Does not resolve missing JSON82 support, warmup unit confusion, replay capacity, checkpoint or GPU; no other root causes bundled.

## Recovery

Step01 parent: `f4d98b31ed9573a0821f9fc8602395dea87fb4fd`.
To read old source without overwriting current files:

```bash
git show f4d98b3:scripts/gpu/train_one_hop_power_v365.py > /tmp/v380_step01_old_entrypoint.py
```

Next proposed independent verification: **D1-C02 (learning_starts units)**.
