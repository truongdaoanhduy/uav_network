# V380 — Step 01 of 149 finding verification: D1-C16 / D6-C02

**Original report:** `V379_DEEP_AUDIT_ROOT_CAUSES_AND_FIXES_20261210.zip`,
`03_arbiter_verified_reports/domain1_arbiter.md`,
`01_ALL_CONFIRMED_ISSUES_MATRIX.csv`.
**Frozen parent:** V379 `76dd49ec417d2c3b9b226d30511f9b3958b7f3c3`.
**Change scope:** the single reported Python pre-3.12 syntax incompatibility.
**Do not claim the other 147 records have been independently revalidated.**

## Claim, root cause, verdict

The original line 280 of `scripts/gpu/train_one_hop_power_v365.py` contained:

```python
raise RuntimeError(f'V373 negative energy: ... over={n['overflow'].numpy().tolist()} ...')
```

The quote delimiting `f'...'` is reused in the replacement expression
`n['overflow']`. **PEP 701 adds this ability in CPython 3.12**;
the CPython 3.11 language reference prohibits same-quote reuse.
Official source: https://peps.python.org/pep-0701/
Documented 3.11 reference:
https://github.com/python/cpython/blob/v3.11.14/Doc/reference/lexical_analysis.rst

**Verdict:** valid compatibility problem for Python <3.12, not a
runtime logic defect on Python 3.13. Same root finding appears twice:
D1-C16 and D6-C02.

## Minimal one-issue fix

Changed only **outer f-string delimiters** to double quotes:
`raise RuntimeError(f"... over={n['overflow']...} ...")`.
No modifications to kernel, energy calculation, data flow, training,
observation, config, RF/MAC or function output.

Why not change the inner indexing quotes? One outer-quote change fixes
all four `n['overflow']`/`world.buffers['...']` expressions in the same
diagnostic while preserving all diagnostic fields.

## Evidence

1. **RED:** New test `tests/test_v380_d1_c16_py311_fstring.py`
   failed against the V379 source with the expected
   `AssertionError: same quote reused inside a replacement expression`.
2. **GREEN:** Same test passed after the change.
3. **Selected regressions:** 142 passed across D1-C16 plus V365–V379
   relevant tests; Python 3.13.2 project environment.
4. **Matched pilot:** V379 and V380, seed 44, 2 envs × 8 steps,
   HELLO82, compact90, 6 MATD3 updates, MAC overflow 0.
   All 79 serialized top-level result fields matched after normalizing
   the naturally different absolute YAML source location.
5. **100x SELF-REVIEW risk-based audit:** `simple` profile,
   git-diff check passed, targeted tests passed, no external agent involved.
6. **Missing test:** Actual CPython 3.11 execution was **not** available
   on Sandbox. Docker Python3.11 image pull failed with
   `unauthorized: personal access token is expired`. Therefore do not claim
   a live 3.11 interpreter was exercised; official Python docs plus a
   source-level quote guard support the compatibility fix.

## Skeptical self-review / outstanding limitations

- The change is limited to one reported line, not a proof that the
  *entire repository* parses under every supported Python version.
- The regression test guards this exact line's lexical structure; a
  future Python3.11 CI job should compile the whole package.
- The branch is separate from frozen V379; the original commit must
  remain unchanged.
- Equality on one 2env × 8step seed proves only that sampled path.
- The error branch is rare; its formatting fields were verified present,
  but deliberately triggering negative energy was not needed to
  reproduce the syntax compatibility issue.
- 147 other reported records remain UNRECHECKED in this pass (D1-C16
  and D6-C02 are a duplicate root cause).

## Reproduce / restore

```bash
P=/home/aduy/Documents/NCKH/uav_network/.venv/bin/python
PYTHONPATH="$PWD/research/zhang_xue/src:$PWD" "$P" -m pytest -q \
  tests/test_v380_d1_c16_py311_fstring.py
git diff 76dd49e -- scripts/gpu/train_one_hop_power_v365.py
# Restore original file contents, read-only:
git show 76dd49e:scripts/gpu/train_one_hop_power_v365.py \
  > /tmp/v379_original_train_one_hop_power_v365.py
```

**Next independently validated issue:** D1-C01, silent scientific CLI
flags ignored in the presence of `--config` (not modified in Step 01).
