# V381: 149 audit claims — evidence ledger (NOT all bugs proven)

The user-provided V379 audit has 149 listed IDs. This ledger performs static
primary-path triage for all 149 and records genuine tested fixes for NINE
IDs corresponding to SEVEN root causes, including duplicated syntax and metric-reader issues.

IMPORTANT: Looking up a file and line does NOT prove the allegation.
The remaining 140 records are NOT_INDEPENDENTLY_TESTED, not false positives.
No GPU runtime parity or 20k-episode training has been performed.

## Per-finding decisions

| ID | Severity | Primary source found | Result | Tested commit |
|---|---|---|---|---|
| D1-C01 | P0 | yes | RED_GREEN_FIXED | 11b9853 |
| D1-C02 | P0 | yes | RED_GREEN_FIXED | 34ef9f3 |
| D1-C03 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C04 | P1 | yes | RED_GREEN_FIXED | 6c64f9c |
| D1-C05 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C06 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C07 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C08 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C09 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C10 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C11 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C12 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C13 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C14 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C15 | P3 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C16 | P0 | yes | RED_GREEN_FIXED | f4d98b3 |
| D1-C17 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C18 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C19 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C20 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C21 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C22 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D1-C23 | P3 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C01 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C02 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C03 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C04 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C05 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C06 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C07 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C08 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C09 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C10 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C11 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C12 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C13 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C14 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C15 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C16 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C17 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C18 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C19 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C20 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C21 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C22 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C23 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C24 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C25 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C26 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C27 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C28 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C29 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D2-C30 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C01 | P0 | yes | RED_GREEN_FIXED | 3e4f53b |
| D3-C02 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C03 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C04 | P0 | yes | RED_GREEN_FIXED | 4495143 |
| D3-C05 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C06 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C07 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C08 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C09 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C10 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C11 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C12 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C13 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C14 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C15 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C16 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C17 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C18 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C19 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C20 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C21 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C22 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C23 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C24 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C25 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C26 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D3-C27 | P3 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C01 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C02 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C03 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C04 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C05 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C06 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C07 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C08 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C09 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C10 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C11 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C12 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C13 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C14 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C15 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C16 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C17 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C18 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C19 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C20 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D4-C21 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C01 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C02 | P0 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C03 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C04 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C05 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C06 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C07 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C08 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C09 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C10 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C11 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C12 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C13 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C14 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C15 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C16 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C17 | P3 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D5-C18 | P3 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C01 | P0 | yes | RED_GREEN_FIXED | 71bad63 |
| D6-C02 | P0 | yes | RED_GREEN_FIXED | f4d98b3 |
| D6-C03 | P0 | yes | RED_GREEN_FIXED | 4495143 |
| D6-C04 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C05 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C06 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C07 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C08 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C09 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C10 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C11 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C12 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C13 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C14 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C15 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C16 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C17 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C18 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C19 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C20 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C21 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C22 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C23 | P3 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C24 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C25 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C26 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C27 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C28 | P1 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C29 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |
| D6-C30 | P2 | yes | NOT_INDEPENDENTLY_TESTED | none |

## Why the unpatched findings remain open

Source-line presence alone never proves a numerical/temporal/PHY failure.
Each needs an executable test or a clear static counterexample, plus change
comparison against pinned UavNetSim where relevant. Many listed claims refer
to older DSDV or alternative baseline modules, not the active Neighbor82 loop.
Do not delete old source or change reward/PHY/model to satisfy an untested claim.

## Recommended workflow (one issue at a time)

1. Match the reported file and runtime path to the exact current commit.
2. Produce an independent failing RED test with known-good oracle.
3. Inspect source and (where relevant) Zhang/Xue or UavNetSim primary formulas.
4. Implement one minimal repair in separate worktree; run GREEN tests.
5. Run related regressions and skeptical SELF-REVIEW; record NOT_RUN gates.
6. Commit and push without rewriting V379; maintain hash mapping and recovery.

## Included evidence

V380 Step01-Step04 fixes: f4d98b3, 11b9853, 34ef9f3, 6c64f9c.
V381 Step05 D3-C01: 3e4f53b; Step06 D6-C01: 71bad63; Step07 D6-C03/D3-C04 source-specific Neighbor82 metrics.
See per-step docs, targeted tests, and source in this snapshot.

## Current scientific limitations

Do not claim all 149 bugs are fixed; do not infer CUDA parity from CPU tests.
A one-second static PHY, sensor Pd/Pf, reward scaling, model convergence,
and UavNetSim event parity remain separate unverified/ablation issues.
