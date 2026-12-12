# V388 CPU checkpoint — partial remediation of V387 93-item audit

- Baseline V387: `8ab0409f72089d82a664a3f6b69ca2a5148c2231`.
- Last code commit: `05b329316271653e833146c7ac9877fdaaeb8776`.
- Branch: `audit/v388-v387-sequential-cpu-fixes`.
- UavNetSim submodule: `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`.
- CPU gate at code commit `b1475dc`: **1258 passed, 74 skipped, 20 deselected** (063).
- CPU gate at code commit `05b3293`: **1262 passed, 74 skipped, 20 deselected, 0 failed** (068), 178.01s, exit code 0.
- Full exact test command: `CPU_EVIDENCE/068_full_cpu_command.json`.
- Raw terminal log: `CPU_EVIDENCE/068_full_cpu.log`.
- JUnit results: `CPU_EVIDENCE/068_full_cpu.xml`.
- Original independent audit: `ORIGINAL_AUDIT_V387.zip`, matching reported SHA256 `2057848832dc23aae8da3e73da87c12be71f289a5e986e892464911b6ce7dda4`.
- Per-claim status: `93_CLAIM_PROGRESS_V388.csv` and `.json` (93 entries).
- All patches, RED evidence and scoped GREEN tests: `WORKLOG.md` and `CPU_EVIDENCE/`.
- Changed `.py` files from V387: 61, none exceeds 500 physical lines.

## Scope and limitations

This is a **partial 93-item audit checkpoint**, not proof that all 93 claims were reproduced, fixed, or invalidated. Several claims are research-design decisions, inactive legacy paths or overlapping manifestations of one root cause. Audit matrix retains explicit pending statuses and rationale. 20 SHA locks pinned to ancestor source were excluded **as in the inherited test protocol**, not counted as PASS. GPU/CUDA and 20,000-episode training have **not** been run. Two old observations (`dirty_gcs`, `active_routes`) have corrected scales, which change the semantics of old policies/checkpoints even though tensor shapes match. Do not rebrand this checkpoint as full UavNetSim simulation parity.

## Next-step procedure

Treat issues sequentially: use a real failing CPU test before changes, verify the proposed cause, patch the smallest reachable surface, run scoped CPU GREEN, then the same inherited CPU gate before combining with another change. Protect the two historical frozen production YAML hashes and pinned UavNetSim source. Keep old evidence and keep research-design modifications behind explicit opt-in ablations.
