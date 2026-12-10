# V388: independent sequential verification of the V387 93-claim audit

Baseline: 8ab0409f72089d82a664a3f6b69ca2a5148c2231, preserved in its own worktree. Upstream UavNetSim c2703f24eb58cdb557a5f67ded5c7b0368a964ed, initialized in this worktree. CPU only. Original audit ZIP: 369597 B, SHA256 2057848832dc23aae8da3e73da87c12be71f289a5e986e892464911b6ce7dda4, 34 members, CRC valid. 93 claim IDs are not 93 independent root causes. Original historical exclusions are retained as recorded in V387; no new behavioral test is excluded to manufacture a pass.

## 001: Y1-C01 / Y2-C03 — defined-only coverage denominator

Confirmed: fresh runs and mixed terminal-world batches infer previous coverage samples from the number of episodes, even when earlier episodes had no targets. A prefix of nine undefined episodes followed by coverage 0.5 reports 0.05. Existing tests only checked a no-target-only run (value zero cannot expose the wrong denominator).

Fix: increment each existing per-metric count from zero. Legacy checkpoint migration still reconstructs available historical counts and preserves its explicit approximation flag if history is incomplete. No change to coverage definition, truth counts, or target scenario.

Evidence: 001_coverage_RED.log = 4 failed / 1 passed. 002_coverage_GREEN.log covers zero prefixes 0,1,9,33; JSON round-trip; mixed simultaneous terminal worlds; legacy migration; real episode-reset integration; complete world/replay/optimizer resume.
