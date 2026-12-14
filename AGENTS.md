# Active repository engineering rules

- Active baseline (user confirmed 14 Dec 2026): MATD3/MASAC, single seed 44, Neighbor82 91D, 5 continuous actions (XY + learned HELLO/DATA/ACK), each RF head capped at 0.1 W; eta=0; frozen-position PHY per 1s tick. The effective V395 contract has 15 targets / 10 buildings / 3 blackouts at 100m altitude. See docs/ACTIVE_BASELINE_V415_VI.md and docs/V416_BASELINE_CLOSURE_VI.md. Historical modes are preserved but unsupported.
- V417 scenario is frozen: run `python scripts/maintenance/verify_scenario_lock_v417.py --check` before and after any future algorithm work. Do not re-seal the manifest or modify its files/symbols. Develop learner/actor/critic/loss/optimizer changes in the editable areas listed in `research/zhang_xue/SCENARIO_LOCK_V417.json`. Use `docs/V417_SCENARIO_FREEZE_VI.md` for the current runbook.
- Old world and radio simulation configs must not be imported or reintroduced.
- Maintain MATD3 and MASAC loss, actor, critic and optimizer semantics.
- Keep every owned source file within 500 lines; organize by module/folder.
- Scientific settings must be validated through YAML, dataclasses and CLI.
- Apply RED -> GREEN -> regression before changing scientific logic.
- Keep environment truth private from decentralized Actor execution.
- Check packet custody, TTL, ACK deduplication, radio energy and physical safety.
- Store model weights, maps, plots, W&B and secrets outside Git; reject **new** generated artifacts and keep existing historical evidence under an explicitly audited legacy-debt inventory.
- Keep the repository root restricted to entrypoints and metadata; archive versioned release READMEs under docs/archive.
- Use pinned root requirements.txt for Vast GPU, requirements/cpu.txt for CPU, and optional requirements/extras.txt for tracking/plots; never use unpinned pyproject extras.
- Do not claim full GPU training or live tracking when not implemented.
- Develop and verify in a dedicated branch first; the authorized repository owner may fast-forward protected main only after pass gates and remote-SHA verification.
- Preserve prior experiment history in Git, not duplicated active files.

Repository contract: docs/PROJECT_ENGINEERING_CONTRACT_20261125.md.
