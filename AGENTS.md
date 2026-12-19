# Active repository engineering rules

Current release: V424 H1, audited on branch `audit/v425-fullflow-20261219`.
`configs/baselines/selected_v424.yaml` and `scripts/presets/selected_v424.py`
are authoritative for active execution: box_tanh only, horizon 400, Actor100,
BatchNorm, 220000 J, replay 1000000 with full terminal-state capacity, MATD3
pre-tanh=0.001 and learner reward scale=0.001. MASAC retains its existing
unscaled objective. V423 and radial-tanh descriptions below are historical.
Use `bash setup.sh --qa` for retained-source checks. Historical V420–V423
verifiers require their full archived trees; do not rewrite their lock files
to make a slim checkout pass. Report the exact verification scope and skips.

- Active baseline (user confirmed 14 Dec 2026): MATD3/MASAC, single seed 44, Neighbor82 91D, 5 continuous actions (XY + learned HELLO/DATA/ACK), each RF head capped at 0.1 W; eta=0; frozen-position PHY per 1s tick. The effective V395 contract has 15 targets / 10 buildings / 3 blackouts at 100m altitude. See docs/ACTIVE_BASELINE_V415_VI.md and docs/V416_BASELINE_CLOSURE_VI.md. Historical modes are preserved but unsupported.
- Owner-selected architecture: V423 shared MATD3/MASAC BatchNorm + V422 no-route MAC, V421 closed contact, pre-Tanh=0 (agent_mean recorded, inactive), no obs/reward normalization or debit/refund. Use configs/baselines/selected_v423.yaml and scripts/run_selected_baseline.py; see docs/SELECTED_BASELINE_V423_VI.md. Only reduced CPU diagnostic integration is wired for V423; do not claim production GPU pool/Actor150/Top20 or exact full-session resume support. V420 is the immutable audited parent, closing the independently verified V419 audit. V419, V418 and V417 locks remain immutable ancestry. Run `python scripts/maintenance/verify_scenario_lock_v420.py --check` before/after algorithm work; do not re-seal historical locks. See docs/V420_VERIFIED_AUDIT_VI.md. Any further scientific change requires a new scenario version.
- V424 is an owner-authorized experiment on top of V423: hard boundary [0,1000] m, Zhang MAX fusion, and paired MATD3 legacy_projected vs radial_tanh; keep battery 220000 J and requested replay 1000000. Use python -m scripts.presets.selected_v424 for this experiment. Preserve the existing MAC rule that a completed DATA transmission without ACK consumes one attempt even on blackout entry (owner confirmed 18 Dec 2026). Do not claim a preferred trained mapping until paired validation completes.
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
