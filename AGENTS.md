# Active repository engineering rules

- Active scenario selection: V254 40 targets / 20 buildings / 7 blackouts, with V255 MATD3 hidden-BN as an opt-in learner architecture. Keep older presets for reproducibility only.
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
