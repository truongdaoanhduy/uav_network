# V421 independent root-cause verification and repair

Base: df5582e48dc9d9e0615443c0f32173586d7232fe, submodule c2703f24.
Input: 104-finding external audit plus supplied Zhang 2024 and Xue 2026 PDFs.
The external VERIFIED labels are claims to test, not proof of our verification.

User instruction: work sequentially, verify a fix before moving on; use the
provided Vast GPU and pinned requirements.txt. Ask and wait before a dependent
change whenever the evidence does not determine the appropriate solution.

## Constraints

- Keep historical V417–V420 locks immutable; scientific changes need a V421
  revision and explicit scientific-contract documentation.
- Latest user override (17 Dec 2026): use exactly 4,000 allocated worlds per
  evaluation GPU, 100 paired cases per checkpoint (40 checkpoints/GPU/wave),
  and 1,000 concurrent held-out worlds. Preserve Q=200; fail if VRAM is busy.
- Preserve decentralized actor privacy, FP32, first-terminal metric capture,
  packet custody, TTL, ACK/energy accounting, and best-validation-only testing.
- No old checkpoint may silently acquire new actor/reward semantics.
- Each owned module stays within 500 lines; no credentials or generated logs
  enter Git. Evidence is retained outside the source repository.

## Sequence

1. Establish exact source, environment and baseline. Reproduce packaging,
   dependency and preflight failures; distinguish missing optional dependencies
   from runtime incompatibility.
2. Verify evaluation seed-bank identity, device selection, worker failure and
   cancellation, cache reuse, compressed-history resume and provenance.
3. Reproduce metric denominator, missing telemetry and checkpoint diagnostic
   state defects; repair each with focused regressions.
4. Verify journal durability, compression, HF retry/restore and W&B delivery;
   integrate only reviewed code, not untested drop-in replacements.
5. Verify all 17 algorithm/replay claims. Numerical repairs are separate from
   scientific design changes; ask the user about the latter before activation.
6. Verify physics, DS, networking and Warp claims against code and paper
   equations. Version any approved scientific changes; preserve ancestry.
7. Account for every legacy, partial and rejected claim and inspect additional
   unreported boundary cases found during the work.
8. Run full CPU regression, supported CUDA regression and real pipeline/resume
   probes. Inspect resulting logs and retain honest residual limitations.

## Evidence rule

For each finding record reproduction, root cause, scope, local verdict,
red/green tests, commit and unresolved decisions. Report design limitations
and untested physical multi-GPU/8,100-world behavior explicitly. No blanket
claim of complete absence of bugs is justified by a green test suite.
