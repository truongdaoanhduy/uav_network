## V398 independent diff and evidence review

**Review complete: one material finding, rated P2.** The finding concerns the reproducibility of the retained CUDA World diagnostics. I did not identify a material defect in the reviewed learner changes, projection mathematics, masking behavior, or reported V398 comparisons.

### [P2] Retain the exact CUDA startup probe and match the launcher’s marker contract to that version

The five V397 full CUDA World receipts all identify `probe_world_startup_v396.py` with SHA256:

`f18d0de6f812aa5a7d339a75a010bc6aa68a2ec193bb178b4c6e58dc367afa6d`

For example, this is recorded at line 36 of [GPU_FULL_WORLD_WARM_NOINLINE_ALL_600S.json](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v397_followup/evidence/gpu/GPU_FULL_WORLD_WARM_NOINLINE_ALL_600S.json). That content is absent from the retained Python/text snapshots and from every file in the immutable V396 archive.

The available [probe_world_startup_v396.py](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v396_matd3_followup/clore_runtime_sources/probe_world_startup_v396.py) instead has SHA256 `b191acccd898acb1308887c124a5e19f2746b3a934b206b922c5f859062aaf24`, correctly recorded in its [SOURCE_MANIFEST.json](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v396_matd3_followup/clore_runtime_sources/SOURCE_MANIFEST.json), line 39. Its output contract also differs:

- The retained probe emits `REAL_WORLD_STEP` at line 83 and `REAL_NEIGHBOR82_WORLD_PASS` at line 85.
- The new [run_cuda_world_warm_trial.py](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v397_followup/run_cuda_world_warm_trial.py), `main`, launches that filename at line 31 but recognizes only `REAL_CUDA_STEP` and `REAL_NEIGHBOR82_CUDA_WORLD_PASS` at lines 91–92.

**Practical consequence:** the reconstruction guidance in [GPU_WORLD_STATUS_V397.md](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/docs/v397_root_cause/GPU_WORLD_STATUS_V397.md), particularly lines 15 and 27, does not provide the exact executable probe used by the five trials. Reconstructing the isolated tree with the supplied historical probe would also cause the launcher to report zero observed steps and no pass marker even if that probe later completed successfully.

This does **not** invalidate the existing five failures: their log hashes match their receipts, and the logs show no completed World initialization or step. The defect is in the reproducible handoff and the launcher/probe interface.

**Required correction:** preserve the exact `f18d0de6…367afa6d` probe from the existing isolated Clore tree as a separately identified historical source, link it to these receipts, and document which probe version the reproduction command selects. Ensure the launcher recognizes the selected probe’s marker format, or rejects an incompatible version before launching. Preserve the existing probe, failed receipts, and logs. This correction does not require another learner experiment.

## Coverage inventory

### Standards and scope

I read the EGM-lite instructions, including Section 4’s fresh-context diff-review rubric; `docs/codex.md`; the read-only `agents/codebase_details.md` persona; the project [AGENTS.md](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/AGENTS.md); [PROJECT_ENGINEERING_CONTRACT_20261125.md](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/docs/PROJECT_ENGINEERING_CONTRACT_20261125.md); and both current execution contracts:

- [EXECUTION_CONTRACT.md](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v397_followup/EXECUTION_CONTRACT.md)
- [EXECUTION_PLAN_V398.md](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v398_method_trials/EXECUTION_PLAN_V398.md)

I assessed the current Neighbor82 **15/10/3** scope.

### Code and tests

I read the complete [SOURCE_CHANGES_V398.patch](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v398_method_trials/SOURCE_CHANGES_V398.patch) and **all 50 changed/new code and configuration files** in [SOURCE_CHANGES_V398.json](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v398_method_trials/SOURCE_CHANGES_V398.json): 17 modified existing files and 33 new files.

This covered the canonical action-mask change, four modified audit scripts, `pyproject.toml`, all 18 changed/new test files, all 15 V397 audit modules, and all 11 V398 audit modules. Direct callers and contracts inspected included canonical/Fast MATD3, both SAC mask consumers, masked Adam and distributional helpers, observation/return normalizers, training/evaluation and CPU–CUDA bridge paths, DS kernels, the reward oracle, energy ledger/statistics, packed backoff storage, and ACK start/exposure/finish kernels.

The review specifically traced bias-aware head projection and its feature-norm precondition; all-invalid optimizer state; actor/target and warmup behavior; normalization chronology; baseline adapter equivalence; SOP, nested tanh, IG and radial derivatives; metric/action scopes; and the V397 RF, DS, ledger and oracle corrections.

### Reports and retained evidence

I read every report and index named in the review request, including the V398 start page, release metadata, main report, claim check, result tables, experiment/test indices, both evidence-verification records, CPU identity comparison, GPU repeatability comparison, both research-provenance records, V397 root-cause report, CUDA World status, and remaining-failure inventory.

Independent read-only checks included:

- All **4,419 original archive paths** remain present. The immutable archive SHA256, supplied patch hash, and all 50 inventory before/after hashes matched.
- All **47 V398 results and receipts** matched their indexed measurements and retained log hashes. All **529 recorded V398 trace objects** matched their corresponding result trajectories. CSV values matched the JSON index.
- All **36 V397 learner results** and their referenced retained source versions were checked. V397 and V398 sampling schedules were treated separately.
- The CPU online identity comparison and GPU same-seed repeatability comparison were recomputed from the raw records. The first recorded GPU baseline divergence is at update 200.
- The replay audit was checked against the retained NPZ: reported statistics, constant features, 512 unique World observations, and all 504 nonterminal temporal-continuity comparisons matched.
- The five failed CUDA World log hashes, exit/timeout distinctions, build-stage evidence and zero-step observations were checked. The 39-file noinline transformation is reconstructible from the retained originals, including the archived pre-ACK-timing `event_queue_v383.py`; the missing startup probe above remains the unresolved source-version reference.
- Unit-test code, retained RED/GREEN logs and JUnit results were inspected. The remaining-failure inventory was parsed, including the pertinent behavior, ABI and manifest entries. Its **264 failure elements across 259 identities** are not evidence of a second full-suite run.

## Review limits

This was a read-only review. **I did not execute tests, training, learner updates, or CUDA World jobs, and I modified no files.** Recorded test successes are retained execution evidence, not executions performed by this reviewer.

The review covers the V396-to-V397/V398 changes and their claims. It does not certify unchanged legacy behavior or resolve the disclosed remaining failures. The retained evidence does not establish convergence, a successful full CUDA World run, a zero-sync experimental harness, bitwise GPU online reproducibility, or a performance advantage from the head constraint.

Final ZIP creation, refreshed manifests, archive CRC verification, all-entry SHA verification, and fresh-unpack validation remain subsequent release steps and were not treated as completed.
