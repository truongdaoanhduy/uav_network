## V398 review follow-up

**[✅ LGTM] The Round 1 P2 is resolved. No remaining material finding was identified within the original reviewed scope and the correction inspected here.**

This is a follow-up by the reviewer who issued [INDEPENDENT_REVIEW_V398_ROUND1.md](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/docs/v398_method_trials/INDEPENDENT_REVIEW_V398_ROUND1.md). It closes that review’s single finding.

### Resolution of the CUDA probe provenance finding

I independently verified that [probe_world_startup_v396_f18d0de6.py](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v397_followup/before/probe_world_startup_v396_f18d0de6.py) has SHA256:

`f18d0de6f812aa5a7d339a75a010bc6aa68a2ec193bb178b4c6e58dc367afa6d`

This matches the startup-probe reference in **all five retained V397 full CUDA World receipts**. The recovered source emits `REAL_CUDA_STEP` and `REAL_NEIGHBOR82_CUDA_WORLD_PASS`, matching the launcher’s parser.

The corrected [run_cuda_world_warm_trial.py](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v397_followup/run_cuda_world_warm_trial.py), in `main`, checks the probe’s hash **before creating output files or calling `subprocess.Popen`**. It rejects both the other historical probe and an edited copy of the required probe. New receipts also record `startup_probe_sha256`. The reviewed launcher’s hash is:

`ec3b6944fc935f130eb3fed1b250732949d782e4b967ee3b04c354b476a8e306`

The original `b191accc…062aaf24` probe remains byte-for-byte identical to its entry in the immutable V396 archive. Its separate test fixture has the same hash. All **three launcher hashes actually recorded in the historical CUDA receipts** resolve to retained V2/V3/V4 sources. The two earlier receipts still lack a launcher-hash field; no value has been invented for them.

The updated [GPU_WORLD_STATUS_V397.md](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/docs/v397_root_cause/GPU_WORLD_STATUS_V397.md) identifies the required probe, its destination filename in an isolated trial tree, the noinline patch and manifest, and the pre-ACK-timing `event_queue_v383.py` snapshot needed when reconstructing from newer source. These changes address the missing source version and the incompatible marker format identified in Round 1.

### Test evidence and failed-attempt disclosure

I read [test_v398_cuda_probe_provenance.py](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/tests/test_v398_cuda_probe_provenance.py), the earlier retained test version, the current [TEST_EXECUTIONS_V398.json](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v398_method_trials/TEST_EXECUTIONS_V398.json), and all `REVIEW_PROBE_*` logs, XML results, receipts and the incomplete-attempt note. I independently checked their hashes and parsed the XML outcomes.

| Retained execution | Verified recorded outcome | Interpretation |
|---|---:|---|
| `REVIEW_PROBE_RED_CPU` | 2 failed, 1 passed | Initial setup lacked the historical fixture; the edited-probe case also reached the old launcher’s `Popen`. |
| `REVIEW_PROBE_GREEN_CPU` | 1 failed, 2 passed | Missing historical fixture; its filename is not treated as evidence of success. |
| `REVIEW_PROBE_RED_V2_CPU` | 1 failed, 2 passed | No completion receipt. Explicitly excluded as a valid RED against the old launcher. |
| `REVIEW_PROBE_ISOLATED_RED_CPU` | 2 failed, 1 passed | Both incompatible probes reached `Popen` under the retained old launcher in a separate temporary tree. |
| `REVIEW_PROBE_GREEN_V2_CPU` | **3 passed, 0 skipped** | The corrected launcher rejects incompatible probes and recognizes the required marker format. |

The [incomplete-attempt note](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v398_method_trials/evidence/REVIEW_PROBE_RED_V2_CPU_NOTE.json) matches the retained log/XML hashes and distinguishes observed outcomes from unrecorded process metadata. It leaves the missing timestamps, launcher hash and process exit code unset. The [fix report](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/docs/v398_method_trials/REVIEW_FIX_V398_VI.md) openly describes the denied writes, dependent failed attempt and subsequent isolated RED execution.

These are **CPU unit tests with mocked child output**. Their eight-step fixture is not counted as a successful CUDA World execution. The five real CUDA World attempts remain failed attempts with zero observed World steps.

### Coverage and consistency checks

I read the **complete patch delta since Round 1** and the full current contents of all four audit modules changed by the correction:

- [run_cuda_world_warm_trial.py](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v397_followup/run_cuda_world_warm_trial.py)
- [verify_evidence_v397.py](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v397_followup/verify_evidence_v397.py)
- [index_tests.py](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v398_method_trials/index_tests.py)
- [build_source_review.py](sandbox:/workspace/scratch/7c27ac9315e2/handoff/extracted/audit/v398_method_trials/build_source_review.py)

I also read the recovered probe, new test, changed documentation, release-metadata changes, saved Round 1 report, and retained source versions relevant to the correction.

The current inventory contains **51 active code/configuration files: 17 modified existing files and 34 new files**. Relative to Round 1, it adds the provenance test and changes the four audit modules listed above. All other previously reviewed active-file hashes match the saved Round 1 inventory, including the learner methods and offline/online trial runners. All 51 current inventory hashes match the files.

The reviewed patch is **205,230 bytes**, with SHA256:

`914ce38764ce4ff80d2e7eadff3b9945a142ddffc2e3996810cc20578e2ea649`

All **4,419 original archive paths** remain present. I independently rechecked the retained source-reference hashes and local-link destinations represented by the updated verification records: **196 V397 learner references, 133 historical evidence files, 39 V397 links, 281 V398 source references and 108 V398 links**, plus the five CUDA probe references and three recorded launcher references. These checks found no mismatch. The V398 source-reference mappings and recorded projection-bound checks are identical to their saved Round 1 versions.

### Limits of this conclusion

**I did not run tests, training, learner updates, CUDA World jobs, or the report-writing verifier entrypoints, and I modified no files.** The test outcomes above are independently inspected retained evidence.

The original review’s coverage of the 50-file V396-to-V397/V398 change set remains applicable, with this follow-up covering the correction and the resulting 51-file inventory. This conclusion does not certify unchanged legacy code, resolve the disclosed remaining failures, establish convergence, establish full CUDA World success, establish bitwise GPU online reproducibility, or demonstrate a task-performance advantage from the head constraint.

Final ZIP creation, refreshed release manifests, archive CRC verification, all-entry SHA verification and fresh-unpack validation remain subsequent release steps.
