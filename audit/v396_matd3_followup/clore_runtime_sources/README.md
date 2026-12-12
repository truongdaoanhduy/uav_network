# Historical Clore diagnostic scripts

These are the original root-level diagnostic scripts and the compressed real E16 observation fixture copied from Clore at handoff. They are preserved for provenance; the maintained measurement entrypoint is `audit/v396_matd3_followup/measure_matd3.py`.

Some historical scripts use fixed relative dataset/output names, including `results/matd3_cuda_actor_real_obs_e16.json`. Run them from a separate working directory with explicitly copied inputs and a project PYTHONPATH if reproducing them. Do not overwrite historical results in the existing Clore runtime. The separate `SOURCE_MANIFEST.json` records their bytes at capture.

The latest legacy ACK timing patch is present in the full source snapshot/Sandbox. The historical Clore kernel copies and measurements predate that narrow legacy-only change; Neighbor82's branch was left unchanged and its eight-step before/after CPU reference is bit-exact.
