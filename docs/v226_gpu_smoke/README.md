# V226 GPU smoke (2026-12-02)

- Real GPU execution on **Vast RTX3060 12 GiB**; one GPU only, not Kaggle T4x2.
- Input: MATD3 Shared, strict V157 scenario, 1,024 env, batch 2,048, U4, seed44, GPU Replay **262,144 full FP32**.
- Smoke executed **240/240 vector steps, 452 optimizer updates**, all 240 steps MAC overflow-checked. Dataflow **PASS**.
- Actor checkpoint T200, on 64 Warp V157 initial observations: `|tanh(a)|>0.99` fraction **100%**, so policy saturation persists.
- Worker exit code 1 is **expected** for bounded stop before episode goal; `v208_job_summary.json` calls this `DATAFLOW_PASS_POLICY_COLLAPSE_DETECTED`, not successful 20k training.
- Raw 15 files (including checkpoints and logs) transferred to Sandbox at `/home/aduy/Documents/NCKH/UAV_V223_STRICT_VANILLA_CAUSAL_AUDIT_20261202/evidence_v226_shared_gpu_t240`, with per-file SHA256 in the JSON manifest. GitHub only records this report and checksums.
- This run does **not** validate dual-GPU checkpoint pool, Kaggle T4x2 replay R524288, Val100 or Test1000. Notebook V226 stays pinned to commit `774bb...`.
