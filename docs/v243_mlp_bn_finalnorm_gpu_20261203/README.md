# V243 — MATD3 final normalization ablation (2026-12-03)

This directory archives the real single-GPU Vast experiments comparing final-layer
LayerNorm, RMSNorm and BatchNorm in a shared MATD3 Actor architecture:

Linear(553,256) → BatchNorm → ReLU → Linear(256,256) → BatchNorm → ReLU → {LN/RMS/BN} → Linear(256,2) → Tanh.

There are **no residual blocks**. The experiments use a six-UAV V157 scenario, seed
44, FP32 (including replay), E256, batch 2048, four optimizer updates per vector
step, 65,536 replay capacity, with 256 completed training episodes per T1000 run.
All 3 final norm options were compared using paired deterministic Val100 seed 100044
on Actor-only checkpoints at steps 0 and 1000. **Test1000 was not used.**

- source/: exact experimental Python scripts (use the frozen V229 source at commit
  17091b72c8908b33531d981f3edd65820c1a65fc).
- T240_{ln,rms,bn}/: real GPU saturation diagnostics, logs and configurations.
- T1000_{ln,rms,bn}/: real GPU training logs, episode metrics and configurations.
- validation/PAIRED_VAL100_6CHECKPOINTS.json: full held-out validation results.
- BAO_CAO_KET_QUA_V243.md: experiment report.
- SHA256SUMS.txt: checksums for 64 archived payload files. Run sha256sum -c
  SHA256SUMS.txt from this directory to verify.
- V243_MATD3_LASTNORM_LN_RMS_BN_GPU_EVIDENCE_20261203.zip: original
  65-file evidence archive, SHA256:
  bd9bcfaf65f3bc4b6eb41eaee0e1492519f716c27772cdb9e6605509ffcb4811

**Interpretation:** BatchNorm is the best trained checkpoint by the original
mission-first Val100 rank, but all three variants retain severe Tanh saturation
after T1000, and a one-seed pilot is not paper-ready. Changing normalization
requires explicitly reporting this as an experimental architecture variant,
not unchanged Vanilla MATD3.

No .pt actor checkpoint tensors or credentials are included. Source and
evaluation harness are preserved for audit; source scripts have Vast-specific
absolute paths and need adaptation on other machines. The canonical code,
frozen scenario, and original V229 branch were not modified.
