# V394 Domain5 — full CPU source and evidence

- Worktree `/home/aduy/Downloads/UAV_NETWORK_V394_D5_CPU_FIXES_20261211`.
- Parent D4 commit `389ba5d7305921c38c8d7549facfd35426d7bce9`.
- Branch `fix/v394-domain5-cpu-20261211`.
- Production routing Neighbor82; DSDV legacy only.
- Selected integrated CPU regression 412 PASS + 143 subtests, 0 fail.
- Separate expanded CPU regression 130 PASS then 1 historical UQ8.8 validation FAIL; not a complete PASS.
- 18-step Neighbor82 actual traffic 102 DATA to GCS + 102 E2E ACK, 0 overflow.
- 27 issues: 18 CPU_PASS / 5 PARTIAL / 2 DEFERRED / 1 REJECTED / 1 NOT_REPRODUCED.
- CUDA unavailable; no GPU parity claim.
- Vietnamese report: REPORT_V394_DOMAIN5_FIX_RESULTS_VI.md
- Machine-readable: STATUS_27.csv, STATUS_27.json
