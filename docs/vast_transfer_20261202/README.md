# Vast → Sandbox full-source and GPU evidence sync (2026-12-02)

- Vast source commit: `3d0141ae5857cbdc4df6fdfc2456c2c53e275853` (intact history).
- Original Vast `/workspace/v223_evidence` copied via SSH to local Sandbox.
- Manifest contains SHA256 for 141 files, totaling 244063867 bytes.
- Raw checkpoint/optimizer/log artifacts are retained only on user Sandbox and Vast; not pushed to git due to size/private logs.
- Learner and V157 scenario remain unchanged.
- This is a separate preservation branch, not a merge into `main` or `experiment/v225-*`.
