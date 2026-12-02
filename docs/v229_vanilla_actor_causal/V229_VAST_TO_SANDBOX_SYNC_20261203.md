# V228/V229: Vast -> Sandbox backup and GitHub verification (2026-12-03)

## Code identity and preservation
- Project: `truongdaoanhduy/uav_network`.
- GitHub experiment branch: `experiment/v229-vanilla-matd3-masac-actor-causal-20261203`.
- Pre-backup verified branch head: `66acc845385234e0ea28d436aabf12750615beac`.
- Vast working repo was clean at V227 commit `63974146f48babbe51e8fc06786344e76066d056`, an ancestor of V229.
- No algorithm implementation, training config, or experiment result was changed as part of this backup.
- Frozen canonical code SHA-256: `b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135` (`uav_network/algorithms/baselines/canonical_continuous.py`).
- Frozen scenario YAML SHA-256: `8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530` (`research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml`).

## Raw GPU data preserved off Vast

Original directories:
- `/workspace/v228_tanh_gpu_trials`: 194 regular files, 48 actor `.pt` snapshots, 247,556,661 bytes total directory size including metadata.
- `/workspace/v229_vanilla_rootcause`: 306 regular files, 69 actor `.pt` snapshots, 355,586,814 bytes total directory size including metadata.

Local Sandbox destination:
`/home/aduy/Documents/NCKH/UAV_VAST_GPU_BACKUP_20261203/`

The exact per-file SHA-256 manifest is `V229_VAST_V228_V229_SHA256_MANIFEST_20261203.txt` in this documentation directory; its original SHA-256 is `d5fe035e42de39e5de8012dbbba6c1be0766eebb540cc54f77c8371bd8935119`.

**Verification completed on Sandbox: 500/500 files passed `sha256sum -c`, 0 mismatches.** The 117 actor `.pt` files are stored on the Sandbox filesystem, **not** in GitHub. Recheck using:

```bash
cd /home/aduy/Documents/NCKH/UAV_VAST_GPU_BACKUP_20261203
sha256sum -c V228_V229_VAST_FILE_SHA256_20261203.txt
```

## Reference sources

The Vast reference repositories were clean at these commits:
- HARL: `PKU-MARL/HARL` commit `099d29e729a0d5796e141aaac2e862bd25ae0db7`.
- MATD3 implementation: `JohannesAck/MATD3implementation` commit `fd6c7d0df4fc4effd4e0fa11abdbc7d12d8f01a1`.
- V227 original research code: `63974146f48babbe51e8fc06786344e76066d056`.

These are reproducible public/source Git histories rather than undocumented Vast-only modifications.

## Important exclusions

The approximately 5.9 GB Python virtual environment `/workspace/.venv-uav-v227-tanh`, service/runtime configs, credentials, and hidden caches are **not** included in this source/evidence backup. Dependency freeze lists and source remain in the V228/V229 evidence. Destroying the Vast instance irreversibly deletes these excluded runtime files. The backed-up actor `.pt` snapshots are not guaranteed to be complete, optimizer-resumable training checkpoints.

This document proves the V228/V229 research evidence is copied to Sandbox; it does not assert a secondary off-site copy of the `.pt` files. GitHub preserves the code, logs tracked in Git, and their integrity ledger—not the raw binary checkpoint contents.
