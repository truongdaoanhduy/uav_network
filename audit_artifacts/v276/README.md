# GPU Evidence Bundle — V276 (based on V275 H1000)

**Source base SHA:** `1da15fba4063c2f17e89ab16e70fc42c51132f50`; final V276 branch will point to a child commit.

**Audit hardware:** Vast NVIDIA RTX 3060 12 GiB, Warp 1.18.0, CUDA. Original V275 checkout was created fresh using git clone, not copied from an older mutable Vast tree. All numerical JSONs under `raw/` and logs in `logs/` are output of executed GPU runs. CPU pytest used Sandbox Python `/home/aduy/miniconda3/bin/python`.

**Important:** Only the user-pasted *summary* of the alleged 4-subagent report was provided. No actual original 4 reports or 24-entry ZIP existed in this conversation; the 29 issues of `verdict_matrix.csv` are a transparent decomposition of the claims that were pasted. Do not claim to have reviewed an unreceived artifact.

## Folder inventory

- `raw/v276_claim_probe_cuda.json`: baseline V275 CUDA pending ACK, 80-cell payload ordering, DS CPU↔GPU, rooftop link (run only on V275 source if using original assertions).
- `raw/v276_repeated_priority_gpu.json`: baseline V275 CUDA 6 successive ACKs; 18 freshest high-cid entries omitted (run only on V275 source).
- `raw/v276_fixed_priority_gpu.json`: V276 CUDA 6 ACKs; high 18 included in first packet.
- `raw/v276_fp_iid_gpu.json`: CUDA Pf=0.1 i.i.d **idealized 360 negatives**, no mission geometry.
- `raw/v276_h1000_actual_gpu.json`: actual V275 Warp mission, seeds 44/45, E32 each, cooldown0 vs5, H1000 hover, FP/target/SoC.
- `raw/v276_oracle_*s44|45.json`: V275 actual-mission A* trajectory, E16×2 seeds×2 route choices.
- `raw/v276_oracle_cd5_return_home_*.json`: matched V275 cooldown5 ablation.
- `raw/v276_fixed_oracle_*.json`: matched patched V276 same A* trajectories, safety/route/target counts.
- `raw/v276_geometry_300.json`: 300 GPU world resets (12,000 generated target cells), target-to-roof footprint distances.
- `raw/v276_phy_snapshot_1024.json`: 1024 V275 random maps and four *sensitivity modes*; **use only base mode when claiming canonical link-SNR**.
- `raw/v276_priority_bench_old.json` and `raw/v276_priority_bench_new_opt80.json`: GPU packet-injection local performance, 32env×6 UAV×80dirty×60rounds. Not full environment throughput.
- `raw/v276_priority_bench_old_E1024.json` / `raw/v276_priority_bench_new_E1024.json`: matched E1024 (6 UAV per world ×80 dirty) 24-run CUDA injection microbenchmark; 0.363ms vs1.389ms, separate from full training.
- `logs/v276_v275_e1024_gate.log`, `logs/v276_patched_e1024_gate.log`: GPU world pretrain smoke E1024×12 ticks before/after patch; learner not started.
- `logs/v276_full_modern_cpu_pytest.log`: V276 CPU regressions, 327 passed / 73 CUDA skips.
- `raw/v276_cpu_smoke_matd3.json` và `raw/v276_cpu_smoke_masac.json`: pilot learner CPU, mỗi thuật toán 3 updates + 1 heldout eval; KHÔNG phải full training.
- `100x_self_review.json`: deterministic selected-gate PASS; SELF-REVIEW, not independent review.
- `aggregate_verified.json`: independent raw evidence reducer (`scripts/audits/v276_aggregate_evidence.py`).
- `source_reference/V275_original_inject_v67.py`: exact original file from `git show 1da15fb:`.
- `source_reference/V275_to_V276_inject.patch.gz` (gzip compressed; decompress with `gzip -dc`): actual diff against baseline.
- `verdict_matrix.json`/`csv`: individually classified claims with source file/line, evidence and remediation.
- `EVIDENCE_SHA256.txt`: checksums of evidence files (generated before README; this file and README are excluded from its own checksum list).

## Reproduction commands

All commands from repository root. Python GPU interpreter below is the Vast venv used in this study; replace with a compatible CUDA Warp Python environment elsewhere.

```bash
export PYTHONPATH=.:src:research/zhang_xue/src
PY=/workspace/uav_v265_audit_venv/bin/python

# Set an absolute path to the checked-out V276 source (where audit scripts live).
V276_SOURCE=/absolute/path/to/V276_source
# In a SEPARATE checkout of the original V275 git branch (old packet order):
# cd /absolute/path/to/V275_source
# export PYTHONPATH=.:src:research/zhang_xue/src
$PY "$V276_SOURCE/scripts/audits/v276_claim_probe_gpu.py" --device cuda:0 --out /tmp/claim.json
$PY "$V276_SOURCE/scripts/audits/v276_repeated_priority_gpu.py" --out /tmp/priority_old.json

# Back in the V276 patched git checkout:
# cd "$V276_SOURCE"
$PY -m pytest -q tests/test_v276_backlog_newest_first.py
$PY scripts/audits/v276_fixed_priority_gpu.py --out /tmp/priority_fixed.json

# Real mission / independent non-training experiments (both branches):
$PY scripts/audits/v276_fp_iid_gpu.py --device cuda:0 --envs 512 --cells 360
$PY scripts/audits/v276_geometry_gpu.py --envs 300
$PY scripts/audits/v276_h1000_actual_gpu.py --envs 32 --steps 1000
$PY scripts/audits/v275_pretrain_gate.py --gpu-smoke --envs 1024 --steps 12
```

**Reproducing paired A* oracle tests** uses `scripts/audits/v268_oracle_route_gpu.py`. Trajectories deliberately access target truth as **oracle/planner only**, not RL actors. Use `--config research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml --envs 16 --seed 44 --steps 600 --device cuda:0 --speed 7 --return-home`; repeat seed45, and omit `--return-home` for no-return; repeat on both branches for before/after. For cooldown5 use a temporary YAML copy with `sensor_revisit_cooldown_steps: 5`.

**Limitations:** Not an exhaustive state-space proof, no GPU RL learner (Vast venv lacks PyTorch), no actual Kaggle T4×2 validation, no 20K training. The problem-specific V276 newest-K selector can be slower in extreme backlog. Fixed mode ties on generation by cid, so is not a complete general fairness guarantee. Leave V275 source unchanged as a published baseline.
