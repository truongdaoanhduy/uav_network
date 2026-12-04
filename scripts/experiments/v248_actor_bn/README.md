# V248 MATD3 actor BN / sqrt(width)

Opt-in architecture: **Linear(553,256) → ReLU → Linear(256,256) → ReLU → BatchNorm1d(256, affine=True) → ×1/16 → Linear(256,2) → tanh**. The six independent actors share no weights. Centralized twin critics remain the plain ReLU MATD3 critics. Changes do not touch V242 preset, safety shield, rewards, action ABI, replay, or MASAC. This is not FlashSAC, nor the strict vanilla MATD3 baseline.

The delayed actor update is the only training-mode BatchNorm pass. Behavior and target inference use running statistics; target BN buffers are copied after each delayed actor update while weights (including BN affine parameters) remain Polyak-averaged. Batch size must be ≥2. Load model-only checkpoints via `MATD3ActorBN.load(path, device=...)`; the distinct format prevents loading with the vanilla class. Full P02 state checkpoint/resume is deliberately blocked for this opt-in until separately verified.

## Reproduce

Vast: create a venv and install `requirements-vast.txt`, then run:
```bash
bash scripts/experiments/v248_actor_bn/reproduce.sh /absolute/output/path
```

Sandbox: install `requirements-sandbox.txt`; run:
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" \
  python -m pytest -q tests/test_v248_matd3_actor_bn.py
python scripts/maintenance/verify_source_manifests.py --check
```

Reference setup: RTX 3060, 32 worlds × 240 vector steps, FP32 with TF32 off, batch=256, replay=8192 raw, 1024 warmup transitions, 1 update/vector step. 209 critic and 104 actor updates. Seeds 44/45, 8 deterministic held-out episodes each at eval seed 10044/10045, horizon=1000. MAC overflow guard checked all 240 train steps and 1000 held-out vector steps in each run.

| Seed | GCS true targets % | Coverage % | Return | `abs(a)>.99` % | Raw disk outside % |
|---:|---:|---:|---:|---:|---:|
| 44 | 45.8333 | 41.4375 | 247.1561 | 0.009375 | 4.347917 |
| 45 | 32.5000 | 29.3437 | 118.1292 | 17.220833 | 28.568750 |

GCS refers to true-target confirmation, not MAC packet delivery. Saturation uses alive-axis count before exploration and environmental projection. BN is not a complete cure for saturation and the short pilot is not evidence of convergence. Do not silently change architecture in the vanilla control.
