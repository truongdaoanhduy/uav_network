# V150 REAL GPU VALIDATION — NEW VAST 2026-11-29

GPU RTX3060 12GiB, CPU 12 threads, host RAM31GiB (0 swap), disk32GiB; Driver550.120, NVCC12.4. Dedicated Python3.10 venv with PyTorch2.7.1+cu118 and Warp1.18.0+cu12. GPU smoke and pip check PASS.

## Real PyTorch+Warp learner tests

- MATD3: V84_ROLLOUT_COMPLETED, 1024 parallel envs, batch 2048, 8 vector steps, 7 real learner updates, time 40.272s.
  - torch peak allocated {'cuda:0': {'max_allocated': 444658688, 'max_reserved': 503316480}} (does not include separately managed Warp memory); safety summary {'boundary_collision': 0, 'building_collision': 0, 'uav_pair_collision': 0, 'braking_margin_warning': 0, 'invalid_action': 0, 'pair_2step_lookahead': 0}
  - JSON SHA256 61f8d5aa3b98d3d89d3c1d643c37440b5b9ecedd84c7bb86d35d51d23a5c97e1
- MASAC_V149_MASKED_ALPHA: V84_ROLLOUT_COMPLETED, 1024 parallel envs, batch 2048, 8 vector steps, 7 real learner updates, time 3.236s.
  - torch peak allocated {'cuda:0': {'max_allocated': 489398784, 'max_reserved': 555745280}} (does not include separately managed Warp memory); safety summary {'boundary_collision': 0, 'building_collision': 0, 'uav_pair_collision': 0, 'braking_margin_warning': 1, 'invalid_action': 0, 'pair_2step_lookahead': 0}
  - JSON SHA256 c466f019d764e4b6a6fa3388f3de35d98c715384a436a980fc693db9bc9377b9

## Required distinction
Learning starts overridden to 2,048 transitions to force several optimizer updates within 8 vector steps. Official config remains 131,072; never use these scores as evaluation or convergence claims.
W&B/HF packages installed but WANDB_API_KEY/HF_TOKEN are absent, so no cloud upload or online canary has run.

## Reproducing
Execute setup/bootstrap_new_vast.sh --verify against source on the same class of host; see logs/gpu for raw logs, checksums, JSON, and README.

## GPU drivers
Do not apt install NVIDIA driver inside Vast. Use the +cu12 NVIDIA Warp wheel on R550. Official reference: https://nvidia.github.io/warp/stable/user_guide/installation.html.