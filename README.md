# UAV Network — MATD3 / MASAC baseline V419

V419 corrects the V418 audit findings RTB-01 (FP32 rectangle boundaries) and RTB-02 (busy retry polling). It preserves V418 choices: **pure Zhang/C3 mission reward, complete-policy cutoff evaluation, source-style overlapping DATA/direct ACK, and decode-time desired signal power**. The supplied Zhang paper is IEEE T-IV2024, DOI10.1109/TIV.2024.3352581; Eq.(16) uses MAX.

Keep seed44, 91D observations, XY plus three independently learned HELLO/DATA/ACK powers in0.025–0.1W, route8, eta0, frozen-position PHY per1s tick and no-shield energy preflight. The mission has6 UAVs+GCS,15 targets,10 buildings of110m height,3 blackouts on a1km map, UAV altitude100m. V418 and V417 locks remain immutable ancestry; V419 has its own active lock.

Read the [V419 scenario contract](docs/V419_RTB_FIXES_VI.md), [audit resolution](docs/V418_AUDIT_RESOLUTION_VI.md) and [Installation](docs/INSTALL.md). The maintained entrypoint is [unified_e2e_train_eval_2xt4.py](baselines_clean/unified_e2e_train_eval_2xt4.py); its historical filename does not require two GPUs or two seeds.

```bash
export PYTHONPATH=.:research/zhang_xue/src:baselines/matd3_masac/src
python scripts/maintenance/verify_scenario_lock_v419.py --check
python scripts/maintenance/verify_source_manifests.py --check
python scripts/maintenance/run_baseline_regression_v419.py --output outputs/supported_baseline
```

For every remaining repository test, use `python scripts/maintenance/run_full_regression_v417.py --output outputs/full_cpu`; that runner's filename is retained for compatibility. It freshly collects all tests, preserves failure exit codes and isolates large VRAM allocations. The baseline runner includes all retained selectors and V419 guards.

A real-world scale validation command (switch `--algo masac` for MASAC):

```bash
python baselines_clean/unified_e2e_train_eval_2xt4.py --algo matd3 \
  --mode single_gpu --device cuda:0 --seed 44 --num-envs 1024 \
  --replay-capacity 1000000 --batch-size 2048 --utd 2 \
  --outer-steps 24 --warmup-outer-steps 4 --horizon 1000 \
  --obs-dim 91 --cont-dim 5 --disc-dim 8 \
  --eval-envs 0 --eval-interval 0 --log-interval 4
```

For full-policy evaluation, set `--eval-envs 2 --eval-interval 1000 --eval-horizon 1000 --eval-tail-silent-steps 0` and run at least1000 outer steps. For full checkpoints add `--checkpoint-dir outputs/session --save-full-checkpoint`; large replay snapshots require additional host RAM/disk. `--resume-from` must preserve the experiment contract and source digests. A V418 checkpoint is not an exact V419 session.

Evaluation reports cutoff PDR and unresolved DATA cohorts. Matured PDR is a separate nullable metric; it is never filled with0 simply because a terminal packet is younger than TTL. Training logs label cutoff PDR and pending TTL explicitly.

Historical modes remain unsupported. Original audit suggestions are not all valid fixes: changing MAX/SUM, adding arbitrary A2G losses or temporal cooldown changes the model. FP32 threshold-rounding and historical code-style debt are reported separately. Runtime checks do not establish policy convergence.

Install the pinned GPU runtime with `python -m pip install -r requirements.txt`.
For CPU use `python -m pip install -r requirements/cpu.txt`; optional tracking/plot tools use `python -m pip install -r requirements/extras.txt`.
