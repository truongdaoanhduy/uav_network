# V162 — step-by-step runbook

**Frozen original** `scenario-v157-v160-frozen-20261129` → `2becd5ebfc2b7804abf0c6807faf22cdd0f2600f`. **V162** separate branch `experiment/v162-upstream-parity-heldout-init-20261129` → `e7bdc2ddcf3282da9a544a80d7455f4b23c16a4a`. V162 does not change V157 YAML or the canonical learner.

## 1. Kiểm tra sau khi giải nén ZIP (không cần .git)

```bash
cd source
export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src:$PWD/scripts/gpu"
python3 -m compileall -q .
python3 scripts/maintenance/verify_source_manifests.py --check
python3 scripts/maintenance/check_project_policy.py --scope full
python3 -m pytest -q
```

Expected Ubuntu: **922 passed, 34 skipped, 203 subtests passed**. 34 skips vẫn là các bài CUDA/opt-in chưa chạy bằng full pytest Ubuntu; GPU test riêng đã có log trong evidence.

## 2. Tái lập lỗi và vá

- Original V161 `scripts/gpu/episode_metrics_v87.py` constructor ở ngoài CUDA ScopedStream; `tests/test_v162_heldout_init_stream_and_upstream_airtime.py` gives **1 failed, 2 passed** before code patch.
- V162 wraps **constructor** in the active borrowed torch stream, matching V161 wrapping of step; postpatch **3 passed**.
- V161 legacy test used textual substring and incorrectly counted `world.step()` in a comment. V162 changes this test to AST-based call counting/inside-ScopedStream verification. Original full-suite false-positive failure was saved, not rewritten.

## 3. CPU 1km scenario E2E

```bash
python3 scripts/gpu/v158_scenario_cpu_e2e.py --seed 44 --mode patrol --output /tmp/v162_cpu_s44.json
python3 scripts/gpu/v158_scenario_cpu_e2e.py --seed 45 --mode stationary --output /tmp/v162_cpu_s45.json
python3 scripts/gpu/v158_scenario_cpu_e2e.py --seed 47 --mode aggressive --output /tmp/v162_cpu_s47.json
```

Stationary expected ends at step 981 because all six batteries depleted, not because horizon1000 was ignored. CPU log JSON has separate `data_enqueued_gcs` and `data_delivered_gcs`.

## 4. Vast RTX3060 GPU: stream, learner, large parallel scenario, MAC cleanroom

Use an installed environment with NVIDIA Warp and PyTorch; verified on Vast RTX3060, Warp1.18, PyTorch2.7.1:

```bash
python3 scripts/gpu/v161_training_path_smoke.py \
  --envs 8 --eval-episodes 8 --seed 44 --device cuda:0 --output /tmp/v162_gpu_heldout.json

python3 scripts/gpu/v98_warp_4096x900_endurance_gate.py \
  --scenario research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml \
  --envs 4096 --steps 1000 --seed 46 --device cuda:0 --motion gentle_patrol \
  --output /tmp/v162_gpu_4096_1000.json

for n in 2 4 6; do
  python3 scripts/gpu/v98_simpy_vs_warp_mac_parity.py \
    --nodes "$n" --envs 32 --chunks 40 --device cuda:0 \
    --output "/tmp/v162_mac_cleanroom_${n}.json"
done
```

**Warning:** historical script name has `900` but flags execute 1000 steps. Cleanroom DES **is not** real upstream SimPy UavNetSim-v2 packet-event parity. 4096×1000 calls are **world-step calls**, not 4.096M guaranteed nonterminal transitions.

## 5. Đối chiếu upstream source đã pin commit

```bash
git clone https://github.com/Zihao-Felix-Zhou/UavNetSim.git /tmp/expected-uavnetsim
git -C /tmp/expected-uavnetsim checkout c2703f24eb58cdb557a5f67ded5c7b0368a964ed
python3 tools/v162_upstream_source_parity.py \
  --upstream /tmp/expected-uavnetsim --project source \
  --output /tmp/v162_upstream_compare.json
```

The tool lives in top-level `tools/` of the ZIP, not inside `source/` and imports upstream numeric config. Upstream 1024B data frame airtime is 4328µs (4.328ms), *not* 4.328µs. Upstream noise differs from literal frozen YAML in ~8e-16 relative precision, not bit-identical.

## 6. Training pilot (NOT executed as part of this artifact)

V157 launcher locks E1024/B2048/CPU R500K and pretrained controller structure. CPU-only FP32 replay 500,000 holds ~488.28 vector steps with E1024 (less than a complete 1000-step synchronized episode). Compare algorithms fairly by env transitions/learner updates, not solely completed episodes. For Pilot, monitor `critic_loss`, `actor_grad_norm_l2`, `critic_grad_norm_l2`, MATD3 action saturation, MASAC `alpha_mean`, heldout discovery/delivery/coverage/AoI and network losses. **Do not blindly run `--execute`** without checking Vast budget, HuggingFace/W&B auth and separate artifact paths. No 2000-episode or 5-seed training claim is included.
