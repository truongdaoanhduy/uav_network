# V160 — Tái hiện kiểm toán không làm thay đổi kịch bản hoặc huấn luyện chính thức

**Giải nén ZIP.** ZIP chứa `source/` với 664 tệp thuộc Git (gồm 2 manifest), `reports/`, `evidence/`. Chỉ dùng source kèm gói, không cần `../reports` từ V158 hoặc `.git`.

```bash
cd source
export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src:$PWD/scripts/gpu"
python scripts/maintenance/verify_source_manifests.py --check
python scripts/maintenance/check_project_policy.py --scope full
python -m pytest -q
python scripts/gpu/v157_launch.py --algorithm both --episodes 20000 --steps 1000 --offline-ok
# dry-run, KHÔNG khởi động training. Thêm --execute chỉ khi chủ động muốn training thật.
python scripts/gpu/v158_scenario_cpu_e2e.py --seed 44 --mode patrol --output /tmp/cpu_v157_default.json
python scripts/gpu/v158_scenario_cpu_e2e.py --seed 44 --mode patrol --stop-and-wait --output /tmp/cpu_stopwait_EXPERIMENTAL.json
python scripts/gpu/v158_scenario_cpu_e2e.py --seed 45 --mode stationary --output /tmp/cpu_battery.json
```

**Trên GPU với NVIDIA Warp/PyTorch thích hợp**:
```bash
python scripts/gpu/v98_warp_4096x900_endurance_gate.py \
 --scenario research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml \
 --envs 4096 --steps 1000 --seed 46 --device cuda:0 --motion gentle_patrol \
 --output /tmp/warp_v160_e4096_step1000.json
```
Tên file script có `900` vì lịch sử nhưng JSON sau V158 ghi gate đúng `E4096_STEP1000`. Không diễn giải `total_world_transitions=4096000` là *số active transitions*, vì runner có thể gọi step không tác động vào done worlds. CUDA peak VRAM chỉ theo torch allocator, không bao gồm Warp.

**Đường learner V147/V149:**
`evidence/gpu/actor_learner_xy2_smoke.py` là probe standalone có source-root Vast trong code; khi chạy máy khác cần sửa `B=` đến gốc thư mục chứa `source/` trước khi chạy, không được dùng làm script official training. Log là bằng chứng một bước update; không có claim hội tụ.

**Chênh lệch MAC:** CPU baseline mặc định cho phép nhiều E2E DATA đang pending, Warp dùng stop-and-wait 1 per dst. Opt-in CPU đóng gói có thể chạy sensitivity; KHÔNG ghi thành đẳng thức UavNetSim upstream packet parity. Upstream reference tại https://github.com/EdwardS201/UavNetSim-v1/tree/64bc3a2424f2976418731ee94f9a8fd3e8810b22

**Bằng chứng trước và sau:** đọc `reports/V160_SCENARIO_AUDIT_ROOTCAUSES_VI.md`, `reports/V160_FINAL_VERIFICATION.json`, `reports/V160_COLD_EXTRACT_VERIFIED.json`; log `.exit` và per-file SHA256 trong `ZIP_MEMBER_SHA256.json` phân biệt test lỗi thực với harness/manifest.
