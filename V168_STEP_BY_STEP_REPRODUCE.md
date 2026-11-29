# V168 — Tái hiện từng bước

1. Checkout GitHub source branch experiment/v168-independent-v167-conflict-audit-20261130, commit f6d400cb4ddbf55ded4301f3dc8cac9a8f9a9a81, hoặc giải nén ZIP V168 vào một thư mục sạch không có Git.
2. Dùng Python có numpy, PyTorch và NVIDIA Warp. Đặt PYTHONPATH gồm root, research/zhang_xue/src và scripts/gpu.
3. Chạy python scripts/maintenance/verify_source_manifests.py --check (root707, research144), python scripts/maintenance/check_project_policy.py --scope full (709 files,0 violations).
4. Chạy python -m pytest -q. Kỳ vọng 1023 passed,34 skipped,203 subtests passed,0 failed. Hai full log máy Ubuntu và một full cold extract trong evidence/pytest hoặc evidence/release.
5. Chạy python -m pytest -q tests/test_v167_hardening_and_parity_guards.py tests/test_v168_seed_and_rf_numeric_boundary.py tests/test_v166_*.py. Kỳ vọng 71PASS (với hai file V166).
6. Original UavNetSim pinned source commit c2703f24eb58cdb557a5f67ded5c7b0368a964ed, SimPy4.1.1: chạy scripts/gpu/v163_original_simpy_packet_event_probe.py --upstream [PATH] --case single_312 --seed 44 --output original.json; lặp single_1024/collision_312/ack_loss_312. Dùng v165_original_simpy_ttl_nodecount_matrix.py extra radios0/4 và v163_original_full_simpy_a2a_trace.py seeds44/45/46 3UAV duration2sec. Kết quả raw trong evidence/upstream.
7. Vast RTX3060: python scripts/gpu/v112_adverse_action_stress_gate.py --scenario research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml --envs 1024 --steps 1000 --seed 44 --device cuda:0 --mode boundary_push --output stress.json (lặp command_churn, random_exploration).
8. Vast: python scripts/gpu/v98_warp_4096x900_endurance_gate.py --scenario research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml --envs 4096 --steps 1000 --seed 46 --device cuda:0 --motion gentle_patrol --output e4096.json. Tên script chứa 900 lịch sử nhưng số bước thực được truyền tường minh là1000.
9. Vast: python scripts/gpu/v161_training_path_smoke.py --device cuda:0 --envs 8 --eval-episodes 4 --seed 44 --output learner.json. Chỉ hai critic updates / algorithm, KHÔNG phải training hội tụ.
10. Chạy python scripts/gpu/v157_launch.py --algorithm both --episodes 2000 --steps 1000 --seed 44 --offline-ok để dry-run không tạo runs_dir. Lệnh có --execute sẽ train thực, không dùng nếu không chuẩn bị đủ Vast CPU RAM, quota và công suất GPU.
11. SHA outer ZIP được lưu cùng .zip.sha256 và mọi thành viên được ghi trong ZIP_MEMBER_SHA256.json. Reports V168_MACHINE_FINAL_GATE.json và V168_54_ISSUE_REGISTER.json là đầu mối kiểm toán máy.
12. Tất cả thay đổi N001–N009 ở nhánh V168, frozen YAML/learner pin 6/6 giữ nguyên. Không xóa các raw logs thất bại trước khi vá vì chính chúng là bằng chứng.
