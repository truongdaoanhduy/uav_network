# V150 — Full source UAV V149 + 48 conflict/risk audit (29/11/2026)

**Đây là gói FULL SOURCE**, không phải chỉ patch. Thư mục `source/` chứa 527 files clean từ V149 trên Sandbox Ubuntu, bao gồm 377 tệp Python, toàn bộ YAML, scripts, core MATD3/MASAC, Warp/UavNetSim và tests. Không chứa private credentials, venv, cache, model checkpoints hoặc W&B/HF tokens.

Đọc theo thứ tự:
1. `reports/FULL_48_FINDINGS_VI.md` — 48 mục riêng, ưu tiên, tình trạng, lý do và source:line evidence.
2. `reports/NEW_VAST_RUNTIME_VI.md` — cấu hình mới và hai GPU train-smoke E1024/B2048/7 optimizer updates.
3. `reports/RESULTS_SUMMARY.json` + `reports/FINDINGS_48.json` — máy đọc được; 527 file hash + AST/YAML scan.
4. `logs/full_cpu_pytest.log` — full CPU: 795 passed, 10 failed, 33 skipped và 201 subtests passed.
5. `logs/gpu/*.json`, `.jsonl`, `.log` — PyTorch+Warp true CUDA MATD3 and MASAC opt-in alpha.
6. `setup/bootstrap_new_vast.sh` — setup --install / verification --verify không chỉnh driver, không tự train.
7. `audit_tools/v150_full_source_analyzer.py` — tái tạo 48 findings và inventory.

**Trạng thái**: V103 scenario SHA 3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5; canonical learner SHA b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135. Không sửa source frozen. GPU smoke PASS không có nghĩa 20k episodes/900-horizon, W&B/HF online, long-run convergence, exact resume hay SimPy MAC equivalence đã PASS.

### Tổng hợp 10 test FAIL của full CPU suite
- 4 tests lịch sử đòi chính xác 30 Python modules thay vì 34 có optional extension hiện hành (V122, V123, V127, V132).
- 2 tests V128 đòi read-only outputs V127 pilot/registry bị exclude trong source archive.
- 1 test V137 đòi missing reports/V136_FROZEN_SOURCE_LINEAGE_SHA256.json.
- 3 tests project-policy fail do 5 runner GPU >500 source lines (V140,V141,V145,V147,V149).
=> Các lỗi này là regression/packaging/policy, **không được tự coi là physics hoặc training bug**. Lưu log traceback gốc để phân biệt.

### Vast mới
- Ubuntu22.04, RTX3060 12GiB, driver550.120, CUDA Toolkit12.4, Python3.10.22.
- Venv riêng đã được tạo trên Vast `/workspace/uav_network_v149_audit/.venv`: torch2.7.1+cu118, warp1.18.0+cu12, numpy2.2.6, SimPy4.1.2, W&B, huggingface_hub; `pip check` PASS.
- Source đang ở `/workspace/uav_network_v149_audit/source`; script bootstrap verify đã chạy PASS.
- Env **không có** WANDB_API_KEY hay HF_TOKEN: chưa upload online. Không ghi token vào ZIP/Git.

### Dùng lại trên Vast khi thuê máy mới
Giải nén ZIP, `cd` vào thư mục có `source/` và `setup/`, ví dụ:

```bash
export UAV_REPO_DIR="$PWD/source"
export UAV_VENV_DIR=/workspace/uav_network_v149_audit/.venv
bash setup/bootstrap_new_vast.sh --install
bash setup/bootstrap_new_vast.sh --verify
```

Sau khi `--verify` PASS mới chạy các test GPU nhỏ; KHÔNG dùng training results 8-step làm benchmark convergence. Script không chạy training tự động. Không cài generic `warp-lang==1.18.0` PyPI CUDA13 trên driver R550; cài binary +cu12 đã pin trong requirements.txt.

### Nguồn phương pháp
- NVIDIA Warp installation: https://nvidia.github.io/warp/stable/user_guide/installation.html
- Time limit semantics: https://proceedings.mlr.press/v80/pardo18a.html
- UavNetSim reference: https://github.com/EdwardS201/UavNetSim-v1

### Giới hạn tính đầy đủ
Quét hết file và kiểm thử các luồng nêu trong logs không thể chứng minh không tồn tại các lỗi trong mọi trạng thái, seed, GPU, thời gian dài hoặc đường truyền ngoài. 48 mục bao gồm confirmed, risk, limitation và unverified; **không phải 48 lỗi runtime đã được chứng minh**.
