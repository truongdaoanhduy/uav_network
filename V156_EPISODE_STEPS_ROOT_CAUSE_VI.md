# V156 — Kiểm toán toàn trình và thống nhất cách gọi step (29/11/2026)

## Kết luận: 900 và 1.000 step khác nhau vì cấu hình runtime, không phải đổi đơn vị

1. **V103 YAML:** `research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml` chứa `safety_horizon_s: 900`. Cấu hình yêu cầu `dt_s=1.0`, nên giới hạn 900 giây tương ứng **900 lần gọi step của mỗi môi trường**.
2. **V151 launcher cũ:** `scripts/gpu/v151_launch.py` mặc định `--episode-steps=1000`. Một cờ explicit `--episode-steps 1000` cũng được dùng trong lệnh chạy thật trên Vast.
3. **V151 runner cũ:** trước V156, `scripts/gpu/run_v151_episode_rollout.py` lấy `args.horizon=args.episode_steps` từ CLI rồi truyền vào `GPUWorldV80Params.from_yaml(..., horizon=1000)`. Đây là **runtime override**; hash file YAML vẫn là hash của V103 900 step mặc dù mô phỏng đang dùng giới hạn 1.000.
4. **CPU:** `environment/transition.py` tăng `self.t` một lần sau mỗi `env.step()`, rồi `truncated = (not terminated) and (self.t >= cfg.safety_horizon_s)`. **Không thấy lỗi off-by-one 899/900** trong test V156.
5. **Warp:** kernel tiến hành kiểm tra giới hạn `params.horizon` theo `episode_step`. Do lệnh V151 thay `params.horizon` thành 1000 nên dữ liệu H1000 không còn là cùng experiment với YAML H900.

### Cách gọi thống nhất

| Tên người dùng | Nghĩa |
|---|---|
| **step** | 1 lần môi trường cập nhật chuyển động, cảm biến, mạng, pin và reward, tương ứng 1 giây mô phỏng trong V103 |
| **episode steps** (`--episode-steps`) | Giới hạn step của mỗi episode, chuẩn V103 là **900** |
| **vector step** (`--steps` trong runner) | 1 lượt đồng thời cập nhật tất cả môi trường; 1 vector step với 1.024 môi trường tạo 1.024 transition |
| **training episode** | Một episode hoàn tất theo thành công/hết pin/lỗi an toàn hoặc đạt step tối đa; số step thực tế có thể nhỏ hơn 900 |

**Lưu ý:** tên `horizon` còn tồn tại **nội bộ** trong dataclass/kernels nhằm giữ tương thích ABI, không phải cờ người dùng bắt buộc. Trong V156, `--horizon` legacy bị ẩn khỏi help và nếu được dùng phải khớp YAML; không thực hiện override vật lý.

### Bản vá V156 (không đổi phương trình mô phỏng, không đổi thuật toán)

- `scripts/gpu/v151_launch.py`: mặc định lấy số step từ YAML, không còn mặc định 1000; fail trước `--execute` khi user yêu cầu 1.000 step với YAML 900.
- `scripts/gpu/v155_cli/v151.py`: runner trực tiếp cũng lấy step từ YAML và cấm `--scenario-set` thay đổi freeze; `args.horizon=None` để cho Warp tải trực tiếp giới hạn từ YAML.
- `scripts/gpu/v156_step_contract.py`: một hợp đồng chung, đòi `dt_s=1.0`, giới hạn dương nguyên, và exact equality giữa YAML với CLI.
- `tests/test_v156_step_contract.py`: kiểm tra mặc định 900, explicit 900, từ chối 1000/override, kế hoạch MASAC và MATD3, CPU dừng đúng step3/4 dưới giới hạn thử.
- `SOURCE_SHA256_MANIFEST.json`: tái sinh theo source version mới. **Giữ nguyên byte** file scenario V103 và thuật toán canonical MATD3/MASAC.

### E2E CPU chạy lại từ đầu — seed 44,45,46,47

4 lượt CPU **900 step** thật đã chạy lại độc lập trong V156 (không lấy kết quả cũ làm kết quả mới), toàn bộ **PASS**. File JSON/JSONL/log/exit nằm dưới `evidence/cpu/`.

Thử nghiệm CPU đứng yên H1000 seed45 **kết thúc ở step 981 vì hết pin** (`termination_reason=2`), không phải vì đủ 1000 step. Ở mốc 900, kiểm thử CPU đứng yên cho battery thấp nhất ~14.857,66 J. Kết quả GPU stationary V154 ở cùng mốc ~14.857,7 J (log **tái sử dụng**, không phải GPU chạy lại trong V156). Thời điểm kết thúc của MASAC còn phụ thuộc chính sách bay và không thể ngoại suy từ stationary.

### Bảo vệ tính khoa học

- **V151 Vast đang chạy H1000** là một run khác V103 H900; không thể gắn nhãn paper-comparable H900 chỉ dựa trên SHA YAML. Giữ nguyên run cũ, không kill/restart/mutate.
- Sự thay đổi step có thể làm khác tần suất reset, phân phối dữ liệu replay, tổng reward, chỉ số AoI, pin và tỷ lệ hoàn tất mục tiêu.
- **GPU V156 mới:** 8 env x 900 step = 7.200 transition trên RTX 3060 **PASS** (16,405 giây, zero unsafe/overflow/nonfinite/reward-ledger mismatch); xem `evidence/gpu/warp_e8_step900.json`. **34 GPU/device test SKIP trong pytest vẫn là SKIP**. V154 trước đó có gate 4.096 env x 900 step trên Warp, nhưng đây là bằng chứng cũ được tái sử dụng, không phải chạy mới.
- **Exact full CPU-Warp packet/event parity và identity với UavNetSim gốc vẫn là OPEN**, các bài kiểm thử phạm vi nhỏ không đủ để tuyên bố tương đương hoàn toàn.
- Nghiên cứu giai đoạn này giữ **XY2 (chỉ 2 action)**; không thêm TX power/relay/communication action, không training lại trong V156.

## Hướng dẫn kiểm chứng

Trong thư mục `source/`:

```bash
export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
python scripts/maintenance/verify_source_manifests.py --check
python scripts/maintenance/check_project_policy.py --scope full
python -m pytest -q --disable-warnings
python scripts/gpu/v151_launch.py --algorithm both --offline-ok
python scripts/gpu/v151_launch.py --algorithm masac --offline-ok --episode-steps 1000  # MUST exit 2
python scripts/maintenance/v154_scenario_lock_preflight.py --algorithm masac --episode-steps 900
```

**Chưa khởi chạy training mới.** `v151_launch.py` chỉ in kế hoạch khi không truyền `--execute`.

## Kết quả hồi quy cuối (source V156 commit 982786c)

- **Full pytest:** 875 passed, **0 failed**, 34 skipped, 202 subtests passed, 80.56 giây; log `evidence/full_repo/pytest.log`, exit 0.
- **Source manifests:** 649 hashes chính + 142 hashes nghiên cứu PASS; project policy 651 file / 0 vi phạm.
- **GPU live RTX3060:** 8 x 900 PASS, 0 failure, 0 overflow, 0 NaN, 0 mismatch reward components; seed44, gentle_patrol.
- **Lưu ý nguyên nhân lỗi test tạm thời:** nhánh worktree ban đầu thiếu evidence V127/V136 và manifest mới, sau đó cache `__pycache__` còn absolute path cũ khi chuyển thư mục. Đã phục hồi provenance, tái tạo manifest và xóa bytecode stale; full test cuối PASS. Không thay đổi physics để khắc phục lỗi packaging.
