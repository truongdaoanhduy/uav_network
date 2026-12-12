# V283 — Đổi action XY từ desired velocity sang Zhang (2024) force control

**Ngày:** 2026-12-06. **Paper gốc:** Boquan Zhang, Xiang Lin, Yifan Zhu, Jing Tian, Zhi Zhu, *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, IEEE TIV 9(2), 3827–3842, DOI: <https://doi.org/10.1109/TIV.2024.3352581>.

**Nhánh code:** `experiment/v283-zhang-force-xy-hybrid-20261206`, phát triển từ V282 commit `4c8e2af`, không thay `main` hoặc nhánh V282.

## 1. Bằng chứng chính xác từ PDF gốc, không suy đoán

- **Phương trình (1), trang IEEE 3830 (PDF page 4), mục III.2 UAV Model:** input của mỗi UAV là **vector lực điều khiển** `F_{i,t}` (hai thành phần `Fx,Fy`), khối lượng giả lập **m=1**; tốc độ mới `v_{t+1} = [clip(||v_t+F_t/m * Δt||,vmin,vmax)/||v_t+F_t/m * Δt||] * (v_t+F_t/m * Δt)`, tọa độ mới `u_{t+1}=u_t+v_{t+1} Δt`. Đó là **kiểm soát lực/gia tốc**, KHÔNG phải actor đoán trực tiếp vận tốc đích.
- **Mục IV.B, trang IEEE 3832 (PDF page 6):** action space continuous theo động lực Eq.(1); DS `m(U),m(F)` đọc ở ô hiện tại, vị trí, vận tốc, vị trí tương đối UAV, thông tin no-fly zone đã quan sát.
- **Fig.3, trang IEEE 3834 (PDF page 8):** hai đầu ra của Actor là lực trong trục X và Y; paper có Noise Net. **Đây là DCDDPG**, không phải MATD3.
- **Bảng II, trang IEEE 3836 (PDF page 10):** `vmax=50` theo đơn vị độ dài/thời gian của paper, `cell_length=50`; **không có Fmax/amax hay mass ngoài việc m=1** được ghi ở bảng, nên không thể khẳng định paper đã dùng `amax=5` của mình.

## 2. So sánh với source V282: khác cái gì

| Tính chất | V282 | Zhang Eq.(1) | V283 |
|---|---|---|---|
| Action learnable XY | 2 scalar | 2 scalar `Fx,Fy` | 2 scalar `Fx,Fy` |
| Ý nghĩa | desired velocity `v_target=15 * decode(a)` | force `F/m` thay đổi vận tốc | `F=m*a_max*radial_clip(a)`, `m=1`, `a_max=5` |
| Action a=(0,0) tại v=(10,0) | phanh về (5,0) sau 1 s | giữ (10,0), không có lực khác | giữ (10,0) ở **nominal candidate** |
| Action (0.5,0) tại v=(10,0) | target velocity 7.5 -> deaccel | v_new = v_old + F Δt | F=(2.5,0) N, v_nominal=(12.5,0) |
| Clip | giới hạn dv và v norm | clip `||v||` theo `[vmin,vmax]` | clip `||v||<=15`, `||dv||<=5` |
| Executed action | 66-candidate Safety Shield | paper dùng penalty va chạm | 66-candidate Safety Shield **giữ nguyên**; có thể sửa nominal force trajectory |
| Learned MAC | `SILENT/GCS/PEER` từ hybrid MATD3 | không có | giữ `SILENT/GCS/PEER` từ V282 |

**Điểm không parity:** `a_max=5 m/s²` và `v_max=15 m/s` của kịch bản V275 khác Zhang `vmax=50`; Zhang không định nghĩa Fmax trong Bảng II. V283 lựa chọn rõ `Fmax=m*a_max=5 N` và **radial clip** normalized action đảm bảo giới hạn vector gia tốc; đó là chuẩn hóa do kịch bản hiện tại yêu cầu, không lấy từ paper. `vmin` ngầm bằng 0. Kết quả v_nominal theo Eq.(1), **v_executed** còn đi qua external shield, nên không claim đã tái hiện Dynamics/Reward/Architecture 100% của Zhang.

## 3. Những gì đã thực sự sửa, những gì không sửa

- `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py`: thêm opt-in `GPUWorldV80Params.zhang_force_action=False`. Khi bật, fail-closed nếu cấu hình V215 disk/penalty hay V218 accel cũ khác0; nội suy `accel_mode=3`. Mặc định vẫn velocity để bảo vệ runs cũ.
- `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py`: nhánh **force mode3** `F=m*a_max*radial_clip(tanh_xy)`, `v_nominal=speed_clip(v_old+F/m*dt)`. Không thay 66 candidates/kinematic Shield, MAC, DS, Pd/Pf, 40 targets hay reward.
- `scripts/gpu/run_v283_zhang_force_learned_comm.py`: launcher mới **luôn bật force**. Kế thừa scenario và learned MAC từ V282; không cho truyền flag `--zhang-force-action` từ launcher V282 để tránh gán sai provenance.
- `scripts/gpu/run_v81_real_rollout.py`: thêm `--zhang-force-action`; chỉ dùng với learned-MAC Zhang-local55 MATD3. JSON ghi rõ `baseline_mode=zhang55_force_hybrid_learned_comm`, `action_semantics=zhang_2024_force_xy_eq1_m1_bounded_Fmax_m_a_max`; giữ state/action dim và replay FP32, không resume checkpoint velocity cũ.
- `scripts/gpu/episode_metrics_v87.py`: truyền force-flag vào cả **validation** và **heldout**; JSON eval ghi `world_params_zhang_force_action=true` để chống train/test action semantic mismatch.
- Actor còn là MATD3 với `2 tanh XY + 3 masked categorical` learned MAC. Không chuyển sang DCDDPG critic-local/NoiseNet hay thay reward khi người dùng chỉ yêu cầu *action*.

## 4. Kết quả thực tế CUDA/CPU, với bằng chứng nguyên bản

- **Unit CPU**: TDD red→green cho action zero force giữ quán tính, action dương/tham số nửa lực, điều khiển đường chéo đúng radial limit, randomized 35×6 action samples pass `||v||<=15`, `||dv||<=5`; kiểm tra không ảnh hưởng V282 default; fail-closed khi force và V218 cũ được yêu cầu đồng thời. **CUDA**: chạy trực tiếp Warp `_candidate_v80` đối chiếu với NumPy closed-form Eq.(1).
- **CPU runner E3×6 steps, 2 heldout episodes**: PASS, train/test đều force true, MAC learned, không pooling.
- **Sandbox targeted regression**: **109 passed, 11 skipped, 1 deselected**, exit0. Một test lịch sử `test_v218_accel_semantics.py::test_unmodified_vanilla_algorithms_and_scenario_sha` có assert SHA **đã stale ở V282**: SHA canonical baseline trước V283 và hiện tại cùng `4d42dbc731b7...`, khác hard-coded 2019... source test `b2aa899fc393...`. **Không thay canonical algorithm để lách test**.
- **Vast RTX3060 GPU:** test source/new action 11 passed (có 2 deselected integration CPU); CUDA physical kernel verified. **Pilot FP32 cùng ngân sách V282**: 32 env, 140 vector steps, learning starts256, batch128, updates-per-step4 => **532 updates**, seed44, replay 4096 compact FP32, `integration_pass=true`, `safety_gate_pass=true`. Heldout seed55: 8 episodes×1000; train và heldout đều `zhang_force_action=True`.

| Metric | V282 velocity + learned MAC | **V283 force + learned MAC** |
|---|---:|---:|
| GCS target delivery, heldout8 | 18.125% | **17.1875%** |
| UAV area coverage, heldout8 | 23.96875% | **25.21875%** |
| Return, heldout8 | -132.4146 | **-135.7749** |
| Tanh `|tanh(z)| > 0.99` tại optimizer update532 | 99.34896% | **100.0%** |
| Mean abs pre-tanh at update532 | 7.4254 | **7.0847** |
| Comm actions SILENT/GCS/PEER | 19855/5381/1644 | **20926/4539/1415** |
| Braking-margin warnings, training 32×140 | 277 | **282** |
| Physical collisions (boundary/building/pair), training | 0/0/0 | **0/0/0** |
| Full40 target success, heldout8 | 0/8 | **0/8** |
| Fatal safety failure, heldout8 | 0/8 | **0/8** |

**Hạn chế:** Đối chiếu duy nhất một seed, 532 optimizer updates, không có completed training episode (140<1000) và heldout chỉ 8 episodes. Không chứng minh lực tốt hơn velocity; tanh saturation **chưa được khắc phục**. Xu hướng coverage tăng nhẹ, delivery/return thấp hơn nhưng không có khoảng tin cậy đủ. Có thể tăng breaking warnings do lực kéo giữ quán tính, cần ablation thêm, không kết luận nhân quả từ chênh 5 cảnh báo.

## 5. Tái hiện

Đã có `requirements.txt` cài trên Vast tại `/workspace/.venv-v280-audit`, không cần cài lại nếu chưa xóa instance.

```bash
export PYTHONPATH=.:src:research/zhang_xue/src
/workspace/.venv-v280-audit/bin/python scripts/gpu/run_v283_zhang_force_learned_comm.py \
 --algorithm matd3 --allow-experimental-physics \
 --world-device cuda:0 --learner-device cuda:0 \
 --envs 32 --steps 140 --batch-size 128 --learning-starts 256 \
 --replay-backend cuda_compact_fp32 --replay-capacity 4096 \
 --updates-per-step 4 --log-interval 35 --forensic-optimizer-log \
 --seed 44 --eval-episodes 8 --eval-seed 55 \
 --output /workspace/v283_gpu_force_e32_s140_seed44_eval8.json
```

Evidence: `docs/V283_EVIDENCE/v283_gpu_force_e32_s140_seed44_eval8.json` (run, heldout), `.optimizer.jsonl` (532 optimizer records), `.progress.jsonl` (steps/safety). SHA-256 `MANIFEST.sha256`. Đã xác nhận bytes Vast→Sandbox SHA256 khớp.

**Không phải kết luận baseline Q1/A*:** Cần chạy 20K episodes nhiều seeds, học phản ứng với local DS và communication, tách phần Zhang-original action/observation khỏi những đóng góp mới và xem xét vấn đề tanh collapse. Không đổi tiêu chuẩn bài toán/độ khó nhằm làm đẹp kết quả.
