# V129 — KIỂM TOÁN TOÀN DIỆN KỊCH BẢN UAV (CHỈ HAI ACTION XY)

**Ngày:** 28-11-2026. **Giai đoạn:** scenario-first; CHƯA mở training/tuning MATD3/MASAC. **Phạm vi:** mã V128 kế thừa nguồn V127/commit `6cdbf6d54acf01b5a6a94454bcf2ba430cc4284a`, sửa lỗi thực sự có RED/GREEN, không đổi hai YAML active hoặc 30 tập tin module `uav_network/algorithms/`. Không tự push GitHub hoặc làm thay đổi nhánh main.

## 1. Hợp đồng khoa học và chuỗi thực thi

Đầu vào: world 1000×1000m, 6 UAV, 15 mục tiêu tĩnh, 400 cell, 5 buildings, 2 blackout areas, GCS cố định (50,50,15) antenna cao 15m. UAV bay ở z=50m **cố định**; tần số môi trường `dt=1s`, horizon=900. Camera nadir radius 50m, Pd=.85/Pf=.03 là **giả định**, not calibrated. DS `m_T,m_F,m_U`, vacuous prior, `mf=me=.8`, confirm threshold .9, ignorance threshold <=.2, raw per-origin counts, SUM cross origins. CPU/GPU tính kinematics v_xy tối đa 15m/s và acceleration 5m/s², kinematic shield. Battery all_depleted.

**Học đúng hai action duy nhất**: `a_xy=(a_x,a_y)∈[-1,1]²` → unit disk projection → 15m/s max → shield → position/energy. Không học: z, speed separately, TX power, Zoom/FoV, camera heading, route selection, HOLD/SEND/PEER categorical. `tx_power_w=0.1`, `enable_tx_power_control=false`. `compact_3` (0=NO_APP_SEND,1=GCS_SEND,2=PEER_SEND) là tầng quyết định *không học* từ local telemetry (controller). NO_APP_SEND không tắt HELLO/DV/control radio. Base PEER dissemination OFF/MULE OFF nhưng GCS multi-hop forwarding vẫn tồn tại. 6 UAV+GCS = 7 radio, không có UAV thứ 7 bay trên cao 15 m.

Sensor measurement: target ground truth chỉ nội bộ generator/reward/metric, không được đưa vào actor/controller. Evidence local của mỗi UAV → dirty entries → network queue → MAC/PHY/ACK/TTL/routing → GCS ledger → DS fusion/confirmation → reward/termination. CPU nhận velocity XY đơn vị m/s; Warp input normalized: phải chuyển đơn vị chính xác qua `step_normalized_xy_2d` khi làm paired parity. Actor canonical raw549+GCS dist1+mask3=553; centralized critic 6×553=3318. V61 *historical* 522 input & earlier learner là integration gate, **không** baseline canonical.

## 2. Kết quả sửa code bắt nguồn từ RED và GREEN

### C39 — Success semantics (thực lỗi logic)

- **Trước**: dù `gcs_tp_latch` (= từng xác nhận) đủ 15, `gcs_tp_active` (= DS hiện tại) chỉ 14, CPU trả `terminated=True`/Warp bit4. Đây là episode dừng quá sớm khi phản chứng vừa xuất hiện.
- **Sửa CPU**: `environment/transition.py` chỉ kết thúc nhiệm vụ khi `np.all(gcs_tp_active[self.true_targets] == 1)` hoặc `all_depleted`. Info thêm `mission_success_contract=current_ds_at_gcs` và phân biệt `mission_success_current_ds`/`mission_success_ever_confirmed`; giữ `gcs_tp_latch` phục vụ reward first-confirmation/ever AUC.
- **Sửa GPU**: trong `_reward_v79`/`mission_v79_kernels.py` kiểm tra `tp_active[e,cid]` thay vì `tp[e,cid]` để tính số mục tiêu hoàn thành. Không thay thuật toán RL, packet stack hoặc sensor parameters.
- **RED CPU thực**: `15 ever, 14 active, terminated True` tại fixture seed44 trên Vast.
- **GREEN GPU thực**: khi `15 ever, 14 active` → `terminal=0 reason=0`; sau bỏ evidence phản chứng `15 active` → `terminal=1 reason=4`, kernel `fdf1973` compiled, đúng source V129. `V129_G07_GPU_ADVERSARIAL_PASS`. Test script: `scripts/gpu/v129_g07_terminal_ds_cuda_contract.py`.
- **Giới hạn**: G07 code contract đã chính xác trên fixture; bản chất DS overconfidence vẫn chờ G01, không đồng nghĩa đã chứng minh success trong tất cả map/seed.

### C103 — Tránh dead action head (thực lỗi action ABI)

- **Trước**: `learners/actor_adapter.py::step_from_policy_action()` nhận `(6,3)` với `power_control="fixed"` và trả full step, âm thầm bỏ chiều RF. Đây là dead learned dimension, trái baseline 2D.
- **Sửa**: fail-closed: fixed TX **chỉ** `(N,2)`; experiment learned RF cũ (không thuộc active scope) **chỉ** `(N,3)` và còn cần flag environment tương ứng. Reject trước khi motion/network/energy side effects.
- **RED thực**: 3D-fixed action được chấp nhận và chạy, 7 phần tử output.
- **GREEN thực**: 3D-fixed ném `ValueError(C103)`; 2D-fixed chạy step t=1 và TX vẫn 0.1W. Test script: `tests/test_v129_c103_c39_scenario_only_two_actions.py`.
- **Không đổi** `uav_network/algorithms/` hay checkpoint baseline. Không tạo learned RF head mới.

### C104 — Stale editable Python install ảnh hưởng giá trị kiểm định (lỗi quy trình nghiêm trọng)

- **RED kiểm thử nhầm nguồn trên Vast**: runner ở cwd V129 vẫn import kernel V125 cũ từ site-packages editable; giá trị terminal y hệt trước sửa, nhầm thành V129 thất bại. Kernel hash `375751f` trong log.
- **Sửa quy trình**: `export PYTHONPATH="$PWD/research/zhang_xue/src:$PWD"`; trước khi claim pass phải in và assert `module.__file__ == correct V129 path`, cùng source hash. Sau đó đúng kernel `fdf1973`, 2-step adversarial PASS.
- **Không xóa hoặc sửa nguồn máy V125** vì cần giữ reproducibility lịch sử. C104 là vấn đề test-environment provenance, không là lỗi simulation physics.

### V61 legacy test integration (không thay baseline)

- Bộ regression đầu sau C103 ghi nhận hai test V61 MATD3/MASAC gửi mặc định `(N,3)` dù fixed TX; đây là đường harness lịch sử, không phải canonical current. Sửa ở `research/zhang_xue/scripts/v61_cpu_actor_learning_gate.py`: khi gọi default fixed-power thì đặt `cfg.continuous_dim=cfg.motion_dim=2` **trước khởi tạo model**, không gọt action 3D lúc step, và từ chối config tùy biến fixed-power nhưng `continuous_dim!=2`. Cả hai integration tests sau sửa đã PASS; không sửa file learner.

## 3. Kiểm toán 104 mã C01–C104

Đọc `outputs/v129_full_scenario_audit/V129_FULL_CONFLICT_REGISTER_C01_C104.{csv,json}` và bản tiếng Việt `.md`. Mỗi ticket có bucket V127 gốc, root cause, anchor tới file thật, trạng thái/chưa đủ chứng minh và hướng xử lý. **104 mã không phải 104 bug đang mở**: 102 là inventory lịch sử V127 (38 code-closed scoped, 31 retired/locked, 3 ABI/contract, 30 cần gate khoa học), thêm C103 confirmed action bug và C104 test infrastructure. Các mã C49,C51,C59,C60,C63,C71,C89 đã được đánh dấu cần kiểm tra lại các giả định đã “retired”. Chỉ đưa ticket code sang `GREEN` khi có test; các giả định science không được “fix” bằng cách tự bịa hệ số.

## 4. Những conflict quan trọng còn lại (không được nói đã giải quyết hết)

| Gate | Conflict nguồn gốc | Hệ quả | Hành động cần nghiệm thu trước freeze |
|---|---|---|---|
| G01 / C04 C66 | Sensor các bước/cùng nguồn phụ thuộc, DS SUM xem độc lập | TP/FP xác nhận quá tự tin | 900-step × nhiều seed/map/rho; hiệu chuẩn corr/cooldown, trace GCS FP/TP; matched CPU/GPU |
| G02 / C23 | Pd .85/Pf .03 không được hiệu chuẩn với mf=me=.8, FoV/resolution | mT không biết độ đáng tin thực | benchmark camera/angle/speed/occlusion, reliability plot và statistical calibration |
| G03 / C13 C20 C32 | Base vs RF khác **đồng thời ba biến** `mac_noise_power_w`, `enable_peer_dissemination`, `enable_data_mule_forwarding`; 12dB/building heuristic | Không quy kết được lợi ích mạng/relay | isolated paired factorial, 900-step Pareto PDR, AoI, energy; sensitivity noise, building loss, RF update interval |
| G04 / C07 C33 C65 | Warp DCF surrogate != UavNetSim SimPy packet-event scheduler; payload/collisions/queue/TTL/ACK khác | claim “mô phỏng UavNetSim” bị reviewer chất vấn | same packet bytes, same contention/backoff, match every event and log deltas |
| G05 / C38 C68 C90 | CPU nhận m/s; Warp normalized controls, float32, event order; shield-only parity | không biết toàn bộ world parity | same seeded world từng tick: XY, DS, GCS ledger, delivery/FP, reward/termination, packet events |
| G06 / C08 C25 C27 C29 | 900-step non-oracle full mission multi maps chưa có | heuristic/learned overclaim | 900-step CPU+Warp >5 unseen maps, controller oracle-taint tests, CI TP/FP/coverage/delivery/energy/AUC |
| G07 / C39 | ever-vs-current success | **CODE FIXED** trên CPU/GPU, chưa calibrate DS/FP | hold contradictory evidence fixtures & scientifically specify success current DS |
| G08 / C11 C26 C42 C103 | actor chỉ continuous XY; `compact_3` nonlearned | claim hybrid learned comm sai | adapter2D FIXED; post-freeze baseline schema/checkpoints and multi-seed training only |

Các thiết kế giữ nguyên **có lý do**: 50m fixed z không cần v_z; XY norm đã điều khiển speed nên không thêm speed head; TX 0.1W chưa có demonstrated Pareto utility nên không học TX; NO_SEND/PEER destination controlled locally; Zoom và Pd(v) chỉ nghiên cứu Phase3, không tự ý thêm. Giá trị 12 dB/building, FOV radius 50m, DS mf=.8 là assumptions, không phải thông số đo của một camera/tòa nhà cụ thể.

## 5. Bằng chứng chạy thực và cách tái lập

1. **V128** đã có 4096×900 GPU no-reset 0 violations (archive V128 được kèm nguyên byte trong ZIP này).
2. **V129 GPU G07:** code `scripts/gpu/v129_g07_terminal_ds_cuda_contract.py`, output trước 15-ever/14-active nonterminal, sau 15-active terminal bit4, kernel đúng source. Đây là adversarial contract fixture, **không phải full-world parity**.
3. **V129 C103 CPU:** RED chấp nhận 3D fixed, GREEN reject 3D và 2D chạy thành công (Vast); test mới bảo vệ no-side-effects.
4. **V129 V61 legacy** hai integration tests sau sửa PASS (MATD3 và MASAC), không chứng nhận algorithm baseline convergence.
5. **V129 4096×900 CUDA** sau sửa C39 PASS, no-reset, seed44 gentle patrol, peak VRAM 2576MiB, 0 safety/overflow/nonfinite/energy-increase/physical violations. Bounded workload only.
6. **Full regression V129**: `682 passed, 6 skipped, 156 subtests passed` trong `99.70 s`, exit 0; source manifest remote 459/459, research 140/140, policy 0 violations trên bản sao V129 (trước các tệp báo cáo mới).
7. **5 test V129 adversarial CPU**: `5 passed` (exit0, 0.32s) trong Vast, độc lập với suite 682; xác minh C103/C39, no extra action và no side effect.
8. **C20 factorial thực mới (CPU)**: seed44,45 ×120 steps ×4 tổ hợp. Base: TP 4/5, Coverage 47.50/47.00%, DATA 578/530. Noise-only: TP 4/3, Coverage 27.25/27.75%, DATA 115/117. PEER+MULE-only bằng base và RF-full bằng noise-only trong hai seed; **không chứng minh PEER vô dụng ở 900-step/adverse topology**. Per-seed trace raw JSONL trên Vast được lưu và hash trong bằng chứng.
9. **C39 GPU hai bước**: source path assert và kernel compile `fdf1973`; `[15 ever/14 active/nonterminal]`→`[15 active/terminated reason4]`.

Log người chạy từ Vast: `/workspace/UAV_V129_SCENARIO_2ACTION_FIXES_20261128/`. Không tự nhận 120KB raw JSONL được sao chép vào ZIP nếu không có tệp thật. `outputs/v129_full_scenario_audit/V129_REMOTE_RAW_LOGS_SHA256.json` là bản kiểm kê hash và đường dẫn tải qua Vast.

**Lệnh tái lập:** chạy từ source root, chắc chắn `PYTHONPATH="$PWD/research/zhang_xue/src:$PWD"` để không dùng editable cũ. Dùng đúng `python scripts/maintenance/verify_source_manifests.py --check`, `python scripts/maintenance/check_project_policy.py --scope full`, `python -m pytest -q tests/ research/zhang_xue/tests/`. GPU `python scripts/gpu/v129_g07_terminal_ds_cuda_contract.py --output outputs/v129_full_scenario_audit/g07.json` và `python scripts/gpu/v121_uninterrupted_cuda_gate.py --scenario research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml --envs 4096 --steps 900 --seed 44 --motion gentle_patrol --output outputs/v129_full_scenario_audit/gpu_4096x900.json`.

## 6. Paper gốc và nguồn giả định

- Zhang et al., IEEE T-IV (2024), DOI `10.1109/TIV.2024.3352581`: multi-UAV search/belief. Không chứng minh mọi thông số của kịch bản hiện tại.
- Zeng et al., IEEE TWC (2019), DOI `10.1109/TWC.2019.2902559`: rotorcraft power model; không đồng nghĩa đo actual aircraft.
- Su et al. (2014), DOI `10.1002/int.21695`; Shafer (2016), DOI `10.1016/j.ijar.2016.05.003`: dependent DS evidence.
- Zhou et al., *UavNetSim-v1*, IEEE ICCC **conference** 2025, DOI `10.1109/ICCC65529.2025.11149314`, upstream `https://github.com/Zihao-Felix-Zhou/UavNetSim-v1`: event-based networking; không mặc nhiên byte/event parity.
- Al-Hourani et al., IEEE GLOBECOM 2014 conference, DOI `10.1109/GLOCOM.2014.7037248`: air–ground radio channel; không đo 12dB/building cho world này.
- Falanga et al. `https://arxiv.org/abs/1804.04811`, Spasojevic et al. `https://arxiv.org/abs/2005.13986`: perception/trajectory coupling, không cung cấp đúng numeric Pd(v) cho sensor của dự án.

## 7. Kết luận và khóa giai đoạn

**Hợp đồng 2 action: ĐÃ SỬA và có bài kiểm tra động.** **C39 CPU/GPU: ĐÃ SỬA và có adversarial GPU PASS.** **4096×900 GPU post-patch: PASS bounded.** **Scenario khoa học: `NOT_FROZEN`** vì G01–G06 vẫn cần hiệu chuẩn/parity/independent seeded mission experiments. G07 code-level đã fix nhưng acceptance scientific còn phụ thuộc G01. Không thay đổi mã learner, hai YAML active hoặc main branch; chưa khởi chạy baseline training. Các lần chạy cũ được giữ riêng theo version, không trộn nhãn V127/V128/V129.
