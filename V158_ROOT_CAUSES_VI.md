# V158 — KIỂM TOÁN E2E KỊCH BẢN UAV, NGUYÊN NHÂN CONFLICT VÀ CHỨNG CỨ
Ngày 29/11/2026; nhánh nguồn riêng `experiment/v158-final-scenario-cold-e2e-20261129`; nền V157 `b0c5012f018f2a45d3c204140c27e740aaf56cde`.

## I. Ranh giới và nguyên tắc chứng minh

Chỉ kiểm toán **môi trường/kịch bản UAV** và hợp đồng tạo báo cáo; KHÔNG chạy thêm MATD3/MASAC training, không đổi actor/critic, không thêm action, không chỉnh kernel mô phỏng hoặc YAML frozen, không can thiệp tiến trình MATD3 đang chạy trên Vast. Kiểm tra gồm CPU event-driven MAC thực, NVIDIA Warp CUDA, phép kiểm hash, fail-closed config, bản sao nguồn độc lập, kiểm thử hồi quy nhiều lượt, cold-extract ZIP.

**Kịch bản V157**: 6 UAV + 1 GCS cố định, map1000×1000m, 15 target tĩnh, belief grid20×20, UAV z50m, 1step=1s, tối đa1000step/episode, DS-only, TX0.1W cố định, PEER dissemination OFF, learned continuous XY2. Config YAML SHA256 `8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530`. Canonical learner SHA256 `b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135`. Gốc V103 900step SHA256 `3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5`. Frozen scenario only changes `safety_horizon_s` V103 900→V157 1000.

## II. Các lỗi và xung đột có bằng chứng trực tiếp

### C01 — Test thất bại khi chuyển source sang thư mục mới (CONFIRMED, FIXED)

- **Triệu chứng thực tế**: lượt full pytest đầu trên bản copy độc lập: 881 PASS, 1 FAIL, 34 SKIP, 202 subtests. `tests/test_v137_benchmarl_curve_protocol.py::test_exact_frozen_algorithms_scenarios_33` báo `FileNotFoundError` cho `../reports/V136_FROZEN_SOURCE_LINEAGE_SHA256.json`.
- **Nguyên nhân gốc**: mã test dùng `ROOT.parent/reports/...` (phụ thuộc cấu trúc ngoài repository), không có bằng chứng SHA trong source khi clone; không phải lỗi vật lý/thuật toán.
- **Sửa**: đưa bản V136 SHA report nguyên gốc vào `source/reports/V136_FROZEN_SOURCE_LINEAGE_SHA256.json`, thay test bằng `ROOT/reports/...`; 33/33 file frozen được đối chiếu đúng SHA, file V136 SHA `7db452c9fdc0c591e92d029d50978b5f4b13c515bc74734d52145ec969c8de46`.
- **Chứng cứ trước/sau**: `evidence/pytest/prepatch_full_1.log`, `.exit=1`; `evidence/pytest/postpatch_full_1.log`, `postpatch_full_2.log` EXIT0; thêm `tests/test_v158_scenario_e2e_hardening.py`.

### C02 — Dữ liệu lịch sử V127 nằm trong output bị bỏ qua khi đóng gói (CONFIRMED STATIC ROOT CAUSE, FIXED)

- **Triệu chứng tiềm ẩn đã truy ra từ code**: `tests/test_v128_scenario_evidence_contracts.py` đọc 2 tệp `outputs/v127_audit_and_action_pilot/*.json`; `outputs/` bị bỏ qua trong `scripts/maintenance/source_inventory.py`, không nằm trong `git ls-files`. Một clone chỉ có tracked files thiếu dữ liệu test.
- **Sửa**: chép byte-identical vào `source/legacy_evidence/v127/`; test trỏ vào nguồn đã track; giữ `outputs/` làm output không commit theo quy tắc quản trị. SHA gốc V127 pilot `fca37cfee008a6b7238c78935ca3ca44f39eff0d47346f395cca99c00c3df41e`, registry `28ee6cf4c7aab90576d6694c07fbefb57c7527ad124b84f6f2d63db924d9d8b4`.
- **Chứng cứ**: lịch sử manifest và `evidence/pytest/`, testcase V128; cold extract kiểm tra tracked archive không cần thư mục ngoài.

### C03 — Báo lỗi giả do bộ kiểm CPU đọc sai cột action mask (CONFIRMED HARNESS BUG, FIXED)

- **FAIL gốc**: `evidence/cpu/false_positive_prepatch/seed44_patrol_1.json` cho 1000/1000 bước nhưng flag `action_mask_peer_disabled=false`.
- **Nguyên nhân**: bộ kiểm V158 mới nhầm thứ tự mask là [GCS,PEER,SILENT]; source thực tại `environment/observations.py:85,117-133` và `environment/transition.py:10-20` quy định `[SILENT,GCS,PEER]`, tức chỉ số 1 là GCS hợp lệ sau khi có dirty evidence, chỉ số 2 mới là PEER. `enable_peer_dissemination=false` nên `mask[:,2]==0` đúng; hệ thống UAV không hề bật PEER sai.
- **Sửa**: harness đổi `mask[:,1]` thành `mask[:,2]`, giữ toàn bộ JSON/JSONL/LOG FAIL trước sửa. Sau sửa 5 CPU full episodes PASS, có regression `test_peer_mask_column_is_2_not_gcs_column_1`.

### C04 — V157 bị gắn nhãn W&B/HuggingFace V151, nguồn V103 (CONFIRMED CODE BUG, FIXED)

- **Nguyên nhân**: `scripts/gpu/v157_launch.py` tái dùng `scripts/gpu/v151_tracking.py`, nhưng mirror hard-code W&B run name/group/tags `V151`, seed44, 20k episodes; metadata `scenario="V103 DS-only XY2; horizon overridden to1000"`; HF upload path `/v151/` và model/report version V151. V157 đã có YAML riêng; đó là provenance sai, dễ bị nhầm benchmark hoặc lưu artifact dưới phiên bản khác.
- **Sửa**: tracker nhận `--scenario-label V157 --scenario-path ... --scenario-sha256 ...`, tự kiểm tra checksum, từ chối drift; W&B name/group/tags, HF shard schema/path/model path, report state gắn đúng phiên bản thực và seed/episodes. V151 legacy default vẫn còn, không sửa process Vast cũ.
- **Chứng cứ**: `tests/test_v158_scenario_e2e_hardening.py` giả lập W&B, verify đầy đủ nhãn, phát hiện SHA giả/missing, xác minh ZIP shard V151/V157 schema. Không suy diễn đã upload W&B/HF thật: user đang yêu cầu kịch bản trước training.

### C05 — Gate GPU 1.000 step bị ghi nhãn cũ “4096×900” (CONFIRMED REPORT METADATA, FIXED)

- **Nguyên nhân**: `scripts/gpu/v98_warp_4096x900_endurance_gate.py` vốn viết cho V103 4096×900, cho phép `--scenario`, `--envs`, `--steps` nhưng trường `gate` trong JSON hardcode `V98_WARP_4096X900_ENDURANCE`. Vì vậy log gốc V157 dù `envs=8/4096, steps=1000`, trường gate gây hiểu lầm.
- **Sửa**: thêm `effective_gate_name(envs,steps)` tạo `WARP_ENDURANCE_E4096_STEP1000` đúng tham số thực; ghi chú `total_world_transitions` cũ biểu thị số **lần gọi bước** (có thể gồm no-op sau done), không được lầm là 4.096.000 transition nonterminal; `torch_peak_vram_mib` chỉ quan sát PyTorch allocator nên 0 không nghĩa GPU không dùng VRAM vì Warp tự cấp phát. Test nhãn ba cấu hình PASS.
- **Bằng chứng GPU V157 trước sửa** được giữ nguyên trong `evidence/gpu/` với thông số `envs,steps,scenario_sha256` đúng; code V158 sau sửa không đổi bất kỳ kernel mô phỏng nào.

## III. Những hành vi trông giống lỗi nhưng không phải lỗi code

### C06 — Mẫu stationary kết thúc ở step981, không phải step1000
- File `evidence/cpu/seed45_stationary_1.jsonl`: step925 còn ~10270J, step950 ~5683J, step975 ~1096J, step981=0J và `termination_reason=2`, `terminated=true, truncated=false`, không NaN/unsafe. Mức hao đo được quãng 925–950 ~183,49J/step; 180000J/183,49≈981step. Thiết kế `battery_termination_mode=all_depleted` là **dừng sớm đúng luật** khi 6 UAV hết pin. Không thay cap180000J/reward để 'ép' đủ1000step.
- Seed44 tuần tra, seed46 tuần tra, seed47 aggressive đều đạt1000step và truncated reason8, 0 safety failure. Seed44 chạy hai lần cho cùng MAC event counters và reward trùng tuyệt đối. Đây là test deterministic reproducibility, không chứng minh mọi seed.
- Trong log CPU, `data_delivered_gcs` là **số lần truyền dữ liệu/chứng cứ mạng** (có thể là âm tính), KHÔNG phải số mục tiêu đã tìm. Ví dụ stationary vẫn hàng nghìn packet delivery nhưng `gcs_tp=0`. Tránh trình bày PDR như tỷ lệ tìm target.

### C07 — Kịch bản V103 900step và V157 1000step không thể so reward/coverage như cùng một mission
- Duration là giới hạn **mỗi episode**, không phải tổng số optimizer steps. V157 YAML đã version riêng; `--steps 900` với kịch bản V157 bị từ chối; ngoài đổi chiều dài mission, 1.000s có thể làm tăng battery termination. Không gộp chart V103/157 hay V151 old process và V157 mới khi khác config.

## IV. MAC/UavNetSim: giới hạn cần công khai thay vì tuyên bố hết conflict

- CPU dùng **mô phỏng event-driven CSMA/CA** thật trong `environment/transition.py`. Warp dùng **GPU DCF surrogate** có các khác biệt được ghi trong `scripts/gpu/v98_simpy_vs_warp_mac_parity.py`: CW inclusive vs upstream noninclusive; frame duration 312µs vs upstream ~4328µs trong thử nghiệm saturation; ACK/channel timing; route/drop effects; hidden terminals.
- Gate **Warp vs clean-room DES 7-state/Bianchi** chạy `nodes=2,4,6`, `envs=32,chunks=40`, EXIT0, status PASS. Relative errors xác nhận từ file `evidence/gpu/mac_warp_vs_cleanroom_des.json` cho IEEE config: p error N2=2,70%, N4=2,20%, N6=1,44%; throughput error N2=0,18%, N4=0,37%, N6=0,18%. Nhóm CW kiểu UavNetSim cũng có error tương ứng ~1,86%, 4,17%, 2,51% trên p. Đó là kiểm thử **surrogate vs clean-room**, không phải event-level parity với upstream UavNetSim.
- JSON MAC gate chủ động ghi `upstream_packet_level_simpy_parity = NOT_TESTED` và `scenario_frozen=false`; KHÔNG được đưa vào kết luận rằng 6 UAV V157 packet-by-packet bằng bản gốc.
- Chưa có proof đồng bộ RNG, đúng từng MAC packet-event và toàn bộ observation CPU–Warp tại mọi step. Đây là **scientific limitation/open**, không đánh dấu PASS giả. Pin, RF loss12dB/tòa, Pd=.85/Pf=.03 và DS .8 là assumptions cần ghi trong paper.

## V. Kiểm thử chạy thực và tiêu chí đóng băng

### CPU TRUE EVENT-DRIVEN, 5 FULL EPISODES
| Seed / mode | Step thực | Kết thúc | Queue overflow | Safety | Status |
|---|---:|---|---:|---:|---|
| 44 patrol run1 | 1000 | truncated reason8 | 0 | 0 | PASS |
| 44 patrol run2 | 1000 | truncated reason8 | 0 | 0 | PASS, số liệu deterministic giống run1 |
| 45 stationary | 981 | terminated reason2: all-depleted | 0 | 0 | PASS |
| 46 patrol | 1000 | truncated reason8 | 0 | 0 | PASS |
| 47 aggressive | 1000 | truncated reason8 | 0 | 0 | PASS |

Kiểm tra trong script `scripts/gpu/v158_scenario_cpu_e2e.py`: reset, shape obs/state/mask, số target15, GCS đứng yên, epoch HELLO0.6s riêng, đồng hồ mạng +1.000.000us/step, không stale, action invalid từ chối **trước khi mutate**, NaN/Inf, battery monotonic, bbox, mask PEER OFF, safety, terminal exclusivity, packet stats.

### NVIDIA Warp CUDA, V157 YAML SHA FROZEN, RTX3060
| Seed / mode | GPU envs | Step/loop | Lần gọi mô phỏng | status |
|---|---:|---:|---:|---|
| 44 gentle_patrol | 8 | 1000 | 8000 | PASS |
| 45 stationary | 8 | 1000 | 8000 | PASS |
| 46 gentle_patrol | 8 | 1000 | 8000 | PASS |
| 44 gentle_patrol | 4096 | 1000 | 4.096.000 | PASS, 94.332s |

Các gate đều ghi `0 safety_failed_worlds, 0 overflow_worlds, 0 nonfinite_rewards, max_reward_sum_err=0`. **Không khẳng định mọi world còn active đủ1000step**, vì gate lịch sử đo số lần gọi, không đo tập nonterminal trên từng bước. Trường `torch_peak_vram_mib=0` trong JSON cũ không phải kết quả đo VRAM Warp. Code V158 đã thêm nhãn/ngữ nghĩa đúng.

### pytest/manifest
- Baseline clone thiếu report: **881 PASS, 1 FAIL** (log giữ nguyên).
- Sau sửa self-contained, tracker: **892 PASS, 0 FAIL, 34 SKIP, 202 subtests** × **2 lượt**; hiện đang thực hiện thêm toàn bộ full pytest ×2 trên bản nguồn có sửa nhãn GPU. Coi `evidence/pytest/final_full_*.exit` là bằng chứng cuối, không được đoán kết quả.
- Source SHA manifest `657` entries (không tính 2 manifest), research subset `143`; frozen 33 file giữ byte-identical, scenario V103/V157 giữ hash; xác minh lại trong cold extract ZIP.
- 34 SKIP là giới hạn test environment Ubuntu (một số CUDA), **không** tự biến thành PASS bởi GPU gate độc lập.
- Không phát sinh training mới, không sửa sản xuất MATD3/MASAC; không tuyên bố model RL hội tụ.

## VI. Tiêu chuẩn chốt thực tế
Có thể **scope-lock** phiên bản kịch bản V157 và mã audit/harness V158 ở mức test đã thực hiện: step1000/YAML/2XY/frozen source, CPU E2E đa seed, CUDA 8 và 4096 env, model reward ledger/queue/safety, nguồn tái lập, nhãn provenance. **Chưa thể chốt tuyên bố tương đương 100% bản gốc UavNetSim hoặc không tồn tại bug ở mọi trạng thái**: upstream SimPy packet-by-packet chưa được kiểm chứng và assumption vật lý chưa hiệu chuẩn. Không yêu cầu đào tạo RL mới để chốt tính đúng phạm vi simulation; training/benchmark là giai đoạn kế tiếp.

## VII. Log/raw provenance trong ZIP
- `source/`: đầy đủ mã tracked, YAML, loader, tests, test mới, lịch sử SHA V136/V127.
- `evidence/pytest/`: first FAIL, 2 passes sau fix, 2 final runs, test command scripts; mỗi run có `.exit`.
- `evidence/cpu/`: 5 JSON + 5 JSONL + 5 logs, fail giả trước sửa.
- `evidence/gpu/`: 4 Warp JSON/LOG/exit, 1 cleanroom MAC parity JSON/LOG/exit, Vast environment/runner commands.
- `reports/`: báo cáo nguyên nhân này, kế hoạch tái hiện, file toàn bộ config hiệu lực V157 và tình trạng test/cold ZIP SHA.

## VIII. V158 bổ sung đối chiếu scoped CPU↔Warp đúng kịch bản 1000step

Chạy code G05 cũ **chỉ sửa đường dẫn kịch bản từ V103 sang V157 ở bản probe độc lập** (`evidence/gpu/v158_g05_v157_scoped.py`, không thay source frozen) trong `25 step` đầu với seed44 và seed45; dùng `Pd=1-10^-12,Pf=10^-12` cho test gần-tất-định, **không phải giá trị cảm biến production Pd=0.85,Pf=0.03**. Chuyển script thăm dò đã dùng và toàn bộ JSONL có 25 dòng/seed, log, summary và mã lỗi về ZIP.

- Seed44: tier A deterministic kinematics/DS/mask/termination PASS, tier B sai lệch pin FP32 <0.02J PASS, tier C số GCS TP trùng PASS; `max_obs_ds_map_500d_diff=5.960464477539063e-08`.
- Seed45: cùng ba tier PASS, max DS map diff tương ứng `5.960464477539063e-08`.
- Đây là scoped parity với noise được ép gần xác định, **không** minh chứng parity cho sensor RNG gốc, MAC event/số packet, full observation hoặc mọi hành động. G05 summary công khai `UavNetSim_SimPy_event_parity_verified=false` và `full_world_all_observations_parity_verified=false`. Không nâng claim lên production CPU–Warp event parity.
