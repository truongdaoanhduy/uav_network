# V386 CPU — kiểm chứng độc lập từng lỗi từ ZIP kiểm toán V385

**Nguồn cố định**: commit V385 `9708470ec3ff5447b07f45ceefd72a61ff3710e4`; upstream UavNetSim submodule `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`; bản ZIP người dùng giao `V385_DEEP_AUDIT_ROOT_CAUSES_AND_FIXES_20261210.zip`, 34 mục. Mỗi tệp gốc được lưu nguyên byte tại `ORIGINAL_AUDIT/`. V386 được sửa trong worktree riêng, **không đụng V385**.

## Kiểm chứng hồi quy rộng — kết quả cuối cùng

**1.162 PASS, 0 FAIL, 74 SKIP, 20 deselected, 176,21 giây trên CPU**. Lệnh chính xác trong `CPU_EVIDENCE/025_final_regression_command.json`, log nguyên trạng `CPU_EVIDENCE/023_full_regression_v386.log`. 20 deselected là ancestor SHA-locked đã công bố từ V385, không loại thêm test để đạt PASS. Toàn bộ file `tests/test_v386_*.py` chạy và kiểm thử các mode RF/ACK/UQ8.8/PHY mới.

**Minh bạch RED/GREEN:** Lần hồi quy trước đạt 1.161 PASS nhưng còn 1 FAIL: `test_v380_d1_c16_py311_fstring` vì refactor bỏ dòng kiểm tra negative-energy tương thích Python 3.11. Bản cuối bổ sung lại guard thực dụng với trạng thái overflow/blocked/failed/done (không sửa hoặc loại test), sau đó 15/15 test trọng điểm PASS và full regression xanh. Xem `CPU_EVIDENCE/023_first_full_regression_1FAIL.log`, `026_targeted_after_final_diagnostic_GREEN.log`.

## Phạm vi và giới hạn không thể bỏ qua

- Người kiểm toán ghi 99 cáo buộc theo 5 miền; trong 99 ID có các **cáo buộc giao thoa**, không phải 99 root causes độc lập. Arbiter V385 là một nguồn cáo buộc quan trọng, **không thay thế tái hiện** trên source thực tế.
- Trạng thái V386: **12 dòng audit có test CPU xác nhận phần sửa cụ thể; 11 dòng mới sửa một phần; 76 dòng chưa độc lập kiểm chứng**. Số 12 bao gồm trùng root cause giữa các miền. Đặc biệt, **chưa thể nói 99/99 bug đã được sửa**, chưa chứng minh convergence của thuật toán hoặc bitwise parity GPU.
- Một số đề xuất của báo cáo thay mục tiêu khoa học: Zhang Eq(27)/(28) thưởng niềm tin đội/ngưỡng dựa trên quan sát chứ không điều kiện `truth`, còn packet-delivery GCS là một tiêu chí khác; thay bằng truth gate hay GCS-only là *đổi reward*, không tự nhiên là sửa lỗi. Đề xuất chặn source PHY ACK sidecar thành strict half-duplex sẽ không còn đúng UavNetSim source.
- Workspace **CPU-only**; không có NVIDIA CUDA driver. Không kết luận CUDA/kernel parity hoặc OOM ở env=1024. Không chạy 20k episode. 20 bài test lịch sử khóa SHA bị loại trừ minh bạch theo danh sách V385 (không sửa SHA/tests để lấy PASS).

## Các sửa V386 đã có bằng chứng kiểm tra CPU (RED→GREEN ở các lỗi tái hiện được)

| ID từ kiểm toán V385 | Nguyên nhân gốc được tái hiện | Chỉnh sửa được giữ lại | Bằng chứng |
|---|---|---|---|
| W1-C07, W3-C18 một phần | `hello_power_control=0` thì MAC gửi HELLO nhưng `hello_tx_airtime_us=0`, toàn bộ thành ACK và hạch toán PA sai. | `event_finish_v383` và `events_v67` luôn phân loại TX HELLO/DATA, chỉ điều kiện extra-PA với cờ học công suất. | `001...RED`, `002...GREEN` (14 PASS), `024...E2E_CLASSIFICATION_GREEN` (9 PASS). |
| W4-C02, W1-C09 | Lúc pin chỉ 0,05 J, bộ đếm RX nghe vẫn ghi 0,17 J, vượt khoản pin thực trả 0,05 J; `propulsion_j=drain - requested_radio` có thể âm. | `radio_energy_v383` ghi funded RX pro-rata; `one_hop_energy_ledger_v386.py` phân bổ radio thực theo từng UAV, trừ `retired_writeoff` khỏi phần bay. `train_one_hop_power_v365.py`, `moving_network_endurance_v372.py` cùng dùng bảng năng lượng. | `003...RED`, `004...GREEN` (6 PASS), `006...GREEN`, `007...actual_learning_smoke`, `017...ENDURANCE_SMOKE` (hai trần RF). |
| W1-C01 / W2-C03 / W4-C10 / W5-C04 | Dùng mask `alive` trước preflight nên UAV không tiêu thụ radio vẫn được miễn trừ IDLE, cấp thưởng ảo cho đồng đội. | `funded_idle_baseline_v386` chỉ miễn trừ IDLE đã thực trả, không vượt lượng nghe, loại trừ preflight retire/failed. | `005...initial` (test CPU), `007...actual_learning_smoke`. |
| W3-C01 / W3-C17 | ACK ưu tiên evict DATA có pending seq chưa giải phóng và có thể evict DATA đang DIFS/BACKOFF không có `active_slot`. | Giải phóng chính xác `pending_seq/pending_dst` của DATA source bị đuổi; không evict trạng thái DIFS/BACKOFF/SIFS; giữ PDR offer-loss, không giả success. | `008...RED` (2 FAIL trước vá), `009...GREEN` (10 PASS). |
| W1-C04 / W2-C01 / W5-C05 một phần | Episode không có target trả coverage `None` nhưng mean vẫn chia tổng episode. | Cộng mẫu số từng metric; giữ `counts` trong episode state và checkpoint. Không thay nguồn gcs_tp/FP. | `010...RED`: 0,5 thay vì 1,0; `011...GREEN`, `012...checkpoint_GREEN` (9 PASS). |
| W1-C02 / W3-C07 | FP32 rooftop diffraction tia i→j và j→i khác nhau; 2.048 world adversarial tạo 960 cặp sai dù V385 thử 128 random không thấy. | Chỉ chuẩn hóa thứ tự endpoint cho **mode 3 rooftop**, giữ arithmetic và contract của 4 mode còn lại. | `013...probe`, `014...RED`, `015...GREEN`, `016...2048_WORLD_GREEN`: 0 asym trong 5 modes. |
| W4-C03 / W5-C02 / W5-C14 một phần | Legacy `static_raw_count=False` lưu 256 (1 count UQ8.8) nhưng reward V288 dùng 256 như raw. **Active Neighbor82 RAW+MAX không bị lỗi này.** | `mission_v288.py` chia `/256` chỉ ở legacy UQ8.8; không áp dụng truth-gating/latch làm lệch Zhang. | `018...RED` (r2 sai bonus), `019...GREEN` (29 PASS,6 SKIP). |
| W3-C20 | NumPy oracle gán tọa độ ngoài map vào cell 0 nên nhận blackout Manhattan, Warp coi ngoài map không nằm trong blackout. | Thêm guard toạ độ ngoài lưới trong NumPy chỉ Manhattan; circle không đổi. | `020...RED` NumPy 0 vs Warp nonzero, `021...GREEN` (4 PASS). |

**Lưu ý nội tại**: mốc RED và GREEN ghi cả các lần xây test sai do cấu hình đầu vào không hợp lệ trước khi tìm được case thực; chỉ những log có phản ví dụ thực với input hợp lệ được lấy làm bằng chứng. Ví dụ W5 UQ8.8 MAX active không thể bật `static_raw_count=False` bởi `GPUWorldV80Params.validate`, nên test RED đúng dùng nhánh legacy SUM thay vì bịa lỗi active.

## Kịch bản smoke CPU có gradient thực

`007_W4_C02_actual_learning_smoke.log` chạy **4 world × 16 bước** Neighbor82, **64 transition**, **15 optimizer updates**. PDR GCS: 14 gói giao thành công, 35 retry; tổng radio ~77,598 J và flight ~76.877,2 J; không có số năng lượng âm. Smoke **không chứng minh 20k episodes hội tụ hoặc không còn reward farming**.

## Trạng thái 9 CRITICAL từ báo cáo

| ID | V386 | Phần chưa chứng minh / lý do chưa sửa nguyên xi |
|---|---|---|
| W1-C07 | **FIX CPU** | CUDA parity chưa kiểm chứng. |
| W3-C01 | **FIX CPU** | Tests queue/pending/PDR đã PASS. Chưa chứng minh mọi race thời gian của scheduler. |
| W4-C01 | **CHƯA ĐỘC LẬP KIỂM CHỨNG** | UavNetSim cho phép PHY ACK sidecar song song với DATA, nên `total_us` đo tổng thời gian phát cộng dồn khác với *union busy receiver*. Không thể ép union TX/ACK rồi gọi tương đương upstream nếu chưa tạo trace overlap từng radio và so nguồn. |
| W4-C02 | **SỬA MỘT PHẦN CPU** | Đã sửa hành vi đo đạc funded radio, phân bổ flight/endurance, nhưng chưa exhaustive trên mọi edge-case pin và multi-seed. |
| W4-C03 | **SỬA MỘT PHẦN CPU** | Sửa UQ8.8 legacy. Cơ chế reward ngưỡng có thể lên xuống theo Zhang: latch vĩnh viễn và truth gate là nghiên cứu khác, phải làm ablation và xác nhận Eq(28). |
| W4-C09 | **CHƯA XÁC NHẬN LÀ BUG** | Centralized team-level training reward **không** đồng nghĩa Actor có observation oracle. Đổi sang GCS-only là thiết kế MDP mới, cần làm so sánh có kiểm soát. |
| W5-C01 | **CHƯA XÁC NHẬN PHƯƠNG ÁN SỬA** | Replayed identical packet không tăng `gcs_max_gain` (test V364 cũ); *mẫu cảm biến mới* tăng count theo thiết kế. Muốn gọi là reward hacking phải định nghĩa novelty theo thời gian và chứng minh bằng nhiều seed/policy. |
| W5-C02 | **SỬA MỘT PHẦN CPU** | UQ8.8 legacy đã đúng; truth-gating/latch không được âm thầm áp dụng vì Zhang Eq(28) không đòi `truth`. |
| W5-C03 | **CHƯA XÁC NHẬN LÀ BUG** | Reward belief toàn đội và thông tin đã tới GCS phải phân tách *shaping* vs *application metric*; chưa có proof tạo double-credit về một **cùng đại lượng**. |

## Các yêu cầu vẫn mở

Mỗi ID trong `99_ISSUE_V386_INDEPENDENT_CPU_ADJUDICATION.csv`/`99_ISSUE_ROOT_CAUSES_ACTIONS_AND_OPEN_GAPS_V386.md` có ID, độ nghiêm trọng, source file:line mà auditor đưa ra, trích kế hoạch sửa trong ZIP gốc, kết quả V386, bằng chứng CPU hay lý do chưa đóng. Một đề xuất hợp lý trong báo cáo vẫn là **đề xuất** cho tới khi có test phản ví dụ và GREEN đúng.

Các lỗi chưa xử lý đáng ưu tiên tiếp theo gồm Data-Mule Top-K starvation (W1-C08/W3-C16), scheduler t_min (W3-C02), source radio overlap dead/alive (W1-C13/W3-C06), half-duplex/source parity (W3-C03), bị mất số liệu sau auto-reset (W2-C02), mask gradient UAV chết (W2-C06/W2-C21), reward count farming (W5-C01), AoI decay (W5-C06/W5-C14), va chạm quét đoạn (W4-C05/C06) và phần PHY moving windows (W4-C07). Chưa chạy RED/GREEN cho từng ID đó nên giữ `NOT_INDEPENDENTLY_VERIFIED` hoặc `PARTIAL`.

## Full source / cách tái hiện

- Nén code + `ORIGINAL_AUDIT` nguyên văn và tất cả test/log V386; bản V385 parent và pin UavNetSim đi cùng. Model weights/outputs nặng và lịch sử Git đầy đủ không cần thiết được loại để ZIP dưới 45MiB.
- Test CPU: `PYTHONPATH="$PWD/research/zhang_xue/src:$PWD" python -m pytest -q tests/test_v386_*.py` trong `SOURCE/`. Lệnh full suite và 20 ancestor SHA-locked deselected nằm ở `CPU_EVIDENCE/025_final_regression_command.json`.
- `env=1024`, Kaggle/Clore GPU, full MATD3 20k eps và UavNetSim SimPy packet-trace parity **chưa chạy**. Không nên đưa V386 lên GPU hoặc dùng làm benchmark cuối khi P0 chưa đóng hết.
