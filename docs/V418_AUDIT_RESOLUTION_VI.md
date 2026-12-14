# V418 — đối chiếu toàn bộ mã kiểm toán

Sáu bảng chi tiết có80 mã:26 đồng thuận,26 phát hiện đơn lẻ,26 conditional/legacy,1 rejected và1 partial. Số78 trong master không tính riêng hai dòng cuối. Các mã trùng cơ chế không phải lỗi độc lập.

| ID | Phân loại | Kết luận và xử lý |
|---|---|---|
| D1-ADJ-01 | REPAIRED | Đã sửa alias done: đồng bộ khóa reset trước khi mask chọn bị xóa; giữ world không chọn nguyên trạng. |
| D1-ADJ-02 | MODEL_PRESERVED | Giữ bán kính loại target201m đã chốt. Vùng FoV ban đầu có thể thấy target là hệ quả cấu hình, không có cam kết zero-visibility để tự tăng lên251m. |
| D1-ADJ-03 | GUARD_HARDENED | Đã ghim roof110m trong hợp đồng thực thi; không đổi chiều cao đang chạy, chặn biến thể75m sai hợp đồng. |
| D1-ADJ-04 | UNSUPPORTED_BRANCH | Lỗi ở lớp V79 cũ; baseline V80/OneHop đã dùng step_blocked. Giữ nhánh cũ ngoài hỗ trợ. |
| D1-ADJ-05 | MODEL_PRESERVED | Dừng tức thời ở tường padding là xung va chạm ngoài miền, đã được mô tả/test; không tự đổi thành gia tốc rotor. |
| D1-ADJ-06 | NONFUNCTIONAL_DEBT | Hai lần bốc RNG thừa là nợ hiệu năng. Không xóa để tránh làm đổi scene seed44. |
| D1-ADJ-07 | UNSUPPORTED_BRANCH | Nhánh V79 cũ thiếu kiểm tra action; baseline V80 có validator, không tái hỗ trợ V79. |
| D1-ADJ-08 | NONFUNCTIONAL_DEBT | Trọng số blocked_motion không tác dụng trong no-shield; không phải khoản phạt phát sinh. |
| D1-ADJ-09 | GUARD_HARDENED | Đã chặn scalar NaN/Inf sớm. Loader đầy đủ trước đây còn có guard sau nên đây là hardening, không phải mọi cấu hình từng lọt lỗi. |
| D1-ADJ-10 | FALSE_OR_OVERSTATED | Nhận định RF di chuyển của UAV đã mute bị bác; chỉ còn scratch HELLO ở nhánh tùy chọn, không tạo truyền RF. |
| D1-ADJ-11 | UNSUPPORTED_BRANCH | Chênh tolerance thuộc shield/CPU reference không dùng trong profile no-shield. |
| D1-ADJ-12 | REPAIRED | Đã sửa sweep bắt đầu tại biên đi xuyên phần trong hình chữ nhật; giữ tiếp tuyến và thoát ra sạch. |
| D2-ADJ-01 | MODEL_PRESERVED | Giữ MAX đúng Eq16 của PDF IEEE T-IV; SUM là đổi mô hình, không phải sửa lỗi của hợp đồng này. |
| D2-ADJ-02 | MODEL_PRESERVED | Giữ credit một lần chống cày thưởng. Cache đã reset theo world và snapshot dẫn xuất không được lưu checkpoint. |
| D2-ADJ-03 | FALSE_OR_OVERSTATED | Không có chứng cứ rằng các lần rút i.i.d. tự gây tương quan thời gian; không tự thêm cooldown9 bước. |
| D2-ADJ-04 | MODEL_PRESERVED | Giảm bất định từ false positive là hệ quả reward xác suất đã chọn. Đề xuất clamp trong ZIP không đạt cả chính ví dụ hồi phục mà nó nêu. |
| D2-ADJ-05 | NUMERICAL_LIMIT | Giữ giới hạn sai số FP32 có điều kiện, không đổi dtype hoặc tuyên bố phép tính mọi ngưỡng đã chính xác tuyệt đối. |
| D2-ADJ-06 | UNSUPPORTED_BRANCH | Dogmatic prior mf/me=1 không thuộc miền tham số baseline; bị chặn trước khi world chạy. |
| D2-ADJ-07 | UNSUPPORTED_BRANCH | Các sai khác CPU reference cũ không phải đường Warp production; không gọi mọi chế độ tham chiếu đạt parity. |
| D2-ADJ-08 | UNSUPPORTED_BRANCH | Helper được gọi masked ngay từ lần đầu có filler khác. Adapter baseline luôn khởi tạo đầy đủ trước masked reset; nhánh trực tiếp này ngoài hỗ trợ. |
| D2-ADJ-09 | UNSUPPORTED_BRANCH | Gain ở tick unlatch của reward tùy chọn còn giới hạn; pure C3 không gọi nhánh gain cộng thêm này. |
| D2-ADJ-10 | UNSUPPORTED_BRANCH | AoI/dogmatic CPU helper là nhánh ngoài eta0 hiện hành, không tự bật để sửa baseline. |
| D2-ADJ-11 | MODEL_PRESERVED | Bộ đếm lịch sử không giảm khi refutation chưa chứng minh là sai nghĩa; không tự thay quy tắc lịch sử. |
| D2-ADJ-12 | UNSUPPORTED_BRANCH | Điều kiện lỗi nằm ngoài horizon/thời gian/quy mô được hỗ trợ; giữ giới hạn đã kiểm tra. |
| D2-ADJ-13 | UNSUPPORTED_BRANCH | UQ8.8 có độ phân giải/hão hòa vốn có; baseline dùng raw_uint16, không dùng nhánh fixed-point cũ. |
| D2-ADJ-14 | MODEL_PRESERVED | Không có chứng minh mô hình FoV đã chọn phải có che khuất giữa các obstacle; đổi sẽ làm đổi thông tin actor. |
| D2-ADJ-15 | UNSUPPORTED_BRANCH | Guard hình học CPU có khoảng trống cho input không hợp lệ ở helper; wrapper baseline đã giới hạn loại hình và tham số. |
| D3-ADJ-01 | MODEL_PRESERVED | Giữ PHY cố định1s theo lựa chọn trước; sai số rời rạc hóa chuyển động là giới hạn mô hình đã biết. |
| D3-ADJ-02 | MODEL_PRESERVED | Giữ mô hình kênh đã ghim. Không có căn cứ tự thêm A2G n2.5/+4dB; upstream không có terrain khi terrain=None. |
| D3-ADJ-03 | UNSUPPORTED_BRANCH | Các sai khác kênh Python reference thuộc nhánh ngoài production Warp. |
| D3-ADJ-04 | UNSUPPORTED_BRANCH | Kernel ACK PA cũ không nằm trên đường học3RF; pa_slope thực sự đã tồn tại, nên đoạn phản biện trong FIX_FINAL cũng sai. |
| D3-ADJ-05 | NONFUNCTIONAL_DEBT | Wrapper ngưỡng CCA hardcode không phải caller active; production truyền threshold thực tế. |
| D3-ADJ-06 | APPROVED_MODEL_UPDATE | Đã bỏ CCA tự chặn own direct ACK theo lựa chọn UavNetSim; vẫn cho self DATA/ACK chồng nhau. |
| D3-ADJ-07 | REPAIRED | Đã sửa tính RX airtime cho tín hiệu giải mã được nhưng dưới CCA. Listening baseline đang bật; không đổi ngưỡng CCA. |
| D3-ADJ-08 | NUMERICAL_LIMIT | Tích lũy nhiễu FP32 vẫn có sai số sát ngưỡng; chưa thêm Kahan và không ghi mục này là đã sửa triệt để. |
| D3-ADJ-09 | UNSUPPORTED_BRANCH | Fallback ACK=None là API tùy chọn; adapter production truyền đủ ba RF mỗi bước. |
| D3-ADJ-10 | UNSUPPORTED_BRANCH | Nhánh dynamic PHY ngoài baseline; ghép shield đã bị guard chặn. Không tự bật50 slices. |
| D3-ADJ-11 | UNSUPPORTED_BRANCH | Self-interference của mode ngoài source không thuộc profile đang hỗ trợ. |
| D3-ADJ-12 | APPROVED_MODEL_UPDATE | Đã đổi tín hiệu mong muốn theo gain tại giải mã như bạn chọn; giữ công suất chụp lúc bắt đầu frame, nhiễu tích lũy và hủy do blackout. |
| D3-ADJ-13 | MODEL_PRESERVED | Các hằng số geometry/time/fleet là miền hỗ trợ được ghim, không phải tùy chọn tổng quát bị hỏng. |
| D3-ADJ-14 | FALSE_OR_OVERSTATED | Báo nhầm: reset cũ đã xóa toàn bộ cả rx_interf_energy và rx_rf_exposure; có test hai world đối chứng. |
| D3-ADJ-15 | UNSUPPORTED_BRANCH | PHY v5.7 cũ không được production gọi, không gọi các hằng số của nó là lỗi kênh hiện hành. |
| D3-ADJ-16 | MODEL_PRESERVED | Blackout tròn, ba RF và một kênh là mở rộng đã được chọn, không phải tự động lỗi parity. |
| D4-ADJ-01 | APPROVED_MODEL_UPDATE | Đã xử lý bất đối xứng own-ACK CCA; giữ chồng ACK/DATA theo nguồn, không ép half-duplex mới. |
| D4-ADJ-02 | REPAIRED | Đã tách feed admission10us khỏi DIFS; kiểm tra lại kênh đúng thời điểm. |
| D4-ADJ-03 | APPROVED_MODEL_UPDATE | Đã thay đuôi drain bằng full-policy cutoff và báo cohort chưa đủ TTL; không giả kéo dài clock của world đã kết thúc. |
| D4-ADJ-04 | PARTIAL_RESOLUTION | Đã gộp ACK ứng dụng trùng src/dst/seq và giữ sequence khác. Reverse-link bất đối xứng vẫn là ràng buộc giao tiếp; không thêm fallback route thiếu chứng cứ. |
| D4-ADJ-05 | NONFUNCTIONAL_DEBT | Budget4096 đã ghim; khác preset16384 chưa đủ chứng minh overflow trong baseline, không tự tăng để che lỗi. |
| D4-ADJ-06 | REPAIRED | Đã giữ grace500ms sau DATA drop/eviction không bị blackout kéo dài; xử lý cả hai writer. |
| D4-ADJ-07 | MODEL_PRESERVED | Giữ biến thể stop-and-wait đã mô tả; không tuyên bố toàn bộ timing giống upstream từng microsecond. |
| D4-ADJ-08 | UNSUPPORTED_BRANCH | Nhánh DSDV/multichannel không phải Neighbor82 một kênh đang hỗ trợ. |
| D4-ADJ-09 | UNSUPPORTED_BRANCH | CapCW chỉ khác khi retry đủ lớn ngoài cấu hình này; ngưỡng trong báo cáo cũng phải sửa từ lần6 sang lần7. |
| D4-ADJ-10 | UNSUPPORTED_BRANCH | Retry counter khi mất route thuộc DSDV legacy, không nằm trên nhánh baseline. |
| D4-ADJ-11 | MODEL_PRESERVED | Geometry/fleet cố định là hợp đồng đã chốt, không tự tổng quát hóa các kernel. |
| D4-ADJ-12 | UNSUPPORTED_BRANCH | Input modulo âm là trạng thái không đạt qua sampler hợp lệ; không có lỗi active tái hiện. |
| D4-ADJ-13 | FALSE_OR_OVERSTATED | Báo nhầm về channel_states[tx] trong nguồn UavNetSim; không áp dụng patch lên upstream. |
| D5-ADJ-01 | APPROVED_MODEL_UPDATE | Khoản phạt radio/retry có thật. Đã bỏ trong pure Zhang/C3 theo bạn chọn; pin/KPI vẫn tính điện thực. |
| D5-ADJ-02 | APPROVED_MODEL_UPDATE | Đã bỏ đuôi ép SILENT của đánh giá thật; KPI bao phủ đủ policy episode thay vì cắt trước12 bước. |
| D5-ADJ-03 | MODEL_PRESERVED | Giữ bộ tham số UAV/rotor/battery đã ghim; đổi sang UAV nặng của UavNetSim sẽ đổi mô hình năng lượng. |
| D5-ADJ-04 | MODEL_PRESERVED | Giữ credit-once dù active TP unlatch; tránh cày lại cùng một mục tiêu. |
| D5-ADJ-05 | NONFUNCTIONAL_DEBT | Snapshot trước reward là nợ hygiene; nó đã bị loại khỏi checkpoint, trái nhận định lưu thừa của báo cáo. |
| D5-ADJ-06 | NONFUNCTIONAL_DEBT | Lane validator thừa là nợ hiệu năng; fallback không Torch ngoài runtime hỗ trợ. Không nhầm chúng với debit lặp. |
| D5-ADJ-07 | APPROVED_MODEL_UPDATE | Đã báo PDR cutoff và gói chưa ngã ngũ. World terminal không được chạy tiếp để tự gọi chúng đủ TTL. |
| D5-ADJ-08 | GUARD_HARDENED | Đã kiểm tra horizon trước reset theo giao thức full-policy mới; không âm thầm mutate phiên eval rồi mới báo sai. |
| D5-ADJ-09 | MODEL_PRESERVED | Reserve đủ bước là bound admission đã chọn, không phải năng lượng bị trừ. Không tự đổi sang preflight theo action. |
| D5-ADJ-10 | FALSE_OR_OVERSTATED | Trọng số no-shield không dùng là metadata; lane overflow bị reject, không phải episode sống tiếp với trạng thái mâu thuẫn. |
| D5-ADJ-11 | FALSE_OR_OVERSTATED | Đã có counterexample CPU/CUDA bác zombie hậu bước. GCS-action count là ý định trước bước, không phải số DATA thực phát. |
| D5-ADJ-12 | UNSUPPORTED_BRANCH | Các helper Kahan cũ không phải đường v400 đang dùng; giữ ngoài phạm vi hỗ trợ. |
| D5-ADJ-13 | UNSUPPORTED_BRANCH | Các nhánh acceleration-energy/ACK cũ có điều kiện không được tự bật trong baseline. |
| D6-ADJ-01 | REPAIRED | Đã lấy RF prior từ controls mạng đã commit để observation không nhiễm NaN. Replay cũ vốn có preflight reject, nên mức P0 phá replay bị nói quá. |
| D6-ADJ-02 | UNSUPPORTED_BRANCH | Filler peer của ABI65 cũ còn conditional; baseline91 không dùng hàm encode này. |
| D6-ADJ-03 | NONFUNCTIONAL_DEBT | Default của helper budget không có caller production; preflight là điều kiện cần có headroom, không chứng minh mọi GPU đều đủ RAM. |
| D6-ADJ-04 | MODEL_PRESERVED | Giữ quy ước dấu91D để không đổi ABI; không tự chuyển92D hoặc đổi thứ tự feature. |
| D6-ADJ-05 | PARTIAL_RESOLUTION | 4KB không phải limit của toolchain hiện tại. Lỗi wp.ref được tái hiện riêng bằng invalid local read; đã thay16 site bằng descriptor nhỏ, không đánh đồng hai nguyên nhân. |
| D6-ADJ-06 | PARTIAL_RESOLUTION | Đã chặn route features stale trên UAV chết. Các phần biểu diễn/mask lặp khác giữ theo ABI hiện hành. |
| D6-ADJ-07 | REPAIRED | Đã sửa sentinel ở ST Gumbel, MATD3 target và MASAC probabilities, tránh0×-inf và giữ gradient hữu hạn. |
| D6-ADJ-08 | REPAIRED | Đã canonicalize XY/route của slot chết trước world validation, không để đầu vào không dùng phá cả world. |
| D6-ADJ-09 | PARTIAL_RESOLUTION | Đã thêm event ordering khi trả quyền về external Warp stream; recipient8 chỉ là hygiene ngoài đường91D, không nhận đã sửa mọi nhánh. |
| D6-ADJ-10 | UNSUPPORTED_BRANCH | Full-session vốn đã hash baselines_clean; giới hạn standalone snapshot/helper cũ không phải lỗ hổng exact-resume active. |
| D6-ADJ-11 | UNSUPPORTED_BRANCH | Masked helper lần đầu ngoài đường chuẩn còn conditional; riêng obstacle đã có wp.full từ trước nên phần đó là báo nhầm. |
