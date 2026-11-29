# V166 — Kết luận kiểm toán cuối cùng của kịch bản UAV (30/11/2026)

## A. Cần hiểu đúng: 45 phát hiện không phải 45 bug

Báo cáo nguồn theo dòng và SHA đầy đủ nằm trong V166_45_ISSUE_REGISTER_DETAILED_VI.md, dữ liệu JSON/CSV tương ứng. Đây là những phát hiện có thể chứng minh từ phiên bản source kiểm tra, không phải bảo đảm tuyệt đối mọi trạng thái và mọi topology không còn bug.

Phân nhóm: 3 lỗi phần mềm tái hiện đã FIX trong V166 (C001–C003); 2 rủi ro dùng sai đường khởi động mà launcher V157 chính thức đã kiểm soát (C004–C005); 40 phát hiện còn lại là mô hình khoa học có điều kiện, khác biệt UavNetSim gốc, rủi ro vận hành và các kiểm thử dài hạn chưa chạy. Các phát hiện cấp P1 **không tự động có nghĩa P1 crash**, mà có thể P1 chất lượng nghiên cứu.

## B. Ba lỗi đã xác minh — nguyên nhân, ảnh hưởng, code và chứng cứ

**C001 — NaN/Inf ngưỡng CCA/SINR, P1.** Trước V166, hàm GPUWorldV79Params.validate chỉ kiểm tra hữu hạn các giá trị công suất/chuyển động và per_building_loss, bỏ qua mac CCA dBm và SINR dB. Do NaN so sánh luôn sai, MAC có thể tính trạng thái busy/PHY decode sai mà chương trình vẫn chấp nhận tham số. Có thể tái hiện trực tiếp với from_yaml(cca_threshold_dbm=float("nan")) và from_yaml(snr_threshold_db=float("nan")). V166 thêm kiểm tra hai giá trị phải là số hữu hạn; không cấm dB âm. 6 ca mới FAIL trước vá, PASS sau vá. Không động vào giá trị -82dBm/6dB trong YAML frozen.

**C002 — kiểm tra bool strict braking thiếu, P2.** Cấu hình V80 trước bản vá nhận None, số 0/1, chuỗi "false", NaN mà không chặn; khi đi vào int/nhánh an toàn, kiểu và ý nghĩa có thể lệch khỏi ý định. V166 validate exact bool. 5 ca FAIL trước vá PASS sau vá. Giá trị mặc định False không đổi.

**C003 — chỉ hash canonical nhưng không hash code masked learner thực tế, P1.** Chính launcher V157 trước V166 hash scenario_v157 và canonical_continuous, nhưng khi MASAC per-agent-alpha TRUE lại dùng v149_masked_continuous; MATD3 dùng v147_masked_continuous. Một sửa code ở đúng learner được gọi có thể qua preflight mà vẫn dán nhãn cùng canonical frozen. V166 pin SHA hai file có thực thi trên launcher. Thử mô phỏng thay hash cho V147 và V149: trước vá 3 FAIL/1 PASS, sau vá 4 PASS; source learner không bị sửa và không bổ sung action nào.

V166 source commit: 322dd5208b9d5fbd05ac479d28c7ae27ad89b939. Kịch bản YAML SHA256 vẫn là 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530. Canonical learner SHA256 vẫn là b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135.

## C. Đối chiếu UavNetSim gốc: nguyên nhân của xung đột gói tin, PDR và mạng

**PHY** — Mã source tham chiếu nguyên bản commit c2703f24... của UavNetSim v2.0.0 mô hình Channel per-packet overlap-weighted SINR, A2A free-space/NLOS và có chế độ ray-tracing. Bản Warp là surrogate với free-space/per-building12dB, kiểm tra va chạm receiver lock và tính interference theo state DCF riêng; không thể khẳng định giống packet-event trong mọi topology. Hạn chế này chưa làm sai test code nhưng làm khác kết quả nghiên cứu.

**Capture** — Warp mặc định lock máy thu theo thứ tự sender; upstream tự đánh giá từng packet. V165 đã thêm enable_strongest_capture=False mặc định. Khi ON, chỉ capture nguồn mạnh hơn bắt đầu cùng slot và đủ threshold6dB. Original upstream simultaneous DATA t70us -> nhận t382us -> MAC ACK t392us; ON tái tạo, OFF giữ baseline; 8 ca CPU/CUDA bằng nhau. ON không có late preamble capture hay fractional overlap, nên chưa là upstream port hoàn chỉnh.

**TTL so với MAC retry** — UavNetSim original mac/csma_ca.py tăng Packet.__ttl mỗi lần transmit, entities/drone.py drop khi >=n_drones+1. Trong thử mất ACK một hop với 5 DATA attempt: 2/3/4/6/7/8 radio lần lượt có 3/2/1/0/0/0 TTL drops. Đây là đếm lẫn attempt với hop nếu coi TTL là Hop Limit, nhưng biến là internal simulation counter, chưa đủ kết luận chứng nhận chuẩn giao thức. Giữ Warp hop TTL độc lập, không copy bug-like behavior để làm cho kết quả trông giống upstream.

**Payload/MAC** — Upstream 1024byte DATA + 464bit header = 8656bits, tại2Mbps là 4328us. Warp semantic DS compact frame khoảng 280+32×entry microsecond, không cùng payload. Backoff upstream randint(0,CW-1), Warp default 0..CW, FIFO queue original200/Warp64, ACK/event scheduling/routing khác. Chúng thay đổi tải kênh, retry, PDR, AoI, energy PA, không nên gắn nhãn full original packet parity. Mô phỏng Warp chạy network HELLO distance-vector đến GCS, không phải replay toàn bộ upstream Greedy/DSDV. PEER semantic off và TX power0.1W cố định; actor MATD3/MASAC CHỈ chọn XY2.

**Đóng băng kênh mỗi timestep** — mission_v80.step gọi MAC n.step(duration_us=1000000) TRƯỚC cập nhật chuyển động và channel gain. Trong một tick 1s, UAV có thể di chuyển 15m nhưng PHY chỉ cập nhật sau tick; dạng giả định quasi-static within second. Không phải lỗi thời gian triển khai engine theo thông số hiện hành, nhưng đáng ablation nếu claim mô phỏng kênh thay đổi theo từng packet.

## D. Các giới hạn bản đồ, DS, reward, safety và UAV

**Map và targets:** 1000×1000m, 20×20 cells, 6 UAV và 1 GCS cố định, 15 mục tiêu tĩnh, altitude50m, sensor radius50m, 3D circular-cylinder occlusion. Không có terrain thực, gió, chuyển động mục tiêu, camera 3D điều khiển altitude hoặc chi tiết phố thực. Đây là benchmark kịch bản cố định; không được gọi trực tiếp là thực nghiệm SAR thực tế.

**Sensing & DS:** Pd=.85, Pf=.03 là định mức mô hình, chưa ROC thực. Raw uint16 positive/negative count có thể cộng lần đo mỗi 1s; độ tin cậy sau nhiều lần hover có thể quá cao nếu cùng nguồn nhiễu / điều kiện camera gây tương quan. Fused counts từ nhiều UAV cũng có thể phụ thuộc nhau. Không phát hiện overflow với H1000; không đủ cơ sở xác nhận calibration của mass tin cậy. So sánh cooldown/discount hiệu dụng, Pd/Pf và confidence reliability sau Pilot nhưng trên branch ablation khác.

**Reward:** first visit tại địa phương không bằng giao hàng tại GCS. TP reward trả một lần ever; current TP confidence có thể giảm trong khi terminal chỉ tính active TP, FP first penalty once plus hold. lambda_b=0 nghĩa không có explicit radio energy reward dù pin vẫn tiêu hao. Công bố bảng reward chính xác và song song metrics discovery/delivery/coverage/AoI/energy/retry, không đánh đồng return với nhiệm vụ hoàn thành.

**Safety:** tối đa15m/s,5m/s², separ50m, 66 candidates +3 sweeps + finite recovery. Đây là heuristic projection + physical detector, không phải theorem CBF hay chứng minh vô hạn. strict braking false cho phép warning nonterminal; collision fail closed. Cần phân biệt safety physical failure, braking warnings, shield cost. Không sửa frozen để ép tất cả warning thành terminal.

**Energy:** công thức blade/induced/parasite rotary wing tham khảo Zeng2019, pin180kJ, PA airtime 0.1W TX. Không có đo profile rotor thật, RX/idle chipset. Hãy mô tả analytic proxy, không gọi đã calibrated UAV.

## E. Training, GPU, reproducibility

**Đường chính thức:** scripts/gpu/v157_launch.py kiểm tra SHA YAML/canonical/V147/V149, yêu cầu E1024 B2048 R500k; v156_step_contract chặn --scenario-set và chiều dài episode khác H1000. Nhưng direct GPUWorldV80Params.from_yaml(override) vẫn có thể tạo môi trường khác dưới cùng SHA YAML, nên không dùng low-level API riêng khi báo baseline. Underlying V151 CLI không có --scenario mặc định chọn V103 H900 (không phải V157 H1000).

**Replay:** 500000 rows /1024 env = 488.28125 vector steps, dưới H1000. Dù CPU RAM ~12.409GiB cho full FP32 replay, Vast host RAM31GiB có thể chứa, Ubuntu local7.5GiB không đủ. V157 launcher checkpoint-interval0 tránh full replay snapshot nặng nhưng không đảm bảo exact resume khi Vast dừng. Các model V147/V149 vẫn giữ textbook canonical architecture constraints.

**Validation:** CUDA E4096×1000, adverse CUDA E1024×1000 với 3 kiểu hành động, genuine two update+heldout smoke kiểm tra engineering. Không có 2k–3k pilot dài và 5seed20k convergence; không được tuyên bố MATD3 tốt hơn MASAC hay đã hội tụ. Một mình 970 pytest PASS vẫn có 34 skip, không chứng minh mọi scenario.

## F. Tiêu chí để chốt kịch bản

**Phần đã chốt (engineering under frozen config):** hash không đổi; RF guard và strict guard; learner provenance; MAC/PHY/safety GPU chạy trong các test đã mô tả; 2 action XY; pipeline CUDA Stream và MATD3/MASAC smoke. Cho phép chuyển sang pilot mà KHÔNG sửa YAML frozen.

**Phần chốt dưới dạng giả định khoa học có ghi chú:** RF/NLOS, compressed payload, cache/scheduling, map synthetic, mass DS independence, energy proxy. Có thể công bố mô phỏng hợp lý nếu thừa nhận scope, kiểm chứng sensitivity và không claim field/SimPy-exact.

**Phần không thể khẳng định đã xong:** formal safety mọi trạng thái, upstream full packet trace parity, đo thực tế PDR/camera/battery, MARL hội tụ dài hạn và chứng cứ Q1 novelty. Đây là các hạng mục nghiên cứu/ablation chứ không phải bug cần sửa ép vào tag.

## G. Mức bằng chứng kiểm thử V166

- Trước khi vá: RF/bool tests 11fail3pass; masked code hash tests 3fail1pass.
- Sau vá: 18 focused PASS; 2 lần full suite 970 PASS,34 SKIP,203 subtests PASS mỗi lần,0 FAIL.
- RTX3060: 1024env×1000step ×3 stress (boundary push, command churn, random exploration), mỗi case 0 safety fail,0 overflow,0 nonfinite, reward ledger error rất nhỏ.
- RTX3060 frozen gentle patrol E4096×1000 PASS trong 51.677s; mọi giá trị ngoài thời gian **y nguyên V165** cùng seed46/motion.
- CUDA smoke MATD3/MASAC mỗi thuật toán 2 critic updates và 4 held-out episodes, PASS; chưa phải learning convergence.
- Source manifest704 + research144 checksum PASS; policy706 file 0 violation; compileall PASS.
- Full gốc UavNetSim-v2 pinned c2703f24..., snapshot source và license MIT có trong release; gói V165 đầy đủ chứa lịch sử V163–V160 đính kèm ZIP.

## H. Tài liệu khoa học đối chứng

Zhang et al., IEEE Transactions on Intelligent Vehicles (2024), DS belief map multi-UAV search: https://ieeexplore.ieee.org/document/10388472 ; Zeng, Xu & Zhang, IEEE Transactions on Wireless Communications (2019), rotary wing power: https://doi.org/10.1109/TWC.2019.2902559 ; Daneshgaran et al., IEEE Transactions on Wireless Communications (2008), 802.11 capture effect; original UavNetSim-v1 study: https://arxiv.org/abs/2507.09852 ; original v2.0.0 code at https://github.com/Zihao-Felix-Zhou/UavNetSim ; AoI and DS communication constrained 2026: https://www.mdpi.com/2079-9292/15/9/1875 ; IETF RFC1812 and RFC8200. Không tự gán CORE A* cho journal; Q1 cần tra danh mục theo năm và chuyên ngành.
