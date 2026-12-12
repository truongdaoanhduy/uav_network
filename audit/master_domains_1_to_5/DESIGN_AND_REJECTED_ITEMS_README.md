# Design/tradeoffs/false-positive candidates outside the 111 confirmed issues

Không đếm các lựa chọn nghiên cứu/false positives thành bug chưa sửa. Để **không bỏ bất kỳ mục thiết kế gốc nào**, trong ZIP giữ nguyên 5 tệp kế hoạch tối ưu có tất cả các mục này. Không dùng kết luận của kế hoạch để ép sửa khi trái contract Neighbor82 hoặc V394 baseline.

| Miền | Nội dung gốc cần tra | Kế hoạch nguyên bản trong ZIP |
|---|---|---|
| D1 | `INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF`, rejected/false-positive hoặc R/T nếu có | `audit/domain1/D1_OPTIMAL_FIX_PLAN_ORIGINAL.md` |
| D2 | `INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF`, rejected/false-positive hoặc R/T nếu có | `audit/domain2/D2_ORIGINAL_FIX_PLAN.md` |
| D3 | `INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF`, rejected/false-positive hoặc R/T nếu có | `audit/domain3/D3_ORIGINAL_FIX_PLAN.md` |
| D4 | `INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF`, rejected/false-positive hoặc R/T nếu có | `audit/domain4/D4_ORIGINAL_FIX_PLAN.md` |
| D5 | `INTENTIONAL_DESIGN_OR_RESEARCH_TRADEOFF`, rejected/false-positive hoặc R/T nếu có | `audit/domain5/D5_ORIGINAL_FIX_PLAN.md` |

**Các ví dụ đã đối chiếu**: R1-01..R1-05 giữ cơ chế hover/DS/fusion/3D và topology 6 UAV; T3-01..T3-05 là đánh đổi PHY/energy; 5 lựa chọn thiết kế Miền 4; T5-01..T5-04 và R5-01..R5-05 nêu trong kế hoạch D5. Mục D5-23 không được triển khai theo đề xuất vì conflict với hợp đồng Neighbor82, vẫn nằm trong chỉ mục 111 với `REJECTED_CONFLICT`.

Để đọc nội dung đầy đủ đến từng đề mục, mở kế hoạch tương ứng (giữ nguyên bytes từ nguồn), không suy diễn rằng chỉ một đoạn tóm tắt trong báo cáo đã thay thế toàn bộ tài liệu kiểm toán.
