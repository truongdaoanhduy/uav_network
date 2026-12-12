# V340 — Gói DATA chia sẻ bằng chứng DS giữa UAV và forwarding qua data-mule

**Nhánh:** `experiment/v340-peer-ds-evidence-network-20261208` từ V339. Giữ các nhánh V336, V337, V338, V339 không đổi. Cơ chế này **khác** baseline UavNetSim ở payload DATA DS và HELLO telemetry 110B.

## Triển khai và xác minh

- `scripts/gpu/peer_ds_evidence_v340.py`: `HelloPeerEvidenceWorldV340` cho phép `enable_peer=True`, tùy chọn `enable_data_mule=True/False`, bắt buộc `decentralized_peer_select=True` và `obs_schema_v2=True`. Cho phép học/thiết lập riêng `P_HELLO`, DATA/MAC ACK/network ACK cố định 100mW. Không sử dụng peer FoV truth để chọn đích.
- Trên kernel Warp sẵn có: 0=SILENT, 1=GCS, 2=PEER qua heuristic DSDV với route/dirty destination/expiry cục bộ; DATA chứa `origin`, `cell`, `generation`, evidence positive/negative; dữ liệu chỉ hợp nhất tại node nhận cuối, không nhầm relay hop với app recipient. DS source ledger cập nhật theo generation/counter, không nhân đôi packet thành quan sát độc lập; MAC ACK và network ACK là hai quá trình khác nhau.
- Test có hai pha. 6 step đầu **chỉ peer DATA**; 8 step sau các UAV 1–5 gửi GCS, còn **UAV0 luôn SILENT ứng dụng**. Nếu GCS có dữ liệu origin0, data-mule UAV khác đã mang giúp (không thể do UAV0 trực tiếp gửi ứng dụng tới GCS). Hai chế độ mule on/off chạy lại cùng seed.

### Số liệu CPU 16 env × 14 steps

| Seed | DATA delivered peer (cả 2 chế độ) | GCS evidence nguồn UAV0, mule OFF | GCS evidence nguồn UAV0, mule ON | GCS DATA delivered mỗi chế độ |
|---|---:|---:|---:|---:|
| 43 | 480 | 0 | 152 | 640 |
| 44 | 480 | 0 | 132 | 640 |
| 45 | 480 | 0 | 144 | 640 |

Ở seed 43 trạng thái ledger/packet có thể lệch giữa hai nhánh do việc mule thay đổi tải DATA. Đây là chính sách truyền chứ không phải một phép so sánh learned policy. Các số lượng evidence là tổng số bản ghi origin0 GCS đã có ở tất cả env, không phải số target được xác nhận.

### Run lại

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v340_peer_ds_mule.py
/home/aduy/miniconda3/bin/python scripts/gpu/peer_ds_evidence_v340.py \
  --envs 16 --seed 44 --peer-steps 6 --gcs-steps 8 \
  --output /tmp/v340_peer_mule_seed44.json
```

Regression V340 + V339 + V338 + V337 + V336 + upstream DSDV/A2A tests: **105 passed, 6 CUDA skipped**. 100x-solo network-critical self-review (unit+invariant) PASS. CPU runtime no NVIDIA CUDA driver. Không huấn luyện full 20K episodes hoặc chứng minh SimPy parity toàn phần.

## Chưa thực hiện trong V340

MATD3 học trực tiếp 8 đích dữ liệu; P_DATA học với per-frame PHY, RX/IDLE energy; policy hybrid joint; kiểm thử CUDA và long-run network ở nhiều topology. Pilot này sử dụng heuristic chọn peer trong DSDV từ **bảng định tuyến cục bộ**, không phải đầu ra learned recipient. Không nhận HELLO không chứng minh vị trí an toàn.
