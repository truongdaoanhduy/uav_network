# V341 — DATA action 8 lựa chọn, mask từ HELLO giải mã + DSDV cục bộ

**Nhánh:** `experiment/v341-explicit-recipient-mask-20261208` từ V340. **Không sửa V336/V337/V338/V339/V340 remote baseline.**

## Chức năng mới

- `0`: SILENT (không truyền DATA ứng dụng; HELLO/ACK vẫn có thể phát).
- `1–6`: chỉ UAV0–5 tương ứng, loại trừ chính mình. **Chỉ** hợp lệ nếu receiver đã nhận HELLO của peer đó ở MAC, timestamp còn hạn 2s, route DSDV/expiry hợp lệ, có DS evidence chưa gửi tới đích và application action-mask cho phép (không blackout).
- `7`: GCS ID6 (phải có route và DS dirty); MAC tự quyết next hop qua DSDV, không bắt Actor chọn relay-hop.
- Dù Actor/host gửi ép ID chưa khám phá, kernel `_peer_allowed_v341` sẽ từ chối **trước khi inject DATA**. Mask được trả về `(E,6,8)` chỉ từ receiver-local network state (`hello_rx_at_us`, `route_hop`, `route_expiry`, `dirty_dest`), không dùng vị trí thật của peer. Safety collision vẫn độc lập với HELLO.
- `dest_v341.py` dùng Warp kernels validation và masked resolution; `recipient_world_v341.py` opt-in class. `mission_v80.py` chỉ thêm hai hook và giữ nguyên body V80; mặc định vẫn dùng validator 0..2 và compact3 resolver cũ. Không thay đổi PHY/MAC/DSD evidence ngoài extension opt-in.
- **Chưa có learned recipient Actor** ở V341: đây là action space và mask dành cho hybrid TD3/MATD3 phiên bản sau; không nhầm với heuristic compact3 2=PEER.

## Kiểm thử

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v341_explicit_recipient_mask.py
```

6 bài kiểm thử bao gồm: mask rỗng khi chưa sensing, HELLO received + dirty sau sensing, không được gửi tới chính mình, xóa HELLO cache nhưng giữ route thì không gửi DATA tới peer, GCS action7 có DATA và network ACK, ID8 bị chặn ở device trước MAC, thay vị trí peer thật không thay đổi mask, **old compact action1 == new explicit action7** (byte-for-byte CPU các counters PHY/MAC DS + positions/battery/observation/reward) trong 4 steps cùng seed.

Regress V341→V336 + DSDV source: **111 PASS, 6 CUDA SKIP**. 100x network-critical audit self-review PASS (diff, unit, parity). Máy không có NVIDIA CUDA driver: CUDA parity chưa chạy; 20K train chưa chạy. Không tuyên bố tương đương 100% SimPy UavNetSim.

## Chưa làm

Learner hybrid liên tục–rời rạc có straight-through/hard-gating hoặc policy-gradient hợp lệ; P_DATA per-frame; RX/IDLE/CCA power; true CUDA parity, 20K episodes, multi-seed long-run.
