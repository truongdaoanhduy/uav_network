# V165 — Phán quyết cuối cập nhật nhận định V164

**GO**: Kịch bản V157/V160 motion-only, MATD3/MASAC XY2 đã khóa, có thể chuyển qua Pilot *với tư cách baseline mô phỏng custom DCF*. **GO riêng cho ablation PHY capture V165 ON**, không thay thế kịch bản khóa. **NO-GO**: tuyên bố tương đương packet-event nguyên bản UavNetSim, chứng nhận IEEE 802.11 PHY đầy đủ, hoặc khẳng định training đã hội tụ.

## Nguyên nhân đã xác minh

(1) Capture effect: upstream original UavNetSim-v2 per-packet SINR cho phép mạnh hơn được nhận ở va chạm đồng thời; Warp V163 first-lock theo thứ tự sender nên có thể bỏ lỡ near sender. V164 gốc user gửi chỉ có Python reference, 1 unittest, chưa sửa Warp GPU. V165 tích hợp flag enable_strongest_capture=False mặc định vào struct/runtime/mission/actual Warp MAC. Chỉ chuyển lock khi cả hai phát cùng slot, candidate đủ SINR >=6dB. CPU và CUDA RTX3060 cùng nhận near packet và phát ACK392us khi ON; OFF vẫn không ACK392us khi far tx0 đứng trước, preserving V163 baseline. Swap sender ID, same power, single frame, ACK outage đều PASS.

(2) TTL: upstream DataPacket.increase_ttl() trong CSMA per-MAC attempt; Drone.receive chặn nếu ttl>=n_drones+1. Đúng là semantic coupling IP-style hop count với MAC ARQ; nhưng original Packet.__ttl không phải IP header thực. SimPy actual node-count matrix 2/3/4/6/7/8 nodes lần lượt MAC ACK2/3/4/5/5/5 trước 5 DATA TX, với ttl_drop3/2/1/0/0/0. Như vậy lỗi ACK suppression của V163 2-node fixture không có cùng cường độ ở mạng 6–7 radio một-hop. Multi-hop vẫn là rủi ro chưa benchmark hết; không được suy diễn Warp 100% standard-compliant.

## Code freeze và bằng chứng

- Tag frozen scenario-v157-v160-frozen-20261129 -> commit 2becd5ebfc2b7804abf0c6807faf22cdd0f2600f (không sửa).
- YAML SHA256 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530, canonical learner SHA256 b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135, giữ nguyên.
- Source V165 branch experiment/v165-capture-opt-in-upstream-parity-20261130, commit f8f67a50a92e925548481e61a80d209c94abbabc (4 production files, new tests/fixtures/probes; not a patch to the frozen tag).
- Prepatch 7 unit expected FAIL -> postpatch 23 new PASS; full Ubuntu pytest 952 PASS x2 (34 skips,203 subtests), cold-extracted release full pytest independent.
- Real Vast RTX3060: all 8 packet-event CPU/GPU snapshots equal; original V98 launcher on V165 E4096x1000 matches V163 ALL non-timing outputs. E4096x1000 on capture OFF and ON 0 safety failure, 0 network overflow, 0 nonfinite reward, 0 reward ledger error.
- Real two-optimizer MATD3+MASAC update with Warp world and 4 heldout episodes per algorithm on non-default CUDA stream PASS, MATD3 policy_delay2 and Polyak max error3.72529e-9. Small smoke does not equal Pilot learning results.

## Observed PHY capture ablation in ONE seed + gentle_patrol input

| Metric across E4096x1000 | OFF | ON | Difference |
|---|---:|---:|---:|
| stats_gcs | 23,314,490 | 23,314,532 | +42 |
| stats_mac_ack | 46,970,197 | 46,964,392 | -5,805 |
| stats_retry | 12,136,494 | 12,095,662 | -40,832 (-0.33644%) |
| stats_drop | 108,122 | 107,873 | -249 (-0.230295%) |
| confirmed targets at GCS | 9,334 | 9,334 | 0 |

Performance OFF 51.727s, ON 51.584s and V165 old-launcher baseline 51.516s; do not call small timing difference statistically meaningful. The counts are aggregated over 4096 **simulations** at one seed and chosen motion, not unique target discoveries per packet; results do not prove learned MARL with capture is better.

## Remaining P1/P2 scientific limitations to tell reviewer

- Link quality: simplified A2A free-space with custom 12dB/building attenuation; no field calibration nor full upstream Sionna RT; fixed 6dB threshold is model assumption.
- Per-packet differences: upstream variable payload (1024B -> 4328us), CW RNG, DCF sensing/polling, receiver preamble/later collision/overlap, queue200 vs Warp64, routing protocol, hop TTL vs retry remain.
- DS: raw evidence counts and mass fusion rely on Pd/Pf assumptions/conditional independence, repeated observations correlated, no real-world sensor validation.
- Map/targets: static 15, grid20x20, 1km square, fixed height50m, not general 3D weather/urban/irregular target distribution.
- Energy Zeng2019 formula does not validate specific UAV 180kJ battery without measured power profile; kinematic shield safety sampled, not a formal proof.
- Replay CPU R500K with E1024 retains 488.28 vector-steps < H1000, possible time-position bias; MATD3/MASAC long-run return, coverage and gcs delivery have NOT been measured over 2k-3k Pilot or 5-seed20k.
- Method novelty: Zhang2024 IEEE T-IV already DS belief map multi-UAV search; Electronics 2026 already AoI+DS constrained communications. Novel claim must specify PHY/network scheduling or method and show ablation, not just stack assembly.
- IEEE TWC/T-IV paper authorship and publication verified; CORE A* cannot be assigned to journals; Q1 quartile depends on citation index, category and year.

**Paper-safe formulation**: “We study two-action decentralized UAV search in a GPU-vectorized event-driven 802.11b DCF surrogate, parameterized using UavNetSim PHY/MAC constants. Direct upstream-SimPy tests verify restricted DATA/ACK timing while exposing PHY capture and TTL/retry differences. A separately enabled same-slot capture option provides a controlled sensitivity ablation; neither mode is claimed as a full exact UavNetSim port.”

Release contains all V165 tracked source, matched original UavNetSim source-code snapshot and full commit file hashes, original SimPy packet traces/TTL matrix, Vast GPU traces/8-case parity, two full pytest suite logs, frozen endurance OFF/ON logs, actor smoke, code diff and nested V163→V162→V161→V160 full archive. This does not claim all possible program bugs are ruled out.
