# V163 — Direct original UavNetSim 2.0.0 SimPy packet-event differential audit

**Full reproducible release ZIP: UAV_V163_REAL_ORIGINAL_SIMPY_UAVNETSIM_PACKET_PARITY_FULL_SOURCE_LOGS_20261129.zip**.
Its adjacent `.zip.sha256` checks full archive SHA-256; inside ZIP `ZIP_MEMBER_SHA256.json` checks each member.

Includes **684 Git-tracked source files**, **173 evidence files**, **6 reports**, and **nested complete V162 ZIP** (which contains V161 and V160 releases).

## Frozen/source commits and actual original upstream

- Original UavNetSim upstream [Zihao-Felix-Zhou/UavNetSim](https://github.com/Zihao-Felix-Zhou/UavNetSim) pinned `c2703f24eb58cdb557a5f67ded5c7b0368a964ed` / project v2.0.0.
- Frozen scenario [scenario-v157-v160-frozen-20261129](https://github.com/truongdaoanhduy/uav_network/tree/scenario-v157-v160-frozen-20261129), commit `2becd5ebfc2b7804abf0c6807faf22cdd0f2600f`.
- V163 source [experiment/v163-upstream-simpy-mac-packet-trace-20261129](https://github.com/truongdaoanhduy/uav_network/tree/experiment/v163-upstream-simpy-mac-packet-trace-20261129), commit `be6efa1ef89ff823816fa487c5d7e5e99d346ccb`.

## Evidence-based conclusions

- **Original unmodified upstream MAC/PHY/Channel/Greedy RX/Drone packet processing** actually executed in SimPy 4.1.1. Single DATA (20B normalized payload) matches real Warp-v67 CPU and Vast RTX3060 CUDA packet-event times **50/362/372/492 microseconds**.
- Original upstream uses **1024B DATA payload**: **4328 microseconds = 4.328 milliseconds**, not 4.328 microseconds. V157 custom DS compact frame has 312us example; packets are different size.
- **Upstream stronger-signal capture (SINR ~+12.041 dB) on simultaneous t70 TX is NOT reproduced by Warp first acquired rx_lock**. This is scientific PHY semantics mismatch; do not assert upstream packet-event parity.
- **Forced lost MAC ACK:** upstream original sends 2 MAC ACK frames then suppresses further ACK via TTL guard; Warp sends 5 MAC ACK frames with different retry/TTL semantics. Not identical packet events.
- Full upstream original `Simulator` compiled demo scene and real Greedy/GaussMarkov3D/CSMA PHY with three 3-UAV×2s seeds 44/45/46, exit0; raw EventBus packet trace and native log in ZIP.
- Real Warp-v67 **CPU and RTX3060 GPU event trace results exactly match** for three controlled cases. Extra real RTX3060 frozen world **E4096 × 1000 steps, seed46** PASS with 0 safety/overflow/nonfinite/reward mismatch and **20 of 20 non-time environmental output fields identical** to V162.
- V163 final source 2 complete pytest runs plus no-Git ZIP cold extract each **929 passed, 34 skipped, 203 subtests passed, 0 failed**. Source SHA manifest root682 + research144, project policy 684 files 0 violations. Frozen V157 YAML and canonical learner SHA unchanged.
- **GO for frozen motion-only XY2 pilot; NO-GO for claiming bit/event-identical upstream UavNetSim.** No full multi-seed training or packet-level full mission parity conducted.

Read the two Vietnamese reports and machine/cold verification JSON included both next to this archive and inside it. The ZIP contains source and raw real CPU/GPU/SimPy logs; external upstream full repo should be cloned and pinned via the reproduction runbook, not modified or represented as this project's source.
