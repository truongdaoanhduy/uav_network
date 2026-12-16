from tests._v420_v308_support import *

def _trace_warp_events(
    net: WarpCompressedRadioNetworkV67,
    stop_time_us: int,
    max_steps: int = 2000,
) -> dict[str, Any]:
    """Step Warp from event deadline to event deadline and record exact TX/ACK/stat traces."""
    stat_keys = (
        "stats_mac_ack",
        "stats_retry",
        "stats_drop",
        "stats_gcs",
        "stats_e2e",
        "stats_ttl",
        "stats_loop",
        "overflow",
    )

    def snap() -> dict[str, Any]:
        buf = {
            k: net.data[k].numpy()[0]
            for k in (
                "now",
                "state",
                "deadline",
                "retries",
                "q_count",
                "tx_pkt_id",
                "next_hop",
                "rx_lock",
                "direct_ack_due",
                "direct_ack_end",
                "source_listen_poll_due",
                "direct_ack_pid",
                "direct_ack_dst",
                *stat_keys,
            )
        }
        radios_info = [
            {
                "radio": r,
                "state": STATE_NAMES[int(buf["state"][r])],
                "deadline_us": int(buf["deadline"][r]),
                "retries": int(buf["retries"][r]),
                "q_count": int(buf["q_count"][r]),
                "tx_pkt_id": int(buf["tx_pkt_id"][r]),
                "next_hop": int(buf["next_hop"][r]),
                "rx_lock": int(buf["rx_lock"][r]),
                "direct_ack_due": int(buf["direct_ack_due"][r]),
                "direct_ack_end": int(buf["direct_ack_end"][r]),
                "source_busy_slot_due": int(buf["source_listen_poll_due"][r + net.radio_n]),
                "direct_ack_pid": int(buf["direct_ack_pid"][r]),
                "direct_ack_dst": int(buf["direct_ack_dst"][r]),
            }
            for r in range(net.radio_n)
        ]
        # Include decoupled wait_ack_deadline if V307 is active.
        extra_deadlines = []
        if "wait_ack_deadline" in net.data:
            wad = net.data["wait_ack_deadline"].numpy()[0]
            extra_deadlines = [int(wad[r]) for r in range(net.radio_n)]
        return {
            "time_us": int(buf["now"]),
            "radios": radios_info,
            "wait_ack_deadlines": extra_deadlines,
            "stats": {k: int(np.ravel(buf[k])[0]) for k in stat_keys},
        }

    timeline = [snap()]
    tx_starts: list[dict[str, Any]] = []
    # Key transmissions by stable frame identity, not the *observation*
    # timestamp. A long TX can span another radio event and would otherwise
    # produce phantom TX starts (V316 audit exposed this harness defect).
    seen_tx: set[tuple] = set()

    # Arm t=0 DIFS with 1 us step.
    net.step(duration_us=1, max_events=10_000)
    timeline.append(snap())

    for _ in range(max_steps):
        curr = timeline[-1]
        now = curr["time_us"]
        future = [
            r["deadline_us"] for r in curr["radios"] if now < r["deadline_us"] < NEVER_US
        ]
        future.extend(d for d in curr["wait_ack_deadlines"] if now < d < NEVER_US)
        future.extend(r["direct_ack_due"] for r in curr["radios"]
                      if now < r["direct_ack_due"] < NEVER_US)
        future.extend(r["direct_ack_end"] for r in curr["radios"]
                      if now < r["direct_ack_end"] < NEVER_US)
        future.extend(r["source_busy_slot_due"] for r in curr["radios"]
                      if now < r["source_busy_slot_due"] < NEVER_US)
        if not future:
            break
        nxt_t = min(future)
        if nxt_t > stop_time_us:
            break
        net.step(duration_us=nxt_t - now, max_events=10_000)
        s = snap()
        assert s["stats"]["overflow"] == 0, f"Warp MAC overflow at t={nxt_t}: {s['stats']}"
        for r in s["radios"]:
            if r["state"] in ("TX", "TX_ACK"):
                key = ("main", r["radio"], r["state"],
                       r["deadline_us"], r["tx_pkt_id"])
                if key not in seen_tx:
                    seen_tx.add(key)
                    tx_starts.append(
                        {
                            "time_us": s["time_us"],
                            "radio": r["radio"],
                            "state": r["state"],
                            "deadline_us": r["deadline_us"],
                            "next_hop": r["next_hop"],
                            "tx_pkt_id": r["tx_pkt_id"],
                        }
                    )
            # UavNetSim source network-layer ACK bypasses the CsmaCa
            # transmitter resource. Warp DSDV mirrors this using an
            # independently scheduled direct-ACK sidecar.
            if r["direct_ack_end"] < NEVER_US and r["direct_ack_end"] > s["time_us"]:
                key = ("source_direct_ack", r["radio"],
                       r["direct_ack_end"], r["direct_ack_pid"])
                if key not in seen_tx:
                    seen_tx.add(key)
                    tx_starts.append(
                        {
                            "time_us": r["direct_ack_end"] - TX_MAC_ACK_US,
                            "radio": r["radio"],
                            "state": "TX_ACK",
                            "deadline_us": r["direct_ack_end"],
                            "next_hop": r["direct_ack_dst"],
                            "tx_pkt_id": r["direct_ack_pid"],
                        }
                    )
        timeline.append(s)

    return {
        "timeline": timeline,
        "tx_starts": sorted(tx_starts, key=lambda x: (x["time_us"], x["radio"])),
        "ending_stats": timeline[-1]["stats"],
    }

__all__ = ['_trace_warp_events']
