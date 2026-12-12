"""V308 P0 Full-Timeline Packet-Event Parity Harness:
Warp GPU (V307 opt-in) vs unmodified third_party/UavNetSim (SimPy).

Implements the 6-scenario End-to-End Full-Timeline Parity Contract:
  - Part A (MUST MATCH under V307 opt-in flags):
      S1: Single-hop clean unicast (airtime, SIFS, ACK, E2E delay <= 20 us).
      S2: Hidden-terminal partial overlap (DATA 2264 us + ACK 120 us / HELLO 440 us).
      S3: 2-hop relay with queue-full rejection (custody & admission MAC ACK, no blackhole).
      S4: ACK loss + 4 retries (5 TX attempts, BEB CW 31->63->127->255->511 in [0, CW-1]).
      S5: Multi-flow contention (5 senders + GCS over 1.0 s: PDR, retry, throughput, E2E delay).
      S6: Same-slot collision with >6 dB power delta (capture symmetry across radio index order).
  - Part B (DELIBERATE ARCHITECTURAL DIVERGENCES, explicitly asserted/documented):
      - SimPy increase_ttl() per MAC retry vs Warp hop-only TTL (asserted in S4).
      - SimPy 20 us wait_idle_channel / 10 us feed_packet polling vs Warp 1 us exact DES.
      - Single-lock without late preemption (covered in V307 unit suite) & strict half-duplex.
"""
from __future__ import annotations

import inspect
import logging
import math
import queue
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

simpy = pytest.importorskip("simpy", reason="Requires SimPy to run third_party/UavNetSim")
wp = pytest.importorskip("warp", reason="Requires NVIDIA Warp to run WarpCompressedRadioNetworkV67")

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_DIR = ROOT / "third_party" / "UavNetSim"
EXPECTED_UPSTREAM_SHA = "c2703f24eb58cdb557a5f67ded5c7b0368a964ed"

for _p in (str(ROOT), str(ROOT / "research" / "zhang_xue" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if UPSTREAM_DIR.exists() and str(UPSTREAM_DIR) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_DIR))

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    DIFS_US,
    NEVER_US,
    PKT_DATA,
    SIFS_US,
    SLOT_US,
    ST_BACKOFF,
    ST_DIFS,
    ST_IDLE,
    ST_SIFS,
    ST_TX,
    ST_TX_ACK,
    ST_WAIT_ACK,
    TX_MAC_ACK_US,
)

STATE_NAMES = ("IDLE", "DIFS", "BACKOFF", "TX", "WAIT_ACK", "SIFS", "TX_ACK")
SPEED_OF_LIGHT = 299_792_458.0
CARRIER_HZ = 2.4e9


def _available_devices() -> list[str]:
    devices = ["cpu"]
    try:
        if wp.is_cuda_available():
            devices.append("cuda:0")
    except Exception:
        pass
    return devices


DEVICES = _available_devices()


# ---------------------------------------------------------------------------
# Shared A2A PHY geometry & RNG preimage helpers
# ---------------------------------------------------------------------------

def a2a_gain(dist_m: float, *, los: bool = True) -> float:
    """Exact UavNetSim phy/a2a.py free_space (LoS) / urban (NLoS) path gain."""
    d = max(1.0, float(dist_m))
    g0 = (SPEED_OF_LIGHT / (4.0 * math.pi * CARRIER_HZ)) ** 2
    if los:
        return g0 * (d ** -2.0)
    return g0 * (d ** -3.0) * (10.0 ** (-12.0 / 10.0))


def build_gain_matrix(
    coords: list[tuple[float, float, float]],
    los_overrides: dict[tuple[int, int], bool] | None = None,
    zero_links: set[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Build (1, R, R) float32 gain matrix matching UavNetSim A2A."""
    n = len(coords)
    gains = np.zeros((1, n, n), dtype=np.float32)
    los_overrides = los_overrides or {}
    zero_links = zero_links or set()
    pts = np.asarray(coords, dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j or (i, j) in zero_links:
                continue
            d = float(np.linalg.norm(pts[i] - pts[j]))
            is_los = los_overrides.get((i, j), los_overrides.get((j, i), True))
            gains[0, i, j] = np.float32(a2a_gain(d, los=is_los))
    return gains


def _mix64_v251(val: int) -> int:
    mask = (1 << 64) - 1
    val = ((val ^ (val >> 30)) * 0xBF58476D1CE4E5B9) & mask
    val = ((val ^ (val >> 27)) * 0x94D049BB133111EB) & mask
    return (val ^ (val >> 31)) & mask


def warp_rng_preimage(
    first_slot: int,
    *,
    inclusive: bool = False,
    second_slot: int | None = None,
    third_slot: int | None = None,
) -> int:
    """Find a SplitMix64 counter preimage producing exact first (and optional second) slot."""
    span1 = 32 if inclusive else 31
    span2 = 64 if inclusive else 63
    mask = (1 << 64) - 1
    if third_slot is not None and second_slot is None:
        raise ValueError("A third controlled draw requires a second draw")
    for val in range(6_000_000 if third_slot is not None else 500_000):
        nxt1 = (val + 0x9E3779B97F4A7C15) & mask
        if ((_mix64_v251(nxt1) >> 32) % span1) != first_slot:
            continue
        if second_slot is not None:
            nxt2 = (nxt1 + 0x9E3779B97F4A7C15) & mask
            if ((_mix64_v251(nxt2) >> 32) % span2) != second_slot:
                continue
            if third_slot is not None:
                nxt3 = (nxt2 + 0x9E3779B97F4A7C15) & mask
                span3 = 128 if inclusive else 127
                if ((_mix64_v251(nxt3) >> 32) % span3) != third_slot:
                    continue
        return val
    raise AssertionError(f"SplitMix64 preimage not found for slots=({first_slot}, {second_slot})")


def upstream_seed_for_slots(desired_slots: dict[int, int]) -> int:
    """Find an upstream seed where CsmaCa rng_mac(id + seed + 5) draws exact first slots."""
    for seed in range(500_000):
        if all(
            random.Random(node_id + seed + 5).randint(0, 30) == slot
            for node_id, slot in desired_slots.items()
        ):
            return seed
    raise AssertionError(f"Upstream seed not found for {desired_slots}")


def _v307_constructor_kwargs(
    *,
    overlap_weighted_sinr_optin: bool = True,
    decouple_wait_ack: bool = True,
) -> dict[str, Any]:
    """Fail-closed check for V307 opt-in flags on WarpCompressedRadioNetworkV67."""
    params = inspect.signature(WarpCompressedRadioNetworkV67.__init__).parameters
    missing = [
        name
        for name in ("overlap_weighted_sinr_optin", "decouple_wait_ack")
        if name not in params
    ]
    if missing:
        pytest.fail(
            f"WarpCompressedRadioNetworkV67 missing V307 opt-in flag(s): {missing}. "
            "Apply V307 opt-in patches before running V308 full-timeline parity suite."
        )
    return {
        "overlap_weighted_sinr_optin": overlap_weighted_sinr_optin,
        "decouple_wait_ack": decouple_wait_ack,
    }


def _put_warp_buf(net: WarpCompressedRadioNetworkV67, name: str, arr: np.ndarray) -> None:
    target = net.data[name]
    src = np.asarray(arr)
    assert src.shape == target.shape, (name, src.shape, target.shape)
    wp.copy(target, wp.array(src, dtype=target.dtype, device=net.device))


def _make_warp_net(
    *,
    num_uavs: int,
    coords: list[tuple[float, float, float]],
    device: str,
    q_cap: int = 64,
    enable_strongest_capture: bool = True,
    overlap_weighted_sinr_optin: bool = True,
    decouple_wait_ack: bool = True,
    cw_inclusive_upper: int = 0,
    enable_peer_telemetry: bool = False,
    los_overrides: dict[tuple[int, int], bool] | None = None,
    zero_links: set[tuple[int, int]] | None = None,
    routes: dict[tuple[int, int], tuple[int, int]] | None = None,
    seed: int = 44,
    require_v307: bool = True,
) -> WarpCompressedRadioNetworkV67:
    """Create a WarpCompressedRadioNetworkV67 configured for controlled timeline parity."""
    extra = (
        _v307_constructor_kwargs(
            overlap_weighted_sinr_optin=overlap_weighted_sinr_optin,
            decouple_wait_ack=decouple_wait_ack,
        )
        if require_v307
        else {}
    )
    net = WarpCompressedRadioNetworkV67(
        num_envs=1,
        num_uavs=num_uavs,
        grid_w=2,
        q_cap=q_cap,
        enable_data_mule=False,
        enable_peer=False,
        enable_peer_telemetry=enable_peer_telemetry,
        enable_strongest_capture=enable_strongest_capture,
        cw_inclusive_upper=cw_inclusive_upper,
        device=device,
        seed=seed,
        **extra,
    )
    radios = num_uavs + 1
    gains = build_gain_matrix(coords, los_overrides=los_overrides, zero_links=zero_links)
    net.set_channel_gain(gains)
    # Suppress background HELLO timers unless explicitly enabled by a test.
    _put_warp_buf(net, "hello_due", np.full((1, radios), NEVER_US, dtype=np.int32))
    _put_warp_buf(net, "hello_pending", np.zeros((1, radios), dtype=np.uint8))

    rh = np.full((1, radios, radios), -1, dtype=np.int8)
    rd = np.full((1, radios, radios), 127, dtype=np.int8)
    re = np.zeros((1, radios, radios), dtype=np.int32)
    if routes:
        for (src, dst), (nh, dist_hops) in routes.items():
            rh[0, src, dst] = nh
            rd[0, src, dst] = dist_hops
            re[0, src, dst] = NEVER_US
    for key, arr in (("route_hop", rh), ("route_dist", rd), ("route_expiry", re)):
        _put_warp_buf(net, key, arr)
    return net


def _inject_warp_packets(
    net: WarpCompressedRadioNetworkV67,
    packets: list[dict[str, int]],
    rng_overrides: dict[int, int] | None = None,
) -> None:
    """Load DATA packets directly into Warp queues (and optional RNG preimages)."""
    radios = net.radio_n
    q_cap = net.q_cap
    qcount = net.data["q_count"].numpy()
    qused = net.data["q_used"].numpy()
    qorder = net.data["q_order"].numpy()
    qtype = net.data["q_type"].numpy()
    qsrc = net.data["q_src"].numpy()
    qdst = net.data["q_dst"].numpy()
    qentries = net.data["q_entries"].numpy()
    qexp = net.data["q_expiry"].numpy()
    qpids = net.data["q_pid"].numpy()
    qvis = net.data["q_visited"].numpy()
    qhops = net.data["q_hops"].numpy()
    qseq = net.data["q_seq"].numpy()

    for idx, pkt in enumerate(packets):
        r = int(pkt["radio"])
        slot = int(qcount[0, r])
        assert slot < q_cap, f"Queue full on radio {r}"
        qused[0, r, slot] = 1
        qorder[0, r, slot] = slot
        qcount[0, r] = slot + 1
        qtype[0, r, slot] = int(pkt.get("ptype", PKT_DATA))
        qsrc[0, r, slot] = int(pkt.get("src", r))
        qdst[0, r, slot] = int(pkt["dst"])
        qentries[0, r, slot] = int(pkt.get("entries", 1))
        qexp[0, r, slot] = int(pkt.get("expiry_us", NEVER_US))
        qpids[0, r, slot] = int(pkt.get("pid", idx + 1))
        qseq[0, r, slot] = int(pkt.get("seq", idx + 1))
        qvis[0, r, slot] = int(pkt.get("visited", 1 << r))
        qhops[0, r, slot] = int(pkt.get("hops", 0))

    for key, arr in (
        ("q_count", qcount),
        ("q_used", qused),
        ("q_order", qorder),
        ("q_type", qtype),
        ("q_src", qsrc),
        ("q_dst", qdst),
        ("q_entries", qentries),
        ("q_expiry", qexp),
        ("q_pid", qpids),
        ("q_visited", qvis),
        ("q_hops", qhops),
        ("q_seq", qseq),
    ):
        _put_warp_buf(net, key, arr)

    if rng_overrides:
        qrng = net.data["rng"].numpy()
        for r, raw_seed in rng_overrides.items():
            qrng[0, r] = np.uint64(raw_seed)
        _put_warp_buf(net, "rng", qrng)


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


# ---------------------------------------------------------------------------
# Unmodified third_party/UavNetSim SimPy runner
# ---------------------------------------------------------------------------

class _CustomAirspace:
    def __init__(self, los_overrides: dict[tuple[int, int], bool] | None = None):
        self._los = los_overrides or {}
        self._coords_to_id: dict[tuple[float, float, float], int] = {}

    def register(self, node_id: int, coord: tuple[float, float, float]) -> None:
        self._coords_to_id[tuple(float(v) for v in coord)] = node_id

    def has_line_of_sight(self, p1, p2) -> bool:
        k1 = tuple(float(v) for v in p1)
        k2 = tuple(float(v) for v in p2)
        i = self._coords_to_id.get(k1)
        j = self._coords_to_id.get(k2)
        if i is None or j is None:
            return True
        return self._los.get((i, j), self._los.get((j, i), True))


class _SimPyEventBus:
    def __init__(self):
        self.events: list[dict[str, Any]] = []

    def publish(self, event_type: str, time_us: float, **kwargs):
        if event_type in (
            "packet_tx_started",
            "packet_rx_succeeded",
            "packet_rx_failed",
            "packet_dropped",
        ):
            rec = {"time_us": float(time_us), "type": event_type}
            for k in (
                "packet_id",
                "packet_type",
                "source",
                "destination",
                "destinations",
                "duration_us",
                "sinr_db",
                "reason",
                "interferers",
            ):
                if k in kwargs:
                    rec[k] = kwargs[k]
            self.events.append(rec)


class _SimPyMetrics:
    def __init__(self):
        self.mac_delay: list[float] = []
        self.e2e_delay_us: list[float] = []
        self.datapacket_arrived: set[int] = set()
        self.phy_ok = 0
        self.phy_failed = 0
        self.phy_failed_collisions = 0

    def record_phy_result(self, success: bool, has_interferers: bool):
        if success:
            self.phy_ok += 1
        else:
            self.phy_failed += 1
            if has_interferers:
                self.phy_failed_collisions += 1

    def calculate_metrics(self, packet):
        self.datapacket_arrived.add(int(packet.packet_id))
        now = float(packet.simulator.env.now)
        self.e2e_delay_us.append(now - float(packet.creation_time))


class _StaticTableRouting:
    """Thin wrapper delegating RX/ACK/queue-full admission to unmodified Greedy.packet_reception."""

    def __init__(self, simulator, my_drone, next_hop_map: dict[int, int]):
        from routing.greedy.greedy import Greedy

        self._greedy = object.__new__(Greedy)
        self._greedy.my_drone = my_drone
        self._greedy.simulator = simulator
        self.my_drone = my_drone
        self.simulator = simulator
        self.next_hop_map = next_hop_map

    def next_hop_selection(self, packet):
        dst_id = packet.dst_drone.identifier
        if dst_id in self.next_hop_map:
            packet.next_hop_id = self.next_hop_map[dst_id]
            return True, packet, False
        return False, packet, False

    def packet_reception(self, packet, src_drone_id):
        return self._greedy.packet_reception(packet, src_drone_id)

    def penalize(self, packet):
        return None


def run_simpy_timeline(
    *,
    coords: list[tuple[float, float, float]],
    schedule: list[dict[str, Any]],
    seed: int,
    duration_us: int,
    max_queue_size: int = 64,
    los_overrides: dict[tuple[int, int], bool] | None = None,
    zero_links: set[tuple[int, int]] | None = None,
    next_hop_tables: dict[int, dict[int, int]] | None = None,
    drop_ack: bool = False,
    use_feed_packet: bool = False,
    prefill_queue: dict[int, int] | None = None,
    full_source_logs: bool = False,
    trace_feed_coroutine: bool = False,
) -> dict[str, Any]:
    """Run unmodified third_party/UavNetSim MAC/PHY/Channel/Greedy.packet_reception."""
    from entities.drone import Drone
    from entities.packet import AckPacket, DataPacket
    from mac.csma_ca import CsmaCa
    from phy.channel import Channel
    from utils import config

    saved_mode = config.CHANNEL_MODE
    saved_ack_id = config.GL_ID_ACK_PACKET
    config.CHANNEL_MODE = "a2a"
    config.GL_ID_ACK_PACKET = 20000

    env = simpy.Environment()
    feed_poll_events = []
    if trace_feed_coroutine:
        # Observe original coroutine's own timeout scheduling WITHOUT
        # modifying any UavNetSim source; SimPy keeps the actual event order.
        real_timeout = env.timeout
        def observed_timeout(delay, *args, **kwargs):
            process = env.active_process
            generator = getattr(process, "_generator", None)
            frame = getattr(generator, "gi_frame", None)
            if frame is not None and frame.f_code.co_name == "feed_packet":
                node = frame.f_locals.get("self")
                feed_poll_events.append({
                    "node_id":getattr(node,"identifier",-1),
                    "time_us":float(env.now),
                    "next_timeout_us":float(delay),
                })
            return real_timeout(delay,*args,**kwargs)
        env.timeout = observed_timeout
    metrics = _SimPyMetrics()
    events = _SimPyEventBus()
    airspace = _CustomAirspace(los_overrides=los_overrides)
    for idx, c in enumerate(coords):
        airspace.register(idx, c)

    n_radios = len(coords)
    simulator = SimpleNamespace(
        env=env,
        seed=seed,
        metrics=metrics,
        event_bus=events,
        airspace=airspace,
        n_drones=n_radios,
        channel_states={i: simpy.Resource(env, capacity=1) for i in range(n_radios)},
        drones=[],
    )
    simulator.channel = Channel(env, simulator)

    if drop_ack or zero_links:
        actual_eval = simulator.channel._evaluate
        actual_busy = simulator.channel.is_busy_for
        zero_set = zero_links or set()

        def patched_eval(target, rx):
            if drop_ack and isinstance(target.packet, AckPacket):
                return -200.0, -200.0, []
            if (target.transmitter_id, rx) in zero_set:
                return -200.0, -200.0, []
            return actual_eval(target, rx)

        def patched_busy(drone, channel_id):
            if not zero_set:
                return actual_busy(drone, channel_id)
            txs = [
                t
                for t in simulator.channel.current_transmitters(channel_id)
                if t.transmitter_id != drone.identifier
                and (t.transmitter_id, drone.identifier) not in zero_set
            ]
            if not txs:
                return False
            return actual_busy(drone, channel_id)

        simulator.channel._evaluate = patched_eval
        simulator.channel.is_busy_for = patched_busy

    next_hop_tables = next_hop_tables or {}
    for i in range(n_radios):
        node = SimpleNamespace(
            identifier=i,
            env=env,
            simulator=simulator,
            coords=coords[i],
            residual_energy=20_000.0,
            sleep=False,
            enable_blocking=True,
            mac_process_finish={},
            mac_process_dict={},
            mac_process_count=0,
            transmitting_queue=queue.Queue(),
            max_queue_size=max_queue_size,
            buffer=simpy.Resource(env, capacity=1),
            inbox=simulator.channel.create_inbox_for_receiver(i),
            waiting_list=[],
        )
        simulator.drones.append(node)
        node.mac_protocol = CsmaCa(node)
        node.routing_protocol = _StaticTableRouting(
            simulator, node, next_hop_tables.get(i, {})
        )
        node.blocking = lambda n=node: Drone.blocking(n)
        node.feed_packet = lambda n=node: Drone.feed_packet(n)
        node.packet_coming = lambda p, n=node: Drone.packet_coming(n, p)
        node.receive = lambda n=node: Drone.receive(n)
        node.remove_from_queue = lambda p, n=node: Drone.remove_from_queue(n, p)
        env.process(node.receive())
        if use_feed_packet:
            env.process(node.feed_packet())

    # Optional queue prefill (for S3 queue-full relay test).
    if prefill_queue:
        for node_id, count in prefill_queue.items():
            node = simulator.drones[node_id]
            for k in range(count):
                dummy = DataPacket(
                    node,
                    dst_drone=node,
                    creation_time=0.0,
                    data_packet_id=90_000 + node_id * 100 + k,
                    data_packet_length=624,
                    simulator=simulator,
                    channel_id=0,
                )
                node.transmitting_queue.put(dummy)

    hdr_bits = config.IP_HEADER_LENGTH + config.MAC_HEADER_LENGTH + config.PHY_HEADER_LENGTH

    def _inject_at(item: dict[str, Any]):
        t0 = float(item.get("start_us", 0.0))
        if t0 > 0:
            yield env.timeout(t0)
        src = simulator.drones[int(item["src"])]
        dst = simulator.drones[int(item["dst"])]
        if "frame_bits" in item:
            frame_bits = int(item["frame_bits"])
        else:
            frame_bits = hdr_bits + 8 * int(item["payload_bytes"])
        p = DataPacket(
            src,
            dst_drone=dst,
            creation_time=float(env.now),
            data_packet_id=int(item["pid"]),
            data_packet_length=frame_bits,
            simulator=simulator,
            channel_id=0,
        )
        p.transmission_mode = int(item.get("transmission_mode", 0))
        p.next_hop_id = int(item.get("next_hop", item["dst"]))
        if item.get("direct_phy", False):
            # Controlled hidden-terminal interferer injected directly at exact t0.
            if p.transmission_mode == 1:
                src.mac_protocol.phy.broadcast(p)
            else:
                src.mac_protocol.phy.unicast(p, p.next_hop_id)
            return
        src.transmitting_queue.put(p)
        if not use_feed_packet:
            env.process(src.packet_coming(p))

    for item in schedule:
        env.process(_inject_at(item))

    # Capture CsmaCa backoff logs for S4 CW verification.
    mac_logs: list[tuple[float, str]] = []

    class _LogCapture(logging.Handler):
        def emit(self, record):
            msg = record.getMessage()
            if full_source_logs or "sets its back-off counter" in msg or "ACK timeout" in msg:
                mac_logs.append((float(env.now), msg))

    root_logger = logging.getLogger()
    prev_lvl = root_logger.level
    cap = _LogCapture()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(cap)
    try:
        env.run(until=duration_us)
    finally:
        root_logger.removeHandler(cap)
        root_logger.setLevel(prev_lvl)
        simulator.channel.close()
        config.CHANNEL_MODE = saved_mode
        config.GL_ID_ACK_PACKET = saved_ack_id

    ev = events.events
    data_tx = [e for e in ev if e["type"] == "packet_tx_started" and e.get("packet_type") == "DataPacket"]
    ack_tx = [e for e in ev if e["type"] == "packet_tx_started" and e.get("packet_type") == "AckPacket"]
    data_rx = [e for e in ev if e["type"] == "packet_rx_succeeded" and e.get("packet_type") == "DataPacket"]
    ack_rx = [e for e in ev if e["type"] == "packet_rx_succeeded" and e.get("packet_type") == "AckPacket"]
    ttl_drops = [e for e in ev if e["type"] == "packet_dropped" and e.get("reason") == "ttl_exceeded"]
    return {
        "events": ev,
        "mac_logs": mac_logs,
        "feed_poll_events": feed_poll_events,
        "data_tx": data_tx,
        "ack_tx": ack_tx,
        "data_rx": data_rx,
        "ack_rx": ack_rx,
        "ttl_drops": ttl_drops,
        "delivered_unique": len(metrics.datapacket_arrived),
        "e2e_delay_us": metrics.e2e_delay_us,
        "phy_ok": metrics.phy_ok,
        "phy_failed": metrics.phy_failed,
    }


# ---------------------------------------------------------------------------
# Upstream pin sanity check
# ---------------------------------------------------------------------------

def test_s0_upstream_submodule_present_and_pinned():
    assert UPSTREAM_DIR.is_dir(), f"Missing {UPSTREAM_DIR}"
    if (UPSTREAM_DIR / ".git").exists():
        sha = subprocess.check_output(
            ["git", "-C", str(UPSTREAM_DIR), "rev-parse", "HEAD"], text=True
        ).strip()
        assert sha == EXPECTED_UPSTREAM_SHA


# ---------------------------------------------------------------------------
# S1: Single-hop clean unicast (tx_time, SIFS, ACK, E2E delay <= 20 us)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "entries,payload_bytes,expected_airtime_us",
    [
        (1, 20, 312),     # Controlled 312 us frame
        (62, 508, 2264),  # V305 K=62 DATA frame (280 + 32*62 = 2264 us)
    ],
)
def test_s1_single_hop_clean_unicast(device: str, entries: int, payload_bytes: int, expected_airtime_us: int):
    coords = [(0.0, 0.0, 50.0), (100.0, 0.0, 50.0)]
    seed = upstream_seed_for_slots({0: 0})

    sim = run_simpy_timeline(
        coords=coords,
        schedule=[{"src": 0, "dst": 1, "next_hop": 1, "pid": 1, "payload_bytes": payload_bytes}],
        seed=seed,
        duration_us=20_000,
        use_feed_packet=False,
    )
    net = _make_warp_net(
        num_uavs=1,
        coords=coords,
        device=device,
        routes={(0, 1): (1, 1)},
    )
    _inject_warp_packets(
        net,
        [{"radio": 0, "dst": 1, "entries": entries, "pid": 1}],
        rng_overrides={0: warp_rng_preimage(0, inclusive=False)},
    )
    wt = _trace_warp_events(net, stop_time_us=20_000)

    # Exact airtime and event counts
    assert sim["delivered_unique"] == 1
    assert len(sim["data_tx"]) == 1
    assert len(sim["ack_tx"]) == 1
    assert len(sim["ack_rx"]) == 1
    assert wt["ending_stats"]["stats_gcs"] == 1
    assert wt["ending_stats"]["stats_mac_ack"] == 1
    assert wt["ending_stats"]["stats_retry"] == 0

    sim_tx_start = int(sim["data_tx"][0]["time_us"])
    sim_ack_start = int(sim["ack_tx"][0]["time_us"])
    sim_ack_end = int(sim["ack_rx"][0]["time_us"])
    sim_e2e_us = float(sim["e2e_delay_us"][0])

    w_tx = [e for e in wt["tx_starts"] if e["state"] == "TX"][0]
    w_ack = [e for e in wt["tx_starts"] if e["state"] == "TX_ACK"][0]
    w_tx_start = int(w_tx["time_us"])
    w_tx_end = int(w_tx["deadline_us"])
    w_ack_start = int(w_ack["time_us"])
    w_ack_end = int(w_ack["deadline_us"])

    assert w_tx_end - w_tx_start == expected_airtime_us
    assert w_ack_start - w_tx_end == SIFS_US
    assert w_ack_end - w_ack_start == TX_MAC_ACK_US
    assert abs(w_tx_start - sim_tx_start) <= 20
    assert abs(w_ack_start - sim_ack_start) <= 20
    assert abs(w_ack_end - sim_ack_end) <= 20
    assert abs(w_tx_end - sim_e2e_us) <= 20


# ---------------------------------------------------------------------------
# S2: Hidden-terminal partial overlap (DATA 2264 us + ACK 120 us / HELLO 440 us)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "d_sig,d_int,int_dur_us,expected_pass",
    [
        (100.0, 100.0, 120, True),   # DATA 2264 us + ACK 120 us (5.30%): SINR = +12.72 dB -> PASS
        (100.0, 100.0, 440, True),   # DATA 2264 us + HELLO 440 us (19.43%): SINR = +7.10 dB -> PASS
        (150.0, 100.0, 440, False),  # DATA 2264 us + HELLO 440 us (19.43%): SINR = +3.58 dB -> FAIL
    ],
)
def test_s2_hidden_terminal_partial_overlap(
    device: str, d_sig: float, d_int: float, int_dur_us: int, expected_pass: bool
):
    # Geometry: TX0 (-d_sig, 0, 50) -> GCS/RX (0, 0, 50) <- TX1 (+d_int, 0, 50)
    # Link (TX0, TX1) is NLoS urban (d >= 200 m -> P_cca <= -101 dBm < -82 dBm): true hidden terminal.
    coords = [(-d_sig, 0.0, 50.0), (d_int, 0.0, 50.0), (0.0, 0.0, 50.0)]
    los_overrides = {(0, 1): False, (1, 0): False}
    seed = upstream_seed_for_slots({0: 0, 1: 0})

    # 1) Unmodified UavNetSim SimPy
    sim = run_simpy_timeline(
        coords=coords,
        schedule=[
            {"src": 0, "dst": 2, "next_hop": 2, "pid": 1, "payload_bytes": 508, "start_us": 0},
            {
                "src": 1,
                "dst": 2,
                "next_hop": 2,
                "pid": 2,
                "frame_bits": int_dur_us * 2,  # 2 Mbps -> exact 120 us or 440 us
                "start_us": 500,               # overlaps strictly inside [50, 2314]
                "direct_phy": True,
                "transmission_mode": 1,
            },
        ],
        seed=seed,
        duration_us=10_000,
        los_overrides=los_overrides,
    )
    # V308 reviewer fix: only FIRST attempt [50, 2314] counts; a later
    # MAC retry after ACK timeout can deliver and must not mask first-attempt failure.
    sim_data_rx_ok = any(
        e["packet_id"] == 1 and e["destination"] == 2
        and float(e["time_us"]) <= 2320.0 for e in sim["data_rx"]
    )
    assert sim_data_rx_ok is expected_pass

    # 2) Warp V307 opt-in (overlap_weighted_sinr_optin=True)
    # Schedule TX1 to start at t=500 via backoff=20*slot (DIFS 50 + 22*20 + 10 -> 490..510 us),
    # or exact slot=22 -> t_start = 50 + 22*20 = 490 us (still 100% inside [50, 2314]).
    def _run_warp(overlap_optin: bool) -> int:
        net = _make_warp_net(
            num_uavs=2,
            coords=coords,
            device=device,
            los_overrides=los_overrides,
            overlap_weighted_sinr_optin=overlap_optin,
            enable_peer_telemetry=(int_dur_us == 440),
            routes={(0, 2): (2, 1), (1, 2): (2, 1)},
        )
        # TX0 sends 2264 us DATA at t=50 (slot 0).
        _inject_warp_packets(
            net,
            [{"radio": 0, "dst": 2, "entries": 62, "pid": 1}],
            rng_overrides={
                0: warp_rng_preimage(0, inclusive=False),
                1: warp_rng_preimage(22, inclusive=False),  # t=50 + 440 = 490 us
            },
        )
        if int_dur_us == 440:
            # Trigger HELLO (440 us) on TX1 at t=0 -> transmits [490, 930].
            hp = np.zeros((1, 3), dtype=np.uint8)
            hp[0, 1] = 1
            _put_warp_buf(net, "hello_pending", hp)
        else:
            # Trigger 120 us MAC ACK frame on TX1 at t=490 via ST_SIFS -> transmits [490, 610].
            st = net.data["state"].numpy()
            dl = net.data["deadline"].numpy()
            ad = net.data["ack_dst"].numpy()
            ap = net.data["ack_pid"].numpy()
            st[0, 1] = ST_SIFS
            dl[0, 1] = 490
            ad[0, 1] = 2
            ap[0, 1] = 999
            for k, arr in (("state", st), ("deadline", dl), ("ack_dst", ad), ("ack_pid", ap)):
                _put_warp_buf(net, k, arr)
        # Step just past TX0's first DATA end (2314 us) so retry cannot mask first-attempt PASS/FAIL.
        wt = _trace_warp_events(net, stop_time_us=2400)
        return wt["ending_stats"]["stats_gcs"]

    v307_gcs = _run_warp(overlap_optin=True)
    assert (v307_gcs == 1) is expected_pass

    # Positive counterexample: V305 Peak-Sum baseline falsely fails the PASS cases!
    if expected_pass:
        v305_gcs = _run_warp(overlap_optin=False)
        assert v305_gcs == 0, "V305 Peak-Sum baseline should false-fail under equal-power partial overlap"


# ---------------------------------------------------------------------------
# S3: 2-hop relay with queue-full rejection (custody & MAC ACK, no blackhole)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
def test_s3_two_hop_relay_queue_full_custody(device: str):
    # Linear 3-node chain: SRC(0) --100m-- RELAY(1) --100m-- DST(2); SRC<->DST blocked.
    coords = [(0.0, 0.0, 50.0), (100.0, 0.0, 50.0), (200.0, 0.0, 50.0)]
    zero_links = {(0, 2), (2, 0)}
    seed = upstream_seed_for_slots({0: 0, 1: 0})

    # --- S3a: RELAY queue FULL (q_cap = 2, prefilled with 2 blocked packets) ---
    sim_full = run_simpy_timeline(
        coords=coords,
        schedule=[{"src": 0, "dst": 2, "next_hop": 1, "pid": 1, "payload_bytes": 20}],
        seed=seed,
        duration_us=15_000,
        max_queue_size=2,
        zero_links=zero_links,
        next_hop_tables={0: {2: 1}, 1: {2: 2}},
        prefill_queue={1: 2},
    )
    assert len(sim_full["ack_tx"]) == 0, "SimPy relay must NOT send MAC ACK when queue is full"
    assert sim_full["delivered_unique"] == 0
    assert len(sim_full["data_tx"]) >= 2, "SimPy source must retain custody and retry"

    net_full = _make_warp_net(
        num_uavs=2,
        coords=coords,
        device=device,
        q_cap=2,
        zero_links=zero_links,
        routes={(0, 2): (1, 2)},  # RELAY has no route for its 2 prefilled packets so they stay queued
    )
    _inject_warp_packets(
        net_full,
        [
            {"radio": 0, "dst": 2, "entries": 1, "pid": 1},
            {"radio": 1, "dst": 0, "entries": 1, "pid": 901},  # no route on RELAY -> keeps queue full
            {"radio": 1, "dst": 0, "entries": 1, "pid": 902},
        ],
        rng_overrides={0: warp_rng_preimage(0, inclusive=False)},
    )
    wt_full = _trace_warp_events(net_full, stop_time_us=15_000)
    assert wt_full["ending_stats"]["stats_mac_ack"] == 0, "Warp relay must NOT ACK when queue full"
    assert wt_full["ending_stats"]["stats_gcs"] == 0
    assert wt_full["ending_stats"]["stats_retry"] >= 1, "Warp source must retain custody and retry"

    # --- S3b: Positive control — RELAY has capacity (2-hop delivery succeeds) ---
    sim_ok = run_simpy_timeline(
        coords=coords,
        schedule=[{"src": 0, "dst": 2, "next_hop": 1, "pid": 1, "payload_bytes": 20}],
        seed=seed,
        duration_us=15_000,
        max_queue_size=4,
        zero_links=zero_links,
        next_hop_tables={0: {2: 1}, 1: {2: 2}},
        use_feed_packet=True,
    )
    assert sim_ok["delivered_unique"] == 1
    # Upstream may ACK retransmissions separately even when app-delivery dedups.
    assert len(sim_ok["ack_rx"]) >= 2

    net_ok = _make_warp_net(
        num_uavs=2,
        coords=coords,
        device=device,
        q_cap=4,
        zero_links=zero_links,
        routes={(0, 2): (1, 2), (1, 2): (2, 1)},
    )
    _inject_warp_packets(
        net_ok,
        [{"radio": 0, "dst": 2, "entries": 1, "pid": 1}],
        rng_overrides={
            0: warp_rng_preimage(0, inclusive=False),
            1: warp_rng_preimage(0, inclusive=False),
        },
    )
    wt_ok = _trace_warp_events(net_ok, stop_time_us=15_000)
    assert wt_ok["ending_stats"]["stats_gcs"] == 1
    assert wt_ok["ending_stats"]["stats_mac_ack"] == 2


# ---------------------------------------------------------------------------
# S4: ACK loss + 4 retries (CW 31->63->127->255->511 & SimPy TTL divergence)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
def test_s4_ack_loss_beb_cw_and_ttl_divergence(device: str):
    coords = [(0.0, 0.0, 50.0), (100.0, 0.0, 50.0)]
    seed = upstream_seed_for_slots({0: 0})
    expected_cw = (31, 63, 127, 255, 511)

    # 1) Unmodified SimPy with reverse ACK loss
    sim = run_simpy_timeline(
        coords=coords,
        schedule=[{"src": 0, "dst": 1, "next_hop": 1, "pid": 1, "payload_bytes": 20}],
        seed=seed,
        duration_us=40_000,
        drop_ack=True,
    )
    # 2) Warp V307 with reverse path gain=0
    net = _make_warp_net(
        num_uavs=1,
        coords=coords,
        device=device,
        zero_links={(1, 0)},
        routes={(0, 1): (1, 1)},
    )
    _inject_warp_packets(
        net,
        [{"radio": 0, "dst": 1, "entries": 1, "pid": 1}],
        rng_overrides={0: warp_rng_preimage(0, inclusive=False)},
    )
    wt = _trace_warp_events(net, stop_time_us=40_000)

    # --- Part A (MUST MATCH): 5 DATA TX attempts, 0 ACK RX, BEB CW progression ---
    sim_tx_times = [int(e["time_us"]) for e in sim["data_tx"]]
    warp_tx_times = [int(e["time_us"]) for e in wt["tx_starts"] if e["state"] == "TX"]
    assert len(sim_tx_times) == 5
    assert len(warp_tx_times) == 5
    assert len(sim["ack_rx"]) == 0
    assert wt["ending_stats"]["stats_mac_ack"] == 0
    assert wt["ending_stats"]["stats_retry"] == 5
    assert wt["ending_stats"]["stats_drop"] == 1

    # Verify every inter-attempt backoff gap lies strictly within [0, (CW_k - 1) * 20 us]
    # Gap between attempt k-1 end and attempt k start = ACK_TIMEOUT(180) + DIFS(50) + backoff_k
    for times in (sim_tx_times, warp_tx_times):
        for k in range(1, 5):
            prev_end = times[k - 1] + 312
            backoff_us = times[k] - prev_end - 180 - DIFS_US
            max_backoff_us = (expected_cw[k] - 1) * SLOT_US
            assert 0 <= backoff_us <= max_backoff_us, (
                f"Attempt {k} backoff {backoff_us} us outside [0, {max_backoff_us}] for CW={expected_cw[k]}"
            )
            assert backoff_us % SLOT_US == 0

    # --- Part B (DOCUMENTED DIVERGENCE): SimPy increase_ttl() per MAC retry ---
    # With n_drones=2, SimPy drops attempts 3,4,5 at RX (ttl=3,4,5 >= n_drones+1=3),
    # sending only 2 MAC ACKs; Warp increments hops only on forwarding -> sends 5 MAC ACKs.
    warp_ack_tx = [e for e in wt["tx_starts"] if e["state"] == "TX_ACK"]
    assert len(sim["ack_tx"]) == 2
    assert len(sim["ttl_drops"]) == 3
    assert len(warp_ack_tx) == 5
    assert wt["ending_stats"]["stats_ttl"] == 0


# ---------------------------------------------------------------------------
# S5: Multi-flow contention (5 senders + GCS over 1.0 s)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
def test_s5_multi_flow_contention_1s(device: str):
    n_senders = 5
    gcs_id = n_senders
    radius_m = 80.0
    coords = [
        (
            radius_m * math.cos(2.0 * math.pi * i / n_senders),
            radius_m * math.sin(2.0 * math.pi * i / n_senders),
            50.0,
        )
        for i in range(n_senders)
    ] + [(0.0, 0.0, 50.0)]

    duration_us = 1_000_000  # 1.0 second
    pkts_per_sender = 10     # 10 pkt/s per UAV = 50 offered packets total
    interval_us = duration_us // pkts_per_sender
    seeds = (44, 45, 46)

    sim_pdrs, warp_pdrs = [], []
    sim_retries, warp_retries = [], []
    sim_tputs, warp_tputs = [], []

    for seed in seeds:
        # Build identical arrival schedule (staggered slightly across senders to avoid artificial lockstep)
        schedule = []
        pid = 1
        for k in range(pkts_per_sender):
            for s in range(n_senders):
                schedule.append(
                    {
                        "src": s,
                        "dst": gcs_id,
                        "next_hop": gcs_id,
                        "pid": pid,
                        "payload_bytes": 508,  # 2264 us
                        "start_us": k * interval_us + s * 2_000,
                    }
                )
                pid += 1

        sim = run_simpy_timeline(
            coords=coords,
            schedule=schedule,
            seed=seed,
            duration_us=duration_us + 50_000,
            use_feed_packet=True,
            next_hop_tables={s: {gcs_id: gcs_id} for s in range(n_senders)},
        )
        offered = len(schedule)
        sim_pdr = sim["delivered_unique"] / offered
        sim_retry_per_pkt = max(0, len(sim["data_tx"]) - offered) / offered
        sim_tput_bps = sim["delivered_unique"] * 4528 / (duration_us / 1e6)
        sim_pdrs.append(sim_pdr)
        sim_retries.append(sim_retry_per_pkt)
        sim_tputs.append(sim_tput_bps)

        # Warp V307: inject packets at the exact same arrival timestamps
        net = _make_warp_net(
            num_uavs=n_senders,
            coords=coords,
            device=device,
            routes={(s, gcs_id): (gcs_id, 1) for s in range(n_senders)},
            seed=seed,
        )
        by_time: dict[int, list[dict[str, Any]]] = {}
        for item in schedule:
            by_time.setdefault(int(item["start_us"]), []).append(item)
        cur_t = 0
        for t_arr in sorted(by_time):
            if t_arr > cur_t:
                net.step(duration_us=t_arr - cur_t, max_events=50_000)
                cur_t = t_arr
            _inject_warp_packets(
                net,
                [
                    {
                        "radio": int(it["src"]),
                        "dst": gcs_id,
                        "entries": 62,
                        "pid": int(it["pid"]),
                        "seq": int(it["pid"]),
                    }
                    for it in by_time[t_arr]
                ],
            )
        net.step(duration_us=(duration_us + 50_000) - cur_t, max_events=200_000)
        assert int(net.data["overflow"].numpy()[0]) == 0
        w_gcs = int(net.data["stats_gcs"].numpy()[0])
        w_ret = int(net.data["stats_retry"].numpy()[0])
        warp_pdrs.append(w_gcs / offered)
        warp_retries.append(w_ret / offered)
        warp_tputs.append(w_gcs * 4528 / (duration_us / 1e6))

    mean_sim_pdr = float(np.mean(sim_pdrs))
    mean_warp_pdr = float(np.mean(warp_pdrs))
    mean_sim_tput = float(np.mean(sim_tputs))
    mean_warp_tput = float(np.mean(warp_tputs))

    # Distributional parity gates (Part A5)
    assert mean_sim_pdr >= 0.90 and mean_warp_pdr >= 0.90
    assert abs(mean_sim_pdr - mean_warp_pdr) <= 0.08, (mean_sim_pdr, mean_warp_pdr)
    assert abs(mean_sim_tput - mean_warp_tput) / max(1.0, mean_sim_tput) <= 0.15


# ---------------------------------------------------------------------------
# S6: Same-slot collision with >6 dB power difference (Capture Symmetry)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "weak_idx,strong_idx",
    [
        (0, 1),  # 6A: TX0=WEAK(300m), TX1=STRONG(100m) -> exposes V305 cap=False asymmetry
        (1, 0),  # 6B: TX0=STRONG(100m), TX1=WEAK(300m) -> symmetric control
    ],
)
def test_s6_same_slot_collision_capture_symmetry(device: str, weak_idx: int, strong_idx: int):
    # Power delta = 20*log10(300/100) = +9.54 dB > 6.0 dB SINR threshold
    coords = [(0.0, 0.0, 50.0), (0.0, 0.0, 50.0), (0.0, 0.0, 50.0)]
    coords[weak_idx] = (300.0, 0.0, 50.0)
    coords[strong_idx] = (100.0, 0.0, 50.0)
    coords[2] = (0.0, 0.0, 50.0)

    seed = upstream_seed_for_slots({0: 1, 1: 1})
    sim = run_simpy_timeline(
        coords=coords,
        schedule=[
            {"src": 0, "dst": 2, "next_hop": 2, "pid": 1, "payload_bytes": 20},
            {"src": 1, "dst": 2, "next_hop": 2, "pid": 2, "payload_bytes": 20},
        ],
        seed=seed,
        duration_us=10_000,
    )
    # Both start at t = DIFS(50) + 1*SLOT(20) = 70 us; end at t = 382 us.
    sim_rx_382 = [
        e
        for e in sim["data_rx"]
        if int(e["time_us"]) == 382 and e["destination"] == 2
    ]
    assert len(sim_rx_382) == 1
    assert sim_rx_382[0]["source"] == strong_idx
    assert sim_rx_382[0]["sinr_db"] > 6.0

    def _run_warp_collision(enable_cap: bool) -> dict[str, Any]:
        net = _make_warp_net(
            num_uavs=2,
            coords=coords,
            device=device,
            enable_strongest_capture=enable_cap,
            routes={(0, 2): (2, 1), (1, 2): (2, 1)},
        )
        _inject_warp_packets(
            net,
            [
                {"radio": 0, "dst": 2, "entries": 1, "pid": 1},
                {"radio": 1, "dst": 2, "entries": 1, "pid": 2},
            ],
            rng_overrides={
                0: warp_rng_preimage(1, inclusive=False, second_slot=38),
                1: warp_rng_preimage(1, inclusive=False, second_slot=59),
            },
        )
        return _trace_warp_events(net, stop_time_us=1000)

    wt_v307 = _run_warp_collision(enable_cap=True)
    snap_382 = [x for x in wt_v307["timeline"] if x["time_us"] == 382]
    assert len(snap_382) == 1
    assert snap_382[0]["stats"]["stats_gcs"] == 1
    ack_392 = [
        e
        for e in wt_v307["tx_starts"]
        if e["state"] == "TX_ACK" and e["time_us"] == 392 and e["radio"] == 2
    ]
    assert len(ack_392) == 1
    assert ack_392[0]["next_hop"] == strong_idx

    # Counterexample check: V305 cap=False fails symmetry when weak_idx == 0.
    if weak_idx == 0:
        wt_no_cap = _run_warp_collision(enable_cap=False)
        snap_no_cap = [x for x in wt_no_cap["timeline"] if x["time_us"] == 382]
        assert snap_no_cap[0]["stats"]["stats_gcs"] == 0
