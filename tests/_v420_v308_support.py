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

__all__ = [name for name in globals() if not name.startswith("__")]
