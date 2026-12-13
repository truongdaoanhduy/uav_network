"""V309: verify the UavNetSim-borrowed networking contract BEFORE training.

Scope is deliberately narrow: pinned upstream source and borrowed PHY/MAC constants,
configured queue/header/SINR/HELLO behavior.  This is not a proof of exact
UavNetSim end-to-end equivalence: routing, app payload, RF outage and receiver
capture/lock are separate modeled layers.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

UPSTREAM_COMMIT = "c2703f24eb58cdb557a5f67ded5c7b0368a964ed"
BORROWED_SOURCES = (
    "utils/config.py",
    "utils/ieee_802_11.py",
    "phy/a2a.py",
    "phy/channel.py",
    "mac/csma_ca.py",
    "routing/parameters.py",
    "routing/greedy/greedy.py",
    "routing/dsdv/dsdv.py",
    "routing/dsdv/dsdv_routing_table.py",
    "entities/drone.py",
    "allocation/channel_assignment.py", "scene/airspace.py", "scene/terrain.py",
    "phy/sionna_rt.py", "phy/phy.py", "entities/packet.py",
    "routing/dsdv/dsdv_packet.py", "simulator/metrics.py",
)

# Additional routing files verified against the official GitHub tree at the
# same pin (V399 release evidence records their original blob IDs).
_ARCHIVE_ROUTING_HASHES = {
    'routing/greedy/greedy_neighbor_table.py': 'b55d497c20eb2e569b84c4300c272c5f75d264f2d04fa85164d605e0943b0b28',
    'routing/greedy/greedy_packet.py': 'ef83784abfe41f1427ae9b910d9a93b338cc58ed1061748f3d5c4d82f4401bb9',
}


def _run_checked(args, *, cwd: Path) -> bytes:
    result = subprocess.run(args, cwd=str(cwd), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, check=False)
    if result.returncode:
        raise RuntimeError(
            f"V309 source preflight failed ({' '.join(map(str, args))}): "
            + result.stderr.decode("utf-8", "replace")[-1500:]
        )
    return result.stdout


def verify_pinned_upstream_files(root: Path, watched=BORROWED_SOURCES) -> tuple[str, dict]:
    """Check Git bytes, or the frozen SHA256 manifest in a source archive.

    A source archive intentionally has no Git object database. Its manifest
    is the generated snapshot checked against upstream when releasing it.
    A real checkout always keeps the stronger commit/object comparison.
    """
    upstream = root / "third_party" / "UavNetSim"
    if not upstream.is_dir():
        raise RuntimeError(f"Missing pinned UavNetSim submodule: {upstream}")
    from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE_PIN, SOURCE_HASHES
    has_git = (upstream / '.git').exists()
    head = (_run_checked(["git", "rev-parse", "HEAD"], cwd=upstream).decode().strip()
            if has_git else SOURCE_PIN)
    if head != UPSTREAM_COMMIT:
        raise RuntimeError(f"UavNetSim checkout {head} != pinned {UPSTREAM_COMMIT}")
    hashes = {}
    for rel in watched:
        live_bytes = (upstream / rel).read_bytes()
        digest = hashlib.sha256(live_bytes).hexdigest()
        if has_git:
            expected_bytes = _run_checked(["git", "show", f"{UPSTREAM_COMMIT}:{rel}"], cwd=upstream)
            matches = expected_bytes == live_bytes
        else:
            matches = digest == SOURCE_HASHES.get(rel, _ARCHIVE_ROUTING_HASHES.get(rel))
        if not matches:
            raise RuntimeError(f"Upstream source modified relative to pin: {rel}")
        hashes[rel] = digest
    return head, hashes


def read_pinned_upstream(root: Path) -> dict:
    upstream = root / "third_party" / "UavNetSim"
    head, hashes = verify_pinned_upstream_files(root)
    # Import the actual upstream library in a separate interpreter.  Never import
    # its generic "utils" package into the UAV learner's Python process.
    source = """
import json
from utils import config
d = dict(
    frequency_hz=config.CARRIER_FREQUENCY,
    bit_rate=config.BIT_RATE,
    bandwidth_hz=config.BANDWIDTH,
    tx_power_w=config.TRANSMITTING_POWER,
    noise_power_w=config.noise_power_watt(),
    cca_dbm=config.CCA_THRESHOLD_DBM,
    sinr_db=config.SINR_THRESHOLD_DB,
    cw_min=config.CW_MIN,
    difs_us=config.DIFS_DURATION,
    sifs_us=config.SIFS_DURATION,
    slot_us=config.SLOT_DURATION,
    ack_timeout_us=config.ACK_TIMEOUT,
    ack_bytes=config.ACK_PACKET_LENGTH // 8,
    max_retx=config.MAX_RETRANSMISSION_ATTEMPT,
    queue_cap=config.MAX_QUEUE_SIZE,
    packet_lifetime_us=config.PACKET_LIFETIME,
    header_us=(config.IP_HEADER_LENGTH+config.MAC_HEADER_LENGTH+
               config.PHY_HEADER_LENGTH)/config.BIT_RATE*1e6,
)
print(json.dumps(d, sort_keys=True))
"""
    actual = json.loads(_run_checked([sys.executable, "-c", source], cwd=upstream))
    return dict(commit=head, watched_sha256=hashes, constants=actual)


def verify_v309_borrowed_core(root: Path, params) -> dict:
    upstream = read_pinned_upstream(Path(root))
    u = upstream["constants"]
    from zhang_xue.communication.common import APP_HEADER_B, LOWER_HEADERS_B, US_PER_BYTE
    from zhang_xue.gpu.state_v67 import (
        UAVNETSIM_CCA_W, UAVNETSIM_NOISE_W, UAVNETSIM_SNR_TH_LIN,
        UAVNETSIM_TX_POWER_W, UPSTREAM_DATA_HEADER_US,
        CW_MIN, DIFS_US, SIFS_US, SLOT_US, TX_MAC_ACK_US,
        ACK_TIMEOUT_US, MAX_RETX, PKT_TTL_US,
    )

    def must_equal(name: str, measured, expected) -> None:
        if isinstance(expected, float):
            if not math.isclose(float(measured), float(expected), rel_tol=2e-6, abs_tol=1e-16):
                raise ValueError(f"V309 borrowed {name} mismatch: {measured} vs upstream {expected}")
        elif measured != expected:
            raise ValueError(f"V309 borrowed {name} mismatch: {measured} vs upstream {expected}")

    for name, measured, original in (
        ("tx_power", UAVNETSIM_TX_POWER_W, u["tx_power_w"]),
        ("noise_power", UAVNETSIM_NOISE_W, u["noise_power_w"]),
        ("cca", UAVNETSIM_CCA_W, 10 ** ((u["cca_dbm"] - 30.0) / 10.0)),
        ("sinr", UAVNETSIM_SNR_TH_LIN, 10 ** (u["sinr_db"] / 10.0)),
        ("cw_min", CW_MIN, u["cw_min"]),
        ("difs", DIFS_US, u["difs_us"]),
        ("sifs", SIFS_US, u["sifs_us"]),
        ("slot", SLOT_US, u["slot_us"]),
        ("ack_duration", TX_MAC_ACK_US, u["ack_bytes"] * 8 / u["bit_rate"] * 1e6),
        ("ack_timeout", ACK_TIMEOUT_US, u["ack_timeout_us"]),
        ("max_retx", MAX_RETX, u["max_retx"]),
        ("ttl", PKT_TTL_US, u["packet_lifetime_us"]),
        ("data_header_duration", UPSTREAM_DATA_HEADER_US, u["header_us"]),
        ("lower_header_bytes", LOWER_HEADERS_B, u["header_us"] / US_PER_BYTE),
        ("ds_app_header_bytes", APP_HEADER_B, 12),
        ("queue", params.queue_capacity, u["queue_cap"]),
        ("tx_power_param", params.tx_power_w, u["tx_power_w"]),
        ("noise_param", params.noise_power_w, u["noise_power_w"]),
        ("cca_param", params.cca_threshold_dbm, u["cca_dbm"]),
        ("sinr_param", params.snr_threshold_db, u["sinr_db"]),
    ):
        must_equal(name, measured, original)
    if params.obstacle_model != "uavnetsim_a2a":
        raise ValueError("V309 requires upstream free-space/urban A2A gain mode")
    if params.data_frame_profile != "uavnetsim_plus_ds_app":
        raise ValueError("V309 requires UavNetSim 232us lower headers PLUS 48us DS app header")
    for flag in ("overlap_weighted_sinr_optin", "decouple_wait_ack",
                 "upstream_hello_jitter", "enable_strongest_capture"):
        if getattr(params, flag) is not True:
            raise ValueError(f"V309 requires {flag}=True")
    if params.cw_inclusive_upper != 0:
        raise ValueError("V309 requires UavNetSim's Python randint(0,CW-1) endpoint")
    upstream["scope"] = (
        "PINNED_BORROWED_PHY_MAC_PARAMETERS_AND_OPTIN_BEHAVIORS_ONLY;"
        "NOT_WHOLE_UAVNETSIM_EQUIVALENCE"
    )
    upstream["effective"] = dict(queue_capacity=params.queue_capacity,
                                  data_frame_profile=params.data_frame_profile,
                                  overlap_weighted_sinr=params.overlap_weighted_sinr_optin,
                                  decouple_wait_ack=params.decouple_wait_ack,
                                  hello_jitter=params.upstream_hello_jitter)
    return upstream
