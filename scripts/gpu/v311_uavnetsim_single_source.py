"""V311 fail-closed source->compiled Warp config contract.

A generated scalar snapshot is required by Warp JIT. The original UavNetSim
Python modules remain the sole author of borrowed values. The snapshot must
regenerate to the exact same bytes before V311 can run (no manual edits).

DS/GCS, blackout, data-mule, reward and learned flight are NOT in upstream and
stay in the project layer; this intentionally does not rename path-vector DSDV.
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE, SOURCE_HASHES, SOURCE_PIN

PROJECT_EXTENSIONS = (
    'DS evidence payload 12B application header plus up to 62 x 8B observations',
    'GCS endpoint, E2E generation watermark ACK and multi-origin data mule',
    'blackout geometry and 20B pose telemetry appended to DSDV HELLO (not upstream)',
    'UAV force-action mobility, sensor FoV and mission reward',
    'route_mode=2 uses source UavNetSim independent overlapping-frame SINR, not single-channel receiver lock/capture; historical one-second radio geometry sampling',
)


def apply_v311_source_defaults() -> dict:
    """Effective V311 radio overrides copied from generated original-source data.

    Mutable application-level values are never pulled from unrelated upstream
    simulator mission defaults (10 drones, 600m map, 1024B Poisson DATA, etc).
    """
    return {
        'tx_power_w': SOURCE['tx_power_w'],
        'noise_power_w': SOURCE['noise_w'],
        'cca_threshold_dbm': SOURCE['cca_dbm'],
        'snr_threshold_db': SOURCE['sinr_db'],
        'queue_capacity': SOURCE['queue_cap'],
        'data_frame_profile': 'uavnetsim_plus_ds_app',
        'upstream_hello_jitter': True,
        'overlap_weighted_sinr_optin': True,
        'decouple_wait_ack': True,
        'cw_inclusive_upper': 0,
        'enable_strongest_capture': True,
    }


def verify_v311_single_source(root: Path, params, *, skip_upstream_scan: bool = False) -> dict:
    root=Path(root)
    from scripts.gpu.v309_uavnetsim_borrowed_contract import (
        UPSTREAM_COMMIT, read_pinned_upstream, verify_v309_borrowed_core,
    )
    if SOURCE_PIN != UPSTREAM_COMMIT or SOURCE['source_pin'] != SOURCE_PIN:
        raise RuntimeError('V311 generated source pin does not match V309 upstream pin')
    for key,expected in apply_v311_source_defaults().items():
        actual=getattr(params,key)
        if isinstance(expected,float):
            equal=isinstance(actual,(int,float)) and math.isclose(actual,expected,rel_tol=1e-13,abs_tol=0.0)
        else:
            equal=type(actual)==type(expected) and actual==expected
        if not equal:
            raise ValueError(f'V311 upstream single-source {key}: actual={actual!r}, expected={expected!r}')
    if params.obstacle_model!='uavnetsim_a2a':
        raise ValueError('V311 source-bound PHY requires UavNetSim A2A mode')
    if not skip_upstream_scan:
        # V311 has no arbitrary fallback to project constants when source changes.
        proc=subprocess.run(
            [sys.executable,str(root/'scripts/gpu/generate_v311_uavnetsim_source.py'),'--check'],
            cwd=root,capture_output=True,text=True,
        )
        if proc.returncode:
            raise RuntimeError(f'V311 upstream source snapshot stale: {proc.stdout} {proc.stderr}')
        upstream=read_pinned_upstream(root)
        if dict(SOURCE_HASHES)!=upstream['watched_sha256']:
            raise RuntimeError('V311 mismatch between generated and checked upstream hashes')
        v309=verify_v309_borrowed_core(root,params)
        if v309['commit'] != SOURCE_PIN:
            raise RuntimeError('V309 source contract changed underneath V311')
    return {
        'result':'PASS_SOURCE_BOUND',
        'source_pin':SOURCE_PIN,
        'upstream_file_sha256':dict(SOURCE_HASHES),
        'borrowed_values':{k:SOURCE[k] for k in (
            'frequency_hz','bandwidth_hz','bit_rate','tx_power_w','noise_w','cca_dbm',
            'sinr_db','cw_min','slot_us','sifs_us','difs_us','queue_cap',
            'ack_airtime_us','ack_timeout_us','max_retx','packet_lifetime_us',
            'lower_header_us','hello_airtime_us','hello_interval_us',
            'hello_jitter_min_us','hello_jitter_max_us','neighbor_lifetime_us',
            'a2a_los_exponent','a2a_nlos_exponent','a2a_nlos_extra_loss_db',
        )},
        'app_protocol_extensions':list(PROJECT_EXTENSIONS),
        'strict_whole_uavnetsim_equivalence':False,
    }
